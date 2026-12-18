import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from collections import defaultdict
from dataclasses import dataclass

def add_poskey_id(df, poskey2id=None):
    df = df.copy()
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))
    if poskey2id is None:
        poskey2id = {k: i for i, k in enumerate(df["pos_key"].unique())}
    df["poskey_id"] = df["pos_key"].map(poskey2id).fillna(-1).astype(int)
    return df, poskey2id

class NanobodyDataset(Dataset):
    def __init__(self, df):
        if "sequence_id" not in df.columns:
            df = df.copy()
            df["sequence_id"] = [f"row_{i}" for i in range(len(df))]
        # ESM-2 스페이스 분리
        self.sequences    = [" ".join(list(s)) for s in df["heavy_sequence"].tolist()]
        self.cdr3s        = [" ".join(list(s)) for s in df["cdr3"].tolist()]
        self.cdr3_lens    = df["cdr3_len"].astype(int).tolist()
        self.poskey_ids   = df["poskey_id"].astype(int).tolist()
        self.sequence_ids = df["sequence_id"].astype(str).tolist()

    def __len__(self): return len(self.sequences)

    def __getitem__(self, idx):
        return {
            "sequence"   : self.sequences[idx],
            "cdr3"       : self.cdr3s[idx],
            "cdr3_len"   : self.cdr3_lens[idx],
            "poskey_id"  : self.poskey_ids[idx],
            "sequence_id": self.sequence_ids[idx],
            "row_idx"    : idx,
        }

@dataclass
class NanobodyCollator:
    tokenizer      : AutoTokenizer
    max_length     : int = 300
    max_cdr3_length: int = 64

    def __call__(self, batch):
        sequences  = [x["sequence"]  for x in batch]
        cdr3s      = [x["cdr3"]      for x in batch]
        cdr3_lens  = [x["cdr3_len"]  for x in batch]
        poskey_ids = [x["poskey_id"] for x in batch]

        enc_full = self.tokenizer(sequences, padding=True, truncation=True,
                                  max_length=self.max_length, return_tensors="pt")
        enc_cdr3 = self.tokenizer(cdr3s, padding=True, truncation=True,
                                  max_length=self.max_cdr3_length, return_tensors="pt")
        return {
            "full_input_ids"      : enc_full["input_ids"],
            "full_attention_mask" : enc_full["attention_mask"],
            "cdr3_input_ids"      : enc_cdr3["input_ids"],
            "cdr3_attention_mask" : enc_cdr3["attention_mask"],
            "cdr3_len"            : torch.tensor(cdr3_lens,  dtype=torch.long),
            "poskey_ids"          : torch.tensor(poskey_ids, dtype=torch.long),
        }

class ESM2Retriever(nn.Module):
    def __init__(self, model_name, projection_dim=128, dropout=0.1,
                 len_vocab_size=40, len_emb_dim=32):
        super().__init__()
        self.encoder       = AutoModel.from_pretrained(model_name)
        hidden_size        = self.encoder.config.hidden_size  # ESM-2 150M: 640
        self.len_embedding = nn.Embedding(len_vocab_size, len_emb_dim)
        self.fusion        = nn.Sequential(
            nn.Linear(hidden_size + hidden_size + len_emb_dim, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
        )
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, projection_dim),
        )

    def mean_pooling(self, last_hidden_state, attention_mask):
        mask   = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        return summed / mask.sum(dim=1).clamp(min=1e-9)

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pooling(out.last_hidden_state, attention_mask)

    def forward(self, full_input_ids, full_attention_mask,
                cdr3_input_ids, cdr3_attention_mask, cdr3_len):
        full_pooled = self.encode(full_input_ids, full_attention_mask)
        cdr3_pooled = self.encode(cdr3_input_ids, cdr3_attention_mask)
        len_ids     = cdr3_len.long().clamp(0, self.len_embedding.num_embeddings - 1)
        len_feat    = self.len_embedding(len_ids)
        fused       = torch.cat([full_pooled, cdr3_pooled, len_feat], dim=1)
        fused       = self.fusion(fused)
        projected   = self.projection_head(fused)
        return F.normalize(projected, p=2, dim=1)

# ── 모델 로딩
device    = torch.device("cuda")
ckpt      = torch.load("./train_test/train/best_model_esm2_poskey.pt", map_location=device)
cfg       = ckpt["config"]
poskey2id = ckpt["poskey2id"]

tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
model     = ESM2Retriever(
    cfg["model_name"], cfg["projection_dim"], cfg["dropout"],
    cfg["cdr3_len_vocab_size"], cfg["cdr3_len_emb_dim"],
).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# ── 데이터 로딩
df_train_raw = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val_raw   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test_raw  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

# reference = train+val
df_ref  = pd.concat([df_train_raw, df_val_raw]).reset_index(drop=True)
df_ref, _ = add_poskey_id(df_ref, poskey2id)

# query = test (poskey가 ref에 있는 것만)
df_test, _ = add_poskey_id(df_test_raw, poskey2id)
df_test    = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

print(f"전체 test : {len(df_test_raw)}건")
print(f"평가 가능 : {len(df_test)}건 (poskey 매칭)")

# ── 임베딩 추출
collator = NanobodyCollator(tokenizer, cfg["max_length"], cfg["max_cdr3_length"])

def get_embeddings(df, tag=""):
    loader = DataLoader(NanobodyDataset(df), batch_size=32,
                        shuffle=False, collate_fn=collator, num_workers=0)
    total = len(loader)
    embs  = []
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            emb = model(
                batch["full_input_ids"].to(device),
                batch["full_attention_mask"].to(device),
                batch["cdr3_input_ids"].to(device),
                batch["cdr3_attention_mask"].to(device),
                batch["cdr3_len"].to(device),
            )
            embs.append(emb.cpu().numpy().astype("float32"))
            if step % 20 == 0 or step == total:
                print(f"  [{tag}] step {step}/{total}", flush=True)
    x = np.concatenate(embs)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

print("\nref(train+val) 임베딩 추출 중...")
xb = get_embeddings(df_ref,  tag="ref")
print("test 임베딩 추출 중...")
xq = get_embeddings(df_test, tag="test")

# ── FAISS 검색
index = faiss.IndexFlatIP(xb.shape[1])
index.add(xb)
_, I = index.search(xq, 10)

# ── 평가
ref_pids   = df_ref["poskey_id"].astype(int).tolist()
query_pids = df_test["poskey_id"].astype(int).tolist()

pid2ref = defaultdict(set)
for j, pid in enumerate(ref_pids): pid2ref[pid].add(j)

recall_hits = defaultdict(int)
rr_list, n_eval = [], 0

for i, q_pid in enumerate(query_pids):
    positives = pid2ref.get(q_pid, set())
    if not positives: continue
    ranked = I[i].tolist()
    for k in [1, 5, 10]:
        if any(j in positives for j in ranked[:k]):
            recall_hits[k] += 1
    rr = next((1.0/(r+1) for r, j in enumerate(ranked) if j in positives), 0.0)
    rr_list.append(rr)
    n_eval += 1

print(f"\n📊 ESM-2 + CL (test 기준):")
for k in [1, 5, 10]:
    print(f"  Recall@{k}  : {recall_hits[k]/max(n_eval,1):.4f}")
print(f"  MRR       : {sum(rr_list)/max(n_eval,1):.4f}")
print(f"  n_eval    : {n_eval}")