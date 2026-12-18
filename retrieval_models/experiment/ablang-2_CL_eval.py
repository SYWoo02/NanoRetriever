import ablang2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from collections import defaultdict

def add_poskey_id(df, poskey2id=None):
    df = df.copy()
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))
    if poskey2id is None:
        poskey2id = {k: i for i, k in enumerate(df["pos_key"].unique())}
    df["poskey_id"] = df["pos_key"].map(poskey2id).fillna(-1).astype(int)
    return df, poskey2id

class AbLang2Retriever(nn.Module):
    def __init__(self, ablang_model, projection_dim=128, dropout=0.1,
                 len_vocab_size=40, len_emb_dim=32, device="cuda"):
        super().__init__()
        self.ablang     = ablang_model
        self.device_str = device
        hidden_size     = 480
        self.len_embedding = nn.Embedding(len_vocab_size, len_emb_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size + len_emb_dim, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
        )
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, projection_dim),
        )

    def encode(self, sequences):
        tokenized = self.ablang.tokenizer(
            sequences, pad=True, w_extra_tkns=False, device=self.device_str)
        rescoding = self.ablang.AbRep(tokenized).last_hidden_states
        return rescoding.mean(dim=1)

    def forward(self, sequences, cdr3_len):
        pooled   = self.encode(sequences)
        len_ids  = cdr3_len.long().clamp(0, self.len_embedding.num_embeddings - 1)
        len_feat = self.len_embedding(len_ids)
        fused    = torch.cat([pooled, len_feat], dim=1)
        fused    = self.fusion(fused)
        return F.normalize(self.projection_head(fused), p=2, dim=1)

@torch.no_grad()
def get_embeddings(model, df, device, batch_size=8, tag=""):
    model.eval()
    seqs      = [f"{s}|" for s in df["heavy_sequence"].tolist()]
    cdr3_lens = df["cdr3_len"].astype(int).tolist()
    total     = (len(seqs) + batch_size - 1) // batch_size
    embs      = []
    for step, i in enumerate(range(0, len(seqs), batch_size), start=1):
        batch_seqs = seqs[i:i+batch_size]
        batch_lens = torch.tensor(cdr3_lens[i:i+batch_size], dtype=torch.long).to(device)
        emb = model(batch_seqs, batch_lens)
        embs.append(emb.cpu().numpy().astype("float32"))
        if step % 20 == 0 or step == total:
            print(f"  [{tag}] step {step}/{total}", flush=True)
    x = np.concatenate(embs)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def eval_retrieval(xq, xb, q_pids, r_pids, topk=[1,5,10]):
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    _, I  = index.search(xq, max(topk))
    pid2ref = defaultdict(set)
    for j, p in enumerate(r_pids): pid2ref[p].add(j)
    hits, rr_list, n = defaultdict(int), [], 0
    for i, qp in enumerate(q_pids):
        pos = pid2ref.get(qp, set())
        if not pos: continue
        ranked = I[i].tolist()
        for k in topk:
            if any(j in pos for j in ranked[:k]): hits[k] += 1
        rr = next((1.0/(r+1) for r, j in enumerate(ranked) if j in pos), 0.0)
        rr_list.append(rr)
        n += 1
    result = {f"Recall@{k}": hits[k]/max(n,1) for k in topk}
    result["MRR"] = sum(rr_list)/max(n,1)
    result["n"]   = n
    return result

# ── 메인
device    = "cuda"
ckpt      = torch.load("./train_test/train/best_model_ablang2_poskey.pt", map_location=device)
poskey2id = ckpt["poskey2id"]
cfg       = ckpt["config"]

ablang = ablang2.pretrained('ablang2-paired', random_init=False, ncpu=1, device=device)
model  = AbLang2Retriever(ablang, cfg["projection_dim"], cfg["dropout"],
                          cfg["cdr3_len_vocab_size"], cfg["cdr3_len_emb_dim"],
                          device=device).to(device)

# ── 체크포인트 로딩 (encoder 학습 버전 vs head만 버전 자동 감지)
if "model_state_dict" in ckpt:
    model.load_state_dict(ckpt["model_state_dict"])
    print("✅ 전체 모델 로딩 (encoder 학습 버전)")
else:
    model.fusion.load_state_dict(ckpt["fusion"])
    model.projection_head.load_state_dict(ckpt["projection_head"])
    model.len_embedding.load_state_dict(ckpt["len_embedding"])
    print("✅ Head만 로딩 (encoder 고정 버전)")
model.eval()

# ── 데이터
df_train_raw = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val_raw   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test_raw  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

df_ref  = pd.concat([df_train_raw, df_val_raw]).reset_index(drop=True)
df_ref, _ = add_poskey_id(df_ref, poskey2id)
df_test, _ = add_poskey_id(df_test_raw, poskey2id)
df_test    = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

print(f"전체 test : {len(df_test_raw)}건")
print(f"평가 가능 : {len(df_test)}건")

print("\nref(train+val) 임베딩 추출 중...")
xb = get_embeddings(model, df_ref,  device, batch_size=8, tag="ref")
print("test 임베딩 추출 중...")
xq = get_embeddings(model, df_test, device, batch_size=8, tag="test")

metrics = eval_retrieval(xq, xb,
                         df_test["poskey_id"].astype(int).tolist(),
                         df_ref["poskey_id"].astype(int).tolist())
print(f"\n📊 AbLang2 + CL (test 기준):")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# 실행 전 키 확인
# ckpt = torch.load("./train_test/train/best_model_ablang2_poskey.pt", map_location="cpu")
# print(ckpt.keys())