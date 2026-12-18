# esm-2_only.py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import faiss
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from collections import defaultdict

MODEL_NAME = "facebook/esm2_t30_150M_UR50D"

def add_poskey_id(df, poskey2id=None):
    df = df.copy()
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))
    if poskey2id is None:
        poskey2id = {k: i for i, k in enumerate(df["pos_key"].unique())}
    df["poskey_id"] = df["pos_key"].map(poskey2id).fillna(-1).astype(int)
    return df, poskey2id

@torch.no_grad()
def get_embeddings(model, tokenizer, df, device, batch_size=64):
    model.eval()

    # ESM-2는 토크나이저 방식이 달라서 스페이스 추가 필요
    # 나노바디 서열을 아미노산 단위로 스페이스 분리
    seqs = [" ".join(list(seq)) for seq in df["heavy_sequence"].tolist()]

    embs, pids = [], []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i+batch_size]
        enc   = tokenizer(batch, padding=True, truncation=True,
                          max_length=200, return_tensors="pt").to(device)
        out   = model(**enc)
        mask  = enc["attention_mask"].unsqueeze(-1).float()
        emb   = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        emb   = F.normalize(emb, dim=-1)
        embs.append(emb.cpu().numpy().astype("float32"))
        pids.extend(df["poskey_id"].iloc[i:i+batch_size].tolist())

        step = i // batch_size + 1
        total = (len(seqs) + batch_size - 1) // batch_size
        if step % 20 == 0 or step == total:
            print(f"  배치 {step}/{total}", flush=True)

    return np.concatenate(embs), pids

def eval_retrieval(xq, xb, q_pids, r_pids, topk=[1,5,10]):
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    _, I  = index.search(xq, max(topk))
    pid2ref = defaultdict(set)
    for j, p in enumerate(r_pids): pid2ref[p].add(j)
    hits = defaultdict(int)
    rr_list = []
    n = 0
    for i, qp in enumerate(q_pids):
        pos = pid2ref.get(qp, set())
        if not pos: continue
        ranked = I[i].tolist()
        for k in topk:
            if any(j in pos for j in ranked[:k]): hits[k] += 1
        rr = next((1.0/(r+1) for r,j in enumerate(ranked) if j in pos), 0.0)
        rr_list.append(rr)
        n += 1
    result = {f"Recall@{k}": hits[k]/max(n,1) for k in topk}
    result["MRR"] = sum(rr_list)/max(n,1)
    result["n"]   = n
    return result

device    = torch.device("cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModel.from_pretrained(MODEL_NAME).to(device)

df_train_raw = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val_raw   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test_raw  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

# train+val+test 전체 기준으로 poskey2id 생성
df_all = pd.concat([df_train_raw, df_val_raw, df_test_raw])
_, poskey2id = add_poskey_id(df_all)

# reference = train+val
df_ref,  _ = add_poskey_id(pd.concat([df_train_raw, df_val_raw]).reset_index(drop=True), poskey2id)

# query = test (poskey가 ref에 있는 것만)
df_test, _ = add_poskey_id(df_test_raw, poskey2id)
df_test    = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

print(f"전체 test : {len(df_test_raw)}건")
print(f"평가 가능 : {len(df_test)}건 (poskey 매칭)")

print("\nref(train+val) 임베딩 추출 중...")
xb, r_pids = get_embeddings(model, tokenizer, df_ref,  device)
print("test 임베딩 추출 중...")
xq, q_pids = get_embeddings(model, tokenizer, df_test, device)

metrics = eval_retrieval(xq, xb, q_pids, r_pids)
print(f"\n📊 ESM-2 only (test 기준):")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")