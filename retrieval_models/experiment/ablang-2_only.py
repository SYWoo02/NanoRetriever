import ablang2
import numpy as np
import pandas as pd
import torch
import faiss
from collections import defaultdict

device = "cuda"

ablang = ablang2.pretrained(
    model_to_use='ablang2-paired',
    random_init=False,
    ncpu=1,
    device=device
)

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
def get_embeddings(df, tag="", batch_size=64):
    # VH만 있으니 VL을 빈 문자열로
    seqs = [f"{s}|" for s in df["heavy_sequence"].tolist()]
    embs, pids = [], []
    total = (len(seqs) + batch_size - 1) // batch_size
    for step, i in enumerate(range(0, len(seqs), batch_size), start=1):
        batch = seqs[i:i+batch_size]
        tokenized = ablang.tokenizer(batch, pad=True,
                                     w_extra_tkns=False, device=device)
        rescoding  = ablang.AbRep(tokenized).last_hidden_states
        seqcoding  = rescoding.mean(dim=1)                # mean pooling
        seqcoding  = torch.nn.functional.normalize(seqcoding, p=2, dim=1)
        embs.append(seqcoding.cpu().numpy().astype("float32"))
        pids.extend(df["poskey_id"].iloc[i:i+batch_size].tolist())
        if step % 20 == 0 or step == total:
            print(f"  [{tag}] step {step}/{total}", flush=True)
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

# 데이터 로딩
df_train_raw = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val_raw   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test_raw  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

df_all = pd.concat([df_train_raw, df_val_raw, df_test_raw])
_, poskey2id = add_poskey_id(df_all)

df_ref,  _ = add_poskey_id(pd.concat([df_train_raw, df_val_raw]).reset_index(drop=True), poskey2id)
df_test, _ = add_poskey_id(df_test_raw, poskey2id)
df_test    = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

print(f"전체 test : {len(df_test_raw)}건")
print(f"평가 가능 : {len(df_test)}건")

print("\nref(train+val) 임베딩 추출 중...")
xb, r_pids = get_embeddings(df_ref,  tag="ref")
print("test 임베딩 추출 중...")
xq, q_pids = get_embeddings(df_test, tag="test")

metrics = eval_retrieval(xq, xb, q_pids, r_pids)
print(f"\n📊 AbLang2 only (test 기준):")
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")