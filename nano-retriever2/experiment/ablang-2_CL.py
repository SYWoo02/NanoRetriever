"""
ablang-2_CL.py
AbLang2 backbone + pos_key 기반 SupCon 대조학습
"""

import gc
import math
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional

import ablang2
import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

CONFIG = {
    "train_csv"  : "./data/using_data/train.csv",
    "val_csv"    : "./data/using_data/val.csv",
    "test_csv"   : "./data/using_data/test.csv",
    "save_path"  : "./train_test/train/best_model_ablang2_poskey.pt",

    "projection_dim"     : 128,
    "cdr3_len_vocab_size": 40,
    "cdr3_len_emb_dim"   : 32,
    "dropout"            : 0.1,

    "n_poskeys"      : 4,
    "k_per_poskey"   : 2,
    "steps_per_epoch": None,

    "epochs"            : 30,
    "encoder_lr"        : 1e-5,
    "head_lr"           : 1e-4,
    "weight_decay"      : 1e-4,
    "accumulation_steps": 8,
    "validate_every"    : 2,
    "grad_clip"         : 1.0,
    "temperature"       : 0.1,

    "eval_batch_size"       : 4,
    "topk_list"             : [1, 5, 10],
    "model_selection_metric": "Recall@1",

    "seed"  : 42,
    "device": "cuda",
}

# ──────────────────────────────────────────────
# Utils
# ──────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_poskey_id(df, poskey2id=None):
    df = df.copy()
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))
    if poskey2id is None:
        poskey2id = {k: i for i, k in enumerate(df["pos_key"].unique())}
    df["poskey_id"] = df["pos_key"].map(poskey2id).fillna(-1).astype(int)
    return df, poskey2id


def format_metrics(metrics):
    parts = []
    for k in sorted([x for x in metrics if x.startswith("Recall@")],
                    key=lambda x: int(x.split("@")[1])):
        parts.append(f"{k}={metrics[k]:.4f}")
    if "MRR" in metrics:
        parts.append(f"MRR={metrics['MRR']:.4f}")
    if "n_eval_queries" in metrics:
        parts.append(f"n={metrics['n_eval_queries']}")
    return " | ".join(parts)

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

class NanobodyDataset(Dataset):
    def __init__(self, df):
        if "sequence_id" not in df.columns:
            df = df.copy()
            df["sequence_id"] = [f"row_{i}" for i in range(len(df))]
        # AbLang2: VH|VL 형식 (VL 없으니 빈 문자열)
        self.sequences    = [f"{s}|" for s in df["heavy_sequence"].tolist()]
        self.cdr3_lens    = df["cdr3_len"].astype(int).tolist()
        self.poskey_ids   = df["poskey_id"].astype(int).tolist()
        self.sequence_ids = df["sequence_id"].astype(str).tolist()

    def __len__(self): return len(self.sequences)

    def __getitem__(self, idx):
        return {
            "sequence"   : self.sequences[idx],
            "cdr3_len"   : self.cdr3_lens[idx],
            "poskey_id"  : self.poskey_ids[idx],
            "sequence_id": self.sequence_ids[idx],
            "row_idx"    : idx,
        }

# ──────────────────────────────────────────────
# Sampler
# ──────────────────────────────────────────────

class PoskeyBalancedBatchSampler(Sampler):
    def __init__(self, df, n_poskeys, k_per_poskey,
                 steps_per_epoch=None, seed=42):
        self.n_poskeys    = n_poskeys
        self.k_per_poskey = k_per_poskey
        self.batch_size   = n_poskeys * k_per_poskey
        self.seed         = seed
        self.epoch        = 0

        self.poskey2idx = defaultdict(list)
        for idx, pid in enumerate(df["poskey_id"].astype(int)):
            self.poskey2idx[pid].append(idx)

        self.poskeys = [pid for pid, idxs in self.poskey2idx.items()
                        if len(idxs) >= 2]

        if len(self.poskeys) < self.n_poskeys:
            raise ValueError(f"유효 poskey 수({len(self.poskeys)})가 "
                             f"n_poskeys({self.n_poskeys})보다 적습니다.")

        total = sum(len(self.poskey2idx[pid]) for pid in self.poskeys)
        self.steps_per_epoch = steps_per_epoch or math.ceil(total / self.batch_size)

    def __len__(self): return self.steps_per_epoch
    def set_epoch(self, epoch): self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        pools     = {}
        ptrs      = {}
        remaining = {}

        for pid in self.poskeys:
            arr = np.array(self.poskey2idx[pid], dtype=np.int64)
            rng.shuffle(arr)
            pools[pid]     = arr
            ptrs[pid]      = 0
            remaining[pid] = len(arr)

        for _ in range(self.steps_per_epoch):
            active = [pid for pid in self.poskeys if remaining[pid] > 0]
            if len(active) < self.n_poskeys:
                for pid in self.poskeys:
                    if remaining[pid] == 0:
                        arr = np.array(self.poskey2idx[pid], dtype=np.int64)
                        rng.shuffle(arr)
                        pools[pid]     = arr
                        ptrs[pid]      = 0
                        remaining[pid] = len(arr)
                active = [pid for pid in self.poskeys if remaining[pid] > 0]

            weights = np.array([remaining[pid] for pid in active], dtype=np.float64)
            weights = weights / weights.sum()
            chosen  = rng.choice(np.array(active, dtype=np.int64),
                                 size=self.n_poskeys, replace=False, p=weights).tolist()

            batch = []
            for pid in chosen:
                arr = pools[pid]
                ptr = ptrs[pid]
                if remaining[pid] >= self.k_per_poskey:
                    sampled = arr[ptr:ptr + self.k_per_poskey].tolist()
                    ptrs[pid]      += self.k_per_poskey
                    remaining[pid] -= self.k_per_poskey
                else:
                    sampled = arr[ptr:].tolist()
                    need    = self.k_per_poskey - len(sampled)
                    extra   = rng.choice(self.poskey2idx[pid], size=need,
                                         replace=len(self.poskey2idx[pid]) < need).tolist()
                    sampled.extend(extra)
                    ptrs[pid]      = len(arr)
                    remaining[pid] = 0
                batch.extend(sampled)
            yield batch

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────

class AbLang2Retriever(nn.Module):
    """
    AbLang2 backbone + CDR3 길이 임베딩 + Projection Head
    hidden_size = 480 (AbLang2)
    """
    def __init__(self, ablang_model, projection_dim=128, dropout=0.1,
                 len_vocab_size=40, len_emb_dim=32, device="cuda"):
        super().__init__()
        self.ablang    = ablang_model
        self.device_str= device
        hidden_size    = 480  # AbLang2 hidden size

        self.len_embedding = nn.Embedding(len_vocab_size, len_emb_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_size + len_emb_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.projection_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, projection_dim),
        )

    def encode(self, sequences):
        tokenized = self.ablang.tokenizer(
            sequences, pad=True, w_extra_tkns=False, device=self.device_str
        )
        rescoding = self.ablang.AbRep(tokenized).last_hidden_states
        return rescoding.mean(dim=1)  # mean pooling → [B, 480]

    def forward(self, sequences, cdr3_len):
        pooled   = self.encode(sequences)
        len_ids  = cdr3_len.long().clamp(0, self.len_embedding.num_embeddings - 1)
        len_feat = self.len_embedding(len_ids)
        fused    = torch.cat([pooled, len_feat], dim=1)
        fused    = self.fusion(fused)
        projected= self.projection_head(fused)
        return F.normalize(projected, p=2, dim=1)

# ──────────────────────────────────────────────
# Loss
# ──────────────────────────────────────────────

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, embeddings, poskey_ids):
        device    = embeddings.device
        B         = embeddings.size(0)
        sim       = torch.matmul(embeddings, embeddings.T) / self.tau
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        label_eq  = poskey_ids.unsqueeze(0) == poskey_ids.unsqueeze(1)
        pos_mask  = label_eq & ~self_mask
        has_pos   = pos_mask.sum(dim=1) > 0
        if has_pos.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        logits      = sim - sim.max(dim=1, keepdim=True).values.detach()
        logits_mask = (~self_mask).float()
        exp_logits  = torch.exp(logits) * logits_mask
        log_prob    = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (
            (log_prob * pos_mask.float()).sum(dim=1) /
            pos_mask.sum(dim=1).clamp(min=1.0)
        )
        return -mean_log_prob_pos[has_pos].mean()

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model, df, device, batch_size=64, tag=""):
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

    x     = np.concatenate(embs)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def retrieval_eval(xq, xb, query_pids, ref_pids, topk_list):
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    _, I  = index.search(xq, max(topk_list))

    pid2ref     = defaultdict(set)
    for j, pid in enumerate(ref_pids): pid2ref[pid].add(j)

    recall_hits = defaultdict(int)
    rr_list     = []
    n_eval      = 0

    for i, q_pid in enumerate(query_pids):
        positives = pid2ref.get(q_pid, set())
        if not positives: continue
        ranked = I[i].tolist()
        for k in topk_list:
            if any(j in positives for j in ranked[:k]):
                recall_hits[k] += 1
        rr = next((1.0/(r+1) for r, j in enumerate(ranked) if j in positives), 0.0)
        rr_list.append(rr)
        n_eval += 1

    result = {f"Recall@{k}": recall_hits[k] / max(n_eval, 1) for k in topk_list}
    result["MRR"]            = float(np.mean(rr_list)) if rr_list else 0.0
    result["n_eval_queries"] = n_eval
    return result


def validate(model, df_train, df_val, device, cfg):
    xb = extract_embeddings(model, df_train, device, cfg["eval_batch_size"], tag="train-ref")
    xq = extract_embeddings(model, df_val,   device, cfg["eval_batch_size"], tag="val-query")
    return retrieval_eval(xq, xb,
                          df_val["poskey_id"].astype(int).tolist(),
                          df_train["poskey_id"].astype(int).tolist(),
                          cfg["topk_list"])


def final_test_eval(model, df_train, df_val, df_test, device, cfg):
    df_ref = pd.concat([df_train, df_val]).reset_index(drop=True)
    xb = extract_embeddings(model, df_ref,  device, cfg["eval_batch_size"], tag="train+val-ref")
    xq = extract_embeddings(model, df_test, device, cfg["eval_batch_size"], tag="test-query")
    return retrieval_eval(xq, xb,
                          df_test["poskey_id"].astype(int).tolist(),
                          df_ref["poskey_id"].astype(int).tolist(),
                          cfg["topk_list"])

# ──────────────────────────────────────────────
# Train
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion,
                    device, accumulation_steps, grad_clip, dataset_size):
    model.train()
    total_loss = 0.0
    steps      = 0
    used_rows  = set()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, start=1):
        sequences  = batch["sequence"]
        cdr3_len   = batch["cdr3_len"].to(device)
        poskey_ids = batch["poskey_id"].to(device)

        embeddings = model(sequences, cdr3_len)
        loss = criterion(embeddings, poskey_ids) / accumulation_steps
        loss.backward()

        used_rows.update(batch["row_idx"].tolist())

        if step % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accumulation_steps
        steps      += 1

        if step % 20 == 0:
            print(f"  [train] step={step}/{len(loader)} "
                  f"loss={total_loss/steps:.4f}", flush=True)

    if steps % accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(
            list(model.fusion.parameters()) +
            list(model.projection_head.parameters()) +
            list(model.len_embedding.parameters()),
            max_norm=grad_clip
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return {
        "loss"    : total_loss / max(steps, 1),
        "coverage": len(used_rows) / max(dataset_size, 1),
        "unique_rows": len(used_rows),
    }

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def collate_fn(batch):
    return {
        "sequence" : [x["sequence"]  for x in batch],
        "cdr3_len" : torch.tensor([x["cdr3_len"]  for x in batch], dtype=torch.long),
        "poskey_id": torch.tensor([x["poskey_id"] for x in batch], dtype=torch.long),
        "row_idx"  : torch.tensor([x["row_idx"]   for x in batch], dtype=torch.long),
    }


def main():
    cfg = CONFIG
    set_seed(cfg["seed"])
    os.makedirs(os.path.dirname(cfg["save_path"]), exist_ok=True)

    device = torch.device(cfg["device"])
    print(f"device: {device}", flush=True)

    # ── 데이터
    print("[1] 데이터 로딩...", flush=True)
    df_train_raw = pd.read_csv(cfg["train_csv"], keep_default_na=False)
    df_val_raw   = pd.read_csv(cfg["val_csv"],   keep_default_na=False)
    df_test_raw  = pd.read_csv(cfg["test_csv"],  keep_default_na=False)

    df_all = pd.concat([df_train_raw, df_val_raw, df_test_raw])
    _, poskey2id = add_poskey_id(df_all)

    df_train, _ = add_poskey_id(df_train_raw, poskey2id)
    df_val,   _ = add_poskey_id(df_val_raw,   poskey2id)
    df_test,  _ = add_poskey_id(df_test_raw,  poskey2id)

    counts        = df_train.groupby("poskey_id")["heavy_sequence"].nunique()
    valid_poskeys = counts[counts >= 2].index
    df_train      = df_train[df_train["poskey_id"].isin(valid_poskeys)].reset_index(drop=True)
    df_val        = df_val[df_val["poskey_id"]   != -1].reset_index(drop=True)
    df_test       = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

    print(f"  train: {len(df_train):,}건 | poskey {df_train['poskey_id'].nunique()}개")
    print(f"  val  : {len(df_val):,}건   | poskey {df_val['poskey_id'].nunique()}개")
    print(f"  test : {len(df_test):,}건  | poskey {df_test['poskey_id'].nunique()}개")

    # ── AbLang2 모델
    print("[2] AbLang2 로딩...", flush=True)
    ablang = ablang2.pretrained(
        model_to_use='ablang2-paired',
        random_init=False,
        ncpu=1,
        device=cfg["device"]
    )

    model = AbLang2Retriever(
        ablang_model   = ablang,
        projection_dim = cfg["projection_dim"],
        dropout        = cfg["dropout"],
        len_vocab_size = cfg["cdr3_len_vocab_size"],
        len_emb_dim    = cfg["cdr3_len_emb_dim"],
        device         = cfg["device"],
    ).to(device)

    # ── DataLoader
    print("[3] DataLoader 구성...", flush=True)
    train_dataset = NanobodyDataset(df_train)
    train_sampler = PoskeyBalancedBatchSampler(
        df=df_train, n_poskeys=cfg["n_poskeys"],
        k_per_poskey=cfg["k_per_poskey"],
        steps_per_epoch=cfg["steps_per_epoch"],
        seed=cfg["seed"],
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler,
        collate_fn=collate_fn, num_workers=0,
    )
    print(f"  배치 크기   : {cfg['n_poskeys']} × {cfg['k_per_poskey']} = {cfg['n_poskeys']*cfg['k_per_poskey']}")
    print(f"  steps/epoch : {len(train_sampler)}")

    # ── Optimizer
    optimizer = torch.optim.AdamW([
        {"params": model.ablang.AbRep.parameters(),  # ← encoder 추가
        "lr": cfg["encoder_lr"], "weight_decay": cfg["weight_decay"]},
        {"params": model.fusion.parameters(),
        "lr": cfg["head_lr"], "weight_decay": cfg["weight_decay"]},
        {"params": model.projection_head.parameters(),
        "lr": cfg["head_lr"], "weight_decay": cfg["weight_decay"]},
        {"params": model.len_embedding.parameters(),
        "lr": cfg["head_lr"], "weight_decay": cfg["weight_decay"]},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"]
    )
    criterion = SupConLoss(temperature=cfg["temperature"])

    # ── 학습
    print("[4] 학습 시작...", flush=True)
    best_metric = -1.0
    best_epoch  = -1

    for epoch in range(1, cfg["epochs"] + 1):
        print(f"\n{'='*60}", flush=True)
        print(f"Epoch {epoch}/{cfg['epochs']}", flush=True)

        train_sampler.set_epoch(epoch)
        stats = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, cfg["accumulation_steps"],
            cfg["grad_clip"], len(train_dataset),
        )
        scheduler.step()

        print(f"  loss={stats['loss']:.4f} | "
              f"coverage={stats['coverage']:.3f} "
              f"({stats['unique_rows']:,}/{len(train_dataset):,})", flush=True)

        if epoch % cfg["validate_every"] == 0:
            print("  [validation: query=val / reference=train]", flush=True)
            val_metrics = validate(model, df_train, df_val, device, cfg)
            print(f"  {format_metrics(val_metrics)}", flush=True)

            score = val_metrics[cfg["model_selection_metric"]]
            if score > best_metric:
                best_metric = score
                best_epoch  = epoch
                torch.save({
                    "epoch"           : epoch,
                    "best_metric"     : best_metric,
                    "model_state_dict": model.state_dict(),  # ← 전체 저장
                    "poskey2id"       : poskey2id,
                    "config"          : cfg,
                }, cfg["save_path"])
                print(f"  💾 best model 저장 "
                      f"({cfg['model_selection_metric']}={best_metric:.4f}, "
                      f"epoch={best_epoch})", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n학습 완료.", flush=True)
    print(f"best {cfg['model_selection_metric']}: {best_metric:.4f} (epoch {best_epoch})", flush=True)

    # ── 최종 test 평가
    print("\n[5] best checkpoint 로드 후 최종 test 평가...", flush=True)
    ckpt = torch.load(cfg["save_path"], map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = final_test_eval(model, df_train, df_val, df_test, device, cfg)
    print(f"  [final test: query=test / reference=train+val]", flush=True)
    print(f"  {format_metrics(test_metrics)}", flush=True)


if __name__ == "__main__":
    main()