# 클로드가 짜준 코드

"""
train_poskey.py
나노바디 pos_key (v_gene + j_gene + cdr3_len) 기반 SupCon 대조학습
"""

import gc
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModel, AutoTokenizer

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

CONFIG = {
    # 경로
    "model_name" : "NaturalAntibody/nanoBERT",
    "train_csv"  : "./data/using_data/train.csv",
    "val_csv"    : "./data/using_data/val.csv",
    "test_csv"   : "./data/using_data/test.csv",
    "save_path"  : "./train_test/train/best_model_poskey.pt",

    # 모델
    "projection_dim"     : 128,
    "max_length"         : 200,
    "max_cdr3_length"    : 32,
    "cdr3_len_vocab_size": 40,
    "cdr3_len_emb_dim"   : 32,
    "dropout"            : 0.1,

    # 배치
    "n_poskeys"      : 32,   # 배치당 pos_key 수
    "k_per_poskey"   : 2,    # pos_key당 나노바디 수 (배치 크기 = 32 × 2 = 64)
    "steps_per_epoch": None, # None이면 전체 데이터 기준 자동 계산

    # 학습
    "epochs"            : 30,
    "encoder_lr"        : 1e-5,
    "head_lr"           : 1e-4,
    "weight_decay"      : 1e-4,
    "accumulation_steps": 1,
    "validate_every"    : 2,
    "grad_clip"         : 1.0,

    # Loss
    "temperature": 0.1,

    # 평가
    "eval_batch_size"       : 64,
    "val_query_limit"       : None,
    "topk_list"             : [1, 5, 10],
    "model_selection_metric": "Recall@1",

    # 기타
    "seed"        : 42,
    "num_workers" : 0,
    "pin_memory"  : True,
}

# ──────────────────────────────────────────────
# Utils
# ──────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_poskey_id(df: pd.DataFrame, poskey2id: Optional[Dict] = None):
    """
    pos_key = v_gene|j_gene|cdr3_len
    poskey_id = 정수 ID
    poskey2id가 None이면 새로 생성 (train용)
    poskey2id가 주어지면 기존 매핑 사용 (val/test용)
    """
    df = df.copy()
    df["pos_key"] = (
        df["v_gene"].astype(str) + "|" +
        df["j_gene"].astype(str) + "|" +
        df["cdr3_len"].astype(str)
    )

    if poskey2id is None:
        poskeys   = df["pos_key"].unique()
        poskey2id = {k: i for i, k in enumerate(poskeys)}

    df["poskey_id"] = df["pos_key"].map(poskey2id).fillna(-1).astype(int)
    return df, poskey2id


def ensure_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    required = ["heavy_sequence", "cdr3", "cdr3_len", "poskey_id"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"필수 컬럼 없음: {col}")
    if "sequence_id" not in df.columns:
        df["sequence_id"] = [f"row_{i}" for i in range(len(df))]
    df["cdr3_len"]   = df["cdr3_len"].astype(int)
    df["poskey_id"]  = df["poskey_id"].astype(int)
    df["sequence_id"]= df["sequence_id"].astype(str)
    return df.reset_index(drop=True)


def format_metrics(metrics: Dict) -> str:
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
    def __init__(self, df: pd.DataFrame):
        self.df          = ensure_dataframe(df)
        self.sequences   = self.df["heavy_sequence"].tolist()
        self.cdr3s       = self.df["cdr3"].tolist()
        self.cdr3_lens   = self.df["cdr3_len"].tolist()
        self.poskey_ids  = self.df["poskey_id"].tolist()
        self.sequence_ids= self.df["sequence_id"].tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        return {
            "sequence"   : self.sequences[idx],
            "cdr3"       : self.cdr3s[idx],
            "cdr3_len"   : self.cdr3_lens[idx],
            "poskey_id"  : self.poskey_ids[idx],
            "sequence_id": self.sequence_ids[idx],
            "row_idx"    : idx,
        }

# ──────────────────────────────────────────────
# Sampler
# ──────────────────────────────────────────────

class PoskeyBalancedBatchSampler(Sampler):
    """
    배치를 N pos_key × K 나노바디로 구성
    같은 배치 안에서 같은 poskey_id = positive 자동 생성
    """

    def __init__(
        self,
        df              : pd.DataFrame,
        n_poskeys       : int,
        k_per_poskey    : int,
        steps_per_epoch : Optional[int] = None,
        seed            : int = 42,
    ):
        self.n_poskeys    = n_poskeys
        self.k_per_poskey = k_per_poskey
        self.batch_size   = n_poskeys * k_per_poskey
        self.seed         = seed
        self.epoch        = 0

        self.poskey2idx: Dict[int, List[int]] = defaultdict(list)
        for idx, pid in enumerate(df["poskey_id"].astype(int)):
            self.poskey2idx[pid].append(idx)

        # 나노바디 2개 이상인 pos_key만 사용
        self.poskeys = [pid for pid, idxs in self.poskey2idx.items()
                        if len(idxs) >= 2]

        if len(self.poskeys) < self.n_poskeys:
            raise ValueError(
                f"유효 poskey 수({len(self.poskeys)})가 "
                f"n_poskeys({self.n_poskeys})보다 적습니다."
            )

        total = sum(len(self.poskey2idx[pid]) for pid in self.poskeys)
        self.steps_per_epoch = steps_per_epoch or math.ceil(total / self.batch_size)

    def __len__(self):
        return self.steps_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        pools    : Dict[int, np.ndarray] = {}
        ptrs     : Dict[int, int]        = {}
        remaining: Dict[int, int]        = {}

        for pid in self.poskeys:
            arr = np.array(self.poskey2idx[pid], dtype=np.int64)
            rng.shuffle(arr)
            pools[pid]     = arr
            ptrs[pid]      = 0
            remaining[pid] = len(arr)

        for _ in range(self.steps_per_epoch):
            active = [pid for pid in self.poskeys if remaining[pid] > 0]

            # pool 소진 시 보충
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

            chosen = rng.choice(
                np.array(active, dtype=np.int64),
                size=self.n_poskeys,
                replace=False,
                p=weights,
            ).tolist()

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
                    extra   = rng.choice(
                        self.poskey2idx[pid],
                        size=need,
                        replace=len(self.poskey2idx[pid]) < need,
                    ).tolist()
                    sampled.extend(extra)
                    ptrs[pid]      = len(arr)
                    remaining[pid] = 0

                batch.extend(sampled)

            yield batch

# ──────────────────────────────────────────────
# Collator
# ──────────────────────────────────────────────

@dataclass
class NanobodyCollator:
    tokenizer      : AutoTokenizer
    max_length     : int = 200
    max_cdr3_length: int = 32

    def __call__(self, batch: List[Dict]) -> Dict:
        sequences    = [x["sequence"]    for x in batch]
        cdr3s        = [x["cdr3"]        for x in batch]
        cdr3_lens    = [x["cdr3_len"]    for x in batch]
        poskey_ids   = [x["poskey_id"]   for x in batch]
        sequence_ids = [x["sequence_id"] for x in batch]
        row_indices  = [x["row_idx"]     for x in batch]

        encoded_full = self.tokenizer(
            sequences,
            padding=True, truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded_cdr3 = self.tokenizer(
            cdr3s,
            padding=True, truncation=True,
            max_length=self.max_cdr3_length,
            return_tensors="pt",
        )

        return {
            "full_input_ids"      : encoded_full["input_ids"],
            "full_attention_mask" : encoded_full["attention_mask"],
            "cdr3_input_ids"      : encoded_cdr3["input_ids"],
            "cdr3_attention_mask" : encoded_cdr3["attention_mask"],
            "cdr3_len"            : torch.tensor(cdr3_lens,  dtype=torch.long),
            "poskey_ids"          : torch.tensor(poskey_ids, dtype=torch.long),
            "row_indices"         : torch.tensor(row_indices,dtype=torch.long),
            "sequence_ids"        : sequence_ids,
        }

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────

class NanoRetriever(nn.Module):
    def __init__(
        self,
        model_name     : str,
        projection_dim : int = 128,
        dropout        : float = 0.1,
        len_vocab_size : int = 40,
        len_emb_dim    : int = 32,
    ):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(model_name)
        hidden_size     = self.encoder.config.hidden_size  # nanoBERT: 512

        self.len_embedding = nn.Embedding(len_vocab_size, len_emb_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_size + hidden_size + len_emb_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.projection_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, projection_dim),
        )

    @staticmethod
    def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask   = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pooling(output.last_hidden_state, attention_mask)

    def forward(
        self,
        full_input_ids      : torch.Tensor,
        full_attention_mask : torch.Tensor,
        cdr3_input_ids      : torch.Tensor,
        cdr3_attention_mask : torch.Tensor,
        cdr3_len            : torch.Tensor,
    ) -> torch.Tensor:
        full_pooled = self.encode(full_input_ids, full_attention_mask)
        cdr3_pooled = self.encode(cdr3_input_ids, cdr3_attention_mask)

        len_ids  = cdr3_len.long().clamp(0, self.len_embedding.num_embeddings - 1)
        len_feat = self.len_embedding(len_ids)

        fused     = torch.cat([full_pooled, cdr3_pooled, len_feat], dim=1)
        fused     = self.fusion(fused)
        projected = self.projection_head(fused)

        return F.normalize(projected, p=2, dim=1)

# ──────────────────────────────────────────────
# Loss
# ──────────────────────────────────────────────

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)
    Positive: 같은 poskey_id
    Negative: 다른 poskey_id (in-batch)
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.tau = temperature

    def forward(self, embeddings: torch.Tensor, poskey_ids: torch.Tensor) -> torch.Tensor:
        device     = embeddings.device
        B          = embeddings.size(0)

        sim        = torch.matmul(embeddings, embeddings.T) / self.tau
        self_mask  = torch.eye(B, dtype=torch.bool, device=device)
        label_eq   = poskey_ids.unsqueeze(0) == poskey_ids.unsqueeze(1)
        pos_mask   = label_eq & ~self_mask

        has_pos    = pos_mask.sum(dim=1) > 0
        if has_pos.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # 수치 안정성: max 빼기
        logits     = sim - sim.max(dim=1, keepdim=True).values.detach()
        logits_mask= (~self_mask).float()
        exp_logits = torch.exp(logits) * logits_mask

        log_prob   = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        mean_log_prob_pos = (
            (log_prob * pos_mask.float()).sum(dim=1) /
            pos_mask.sum(dim=1).clamp(min=1.0)
        )
        loss = -mean_log_prob_pos[has_pos].mean()
        return loss

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model  : NanoRetriever,
    loader : DataLoader,
    device : torch.device,
    tag    : str = "eval",
) -> np.ndarray:
    model.eval()
    embs = []

    for step, batch in enumerate(loader, start=1):
        emb = model(
            batch["full_input_ids"].to(device),
            batch["full_attention_mask"].to(device),
            batch["cdr3_input_ids"].to(device),
            batch["cdr3_attention_mask"].to(device),
            batch["cdr3_len"].to(device),
        )
        embs.append(emb.cpu().numpy().astype("float32"))
        if step % 20 == 0:
            print(f"  [{tag}] step {step}/{len(loader)}", flush=True)

    x     = np.concatenate(embs, axis=0)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def retrieval_eval(
    xq         : np.ndarray,
    xb         : np.ndarray,
    query_pids : List[int],
    ref_pids   : List[int],
    topk_list  : List[int],
) -> Dict:
    """poskey_id 기준 retrieval 평가"""
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    max_k = max(topk_list)
    _, I  = index.search(xq, max_k)

    pid2ref = defaultdict(set)
    for j, pid in enumerate(ref_pids):
        pid2ref[pid].add(j)

    recall_hits = defaultdict(int)
    rr_list     = []
    n_eval      = 0

    for i, q_pid in enumerate(query_pids):
        positives = pid2ref.get(q_pid, set())
        if not positives:
            continue

        ranked = I[i].tolist()[:max_k]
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


def build_eval_loader(df: pd.DataFrame, tokenizer: AutoTokenizer, config: Dict) -> DataLoader:
    collator = NanobodyCollator(
        tokenizer       = tokenizer,
        max_length      = config["max_length"],
        max_cdr3_length = config["max_cdr3_length"],
    )
    return DataLoader(
        NanobodyDataset(df),
        batch_size  = config["eval_batch_size"],
        shuffle     = False,
        collate_fn  = collator,
        num_workers = 0,
        pin_memory  = False,
    )


def run_retrieval_eval(
    model      : NanoRetriever,
    df_query   : pd.DataFrame,
    df_ref     : pd.DataFrame,
    tokenizer  : AutoTokenizer,
    config     : Dict,
    device     : torch.device,
    query_tag  : str,
    ref_tag    : str,
) -> Dict:
    q_loader = build_eval_loader(df_query, tokenizer, config)
    r_loader = build_eval_loader(df_ref,   tokenizer, config)

    xq = extract_embeddings(model, q_loader, device, tag=query_tag)
    xb = extract_embeddings(model, r_loader, device, tag=ref_tag)

    return retrieval_eval(
        xq         = xq,
        xb         = xb,
        query_pids = df_query["poskey_id"].astype(int).tolist(),
        ref_pids   = df_ref["poskey_id"].astype(int).tolist(),
        topk_list  = config["topk_list"],
    )


def validate(
    model     : NanoRetriever,
    df_train  : pd.DataFrame,
    df_val    : pd.DataFrame,
    tokenizer : AutoTokenizer,
    config    : Dict,
    device    : torch.device,
) -> Dict:
    """validation: query=val / reference=train"""
    df_query = df_val.copy()
    if config["val_query_limit"] and len(df_query) > config["val_query_limit"]:
        df_query = df_query.sample(
            n=config["val_query_limit"], random_state=config["seed"]
        ).reset_index(drop=True)

    return run_retrieval_eval(
        model, df_query, df_train, tokenizer, config, device,
        query_tag="val-query", ref_tag="train-ref",
    )


def final_test_eval(
    model     : NanoRetriever,
    df_train  : pd.DataFrame,
    df_val    : pd.DataFrame,
    df_test   : pd.DataFrame,
    tokenizer : AutoTokenizer,
    config    : Dict,
    device    : torch.device,
) -> Dict:
    """최종 평가: query=test / reference=train+val"""
    df_ref = pd.concat([df_train, df_val]).reset_index(drop=True)

    return run_retrieval_eval(
        model, df_test, df_ref, tokenizer, config, device,
        query_tag="test-query", ref_tag="train+val-ref",
    )

# ──────────────────────────────────────────────
# Train
# ──────────────────────────────────────────────

def train_one_epoch(
    model              : NanoRetriever,
    loader             : DataLoader,
    optimizer          : torch.optim.Optimizer,
    criterion          : SupConLoss,
    device             : torch.device,
    accumulation_steps : int,
    grad_clip          : float,
    dataset_size       : int,
) -> Dict:
    model.train()
    total_loss = 0.0
    steps      = 0
    used_rows  = set()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, start=1):
        embeddings = model(
            batch["full_input_ids"].to(device),
            batch["full_attention_mask"].to(device),
            batch["cdr3_input_ids"].to(device),
            batch["cdr3_attention_mask"].to(device),
            batch["cdr3_len"].to(device),
        )
        poskey_ids = batch["poskey_ids"].to(device)

        loss = criterion(embeddings, poskey_ids) / accumulation_steps
        loss.backward()

        used_rows.update(batch["row_indices"].tolist())

        if step % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accumulation_steps
        steps      += 1

        if step % 20 == 0:
            print(
                f"  [train] step={step}/{len(loader)} "
                f"loss={total_loss/steps:.4f}",
                flush=True
            )

    # leftover gradient 처리
    if steps % accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return {
        "loss"       : total_loss / max(steps, 1),
        "unique_rows": len(used_rows),
        "coverage"   : len(used_rows) / max(dataset_size, 1),
    }


def build_optimizer(model: NanoRetriever, config: Dict) -> torch.optim.Optimizer:
    no_decay = ["bias", "LayerNorm.weight"]

    encoder_decay, encoder_nodecay = [], []
    for n, p in model.encoder.named_parameters():
        if not p.requires_grad: continue
        (encoder_nodecay if any(nd in n for nd in no_decay) else encoder_decay).append(p)

    head_decay, head_nodecay = [], []
    for module in [model.fusion, model.projection_head, model.len_embedding]:
        for n, p in module.named_parameters():
            if not p.requires_grad: continue
            (head_nodecay if any(nd in n for nd in no_decay) else head_decay).append(p)

    return torch.optim.AdamW([
        {"params": encoder_decay,   "lr": config["encoder_lr"], "weight_decay": config["weight_decay"]},
        {"params": encoder_nodecay, "lr": config["encoder_lr"], "weight_decay": 0.0},
        {"params": head_decay,      "lr": config["head_lr"],    "weight_decay": config["weight_decay"]},
        {"params": head_nodecay,    "lr": config["head_lr"],    "weight_decay": 0.0},
    ])


def main():
    cfg = CONFIG
    set_seed(cfg["seed"])
    os.makedirs(os.path.dirname(cfg["save_path"]), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    # ── 데이터 로딩 및 poskey_id 생성
    print("[1] 데이터 로딩...", flush=True)
    df_train_raw = pd.read_csv(cfg["train_csv"], keep_default_na=False)
    df_val_raw   = pd.read_csv(cfg["val_csv"],   keep_default_na=False)
    df_test_raw  = pd.read_csv(cfg["test_csv"],  keep_default_na=False)

    # train 기준으로 poskey2id 생성, val/test는 동일 매핑 사용
    df_all = pd.concat([df_train_raw, df_val_raw, df_test_raw])
    _, poskey2id = add_poskey_id(df_all)

    df_train, _ = add_poskey_id(df_train_raw, poskey2id)
    df_val,   _ = add_poskey_id(df_val_raw,   poskey2id)
    df_test,  _ = add_poskey_id(df_test_raw,  poskey2id)

    # train: poskey당 나노바디 2개↑만 유지
    counts       = df_train.groupby("poskey_id")["heavy_sequence"].nunique()
    valid_poskeys= counts[counts >= 2].index
    df_train     = df_train[df_train["poskey_id"].isin(valid_poskeys)].reset_index(drop=True)

    # poskey_id=-1 (val/test에서 train에 없는 poskey) 제거
    df_val  = df_val[df_val["poskey_id"]  != -1].reset_index(drop=True)
    df_test = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

    print(f"  train: {len(df_train):,}건 | poskey {df_train['poskey_id'].nunique()}개")
    print(f"  val  : {len(df_val):,}건   | poskey {df_val['poskey_id'].nunique()}개")
    print(f"  test : {len(df_test):,}건  | poskey {df_test['poskey_id'].nunique()}개")

    common_vt = len(set(df_val["poskey_id"]) & set(df_train["poskey_id"]))
    common_te = len(set(df_test["poskey_id"]) & set(df_val["poskey_id"]))
    print(f"  공통 poskey (val∩train) : {common_vt}개")
    print(f"  공통 poskey (test∩val)  : {common_te}개")

    # poskey intra 유사도 샘플 확인
    print("\n  [poskey intra 유사도 샘플 확인]")
    poskey2seqs = defaultdict(list)
    for pid, seq in zip(df_train["poskey_id"].tolist(),
                    df_train["heavy_sequence"].tolist()):
        poskey2seqs[pid].append(seq)

    sims = []
    for pid, seqs in list(poskey2seqs.items())[:200]:
        if len(seqs) < 2: continue
        sample = seqs[:5]
        for i in range(len(sample)):
            for j in range(i+1, len(sample)):
                s1, s2   = sample[i], sample[j]
                max_len  = max(len(s1), len(s2))
                if max_len == 0: continue
                sim = sum(a==b for a,b in zip(s1,s2)) / max_len
                sims.append(sim)

    if sims:
        print(f"  평균  : {np.mean(sims):.4f}")
        print(f"  중앙값: {np.median(sims):.4f}")
        print(f"  0.5↑  : {np.mean(np.array(sims)>0.5)*100:.1f}%")
        print(f"  0.3↓  : {np.mean(np.array(sims)<0.3)*100:.1f}%")

    # ── DataLoader
    print("\n[2] DataLoader 구성...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])

    train_dataset = NanobodyDataset(df_train)
    train_sampler = PoskeyBalancedBatchSampler(
        df              = df_train,
        n_poskeys       = cfg["n_poskeys"],
        k_per_poskey    = cfg["k_per_poskey"],
        steps_per_epoch = cfg["steps_per_epoch"],
        seed            = cfg["seed"],
    )
    collator = NanobodyCollator(tokenizer, cfg["max_length"], cfg["max_cdr3_length"])

    train_loader = DataLoader(
        train_dataset,
        batch_sampler     = train_sampler,
        collate_fn        = collator,
        num_workers       = cfg["num_workers"],
        pin_memory        = cfg["pin_memory"] and device.type == "cuda",
        persistent_workers= cfg["num_workers"] > 0,
    )

    print(f"  배치 크기     : {cfg['n_poskeys']} × {cfg['k_per_poskey']} = {cfg['n_poskeys']*cfg['k_per_poskey']}")
    print(f"  steps/epoch   : {len(train_sampler)}")

    # ── 모델
    print("[3] 모델 로딩...", flush=True)
    model = NanoRetriever(
        model_name     = cfg["model_name"],
        projection_dim = cfg["projection_dim"],
        dropout        = cfg["dropout"],
        len_vocab_size = cfg["cdr3_len_vocab_size"],
        len_emb_dim    = cfg["cdr3_len_emb_dim"],
    ).to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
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

        print(
            f"  loss={stats['loss']:.4f} | "
            f"coverage={stats['coverage']:.3f} ({stats['unique_rows']:,}/{len(train_dataset):,})",
            flush=True
        )

        if epoch % cfg["validate_every"] == 0:
            print("  [validation: query=val / reference=train]", flush=True)
            val_metrics = validate(model, df_train, df_val, tokenizer, cfg, device)
            print(f"  {format_metrics(val_metrics)}", flush=True)

            score = val_metrics[cfg["model_selection_metric"]]
            if score > best_metric:
                best_metric = score
                best_epoch  = epoch
                torch.save(
                    {
                        "epoch"           : epoch,
                        "best_metric"     : best_metric,
                        "model_state_dict": model.state_dict(),
                        "poskey2id"       : poskey2id,
                        "config"          : cfg,
                    },
                    cfg["save_path"],
                )
                print(
                    f"  💾 best model 저장 "
                    f"({cfg['model_selection_metric']}={best_metric:.4f}, epoch={best_epoch})",
                    flush=True,
                )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n학습 완료.", flush=True)
    print(f"best {cfg['model_selection_metric']}: {best_metric:.4f} (epoch {best_epoch})", flush=True)

    # ── 최종 test 평가
    print("\n[5] best checkpoint 로드 후 최종 test 평가...", flush=True)
    ckpt = torch.load(cfg["save_path"], map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = final_test_eval(
    model, df_train, df_val, df_test, tokenizer, cfg, device
    ) # 전체 DB(train+val)에서 검색하여 test 쿼리 평가
    print(f"  [final test: query=test / reference=train+val]", flush=True)
    print(f"  {format_metrics(test_metrics)}", flush=True)


if __name__ == "__main__":
    main()