"""
train_antigen_supcon.py
나노바디 항원 레이블 기반 SupCon 대조학습
"""

import gc
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoTokenizer, AutoModel
import faiss

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

CONFIG = {
    # 경로
    "model_name" : "NaturalAntibody/nanoBERT",
    "train_csv"  : "./data/using_data/train.csv",
    "val_csv"    : "./data/using_data/val.csv",
    "test_csv"   : "./data/using_data/test.csv",
    "save_path"  : "./train_test/train/best_model.pt",

    # 모델
    "projection_dim"  : 128,
    "max_length"      : 200,
    "max_cdr3_length" : 32,
    "dropout"         : 0.1,

    # 배치
    "n_antigens"      : 16,    # 배치당 항원 수
    "k_per_antigen"   : 4,     # 항원당 나노바디 수 (배치 크기 = n * k = 64)

    # 학습
    "epochs"          : 50, # 30 -> 50
    "learning_rate"   : 1e-5,
    "weight_decay"    : 1e-4,
    "accumulation_steps": 1,
    "validate_every"  : 2,

    # Loss
    "temperature"     : 0.1, # 0.07 -> 0.1

    # 평가
    "val_query_limit" : None,   # validation query 샘플 수 (전체 사용)
    "topk_list"       : [1, 5, 10],

    # 기타
    "seed"            : 42,
    "num_workers"     : 4,
    "pin_memory"      : True,
}

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

class NanobodyDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.sequences   = df["heavy_sequence"].tolist()
        self.cdr3s       = df["cdr3"].tolist()
        self.cdr3_lens   = df["cdr3_len"].astype(int).tolist()
        self.antigen_ids = df["antigen_id"].astype(int).tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {
            "sequence"   : self.sequences[idx],
            "cdr3"       : self.cdr3s[idx],
            "cdr3_len"   : self.cdr3_lens[idx],
            "antigen_id" : self.antigen_ids[idx],
        }


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.sequences   = df["heavy_sequence"].tolist()
        self.cdr3s       = df["cdr3"].tolist()
        self.cdr3_lens   = df["cdr3_len"].astype(int).tolist()
        self.antigen_ids = df["antigen_id"].astype(int).tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {
            "sequence"   : self.sequences[idx],
            "cdr3"       : self.cdr3s[idx],
            "cdr3_len"   : self.cdr3_lens[idx],
            "antigen_id" : self.antigen_ids[idx],
        }

# ──────────────────────────────────────────────
# Sampler
# ──────────────────────────────────────────────

class AntigenBalancedSampler(Sampler):
    """
    배치를 N-항원 x K-나노바디로 구성
    같은 배치 안에서 같은 antigen_id = positive 자동 생성
    """
    def __init__(self, df: pd.DataFrame, n_antigens: int, k_per_antigen: int, seed: int = 42):
        self.n_antigens    = n_antigens
        self.k_per_antigen = k_per_antigen
        self.rng           = np.random.default_rng(seed)

        self.antigen2idx: Dict[int, List[int]] = defaultdict(list)
        for idx, aid in enumerate(df["antigen_id"].astype(int)):
            self.antigen2idx[aid].append(idx)

        # 나노바디가 2개 이상인 항원만 (positive pair 구성 가능)
        self.antigens = [a for a, idxs in self.antigen2idx.items() if len(idxs) >= 2]

    def __iter__(self):
        antigens = self.antigens.copy()
        self.rng.shuffle(antigens)

        batch = []
        for antigen in antigens:
            idxs = self.antigen2idx[antigen]
            sampled = self.rng.choice(
                idxs,
                size=self.k_per_antigen,
                replace=len(idxs) < self.k_per_antigen
            ).tolist()
            batch.extend(sampled)

            if len(batch) >= self.n_antigens * self.k_per_antigen:
                yield batch
                batch = []

    def __len__(self):
        # 배치 수 = (각 항원당 나노바디 수) // (배치 크기) = 455
        total = sum(len(v) for v in self.antigen2idx.values())
        return total // (self.n_antigens * self.k_per_antigen)

# ──────────────────────────────────────────────
# Collator
# ──────────────────────────────────────────────

@dataclass
class NanobodyCollator:
    tokenizer      : AutoTokenizer
    max_length     : int = 200
    max_cdr3_length: int = 32

    def __call__(self, batch: List[Dict]) -> Dict:
        sequences   = [x["sequence"]   for x in batch]
        cdr3s       = [x["cdr3"]       for x in batch]
        cdr3_lens   = [x["cdr3_len"]   for x in batch]
        antigen_ids = [x["antigen_id"] for x in batch]

        encoded_full = self.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded_cdr3 = self.tokenizer(
            cdr3s,
            padding=True,
            truncation=True,
            max_length=self.max_cdr3_length,
            return_tensors="pt",
        )

        return {
            "full_input_ids"      : encoded_full["input_ids"],
            "full_attention_mask" : encoded_full["attention_mask"],
            "cdr3_input_ids"      : encoded_cdr3["input_ids"],
            "cdr3_attention_mask" : encoded_cdr3["attention_mask"],
            "cdr3_len"            : torch.tensor(cdr3_lens, dtype=torch.float32),
            "antigen_ids"         : torch.tensor(antigen_ids, dtype=torch.long),
        }

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────

class NanoRetriever(nn.Module):
    def __init__(self, model_name: str, projection_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder   = AutoModel.from_pretrained(model_name)
        hidden_size    = self.encoder.config.hidden_size  # nanoBERT: 512

        # CDR3 길이 임베딩 (기존 코드 유지)
        self.len_embedding = nn.Embedding(40, 32)

        # Fusion: full_seq + cdr3 + len → hidden
        fusion_input_dim = hidden_size + hidden_size + 32
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Projection head
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, projection_dim),
        )

    def mean_pooling(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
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

        len_ids  = cdr3_len.long().clamp(min=0, max=39)
        len_feat = self.len_embedding(len_ids)

        fused     = torch.cat([full_pooled, cdr3_pooled, len_feat], dim=1)
        fused     = self.fusion(fused)
        projected = self.projection_head(fused)
        projected = F.normalize(projected, p=2, dim=1)
        return projected

# ──────────────────────────────────────────────
# Loss
# ──────────────────────────────────────────────

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)

    Positive : 배치 안에서 같은 antigen_id
    Negative : 배치 안에서 다른 antigen_id (in-batch)
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.tau = temperature

    def forward(self, embeddings: torch.Tensor, antigen_ids: torch.Tensor) -> torch.Tensor:
        B = embeddings.size(0)
        device = embeddings.device

        # 코사인 유사도 / temperature
        sim = torch.matmul(embeddings, embeddings.T) / self.tau

        # 자기 자신 마스크
        self_mask = torch.eye(B, dtype=torch.bool, device=device)

        # positive 마스크
        label_eq = antigen_ids.unsqueeze(0) == antigen_ids.unsqueeze(1)
        pos_mask = label_eq & ~self_mask

        # positive 없는 샘플 제외
        has_pos = pos_mask.sum(dim=1) > 0

        if has_pos.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # ── 수정: masked_fill 대신 대각선만 매우 작은 값으로
        sim = sim - self_mask.float() * 1e9

        # log_softmax
        log_prob = F.log_softmax(sim, dim=1)  # ← logsumexp 직접 대신 log_softmax 사용

        # positive pair 평균 log prob
        loss = -(log_prob * pos_mask.float()).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1)
        loss = loss[has_pos].mean()

        return loss

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model     : NanoRetriever,
    loader    : DataLoader,
    device    : torch.device,
    tag       : str = "eval",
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
    xq          : np.ndarray,
    xb          : np.ndarray,
    query_aids  : List[int],
    ref_aids    : List[int],
    topk_list   : List[int],
) -> Dict:
    """
    antigen_id 기준 retrieval 평가
    Positive = 같은 antigen_id
    """
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    max_k = max(topk_list)

    D, I = index.search(xq, max_k)

    recall_hits = defaultdict(int)
    rr_list     = []
    n_eval      = 0

    for i, q_aid in enumerate(query_aids):
        # 같은 antigen_id가 ref에 있는 경우만 평가
        positives = {j for j, r_aid in enumerate(ref_aids) if r_aid == q_aid}
        if not positives:
            continue

        ranked = I[i].tolist()

        for k in topk_list:
            if any(idx in positives for idx in ranked[:k]):
                recall_hits[k] += 1

        rr = 0.0
        for rank, idx in enumerate(ranked, start=1):
            if idx in positives:
                rr = 1.0 / rank
                break
        rr_list.append(rr)
        n_eval += 1

    result = {f"Recall@{k}": recall_hits[k] / max(n_eval, 1) for k in topk_list}
    result["MRR"]           = sum(rr_list) / max(n_eval, 1)
    result["n_eval_queries"] = n_eval
    return result


def validate(
    model     : NanoRetriever,
    df_val    : pd.DataFrame,
    tokenizer : AutoTokenizer,
    config    : Dict,
    device    : torch.device,
) -> Dict:
    collator = NanobodyCollator(tokenizer, config["max_length"], config["max_cdr3_length"])

    # ── query: test.csv 사용 / reference: val.csv 사용
    df_test = pd.read_csv(
        config["test_csv"], keep_default_na=False
    )

    q_loader = DataLoader(
        EvalDataset(df_test),
        batch_size=64,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    r_loader = DataLoader(
        EvalDataset(df_val),
        batch_size=64,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    xq = extract_embeddings(model, q_loader, device, tag="test-query")
    xb = extract_embeddings(model, r_loader, device, tag="val-ref")

    metrics = retrieval_eval(
        xq,
        xb,
        query_aids=df_test["antigen_id"].astype(int).tolist(),
        ref_aids=df_val["antigen_id"].astype(int).tolist(),
        topk_list=config["topk_list"],
    )
    return metrics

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
) -> float:
    model.train()
    total_loss = 0.0
    steps      = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, start=1):
        embeddings = model(
            batch["full_input_ids"].to(device),
            batch["full_attention_mask"].to(device),
            batch["cdr3_input_ids"].to(device),
            batch["cdr3_attention_mask"].to(device),
            batch["cdr3_len"].to(device),
        )
        antigen_ids = batch["antigen_ids"].to(device)

        loss = criterion(embeddings, antigen_ids) / accumulation_steps
        loss.backward()

        if step % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accumulation_steps
        steps      += 1

        if step % 20 == 0:
            print(f"  [train] step={step}/{len(loader)} loss={total_loss/steps:.4f}", flush=True)

    return total_loss / max(steps, 1)


def main():
    cfg = CONFIG

    # 재현성
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    # ── 데이터 로딩
    print("[1] 데이터 로딩...", flush=True)
    df_train = pd.read_csv(cfg["train_csv"], keep_default_na=False)
    df_val   = pd.read_csv(cfg["val_csv"], keep_default_na=False)
    print(f"  train: {len(df_train):,}건 | 항원 {df_train['antigen_id'].nunique()}개")
    print(f"  val  : {len(df_val):,}건   | 항원 {df_val['antigen_id'].nunique()}개")

    # ── 토크나이저
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])

    # ── DataLoader
    print("[2] DataLoader 구성...", flush=True)
    sampler = AntigenBalancedSampler(
        df_train,
        n_antigens   = cfg["n_antigens"],
        k_per_antigen= cfg["k_per_antigen"],
        seed         = cfg["seed"],
    )
    collator = NanobodyCollator(tokenizer, cfg["max_length"], cfg["max_cdr3_length"])
    train_loader = DataLoader(
        NanobodyDataset(df_train),
        batch_sampler     = sampler,
        collate_fn        = collator,
        num_workers       = cfg["num_workers"],
        pin_memory        = cfg["pin_memory"] and device.type == "cuda",
        persistent_workers= cfg["num_workers"] > 0,
    )
    print(f"  배치 크기: {cfg['n_antigens']} × {cfg['k_per_antigen']} = {cfg['n_antigens']*cfg['k_per_antigen']}")
    print(f"  배치 수  : {len(sampler)}")

    # ── 모델
    print("[3] 모델 로딩...", flush=True)
    model = NanoRetriever(
        cfg["model_name"],
        cfg["projection_dim"],
        cfg["dropout"],
    ).to(device)

    # optimizer = torch.optim.AdamW(
    #     model.parameters(),
    #     lr           = cfg["learning_rate"],
    #     weight_decay = cfg["weight_decay"],
    # )

    # optimizer를 파라미터 그룹별로 분리
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(),        "lr": 1e-5},
        {"params": model.fusion.parameters(),          "lr": 1e-4},
        {"params": model.projection_head.parameters(), "lr": 1e-4},
        {"params": model.len_embedding.parameters(),   "lr": 1e-4},
    ], weight_decay=cfg["weight_decay"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"]
    )
    criterion = SupConLoss(temperature=cfg["temperature"])

    # ── 학습
    print("[4] 학습 시작...", flush=True)
    best_recall = -1.0

    for epoch in range(1, cfg["epochs"] + 1):
        print(f"\n{'='*50}", flush=True)
        print(f"Epoch {epoch}/{cfg['epochs']}", flush=True)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, cfg["accumulation_steps"]
        )
        scheduler.step()

        print(f"  train loss: {train_loss:.4f}", flush=True)

        if epoch % cfg["validate_every"] == 0:
            print("  [validation]", flush=True)
            metrics = validate(model, df_val, tokenizer, cfg, device)

            recall1 = metrics["Recall@1"]
            recall5 = metrics["Recall@5"]
            recall10= metrics["Recall@10"]
            mrr     = metrics["MRR"]
            n_eval  = metrics["n_eval_queries"]

            print(
                f"  Recall@1={recall1:.4f} | Recall@5={recall5:.4f} | "
                f"Recall@10={recall10:.4f} | MRR={mrr:.4f} | n={n_eval}",
                flush=True
            )

            if recall1 > best_recall:
                best_recall = recall1
                torch.save(model.state_dict(), cfg["save_path"])
                print(f"  💾 best model 저장 (Recall@1={best_recall:.4f})", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n학습 완료.", flush=True)
    print(f"best Recall@1: {best_recall:.4f}", flush=True)


if __name__ == "__main__":
    main()
