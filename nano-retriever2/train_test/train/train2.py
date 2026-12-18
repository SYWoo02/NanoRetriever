# GPT가 짜준 코드
"""
train2.py
nano-Retriever용 hard-aware contrastive training
- test leakage 제거
- validation / final test 분리
- antigen-balanced sampler 유지
- positive quality 보정 (CDR3 similarity + length gap + v/j gene)
- hard negative-aware batch-hard triplet auxiliary loss 추가
- full sequence: CLS pooling / CDR3: mean pooling
"""

import gc
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
    "model_name": "NaturalAntibody/nanoBERT",
    "train_csv": "./data/using_data/train.csv",
    "val_csv": "./data/using_data/val.csv",
    "test_csv": "./data/using_data/test.csv",
    "save_path": "./train_test/train/best_model.pt",

    # 모델
    "projection_dim": 128,
    "max_length": 200,
    "max_cdr3_length": 32,
    "cdr3_len_vocab_size": 40,
    "cdr3_len_emb_dim": 32,
    "dropout": 0.1,
    "full_pooling": "cls",   # "cls" or "mean"
    "cdr3_pooling": "mean",  # "cls" or "mean"

    # 배치
    "n_antigens": 24,
    "k_per_antigen": 3,
    "steps_per_epoch": None,   # None이면 ceil(valid_rows / batch_size)

    # 학습
    "epochs": 30,
    "encoder_lr": 1e-5,
    "head_lr": 1e-4,
    "weight_decay": 1e-4,
    "accumulation_steps": 1,
    "validate_every": 2,
    "grad_clip": 1.0,

    # Loss
    "temperature": 0.07,
    "supcon_weight": 1.0,
    "triplet_weight": 0.5,
    "triplet_margin": 0.15,

    # Positive / hard negative 제어
    "pos_len_gap_max": 2,
    "pos_cdr3_sim_floor": 0.30,
    "hard_neg_sim_floor": 0.45,
    "hard_neg_len_gap_max": 2,

    # 평가
    "eval_batch_size": 64,
    "val_query_limit": None,
    "topk_list": [1, 5, 10],
    "model_selection_metric": "Recall@1",

    # 기타
    "seed": 42,
    "num_workers": 4,
    "pin_memory": True,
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


def ensure_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_cols = ["heavy_sequence", "cdr3", "cdr3_len", "antigen_id"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"필수 컬럼이 없습니다: {col}")

    if "sequence_id" not in df.columns:
        df["sequence_id"] = [f"row_{i}" for i in range(len(df))]
    if "v_gene" not in df.columns:
        df["v_gene"] = ""
    if "j_gene" not in df.columns:
        df["j_gene"] = ""

    df["cdr3_len"] = df["cdr3_len"].astype(int)
    df["antigen_id"] = df["antigen_id"].astype(int)
    df["sequence_id"] = df["sequence_id"].astype(str)
    df["v_gene"] = df["v_gene"].astype(str)
    df["j_gene"] = df["j_gene"].astype(str)

    return df.reset_index(drop=True)


def format_metrics(metrics: Dict) -> str:
    parts = []
    for k in sorted(
        [x for x in metrics.keys() if x.startswith("Recall@")],
        key=lambda x: int(x.split("@")[1]),
    ):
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
        self.df = ensure_dataframe(df)
        self.sequences = self.df["heavy_sequence"].tolist()
        self.cdr3s = self.df["cdr3"].tolist()
        self.cdr3_lens = self.df["cdr3_len"].tolist()
        self.antigen_ids = self.df["antigen_id"].tolist()
        self.sequence_ids = self.df["sequence_id"].tolist()
        self.v_genes = self.df["v_gene"].tolist()
        self.j_genes = self.df["j_gene"].tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        return {
            "sequence": self.sequences[idx],
            "cdr3": self.cdr3s[idx],
            "cdr3_len": self.cdr3_lens[idx],
            "antigen_id": self.antigen_ids[idx],
            "sequence_id": self.sequence_ids[idx],
            "v_gene": self.v_genes[idx],
            "j_gene": self.j_genes[idx],
            "row_idx": idx,
        }


# ──────────────────────────────────────────────
# Sampler
# ──────────────────────────────────────────────

class AntigenBalancedBatchSampler(Sampler):
    """
    배치를 N-항원 x K-샘플로 구성.
    epoch 안에서 가능한 많은 샘플을 보도록 설계.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        n_antigens: int,
        k_per_antigen: int,
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
    ):
        self.df = ensure_dataframe(df)
        self.n_antigens = n_antigens
        self.k_per_antigen = k_per_antigen
        self.batch_size = n_antigens * k_per_antigen
        self.seed = seed
        self.epoch = 0

        self.antigen2idx: Dict[int, List[int]] = defaultdict(list)
        for idx, aid in enumerate(self.df["antigen_id"].tolist()):
            self.antigen2idx[aid].append(idx)

        self.antigens = [aid for aid, idxs in self.antigen2idx.items() if len(idxs) >= 2]
        if len(self.antigens) < self.n_antigens:
            raise ValueError(
                f"유효 항원 수({len(self.antigens)})가 n_antigens({self.n_antigens})보다 적습니다."
            )

        total_valid_rows = sum(len(self.antigen2idx[aid]) for aid in self.antigens)
        self.steps_per_epoch = steps_per_epoch or math.ceil(total_valid_rows / self.batch_size)

    def __len__(self):
        return self.steps_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        pools: Dict[int, np.ndarray] = {}
        ptrs: Dict[int, int] = {}
        remaining: Dict[int, int] = {}

        for aid in self.antigens:
            arr = np.array(self.antigen2idx[aid], dtype=np.int64)
            rng.shuffle(arr)
            pools[aid] = arr
            ptrs[aid] = 0
            remaining[aid] = len(arr)

        for _ in range(self.steps_per_epoch):
            active_antigens = [aid for aid in self.antigens if remaining[aid] > 0]

            if len(active_antigens) < self.n_antigens:
                for aid in self.antigens:
                    if remaining[aid] == 0:
                        arr = np.array(self.antigen2idx[aid], dtype=np.int64)
                        rng.shuffle(arr)
                        pools[aid] = arr
                        ptrs[aid] = 0
                        remaining[aid] = len(arr)
                active_antigens = [aid for aid in self.antigens if remaining[aid] > 0]

            weights = np.array([remaining[aid] for aid in active_antigens], dtype=np.float64)
            weights = weights / weights.sum()

            chosen_antigens = rng.choice(
                np.array(active_antigens, dtype=np.int64),
                size=self.n_antigens,
                replace=False,
                p=weights,
            ).tolist()

            batch = []
            for aid in chosen_antigens:
                arr = pools[aid]
                ptr = ptrs[aid]

                if remaining[aid] >= self.k_per_antigen:
                    sampled = arr[ptr:ptr + self.k_per_antigen].tolist()
                    ptrs[aid] += self.k_per_antigen
                    remaining[aid] -= self.k_per_antigen
                else:
                    sampled = arr[ptr:].tolist()
                    need = self.k_per_antigen - len(sampled)
                    extra = rng.choice(
                        self.antigen2idx[aid],
                        size=need,
                        replace=len(self.antigen2idx[aid]) < need,
                    ).tolist()
                    sampled.extend(extra)
                    ptrs[aid] = len(arr)
                    remaining[aid] = 0

                batch.extend(sampled)

            if len(batch) != self.batch_size:
                raise RuntimeError(f"잘못된 batch size: {len(batch)} != {self.batch_size}")

            yield batch


# ──────────────────────────────────────────────
# Collator
# ──────────────────────────────────────────────

@dataclass
class NanobodyCollator:
    tokenizer: AutoTokenizer
    max_length: int = 200
    max_cdr3_length: int = 32

    def __call__(self, batch: List[Dict]) -> Dict:
        sequences = [x["sequence"] for x in batch]
        cdr3s = [x["cdr3"] for x in batch]
        cdr3_lens = [x["cdr3_len"] for x in batch]
        antigen_ids = [x["antigen_id"] for x in batch]
        sequence_ids = [x["sequence_id"] for x in batch]
        v_genes = [x["v_gene"] for x in batch]
        j_genes = [x["j_gene"] for x in batch]
        row_indices = [x["row_idx"] for x in batch]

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
            "full_input_ids": encoded_full["input_ids"],
            "full_attention_mask": encoded_full["attention_mask"],
            "cdr3_input_ids": encoded_cdr3["input_ids"],
            "cdr3_attention_mask": encoded_cdr3["attention_mask"],
            "cdr3_len": torch.tensor(cdr3_lens, dtype=torch.long),
            "antigen_ids": torch.tensor(antigen_ids, dtype=torch.long),
            "row_indices": torch.tensor(row_indices, dtype=torch.long),
            "sequence_ids": sequence_ids,
            "cdr3_strings": cdr3s,
            "v_genes": v_genes,
            "j_genes": j_genes,
        }


# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────

class NanoRetriever(nn.Module):
    def __init__(
        self,
        model_name: str,
        projection_dim: int = 128,
        dropout: float = 0.1,
        len_vocab_size: int = 40,
        len_emb_dim: int = 32,
        full_pooling: str = "cls",
        cdr3_pooling: str = "mean",
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size  # nanoBERT: 512

        self.len_embedding = nn.Embedding(len_vocab_size, len_emb_dim)
        self.full_pooling = full_pooling
        self.cdr3_pooling = cdr3_pooling

        fusion_input_dim = hidden_size + hidden_size + len_emb_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_size),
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
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    @staticmethod
    def cls_pooling(last_hidden_state: torch.Tensor) -> torch.Tensor:
        return last_hidden_state[:, 0]

    def pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor, pool_type: str) -> torch.Tensor:
        if pool_type == "cls":
            return self.cls_pooling(last_hidden_state)
        if pool_type == "mean":
            return self.mean_pooling(last_hidden_state, attention_mask)
        raise ValueError(f"지원하지 않는 pooling: {pool_type}")

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pool_type: str) -> torch.Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.pool(output.last_hidden_state, attention_mask, pool_type)

    def forward(
        self,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        cdr3_input_ids: torch.Tensor,
        cdr3_attention_mask: torch.Tensor,
        cdr3_len: torch.Tensor,
    ) -> torch.Tensor:
        full_pooled = self.encode(full_input_ids, full_attention_mask, self.full_pooling)
        cdr3_pooled = self.encode(cdr3_input_ids, cdr3_attention_mask, self.cdr3_pooling)

        len_ids = cdr3_len.long().clamp(min=0, max=self.len_embedding.num_embeddings - 1)
        len_feat = self.len_embedding(len_ids)

        fused = torch.cat([full_pooled, cdr3_pooled, len_feat], dim=1)
        fused = self.fusion(fused)
        projected = self.projection_head(fused)

        return F.normalize(projected, p=2, dim=1)


# ──────────────────────────────────────────────
# Loss
# ──────────────────────────────────────────────

class HardAwareSupConTripletLoss(nn.Module):
    """
    1) Weighted SupCon
       - 같은 antigen_id라도 CDR3 similarity / length gap / v/j gene로 positive 품질 보정
    2) Batch-hard triplet auxiliary
       - embedding 공간에서 가장 헷갈리는 negative를 직접 밀어냄
    """

    def __init__(
        self,
        temperature: float = 0.07,
        supcon_weight: float = 1.0,
        triplet_weight: float = 0.5,
        triplet_margin: float = 0.15,
        pos_len_gap_max: int = 2,
        pos_cdr3_sim_floor: float = 0.30,
        hard_neg_sim_floor: float = 0.45,
        hard_neg_len_gap_max: int = 2,
    ):
        super().__init__()
        self.tau = temperature
        self.supcon_weight = supcon_weight
        self.triplet_weight = triplet_weight
        self.triplet_margin = triplet_margin
        self.pos_len_gap_max = pos_len_gap_max
        self.pos_cdr3_sim_floor = pos_cdr3_sim_floor
        self.hard_neg_sim_floor = hard_neg_sim_floor
        self.hard_neg_len_gap_max = hard_neg_len_gap_max

    @staticmethod
    def _pairwise_cdr3_similarity(cdr3_list: List[str]) -> torch.Tensor:
        """
        간단한 normalized positional similarity
        = 같은 위치 동일 문자 수 / max(len_i, len_j)
        """
        B = len(cdr3_list)
        sim = torch.zeros(B, B, dtype=torch.float32)
        for i in range(B):
            a = cdr3_list[i]
            for j in range(i, B):
                b = cdr3_list[j]
                max_len = max(len(a), len(b), 1)
                match = sum(1 for x, y in zip(a, b) if x == y)
                val = match / max_len
                sim[i, j] = val
                sim[j, i] = val
        return sim

    @staticmethod
    def _pairwise_str_equal(values: List[str]) -> torch.Tensor:
        B = len(values)
        out = torch.zeros(B, B, dtype=torch.bool)
        for i in range(B):
            for j in range(i, B):
                same = (values[i] == values[j]) and (values[i] != "")
                out[i, j] = same
                out[j, i] = same
        return out

    def _build_masks(
        self,
        antigen_ids: torch.Tensor,
        cdr3_lens: torch.Tensor,
        cdr3_strings: List[str],
        v_genes: List[str],
        j_genes: List[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = antigen_ids.size(0)
        self_mask = torch.eye(B, dtype=torch.bool, device=device)

        same_antigen = antigen_ids.unsqueeze(0) == antigen_ids.unsqueeze(1)
        len_gap = (cdr3_lens.unsqueeze(0) - cdr3_lens.unsqueeze(1)).abs().to(device)

        cdr3_sim = self._pairwise_cdr3_similarity(cdr3_strings).to(device)
        same_v = self._pairwise_str_equal(v_genes).to(device)
        same_j = self._pairwise_str_equal(j_genes).to(device)

        # ── Positive quality 보정
        pos_base = same_antigen & ~self_mask
        pos_len_ok = len_gap <= self.pos_len_gap_max

        pos_weight = pos_base.float()
        pos_weight = pos_weight * pos_len_ok.float()
        pos_weight = pos_weight * (0.60 + 0.40 * cdr3_sim)
        pos_weight = pos_weight * (cdr3_sim >= self.pos_cdr3_sim_floor).float()
        pos_weight = pos_weight * (1.00 + 0.10 * same_v.float() + 0.05 * same_j.float())

        # 너무 엄격해서 positive가 사라지는 anchor는 fallback
        for i in range(B):
            if pos_weight[i].sum() <= 0:
                fallback = pos_base[i]
                if fallback.any():
                    pos_weight[i, fallback] = 1.0

        # ── Hard negative 후보
        neg_base = (~same_antigen) & (~self_mask)
        hard_neg_mask = neg_base & (
            (cdr3_sim >= self.hard_neg_sim_floor) |
            (len_gap <= self.hard_neg_len_gap_max) |
            same_v |
            same_j
        )

        return pos_weight, neg_base, hard_neg_mask

    def forward(
        self,
        embeddings: torch.Tensor,
        antigen_ids: torch.Tensor,
        cdr3_lens: torch.Tensor,
        cdr3_strings: List[str],
        v_genes: List[str],
        j_genes: List[str],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = embeddings.device
        B = embeddings.size(0)

        pos_weight, neg_base, hard_neg_mask = self._build_masks(
            antigen_ids=antigen_ids,
            cdr3_lens=cdr3_lens,
            cdr3_strings=cdr3_strings,
            v_genes=v_genes,
            j_genes=j_genes,
            device=device,
        )

        # normalized embedding이므로 cosine similarity와 동일
        sim = torch.matmul(embeddings, embeddings.T)

        # ── 1) Weighted SupCon
        logits = sim / self.tau
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        logits = logits.masked_fill(self_mask, -1e9)
        log_prob = F.log_softmax(logits, dim=1)

        pos_sum = pos_weight.sum(dim=1)
        has_pos = pos_sum > 0

        if has_pos.any():
            supcon_i = -(log_prob * pos_weight).sum(dim=1) / pos_sum.clamp(min=1e-12)
            supcon_loss = supcon_i[has_pos].mean()
        else:
            supcon_loss = torch.tensor(0.0, device=device, requires_grad=True)

        # ── 2) Batch-hard triplet auxiliary
        dist = 1.0 - sim
        triplet_terms = []

        for i in range(B):
            pos_idx = torch.where(pos_weight[i] > 0)[0]
            if len(pos_idx) == 0:
                continue

            # hardest positive = 가장 멀리 있는 positive
            hard_pos_dist = dist[i, pos_idx].max()

            # hardest negative = 가장 가까운 negative
            neg_idx = torch.where(hard_neg_mask[i])[0]
            if len(neg_idx) == 0:
                neg_idx = torch.where(neg_base[i])[0]
            if len(neg_idx) == 0:
                continue

            hard_neg_dist = dist[i, neg_idx].min()
            triplet_terms.append(F.relu(hard_pos_dist - hard_neg_dist + self.triplet_margin))

        if len(triplet_terms) > 0:
            triplet_loss = torch.stack(triplet_terms).mean()
        else:
            triplet_loss = torch.tensor(0.0, device=device, requires_grad=True)

        total_loss = self.supcon_weight * supcon_loss + self.triplet_weight * triplet_loss

        stats = {
            "supcon": float(supcon_loss.detach().cpu()),
            "triplet": float(triplet_loss.detach().cpu()),
            "pos_per_anchor": float((pos_weight > 0).sum(dim=1).float().mean().detach().cpu()),
            "hard_neg_per_anchor": float(hard_neg_mask.sum(dim=1).float().mean().detach().cpu()),
        }
        return total_loss, stats


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model: NanoRetriever,
    loader: DataLoader,
    device: torch.device,
    tag: str = "eval",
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

    x = np.concatenate(embs, axis=0)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def retrieval_eval(
    xq: np.ndarray,
    xb: np.ndarray,
    query_aids: List[int],
    ref_aids: List[int],
    topk_list: List[int],
    query_seq_ids: Optional[List[str]] = None,
    ref_seq_ids: Optional[List[str]] = None,
    exclude_same_sequence: bool = False,
) -> Dict:
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)

    max_k = max(topk_list)
    search_k = min(xb.shape[0], max_k + 1 if exclude_same_sequence else max_k)
    _, I = index.search(xq, search_k)

    aid2refidx = defaultdict(list)
    for j, aid in enumerate(ref_aids):
        aid2refidx[aid].append(j)

    recall_hits = defaultdict(int)
    rr_list = []
    n_eval = 0

    for i, q_aid in enumerate(query_aids):
        positives = aid2refidx.get(q_aid, [])

        if exclude_same_sequence and query_seq_ids is not None and ref_seq_ids is not None:
            positives = [j for j in positives if ref_seq_ids[j] != query_seq_ids[i]]

        if len(positives) == 0:
            continue

        ranked = I[i].tolist()

        if exclude_same_sequence and query_seq_ids is not None and ref_seq_ids is not None:
            ranked = [j for j in ranked if ref_seq_ids[j] != query_seq_ids[i]]

        ranked = ranked[:max_k]
        positive_set = set(positives)

        for k in topk_list:
            if any(idx in positive_set for idx in ranked[:k]):
                recall_hits[k] += 1

        rr = 0.0
        for rank, idx in enumerate(ranked, start=1):
            if idx in positive_set:
                rr = 1.0 / rank
                break

        rr_list.append(rr)
        n_eval += 1

    result = {f"Recall@{k}": recall_hits[k] / max(n_eval, 1) for k in topk_list}
    result["MRR"] = float(np.mean(rr_list)) if rr_list else 0.0
    result["n_eval_queries"] = n_eval
    return result


def build_eval_loader(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    config: Dict,
) -> DataLoader:
    collator = NanobodyCollator(
        tokenizer=tokenizer,
        max_length=config["max_length"],
        max_cdr3_length=config["max_cdr3_length"],
    )
    loader = DataLoader(
        NanobodyDataset(df),
        batch_size=config["eval_batch_size"],
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=False,
    )
    return loader


def run_retrieval_eval(
    model: NanoRetriever,
    df_query: pd.DataFrame,
    df_ref: pd.DataFrame,
    tokenizer: AutoTokenizer,
    config: Dict,
    device: torch.device,
    query_tag: str,
    ref_tag: str,
    exclude_same_sequence: bool = False,
) -> Dict:
    q_loader = build_eval_loader(df_query, tokenizer, config)
    r_loader = build_eval_loader(df_ref, tokenizer, config)

    xq = extract_embeddings(model, q_loader, device, tag=query_tag)
    xb = extract_embeddings(model, r_loader, device, tag=ref_tag)

    metrics = retrieval_eval(
        xq=xq,
        xb=xb,
        query_aids=df_query["antigen_id"].astype(int).tolist(),
        ref_aids=df_ref["antigen_id"].astype(int).tolist(),
        topk_list=config["topk_list"],
        query_seq_ids=df_query["sequence_id"].astype(str).tolist(),
        ref_seq_ids=df_ref["sequence_id"].astype(str).tolist(),
        exclude_same_sequence=exclude_same_sequence,
    )
    return metrics


def validate(
    model: NanoRetriever,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    tokenizer: AutoTokenizer,
    config: Dict,
    device: torch.device,
) -> Dict:
    df_query = df_val.copy()

    if config["val_query_limit"] is not None and len(df_query) > config["val_query_limit"]:
        df_query = df_query.sample(
            n=config["val_query_limit"],
            random_state=config["seed"],
        ).reset_index(drop=True)

    return run_retrieval_eval(
        model=model,
        df_query=df_query,
        df_ref=df_train,
        tokenizer=tokenizer,
        config=config,
        device=device,
        query_tag="val-query",
        ref_tag="train-ref",
        exclude_same_sequence=False,
    )


def final_test_eval(
    model: NanoRetriever,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    tokenizer: AutoTokenizer,
    config: Dict,
    device: torch.device,
) -> Dict:
    return run_retrieval_eval(
        model=model,
        df_query=df_test,
        df_ref=df_val,
        tokenizer=tokenizer,
        config=config,
        device=device,
        query_tag="test-query",
        ref_tag="val-ref",
        exclude_same_sequence=False,
    )


# ──────────────────────────────────────────────
# Train
# ──────────────────────────────────────────────

def train_one_epoch(
    model: NanoRetriever,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: HardAwareSupConTripletLoss,
    device: torch.device,
    accumulation_steps: int,
    grad_clip: float,
    dataset_size: int,
) -> Dict:
    model.train()

    total_loss = 0.0
    total_supcon = 0.0
    total_triplet = 0.0
    steps = 0
    used_rows = set()
    pos_per_anchor_vals = []
    hard_neg_per_anchor_vals = []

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

        loss, loss_stats = criterion(
            embeddings=embeddings,
            antigen_ids=antigen_ids,
            cdr3_lens=batch["cdr3_len"].to(device),
            cdr3_strings=batch["cdr3_strings"],
            v_genes=batch["v_genes"],
            j_genes=batch["j_genes"],
        )

        (loss / accumulation_steps).backward()
        used_rows.update(batch["row_indices"].tolist())

        if step % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().cpu())
        total_supcon += loss_stats["supcon"]
        total_triplet += loss_stats["triplet"]
        pos_per_anchor_vals.append(loss_stats["pos_per_anchor"])
        hard_neg_per_anchor_vals.append(loss_stats["hard_neg_per_anchor"])
        steps += 1

        if step % 20 == 0:
            print(
                f"  [train] step={step}/{len(loader)} "
                f"loss={total_loss/steps:.4f} "
                f"(supcon={total_supcon/steps:.4f}, triplet={total_triplet/steps:.4f})",
                flush=True,
            )

    if steps % accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    coverage = len(used_rows) / max(dataset_size, 1)

    return {
        "loss": total_loss / max(steps, 1),
        "supcon": total_supcon / max(steps, 1),
        "triplet": total_triplet / max(steps, 1),
        "unique_rows": len(used_rows),
        "coverage": coverage,
        "pos_per_anchor": float(np.mean(pos_per_anchor_vals)) if pos_per_anchor_vals else 0.0,
        "hard_neg_per_anchor": float(np.mean(hard_neg_per_anchor_vals)) if hard_neg_per_anchor_vals else 0.0,
    }


def build_optimizer(model: NanoRetriever, config: Dict) -> torch.optim.Optimizer:
    no_decay = ["bias", "LayerNorm.weight"]

    encoder_decay = []
    encoder_nodecay = []

    for n, p in model.encoder.named_parameters():
        if not p.requires_grad:
            continue
        if any(nd in n for nd in no_decay):
            encoder_nodecay.append(p)
        else:
            encoder_decay.append(p)

    head_decay = []
    head_nodecay = []

    for module in [model.fusion, model.projection_head, model.len_embedding]:
        for n, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if any(nd in n for nd in no_decay):
                head_nodecay.append(p)
            else:
                head_decay.append(p)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_decay,
                "lr": config["encoder_lr"],
                "weight_decay": config["weight_decay"],
            },
            {
                "params": encoder_nodecay,
                "lr": config["encoder_lr"],
                "weight_decay": 0.0,
            },
            {
                "params": head_decay,
                "lr": config["head_lr"],
                "weight_decay": config["weight_decay"],
            },
            {
                "params": head_nodecay,
                "lr": config["head_lr"],
                "weight_decay": 0.0,
            },
        ]
    )
    return optimizer


def load_best_checkpoint(model: nn.Module, ckpt_path: str, device: torch.device) -> None:
    checkpoint = torch.load(ckpt_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)


def main():
    cfg = CONFIG
    set_seed(cfg["seed"])

    os.makedirs(os.path.dirname(cfg["save_path"]), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    # ── 데이터 로딩
    print("[1] 데이터 로딩...", flush=True)
    df_train = ensure_dataframe(pd.read_csv(cfg["train_csv"], keep_default_na=False))
    df_val = ensure_dataframe(pd.read_csv(cfg["val_csv"], keep_default_na=False))
    df_test = ensure_dataframe(pd.read_csv(cfg["test_csv"], keep_default_na=False))

    print(f"  train: {len(df_train):,}건 | 항원 {df_train['antigen_id'].nunique()}개")
    print(f"  val  : {len(df_val):,}건 | 항원 {df_val['antigen_id'].nunique()}개")
    print(f"  test : {len(df_test):,}건 | 항원 {df_test['antigen_id'].nunique()}개")

    common_val_train = len(set(df_val["antigen_id"]) & set(df_train["antigen_id"]))
    common_test_val = len(set(df_test["antigen_id"]) & set(df_val["antigen_id"]))
    print(f"  공통 항원 수 (val ∩ train): {common_val_train}")
    print(f"  공통 항원 수 (test ∩ val): {common_test_val}")

    # ── 토크나이저 / 데이터셋 / 로더
    print("[2] DataLoader 구성...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    train_dataset = NanobodyDataset(df_train)

    train_sampler = AntigenBalancedBatchSampler(
        df=df_train,
        n_antigens=cfg["n_antigens"],
        k_per_antigen=cfg["k_per_antigen"],
        steps_per_epoch=cfg["steps_per_epoch"],
        seed=cfg["seed"],
    )

    collator = NanobodyCollator(
        tokenizer=tokenizer,
        max_length=cfg["max_length"],
        max_cdr3_length=cfg["max_cdr3_length"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collator,
        num_workers=cfg["num_workers"],
        pin_memory=cfg["pin_memory"] and device.type == "cuda",
        persistent_workers=cfg["num_workers"] > 0,
    )

    print(f"  배치 크기: {cfg['n_antigens']} × {cfg['k_per_antigen']} = {cfg['n_antigens']*cfg['k_per_antigen']}")
    print(f"  steps_per_epoch: {len(train_sampler)}")

    # ── 모델
    print("[3] 모델 로딩...", flush=True)
    model = NanoRetriever(
        model_name=cfg["model_name"],
        projection_dim=cfg["projection_dim"],
        dropout=cfg["dropout"],
        len_vocab_size=cfg["cdr3_len_vocab_size"],
        len_emb_dim=cfg["cdr3_len_emb_dim"],
        full_pooling=cfg["full_pooling"],
        cdr3_pooling=cfg["cdr3_pooling"],
    ).to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"],
    )

    criterion = HardAwareSupConTripletLoss(
        temperature=cfg["temperature"],
        supcon_weight=cfg["supcon_weight"],
        triplet_weight=cfg["triplet_weight"],
        triplet_margin=cfg["triplet_margin"],
        pos_len_gap_max=cfg["pos_len_gap_max"],
        pos_cdr3_sim_floor=cfg["pos_cdr3_sim_floor"],
        hard_neg_sim_floor=cfg["hard_neg_sim_floor"],
        hard_neg_len_gap_max=cfg["hard_neg_len_gap_max"],
    )

    # ── 학습
    print("[4] 학습 시작...", flush=True)
    best_metric = -1.0
    best_epoch = -1

    for epoch in range(1, cfg["epochs"] + 1):
        print("\n" + "=" * 60, flush=True)
        print(f"Epoch {epoch}/{cfg['epochs']}", flush=True)

        train_sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            accumulation_steps=cfg["accumulation_steps"],
            grad_clip=cfg["grad_clip"],
            dataset_size=len(train_dataset),
        )
        scheduler.step()

        print(
            f"  train loss={train_stats['loss']:.4f} "
            f"(supcon={train_stats['supcon']:.4f}, triplet={train_stats['triplet']:.4f}) | "
            f"unique_rows={train_stats['unique_rows']:,}/{len(train_dataset):,} | "
            f"coverage={train_stats['coverage']:.4f} | "
            f"avg_pos={train_stats['pos_per_anchor']:.2f} | "
            f"avg_hard_neg={train_stats['hard_neg_per_anchor']:.2f}",
            flush=True,
        )

        if epoch % cfg["validate_every"] == 0:
            print("  [validation: query=val / reference=train]", flush=True)

            val_metrics = validate(
                model=model,
                df_train=df_train,
                df_val=df_val,
                tokenizer=tokenizer,
                config=cfg,
                device=device,
            )

            print(f"  {format_metrics(val_metrics)}", flush=True)

            score = val_metrics[cfg["model_selection_metric"]]
            if score > best_metric:
                best_metric = score
                best_epoch = epoch

                torch.save(
                    {
                        "epoch": epoch,
                        "best_metric": best_metric,
                        "model_state_dict": model.state_dict(),
                        "config": cfg,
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

    print("\n학습 완료.", flush=True)
    print(f"best {cfg['model_selection_metric']}: {best_metric:.4f} (epoch {best_epoch})", flush=True)

    # ── 최종 test 평가
    if not os.path.exists(cfg["save_path"]):
        raise FileNotFoundError(f"best checkpoint가 없습니다: {cfg['save_path']}")

    print("\n[5] best checkpoint 로드 후 최종 test 평가...", flush=True)
    load_best_checkpoint(model, cfg["save_path"], device)

    test_metrics = final_test_eval(
        model=model,
        df_val=df_val,
        df_test=df_test,
        tokenizer=tokenizer,
        config=cfg,
        device=device,
    )

    print(f"  [final test: query=test / reference=val] {format_metrics(test_metrics)}", flush=True)


if __name__ == "__main__":
    main()