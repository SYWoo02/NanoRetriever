# t-sne.py
# 나노바디 수가 많은 상위 10개 poskey 기준 t-SNE 시각화

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
import ablang2
from collections import defaultdict
import matplotlib as mpl

mpl.rcParams["svg.fonttype"] = "none"

# ── 공통 함수
def add_poskey_id(df, poskey2id=None):
    df = df.copy()
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))
    if poskey2id is None:
        poskey2id = {k: i for i, k in enumerate(df["pos_key"].unique())}
    df["poskey_id"] = df["pos_key"].map(poskey2id).fillna(-1).astype(int)
    return df, poskey2id

# ── 데이터 로딩
df_test_raw  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)
df_train_raw = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val_raw   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)

df_all = pd.concat([df_train_raw, df_val_raw, df_test_raw])
_, poskey2id = add_poskey_id(df_all)

df_test, _ = add_poskey_id(df_test_raw, poskey2id)
df_test     = df_test[df_test["poskey_id"] != -1].reset_index(drop=True)

# ── 상위 N개 poskey만 선택
TOP_N = 10
counts       = df_test.groupby("poskey_id").size().sort_values(ascending=False)
top_poskeys  = counts.head(TOP_N).index.tolist()
df_viz       = df_test[df_test["poskey_id"].isin(top_poskeys)].reset_index(drop=True)

print(f"시각화 대상: {len(df_viz)}건 | poskey {len(top_poskeys)}개")

# poskey → 0~N-1로 재매핑 (색상용)
poskey_remap = {pid: i for i, pid in enumerate(top_poskeys)}
df_viz["color_id"] = df_viz["poskey_id"].map(poskey_remap)

device = "cuda"

# ──────────────────────────────────────────────
# 모델별 임베딩 추출 함수들
# ──────────────────────────────────────────────

from transformers import AutoTokenizer, AutoModel

@torch.no_grad()
def get_bert_embeddings(model_name, df, device, batch_size=64):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    seqs = df["heavy_sequence"].tolist()
    embs = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i+batch_size]
        enc   = tokenizer(batch, padding=True, truncation=True,
                          max_length=200, return_tensors="pt").to(device)
        out   = model(**enc)
        mask  = enc["attention_mask"].unsqueeze(-1).float()
        emb   = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        emb   = F.normalize(emb, dim=-1)
        embs.append(emb.cpu().numpy().astype("float32"))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs)

@torch.no_grad()
def get_esm2_embeddings(model_name, df, device, batch_size=32):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    seqs = [" ".join(list(s)) for s in df["heavy_sequence"].tolist()]
    embs = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i+batch_size]
        enc   = tokenizer(batch, padding=True, truncation=True,
                          max_length=300, return_tensors="pt").to(device)
        out   = model(**enc)
        mask  = enc["attention_mask"].unsqueeze(-1).float()
        emb   = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        emb   = F.normalize(emb, dim=-1)
        embs.append(emb.cpu().numpy().astype("float32"))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs)

# ── ESM-2 + CL 임베딩
@torch.no_grad()
def get_esm2_cl_embeddings(df, device, batch_size=16):
    from dataclasses import dataclass

    ckpt      = torch.load("./train_test/train/best_model_esm2_poskey.pt", map_location=device)
    cfg       = ckpt["config"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])

    class ESM2Retriever(nn.Module):
        def __init__(self, model_name, projection_dim=128, dropout=0.1,
                     len_vocab_size=40, len_emb_dim=32):
            super().__init__()
            self.encoder       = AutoModel.from_pretrained(model_name)
            hidden_size        = self.encoder.config.hidden_size  # 640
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
            return F.normalize(self.projection_head(fused), p=2, dim=1)

    model = ESM2Retriever(cfg["model_name"], cfg["projection_dim"],
                          cfg["dropout"], cfg["cdr3_len_vocab_size"],
                          cfg["cdr3_len_emb_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ESM-2 스페이스 분리
    seqs      = [" ".join(list(s)) for s in df["heavy_sequence"].tolist()]
    cdr3s     = [" ".join(list(s)) for s in df["cdr3"].tolist()]
    cdr3_lens = df["cdr3_len"].astype(int).tolist()
    embs      = []

    for i in range(0, len(seqs), batch_size):
        enc_full = tokenizer(seqs[i:i+batch_size], padding=True, truncation=True,
                             max_length=300, return_tensors="pt").to(device)
        enc_cdr3 = tokenizer(cdr3s[i:i+batch_size], padding=True, truncation=True,
                             max_length=64, return_tensors="pt").to(device)
        lens     = torch.tensor(cdr3_lens[i:i+batch_size], dtype=torch.long).to(device)
        emb      = model(enc_full["input_ids"], enc_full["attention_mask"],
                         enc_cdr3["input_ids"], enc_cdr3["attention_mask"], lens)
        embs.append(emb.cpu().numpy().astype("float32"))

    del model
    torch.cuda.empty_cache()
    x = np.concatenate(embs)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

# ── nanoBERT + CL 임베딩
class NanoRetriever(nn.Module):
    def __init__(self, model_name, projection_dim=128, dropout=0.1,
                 len_vocab_size=40, len_emb_dim=32):
        super().__init__()
        self.encoder       = AutoModel.from_pretrained(model_name)
        hidden_size        = self.encoder.config.hidden_size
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
        return F.normalize(self.projection_head(fused), p=2, dim=1)

@torch.no_grad()
def get_nanobert_cl_embeddings(df, device, batch_size=64):
    from dataclasses import dataclass

    ckpt      = torch.load("./train_test/train/best_model_poskey.pt", map_location=device)
    cfg       = ckpt["config"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model     = NanoRetriever(cfg["model_name"], cfg["projection_dim"],
                              cfg["dropout"], cfg["cdr3_len_vocab_size"],
                              cfg["cdr3_len_emb_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    seqs      = df["heavy_sequence"].tolist()
    cdr3s     = df["cdr3"].tolist()
    cdr3_lens = df["cdr3_len"].astype(int).tolist()
    embs      = []

    for i in range(0, len(seqs), batch_size):
        enc_full = tokenizer(seqs[i:i+batch_size], padding=True, truncation=True,
                             max_length=200, return_tensors="pt").to(device)
        enc_cdr3 = tokenizer(cdr3s[i:i+batch_size], padding=True, truncation=True,
                             max_length=32, return_tensors="pt").to(device)
        lens     = torch.tensor(cdr3_lens[i:i+batch_size], dtype=torch.long).to(device)
        emb      = model(enc_full["input_ids"], enc_full["attention_mask"],
                         enc_cdr3["input_ids"], enc_cdr3["attention_mask"], lens)
        embs.append(emb.cpu().numpy().astype("float32"))

    del model
    torch.cuda.empty_cache()
    x = np.concatenate(embs)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

# ──────────────────────────────────────────────
# 임베딩 추출
# ──────────────────────────────────────────────

print("nanoBERT only 임베딩 추출 중...")
emb_nanobert_only = get_bert_embeddings("NaturalAntibody/nanoBERT", df_viz, device)

print("nanoBERT + CL 임베딩 추출 중...")
emb_nanobert_cl = get_nanobert_cl_embeddings(df_viz, device)

print("ESM-2 only 임베딩 추출 중...")
emb_esm2_only = get_esm2_embeddings("facebook/esm2_t30_150M_UR50D", df_viz, device)

print("ESM-2 + CL 임베딩 추출 중...")
emb_esm2_cl = get_esm2_cl_embeddings(df_viz, device)

# ──────────────────────────────────────────────
# t-SNE
# ──────────────────────────────────────────────

def run_tsne(embeddings, perplexity=30, random_state=42):
    return TSNE(n_components=2, perplexity=perplexity,
                random_state=random_state, max_iter=1000).fit_transform(embeddings)

print("t-SNE 실행 중...")
tsne_nanobert_only = run_tsne(emb_nanobert_only)
tsne_nanobert_cl   = run_tsne(emb_nanobert_cl)
tsne_esm2_only     = run_tsne(emb_esm2_only)
tsne_esm2_cl = run_tsne(emb_esm2_cl)

# ──────────────────────────────────────────────
# 시각화
# ──────────────────────────────────────────────

# colors = [
#     "#E63946",  # 빨강
#     "#1D3557",  # 남색
#     "#2DC653",  # 초록
#     "#FF6B00",  # 주황
#     "#7B2D8B",  # 보라
#     "#00B4D8",  # 하늘
#     "#FFD60A",  # 노랑
#     "#6B3A2A",  # 갈색
#     "#FF69B4",  # 분홍
#     "#1B4332",  # 짙은 초록
# ]
# color_ids  = df_viz["color_id"].tolist()
# color_list = [colors[i] for i in color_ids]

# fig, axes = plt.subplots(2, 2, figsize=(18, 18))

# def plot_tsne(ax, tsne, title):
#     ax.scatter(tsne[:, 0], tsne[:, 1],
#                c=color_list, s=20, alpha=0.7, linewidths=0)
#     ax.set_title(title, fontsize=30, fontweight="bold")
#     ax.set_xlabel("t-SNE 1",  fontsize=20)
#     ax.set_ylabel("t-SNE 2",  fontsize=20)
#     ax.set_xticks([])
#     ax.set_yticks([])

# plot_tsne(axes[0, 0], tsne_nanobert_only, "nanoBERT only")
# plot_tsne(axes[0, 1], tsne_nanobert_cl,   "NanoRetriever")
# plot_tsne(axes[1, 0], tsne_esm2_only,     "ESM-2 only")
# plot_tsne(axes[1, 1], tsne_esm2_cl,       "ESM-2 + CL")

# # 범례
# patches = [mpatches.Patch(color=colors[i % 20], label=f"poskey {i+1}")
#            for i in range(TOP_N)]
# fig.legend(handles=patches, loc="lower center", ncol=6,
#            fontsize=25, bbox_to_anchor=(0.5, -0.07))

# plt.suptitle("t-SNE Visualization of Nanobody Embeddings\n"
#              f"(Top-{TOP_N} poskeys, n={len(df_viz)})",
#              fontsize=30, fontweight="bold")
# plt.tight_layout()
# plt.savefig("./experiment/t-sne/tsne_comparison.png", dpi=800, bbox_inches="tight")
# plt.show()
# print("💾 저장 완료: ./experiment/t-sne/tsne_comparison.png")
# print(f"시각화 대상: {len(df_viz)}건 | poskey {len(top_poskeys)}개")

# ──────────────────────────────────────────────
# 시각화: 포스터 출력용
# ──────────────────────────────────────────────

colors = [
    "#E63946",  # 빨강
    "#1D3557",  # 남색
    "#2DC653",  # 초록
    "#FF6B00",  # 주황
    "#7B2D8B",  # 보라
    "#00B4D8",  # 하늘
    "#FFD60A",  # 노랑
    "#6B3A2A",  # 갈색
    "#FF69B4",  # 분홍
    "#1B4332",  # 짙은 초록
]

color_ids  = df_viz["color_id"].tolist()
color_list = [colors[i] for i in color_ids]

# 포스터용: 크기 유지 또는 약간 확대
fig, axes = plt.subplots(2, 2, figsize=(30, 25))

def plot_tsne(ax, tsne, title):
    ax.scatter(
        tsne[:, 0], tsne[:, 1],
        c=color_list,
        s=80,
        alpha=0.75,
        linewidths=0
    )
    ax.set_title(title, fontsize=38, fontweight="bold", pad=8)
    ax.set_xlabel("t-SNE 1", fontsize=30, labelpad=2)
    ax.set_ylabel("t-SNE 2", fontsize=30, labelpad=2)
    ax.set_xticks([])
    ax.set_yticks([])

plot_tsne(axes[0, 0], tsne_nanobert_only, "nanoBERT only")
plot_tsne(axes[0, 1], tsne_nanobert_cl,   "NanoRetriever")
plot_tsne(axes[1, 0], tsne_esm2_only,     "ESM-2 only")
plot_tsne(axes[1, 1], tsne_esm2_cl,       "ESM-2 + CL")

# 범례
patches = [
    mpatches.Patch(color=colors[i], label=f"poskey {i+1}")
    for i in range(TOP_N)
]

fig.legend(
    handles=patches,
    loc="lower center",
    ncol=5,
    fontsize=30,
    bbox_to_anchor=(0.5, 0.055),
    frameon=True
)

plt.suptitle(
    "t-SNE Visualization of Nanobody Embeddings\n"
    f"(Top-{TOP_N} poskeys, n={len(df_viz)})",
    fontsize=44,
    fontweight="bold",
    y=0.96
)

# subplot 사이 여백 조정
plt.subplots_adjust(
    top=0.86,      # 제목과 그래프 사이
    bottom=0.16,   # 아래 그래프와 범례 사이 공간 확보
    hspace=0.18,   # 위아래 subplot 간격
    wspace=0.08    # 좌우 subplot 간격
)

plt.savefig(
    "./experiment/t-sne/tsne_comparison_poster.png",
    dpi=800,
    bbox_inches="tight"
)

plt.savefig(
    "./experiment/t-sne/tsne_comparison_poster.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "./experiment/t-sne/tsne_comparison_poster.svg",
    format="svg",
    bbox_inches="tight"
)

print("💾 저장 완료: ./experiment/t-sne/tsne_comparison_poster.png")
print("💾 저장 완료: ./experiment/t-sne/tsne_comparison_poster.pdf")
print("💾 저장 완료: ./experiment/t-sne/tsne_comparison_poster.svg")