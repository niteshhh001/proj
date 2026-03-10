"""
ablation.py — Ablation study for paper Table IV
Tests 5 configurations on WISDM dataset
Each run takes ~5 minutes, total ~25-30 minutes
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
import os
import json

from training.train_v2 import (
    ImprovedSessionDataset,
    ImprovedContrastiveLoss,
    evaluate_per_user,
    CONFIG
)


# ── Modified Transformer for ablation ─────────────────────────────
class AblationTransformer(nn.Module):
    def __init__(self, input_dim=51, embed_dim=64,
                 num_layers=3, use_pos_encoding=True):
        super().__init__()
        self.use_pos_encoding = use_pos_encoding

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        if use_pos_encoding:
            self.pos_embedding = nn.Parameter(
                torch.randn(1, 50, 128) * 0.02
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4,
            dim_feedforward=256,
            dropout=0.1, batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.proj_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, embed_dim)
        )

    def encode(self, x):
        x = self.input_proj(x)
        if self.use_pos_encoding:
            x = x + self.pos_embedding[:, :x.size(1), :]
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.proj_head(x)
        return F.normalize(x, p=2, dim=1)

    def forward(self, x1, x2):
        e1 = self.encode(x1)
        e2 = self.encode(x2)
        sim = F.cosine_similarity(e1, e2, dim=1)
        return sim, e1, e2


# ── Pure contrastive loss (no NTXent) ─────────────────────────────
class PureContrastiveLoss(nn.Module):
    def __init__(self, margin=0.4):
        super().__init__()
        self.margin = margin

    def forward(self, sim, emb1, emb2, labels):
        pos_loss = labels.float() * (1 - sim) ** 2
        neg_loss = (1 - labels.float()) * \
                   F.relu(sim - self.margin) ** 2
        return (pos_loss + neg_loss).mean()


# ── Train one ablation config ──────────────────────────────────────
def train_ablation(config_name, train_features,
                   train_labels, test_features,
                   test_labels, model_kwargs,
                   loss_type="combined",
                   augment=True, epochs=80):

    print(f"\n  Training: {config_name}...")
    device = torch.device("cpu")

    train_ds = ImprovedSessionDataset(
        train_features, train_labels,
        seq_len=CONFIG["seq_len"],
        pairs_per_user=100,
        augment=augment, seed=42
    )
    test_ds = ImprovedSessionDataset(
        test_features, test_labels,
        seq_len=CONFIG["seq_len"],
        pairs_per_user=50,
        augment=False, seed=99
    )
    train_loader = DataLoader(
        train_ds, batch_size=64,
        shuffle=True, num_workers=0
    )

    model = AblationTransformer(**model_kwargs).to(device)

    if loss_type == "combined":
        criterion = ImprovedContrastiveLoss(
            margin=0.4, temperature=0.1
        )
    else:
        criterion = PureContrastiveLoss(margin=0.4)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-4
    )

    def lr_lambda(epoch):
        warmup = 8
        if epoch < warmup:
            return epoch / warmup
        progress = (epoch - warmup) / (epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda
    )

    best_eer = 1.0
    test_sessions    = test_ds.sessions
    test_sess_labels = test_ds.session_labels

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for x1, x2, labels in train_loader:
            x1  = x1.to(device)
            x2  = x2.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            sim, e1, e2 = model(x1, x2)
            loss = criterion(sim, e1, e2, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        if epoch % 20 == 0 or epoch == epochs:
            eer, roc_auc, _, _, _ = evaluate_per_user(
                model, test_sessions,
                test_sess_labels, device
            )
            if eer < best_eer:
                best_eer = eer
            print(f"    Epoch {epoch:3d} | "
                  f"EER: {eer*100:.2f}% | "
                  f"AUC: {roc_auc:.4f} | "
                  f"Best: {best_eer*100:.2f}%")

    params = sum(
        p.numel() for p in model.parameters()
    )
    print(f"  ✅ {config_name}: "
          f"Best EER = {best_eer*100:.2f}% "
          f"| Params = {params:,}")
    return best_eer, params


# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'='*55}")
    print(f"  ABLATION STUDY — WISDM Dataset")
    print(f"{'='*55}")

    # Load data
    train_features = np.load(
        "data/processed/train_features.npy")
    train_labels   = np.load(
        "data/processed/train_labels.npy")
    test_features  = np.load(
        "data/processed/test_features.npy")
    test_labels    = np.load(
        "data/processed/test_labels.npy")

    scaler         = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    # ── Define 5 ablation configs ──────────────────────────────────
    configs = [
        {
            "name"        : "Full Model (Ours)",
            "model_kwargs": {
                "input_dim"      : 51,
                "embed_dim"      : 64,
                "num_layers"     : 3,
                "use_pos_encoding": True
            },
            "loss_type"   : "combined",
            "augment"     : True,
        },
        {
            "name"        : "w/o Positional Encoding",
            "model_kwargs": {
                "input_dim"      : 51,
                "embed_dim"      : 64,
                "num_layers"     : 3,
                "use_pos_encoding": False
            },
            "loss_type"   : "combined",
            "augment"     : True,
        },
        {
            "name"        : "1 Transformer Layer",
            "model_kwargs": {
                "input_dim"      : 51,
                "embed_dim"      : 64,
                "num_layers"     : 1,
                "use_pos_encoding": True
            },
            "loss_type"   : "combined",
            "augment"     : True,
        },
        {
            "name"        : "2 Transformer Layers",
            "model_kwargs": {
                "input_dim"      : 51,
                "embed_dim"      : 64,
                "num_layers"     : 2,
                "use_pos_encoding": True
            },
            "loss_type"   : "combined",
            "augment"     : True,
        },
        {
            "name"        : "w/o Data Augmentation",
            "model_kwargs": {
                "input_dim"      : 51,
                "embed_dim"      : 64,
                "num_layers"     : 3,
                "use_pos_encoding": True
            },
            "loss_type"   : "combined",
            "augment"     : False,
        },
        {
            "name"        : "Pure Contrastive Loss",
            "model_kwargs": {
                "input_dim"      : 51,
                "embed_dim"      : 64,
                "num_layers"     : 3,
                "use_pos_encoding": True
            },
            "loss_type"   : "contrastive",
            "augment"     : True,
        },
    ]

    results = []

    for cfg in configs:
        eer, params = train_ablation(
            config_name    = cfg["name"],
            train_features = train_features,
            train_labels   = train_labels,
            test_features  = test_features,
            test_labels    = test_labels,
            model_kwargs   = cfg["model_kwargs"],
            loss_type      = cfg["loss_type"],
            augment        = cfg["augment"],
            epochs         = 80
        )
        results.append({
            "config": cfg["name"],
            "eer"   : eer,
            "params": params
        })

    # ── Print final table ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  ABLATION STUDY RESULTS — TABLE IV")
    print(f"{'='*60}")
    print(f"  {'Configuration':<30} {'EER':>8}  {'Params':>10}")
    print(f"  {'─'*52}")
    for r in results:
        marker = " ✅" if r["config"] == "Full Model (Ours)" \
                 else ""
        print(f"  {r['config']:<30} "
              f"{r['eer']*100:>7.2f}%  "
              f"{r['params']:>10,}"
              f"{marker}")
    print(f"{'='*60}")

    # Save results
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Saved → experiments/ablation_results.json")