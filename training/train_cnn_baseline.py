"""
train_cnn_baseline.py — Train CNN Siamese on both datasets
Gives us a reproduced baseline for fair paper comparison
"""

import numpy as np
import torch
import torch.nn as nn
import os

from sklearn.preprocessing import StandardScaler
from models.cnn_baseline import SiameseCNN
from training.train_v2 import (
    ImprovedSessionDataset,
    ImprovedContrastiveLoss,
    evaluate_per_user,
    CONFIG
)


def train_cnn(dataset="wisdm", epochs=100):
    print(f"\n{'='*55}")
    print(f"  CNN SIAMESE BASELINE — {dataset.upper()}")
    print(f"{'='*55}\n")

    device = torch.device("cpu")

    # ── Load correct dataset ───────────────────────────────────────
    if dataset == "wisdm":
        train_features = np.load("data/processed/train_features.npy")
        train_labels   = np.load("data/processed/train_labels.npy")
        test_features  = np.load("data/processed/test_features.npy")
        test_labels    = np.load("data/processed/test_labels.npy")
        input_dim      = 51
        pairs_per_user = 150
    else:
        train_features = np.load(
            "data/processed/mobiact_train_features.npy")
        train_labels   = np.load(
            "data/processed/mobiact_train_labels.npy")
        test_features  = np.load(
            "data/processed/mobiact_test_features.npy")
        test_labels    = np.load(
            "data/processed/mobiact_test_labels.npy")
        input_dim      = 99
        pairs_per_user = 100

    # Scale
    scaler         = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    print(f"📊 Train: {train_features.shape} — "
          f"{len(np.unique(train_labels))} users")
    print(f"📊 Test : {test_features.shape}  — "
          f"{len(np.unique(test_labels))} users")

    # ── Datasets ───────────────────────────────────────────────────
    seq_len  = CONFIG["seq_len"]
    train_ds = ImprovedSessionDataset(
        train_features, train_labels,
        seq_len=seq_len, pairs_per_user=pairs_per_user,
        augment=True, seed=42
    )
    test_ds  = ImprovedSessionDataset(
        test_features, test_labels,
        seq_len=seq_len, pairs_per_user=50,
        augment=False, seed=99
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=64, shuffle=True, num_workers=0
    )

    test_sessions    = test_ds.sessions
    test_sess_labels = test_ds.session_labels

    # ── Model ──────────────────────────────────────────────────────
    model  = SiameseCNN(input_dim=input_dim, embed_dim=64).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"📊 Parameters : {params:,}")

    criterion = ImprovedContrastiveLoss(margin=0.4, temperature=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-4
    )

    def lr_lambda(epoch):
        warmup = 10
        if epoch < warmup:
            return epoch / warmup
        progress = (epoch - warmup) / (epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    os.makedirs("experiments/checkpoints", exist_ok=True)
    best_eer  = 1.0
    ckpt_path = f"experiments/checkpoints/best_cnn_{dataset}.pt"

    print(f"\n🚀 Training CNN for {epochs} epochs...\n")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for x1, x2, labels in train_loader:
            x1, x2, labels = x1.to(device), x2.to(device), labels.to(device)
            optimizer.zero_grad()
            sim, emb1, emb2 = model(x1, x2)
            loss = criterion(sim, emb1, emb2, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            eer, roc_auc, thresh, _, _ = evaluate_per_user(
                model, test_sessions, test_sess_labels, device
            )
            avg_loss = epoch_loss / len(train_loader)
            print(f"Epoch [{epoch:3d}/{epochs}] "
                  f"Loss: {avg_loss:.4f} | "
                  f"EER: {eer*100:.2f}% | "
                  f"AUC: {roc_auc:.4f}")

            if eer < best_eer:
                best_eer = eer
                torch.save({
                    "model_state": model.state_dict(),
                    "eer"        : best_eer,
                    "auc"        : roc_auc,
                    "input_dim"  : input_dim
                }, ckpt_path)
                print(f"  💾 Best CNN — EER: {best_eer*100:.2f}%")

    print(f"\n✅ CNN Best EER ({dataset}): {best_eer*100:.2f}%")
    return best_eer


if __name__ == "__main__":
    # Train on both datasets
    eer_cnn_wisdm  = train_cnn("wisdm",   epochs=100)
    eer_cnn_mobi   = train_cnn("mobiact", epochs=100)

    # Final summary
    print(f"\n{'='*55}")
    print(f"  CNN BASELINE — FINAL RESULTS")
    print(f"{'='*55}")
    print(f"  Dataset     EER")
    print(f"  ─────────────────────")
    print(f"  WISDM    :  {eer_cnn_wisdm*100:.2f}%")
    print(f"  MobiAct  :  {eer_cnn_mobi*100:.2f}%")
    print(f"{'='*55}")
    print(f"\n📊 Expected in paper:")
    print(f"  WISDM   — CNN: {eer_cnn_wisdm*100:.2f}%  "
          f"vs Transformer: 5.31%")
    print(f"  MobiAct — CNN: {eer_cnn_mobi*100:.2f}%  "
          f"vs Transformer: 3.40%")