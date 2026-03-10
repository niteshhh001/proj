

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
import os
import json

from models.siamese_network import SiameseHARNet
from models.baselines import SiameseLSTM
from training.train_v2 import (
    ImprovedSessionDataset,
    ImprovedContrastiveLoss,
    evaluate_per_user
)


CONFIG_MOBIACT = {
    "seq_len"        : 10,
    "input_dim"      : 99,    # 6-axis features (vs 51 for WISDM)
    "pairs_per_user" : 100,
    "embed_dim"      : 64,
    "epochs"         : 100,
    "batch_size"     : 64,
    "learning_rate"  : 1e-4,
    "weight_decay"   : 1e-4,
    "warmup_epochs"  : 10,
    "margin"         : 0.4,
    "save_dir"       : "experiments/checkpoints",
    "log_path"       : "experiments/training_log_mobiact.json",
}


def train_mobiact(model_name="transformer"):
    print(f"\n{'='*55}")
    print(f"  MobiAct Training — {model_name.upper()}")
    print(f"{'='*55}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device : {device}")

    # Load MobiAct features
    print("📂 Loading MobiAct features...")
    train_features = np.load("data/processed/mobiact_train_features.npy")
    train_labels   = np.load("data/processed/mobiact_train_labels.npy")
    test_features  = np.load("data/processed/mobiact_test_features.npy")
    test_labels    = np.load("data/processed/mobiact_test_labels.npy")

    # Scale
    scaler         = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    print(f"   Train: {train_features.shape} — "
          f"{len(np.unique(train_labels))} users")
    print(f"   Test : {test_features.shape}  — "
          f"{len(np.unique(test_labels))} users")

    # Build datasets
    print("🔧 Building pair datasets...")
    train_ds = ImprovedSessionDataset(
        train_features, train_labels,
        seq_len        = CONFIG_MOBIACT["seq_len"],
        pairs_per_user = CONFIG_MOBIACT["pairs_per_user"],
        augment        = True, seed=42
    )
    test_ds = ImprovedSessionDataset(
        test_features, test_labels,
        seq_len        = CONFIG_MOBIACT["seq_len"],
        pairs_per_user = 50,
        augment        = False, seed=99
    )

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG_MOBIACT["batch_size"],
        shuffle=True, num_workers=0
    )

    # Build model with 99-dim input
    if model_name == "transformer":
        model = SiameseHARNet(
            input_dim = CONFIG_MOBIACT["input_dim"],
            embed_dim = CONFIG_MOBIACT["embed_dim"]
        ).to(device)
    else:
        model = SiameseLSTM(
            input_dim = CONFIG_MOBIACT["input_dim"],
            embed_dim = CONFIG_MOBIACT["embed_dim"]
        ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Parameters : {total_params:,}")

    criterion = ImprovedContrastiveLoss(
        margin=CONFIG_MOBIACT["margin"], temperature=0.1
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = CONFIG_MOBIACT["learning_rate"],
        weight_decay = CONFIG_MOBIACT["weight_decay"]
    )

    def lr_lambda(epoch):
        if epoch < CONFIG_MOBIACT["warmup_epochs"]:
            return epoch / CONFIG_MOBIACT["warmup_epochs"]
        progress = (epoch - CONFIG_MOBIACT["warmup_epochs"]) / \
                   (CONFIG_MOBIACT["epochs"] - CONFIG_MOBIACT["warmup_epochs"])
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    os.makedirs(CONFIG_MOBIACT["save_dir"], exist_ok=True)
    best_eer  = 1.0
    history   = []
    best_ckpt = f"{CONFIG_MOBIACT['save_dir']}/best_{model_name}_mobiact.pt"

    test_sessions    = test_ds.sessions
    test_sess_labels = test_ds.session_labels

    print(f"\n🚀 Training for {CONFIG_MOBIACT['epochs']} epochs...\n")

    for epoch in range(1, CONFIG_MOBIACT["epochs"] + 1):
        model.train()
        epoch_loss = 0.0

        for x1, x2, labels in train_loader:
            x1, x2, labels = (x1.to(device), x2.to(device),
                               labels.to(device))
            optimizer.zero_grad()
            sim, emb1, emb2 = model(x1, x2)
            loss = criterion(sim, emb1, emb2, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss   = epoch_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']

        if epoch % 10 == 0 or epoch == 1:
            eer, roc_auc, thresh, _, _ = evaluate_per_user(
                model, test_sessions, test_sess_labels, device
            )
            print(f"Epoch [{epoch:3d}/{CONFIG_MOBIACT['epochs']}] "
                  f"Loss: {avg_loss:.4f} | "
                  f"EER: {eer*100:.2f}% | "
                  f"AUC: {roc_auc:.4f} | "
                  f"LR: {current_lr:.6f}")

            history.append({
                "epoch": epoch, "loss": avg_loss,
                "eer": eer, "auc": roc_auc
            })

            if eer < best_eer:
                best_eer = eer
                torch.save({
                    "epoch"      : epoch,
                    "model_state": model.state_dict(),
                    "eer"        : best_eer,
                    "auc"        : roc_auc,
                    "threshold"  : thresh,
                    "input_dim"  : CONFIG_MOBIACT["input_dim"]
                }, best_ckpt)
                print(f"  💾 Best — EER: {best_eer*100:.2f}%  "
                      f"AUC: {roc_auc:.4f}")

    with open(CONFIG_MOBIACT["log_path"], "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  ✅ MobiAct Training Complete!")
    print(f"  🏆 Best EER : {best_eer*100:.2f}%")
    print(f"  💾 Saved    : {best_ckpt}")
    print(f"{'='*55}\n")

    return history, best_eer


if __name__ == "__main__":
    # Train Transformer
    history_t, eer_t = train_mobiact("transformer")

    # Train LSTM baseline
    history_l, eer_l = train_mobiact("lstm")

    # Final comparison
    print(f"\n{'='*55}")
    print(f"  MOBIACT RESULTS — PAPER TABLE II")
    print(f"{'='*55}")
    print(f"  Model                  EER")
    print(f"  ───────────────────────────")
    print(f"  Transformer (Ours)  :  {eer_t*100:.2f}%")
    print(f"  LSTM Siamese        :  {eer_l*100:.2f}%")
    print(f"{'='*55}")
    improvement = (eer_l - eer_t) / eer_l * 100
    if improvement > 0:
        print(f"  ✅ Improvement: {improvement:.1f}% over LSTM")
    print(f"{'='*55}")