import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
import os
import json
import time

from models.siamese_network import SiameseHARNet
from models.baselines import SiameseLSTM
from training.pair_generator import SessionDataset
from training.losses import CombinedLoss


CONFIG = {
    # Data
    "seq_len"        : 10,
    "input_dim"      : 51,
    "pairs_per_user" : 100,     # increased from 50

    # Model
    "embed_dim"      : 64,

    # Training
    "epochs"         : 100,     # increased from 50
    "batch_size"     : 64,      # increased from 32
    "learning_rate"  : 3e-4,    # reduced from 1e-3
    "weight_decay"   : 1e-4,
    "patience"       : 20,      # increased from 10

    # Loss — favour contrastive more
    "temperature"    : 0.1,     # increased from 0.07
    "margin"         : 0.3,     # reduced from 0.5
    "alpha"          : 0.7,     # more contrastive, less NTXent

    # Threshold
    "threshold"      : 0.5,

    # Paths
    "save_dir"       : "experiments/checkpoints",
    "log_path"       : "experiments/training_log.json",
}


# ── Metrics ────────────────────────────────────────────────────────
def compute_metrics(similarities, labels, threshold=0.5):
    """
    Compute FAR, FRR, EER-like metrics at a given threshold.
    similarities : np.array (N,)
    labels       : np.array (N,) — 1=genuine, 0=impostor
    """
    preds = (similarities >= threshold).astype(int)

    genuine_mask  = labels == 1
    impostor_mask = labels == 0

    # FAR: impostors accepted as genuine
    far = np.mean(preds[impostor_mask] == 1) if impostor_mask.sum() > 0 else 0

    # FRR: genuine users rejected
    frr = np.mean(preds[genuine_mask] == 0) if genuine_mask.sum() > 0 else 0

    # Accuracy
    acc = np.mean(preds == labels)

    return {"FAR": far, "FRR": frr, "ACC": acc}


def find_eer_threshold(similarities, labels):
    """
    Find threshold where FAR ≈ FRR (Equal Error Rate).
    """
    thresholds = np.linspace(0, 1, 200)
    best_eer   = 1.0
    best_thresh = 0.5

    for thresh in thresholds:
        m = compute_metrics(similarities, labels, thresh)
        eer_approx = abs(m["FAR"] - m["FRR"])
        eer_val    = (m["FAR"] + m["FRR"]) / 2

        if eer_approx < abs(best_eer - 0.5) or eer_val < best_eer:
            best_eer    = eer_val
            best_thresh = thresh

    return best_eer, best_thresh


# ── Evaluation ─────────────────────────────────────────────────────
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_sims   = []
    all_labels = []

    with torch.no_grad():
        for x1, x2, labels in loader:
            x1     = x1.to(device)
            x2     = x2.to(device)
            sim, _, _ = model(x1, x2)
            all_sims.extend(sim.cpu().numpy())
            all_labels.extend(labels.squeeze().numpy())

    all_sims   = np.array(all_sims)
    all_labels = np.array(all_labels)

    metrics        = compute_metrics(all_sims, all_labels, threshold)
    eer, eer_thresh = find_eer_threshold(all_sims, all_labels)
    metrics["EER"] = eer
    metrics["EER_threshold"] = eer_thresh

    return metrics, all_sims, all_labels


# ── Training Loop ──────────────────────────────────────────────────
def train(model_name="transformer"):
    print(f"\n{'='*55}")
    print(f"  Training: {model_name.upper()} Siamese Network")
    print(f"{'='*55}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device : {device}")

    # Load and scale features
    print("📂 Loading data...")
    train_features = np.load("data/processed/train_features.npy")
    train_labels   = np.load("data/processed/train_labels.npy")
    test_features  = np.load("data/processed/test_features.npy")
    test_labels    = np.load("data/processed/test_labels.npy")

    # Scale features (fit on train only)
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    # Save scaler stats for inference
    np.save("data/processed/scaler_mean.npy", scaler.mean_)
    np.save("data/processed/scaler_std.npy",  scaler.scale_)

    # Build datasets
    print("🔧 Building pair datasets...")
    train_dataset = SessionDataset(
        train_features, train_labels,
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = CONFIG["pairs_per_user"],
        seed           = 42
    )
    test_dataset = SessionDataset(
        test_features, test_labels,
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 30,
        seed           = 99
    )

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                              shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=0)

    # Build model
    if model_name == "transformer":
        model = SiameseHARNet(
            input_dim = CONFIG["input_dim"],
            embed_dim = CONFIG["embed_dim"]
        )
    elif model_name == "lstm":
        model = SiameseLSTM(
            input_dim = CONFIG["input_dim"],
            embed_dim = CONFIG["embed_dim"]
        )

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Model parameters : {total_params:,}")

    # Loss + Optimizer + Scheduler
    criterion = CombinedLoss(
        temperature = CONFIG["temperature"],
        margin      = CONFIG["margin"],
        alpha       = CONFIG["alpha"]
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = CONFIG["learning_rate"],
        weight_decay = CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"], eta_min=1e-5
    )

    # Training state
    os.makedirs(CONFIG["save_dir"], exist_ok=True)
    best_eer      = 1.0
    patience_ctr  = 0
    history       = []
    best_ckpt     = f"{CONFIG['save_dir']}/best_{model_name}.pt"

    print(f"\n🚀 Starting training for {CONFIG['epochs']} epochs...\n")

    for epoch in range(1, CONFIG["epochs"] + 1):
        # ── Train ──
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for x1, x2, labels in train_loader:
            x1     = x1.to(device)
            x2     = x2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            sim, emb1, emb2 = model(x1, x2)
            loss = criterion(sim, emb1, emb2, labels)
            loss.backward()

            # Gradient clipping for stability
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)

        # ── Evaluate every 5 epochs ──
        if epoch % 5 == 0 or epoch == 1:
            metrics, _, _ = evaluate(model, test_loader, device,
                                     CONFIG["threshold"])
            elapsed = time.time() - start_time

            print(f"Epoch [{epoch:3d}/{CONFIG['epochs']}] "
                  f"Loss: {avg_loss:.4f} | "
                  f"EER: {metrics['EER']:.4f} | "
                  f"FAR: {metrics['FAR']:.4f} | "
                  f"FRR: {metrics['FRR']:.4f} | "
                  f"ACC: {metrics['ACC']:.4f} | "
                  f"⏱ {elapsed:.1f}s")

            history.append({
                "epoch": epoch,
                "loss" : avg_loss,
                **metrics
            })

            # Save best model
            if metrics["EER"] < best_eer:
                best_eer = metrics["EER"]
                torch.save({
                    "epoch"      : epoch,
                    "model_state": model.state_dict(),
                    "optimizer"  : optimizer.state_dict(),
                    "eer"        : best_eer,
                    "config"     : CONFIG
                }, best_ckpt)
                print(f"  💾 Saved best model — EER: {best_eer:.4f}")
                patience_ctr = 0
            else:
                patience_ctr += 1

            # Early stopping
            # Early stopping
            if patience_ctr >= CONFIG["patience"]:
                print(f"\n⏹️  Early stopping at epoch {epoch}")
                break

    # Save training log
    with open(CONFIG["log_path"], "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  ✅ Training Complete!")
    print(f"  🏆 Best EER        : {best_eer:.4f} ({best_eer*100:.2f}%)")
    print(f"  💾 Checkpoint      : {best_ckpt}")
    print(f"  📋 Log saved       : {CONFIG['log_path']}")
    print(f"{'='*55}\n")

    return history, best_eer


if __name__ == "__main__":
    # Train transformer (your model)
    print("=" * 55)
    print("  STEP 1: Training Transformer Siamese (Your Model)")
    print("=" * 55)
    history_transformer, eer_transformer = train("transformer")

    # Train LSTM baseline
    print("\n" + "=" * 55)
    print("  STEP 2: Training LSTM Siamese (Baseline)")
    print("=" * 55)
    history_lstm, eer_lstm = train("lstm")

    # Final comparison
    print("\n" + "=" * 55)
    print("  FINAL RESULTS COMPARISON")
    print("=" * 55)
    print(f"  Transformer EER : {eer_transformer:.4f} ({eer_transformer*100:.2f}%)")
    print(f"  LSTM EER        : {eer_lstm:.4f} ({eer_lstm*100:.2f}%)")
    improvement = (eer_lstm - eer_transformer) / eer_lstm * 100
    print(f"  Improvement     : {improvement:.1f}%")
    print("=" * 55)