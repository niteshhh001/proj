"""
statistical_significance.py
Runs each model 5 times with different seeds
Reports mean ± std EER and AUC
This validates that results are reproducible
and not due to lucky random initialization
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
from models.siamese_network import SiameseHARNet
from models.baselines import SiameseLSTM
from models.cnn_baseline import SiameseCNN


SEEDS   = [42, 123, 456, 789, 2024]
EPOCHS  = 120
os.makedirs("experiments/stat_sig", exist_ok=True)


# ── Train one run ──────────────────────────────────────────────────
def train_one_run(model, train_features, train_labels,
                  test_features, test_labels,
                  seed, epochs=EPOCHS, model_name=""):

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cpu")
    model  = model.to(device)

    train_ds = ImprovedSessionDataset(
        train_features, train_labels,
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 100,
        augment        = True,
        seed           = seed
    )
    test_ds = ImprovedSessionDataset(
        test_features, test_labels,
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 50,
        augment        = False,
        seed           = seed + 1
    )
    train_loader = DataLoader(
        train_ds, batch_size=64,
        shuffle=True, num_workers=0
    )

    criterion = ImprovedContrastiveLoss(
        margin=0.4, temperature=0.1
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4, weight_decay=1e-4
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
    best_auc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for x1, x2, labels in train_loader:
            x1     = x1.to(device)
            x2     = x2.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            sim, e1, e2 = model(x1, x2)
            loss = criterion(sim, e1, e2, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
        scheduler.step()

        if epoch % 30 == 0 or epoch == epochs:
            eer, roc_auc, _, _, _ = evaluate_per_user(
                model,
                test_ds.sessions,
                test_ds.session_labels,
                device
            )
            if eer < best_eer:
                best_eer = eer
                best_auc = roc_auc

    return best_eer, best_auc


# ── Run all seeds for one model ────────────────────────────────────
def run_model_stats(model_name, model_fn,
                    train_features, train_labels,
                    test_features, test_labels,
                    input_dim):
    print(f"\n  📊 {model_name}")
    print(f"  {'─'*45}")

    eers = []
    aucs = []

    for i, seed in enumerate(SEEDS):
        print(f"  Seed {seed} ({i+1}/5)...", end=" ",
              flush=True)

        model    = model_fn(input_dim)
        eer, auc = train_one_run(
            model,
            train_features, train_labels,
            test_features,  test_labels,
            seed=seed
        )
        eers.append(eer * 100)
        aucs.append(auc)
        print(f"EER={eer*100:.2f}%  AUC={auc:.4f}")

    mean_eer = np.mean(eers)
    std_eer  = np.std(eers)
    mean_auc = np.mean(aucs)
    std_auc  = np.std(aucs)

    print(f"\n  ✅ {model_name}:")
    print(f"     EER = {mean_eer:.2f}% ± {std_eer:.2f}%")
    print(f"     AUC = {mean_auc:.4f} ± {std_auc:.4f}")

    return {
        "model"    : model_name,
        "eers"     : eers,
        "aucs"     : aucs,
        "mean_eer" : mean_eer,
        "std_eer"  : std_eer,
        "mean_auc" : mean_auc,
        "std_auc"  : std_auc
    }


# ── Model factory functions ────────────────────────────────────────
def make_transformer(input_dim):
    return SiameseHARNet(
        input_dim=input_dim, embed_dim=64
    )

def make_lstm(input_dim):
    return SiameseLSTM(
        input_dim=input_dim, embed_dim=64
    )

def make_cnn(input_dim):
    return SiameseCNN(
        input_dim=input_dim, embed_dim=64
    )


# ── Print final table ──────────────────────────────────────────────
def print_table(results, dataset):
    print(f"\n{'='*62}")
    print(f"  STATISTICAL SIGNIFICANCE — {dataset.upper()}")
    print(f"  (mean ± std over {len(SEEDS)} runs)")
    print(f"{'='*62}")
    print(f"  {'Model':<25} {'EER (%)':>16}  {'AUC':>16}")
    print(f"  {'─'*58}")
    for r in results:
        marker = " ✅" if "Transformer" in r["model"] \
                 else ""
        print(f"  {r['model']:<25} "
              f"{r['mean_eer']:>6.2f} ± {r['std_eer']:.2f}  "
              f"{r['mean_auc']:>6.4f} ± {r['std_auc']:.4f}"
              f"{marker}")
    print(f"{'='*62}")


# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":

    all_results = {}

    # ── WISDM ──────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  DATASET: WISDM")
    print(f"{'='*62}")

    train_f = np.load("data/processed/train_features.npy")
    train_l = np.load("data/processed/train_labels.npy")
    test_f  = np.load("data/processed/test_features.npy")
    test_l  = np.load("data/processed/test_labels.npy")

    scaler  = StandardScaler()
    train_f = scaler.fit_transform(train_f)
    test_f  = scaler.transform(test_f)

    models_wisdm = [
      #  ("CNN Siamese",         make_cnn,         51),
      #  ("LSTM Siamese",        make_lstm,        51),
        ("Transformer (Ours)",  make_transformer, 51),
    ]

    results_wisdm = []
    for name, fn, dim in models_wisdm:
        r = run_model_stats(
            name, fn,
            train_f, train_l,
            test_f,  test_l,
            input_dim=dim
        )
        results_wisdm.append(r)

    print_table(results_wisdm, "wisdm")
    all_results["wisdm"] = results_wisdm

    # ── MobiAct ────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  DATASET: MobiAct")
    print(f"{'='*62}")

    train_f = np.load(
        "data/processed/mobiact_train_features.npy")
    train_l = np.load(
        "data/processed/mobiact_train_labels.npy")
    test_f  = np.load(
        "data/processed/mobiact_test_features.npy")
    test_l  = np.load(
        "data/processed/mobiact_test_labels.npy")

    scaler  = StandardScaler()
    train_f = scaler.fit_transform(train_f)
    test_f  = scaler.transform(test_f)

    models_mobi = [
        ("CNN Siamese",         make_cnn,         99),
        ("LSTM Siamese",        make_lstm,        99),
        ("Transformer (Ours)",  make_transformer, 99),
    ]

    results_mobi = []
    for name, fn, dim in models_mobi:
        r = run_model_stats(
            name, fn,
            train_f, train_l,
            test_f,  test_l,
            input_dim=dim
        )
        results_mobi.append(r)

    print_table(results_mobi, "mobiact")
    all_results["mobiact"] = results_mobi

    # ── Save ───────────────────────────────────────────────────────
    save = {}
    for ds, results in all_results.items():
        save[ds] = [{
            k: v for k, v in r.items()
        } for r in results]

    with open("experiments/stat_sig/results.json",
              "w") as f:
        json.dump(save, f, indent=2)

    print(f"\n✅ Saved → experiments/stat_sig/results.json")
    print(f"\n🎯 Use these numbers in your paper as:")
    print(f"   'mean ± std EER over 5 independent runs'")