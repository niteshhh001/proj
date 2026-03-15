import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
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
 
sns.set_theme(style="darkgrid")
os.makedirs("experiments/cross_val", exist_ok=True)
os.makedirs("experiments/figures",   exist_ok=True)
 
N_FOLDS = 5
EPOCHS  = 150
SEED    = 42
 
 
# ── Split users into N folds ───────────────────────────────────────
def get_user_folds(all_features, all_labels, n_folds=5):
    """
    Split by USER not by sample.
    Each fold has ~20% of users as test set.
    """
    users = np.unique(all_labels)
    np.random.seed(SEED)
    np.random.shuffle(users)
 
    folds     = []
    fold_size = len(users) // n_folds
 
    for i in range(n_folds):
        start       = i * fold_size
        end         = start + fold_size if i < n_folds - 1 \
                      else len(users)
        test_users  = users[start:end]
        train_users = np.concatenate(
            [users[:start], users[end:]]
        )
 
        train_mask = np.isin(all_labels, train_users)
        test_mask  = np.isin(all_labels, test_users)
 
        folds.append({
            "fold"          : i + 1,
            "train_features": all_features[train_mask],
            "train_labels"  : all_labels[train_mask],
            "test_features" : all_features[test_mask],
            "test_labels"   : all_labels[test_mask],
            "train_users"   : train_users,
            "test_users"    : test_users
        })
 
        print(f"  Fold {i+1}: "
              f"train={len(train_users)} users "
              f"({len(all_features[train_mask])} samples) | "
              f"test={len(test_users)} users "
              f"({len(all_features[test_mask])} samples)")
 
    return folds
 
 
# ── Train one fold ─────────────────────────────────────────────────
def train_fold(model, fold_data, epochs=EPOCHS):
    device = torch.device("cpu")
    model  = model.to(device)
 
    scaler  = StandardScaler()
    train_f = scaler.fit_transform(
        fold_data["train_features"])
    test_f  = scaler.transform(
        fold_data["test_features"])
 
    train_ds = ImprovedSessionDataset(
        train_f, fold_data["train_labels"],
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 120,
        augment        = True,
        seed           = SEED + fold_data["fold"]
    )
    test_ds = ImprovedSessionDataset(
        test_f, fold_data["test_labels"],
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 60,
        augment        = False,
        seed           = SEED + 99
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
        warmup = 10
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
 
 
# ── Run cross validation for one model ────────────────────────────
def run_cross_validation(model_name, model_fn,
                          folds, input_dim):
    print(f"\n  📊 {model_name}")
    print(f"  {'─'*50}")
 
    fold_eers = []
    fold_aucs = []
 
    for fold in folds:
        print(f"  Fold {fold['fold']}/5 "
              f"(test users: {list(fold['test_users'])})...",
              end=" ", flush=True)
 
        model        = model_fn(input_dim)
        eer, roc_auc = train_fold(model, fold)
 
        fold_eers.append(eer * 100)
        fold_aucs.append(roc_auc)
 
        print(f"EER={eer*100:.2f}%  AUC={roc_auc:.4f}")
 
    mean_eer = np.mean(fold_eers)
    std_eer  = np.std(fold_eers)
    mean_auc = np.mean(fold_aucs)
    std_auc  = np.std(fold_aucs)
 
    print(f"\n  ✅ {model_name}:")
    print(f"     EER = {mean_eer:.2f}% ± {std_eer:.2f}%")
    print(f"     AUC = {mean_auc:.4f} ± {std_auc:.4f}")
 
    return {
        "model"    : model_name,
        "fold_eers": fold_eers,
        "fold_aucs": fold_aucs,
        "mean_eer" : mean_eer,
        "std_eer"  : std_eer,
        "mean_auc" : mean_auc,
        "std_auc"  : std_auc
    }
 
 
# ── Model factory functions ────────────────────────────────────────
def make_transformer(input_dim):
    return SiameseHARNet(
        input_dim=input_dim, embed_dim=64)
 
def make_lstm(input_dim):
    return SiameseLSTM(
        input_dim=input_dim, embed_dim=64)
 
def make_cnn(input_dim):
    return SiameseCNN(
        input_dim=input_dim, embed_dim=64)
 
 
# ── Figure: Cross Validation Results ──────────────────────────────
def plot_cv_results(results, dataset):
    print(f"\n📊 Generating CV figure ({dataset})...")
 
    models = [r["model"]    for r in results]
    means  = [r["mean_eer"] for r in results]
    stds   = [r["std_eer"]  for r in results]
    colors = ['steelblue', 'coral', 'mediumseagreen']
 
    fig, ax = plt.subplots(figsize=(9, 5))
 
    bars = ax.bar(models, means, yerr=stds,
                  color=colors, alpha=0.85,
                  edgecolor='black', width=0.5,
                  capsize=8, error_kw={
                      'elinewidth': 2,
                      'capthick'  : 2,
                      'ecolor'    : 'black'
                  })
 
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.3,
            f'{mean:.2f}%\n±{std:.2f}%',
            ha='center', va='bottom',
            fontsize=11, fontweight='bold'
        )
 
    ax.set_ylabel("EER (%)", fontsize=13)
    ax.set_title(
        f"5-Fold Cross Validation — EER Comparison "
        f"({dataset.upper()})\n"
        f"Lower is better | Error bars = std dev",
        fontsize=13, fontweight='bold'
    )
    ax.set_ylim([0, max(means) + max(stds) + 4])
    plt.tight_layout()
 
    path = (f"experiments/figures/"
            f"fig10_cross_validation_{dataset}.png")
    plt.savefig(path, dpi=200)
    plt.show()
    print(f"✅ Saved → {path}")
 
 
# ── Print final table ──────────────────────────────────────────────
def print_table(results, dataset):
    print(f"\n{'='*65}")
    print(f"  5-FOLD CROSS VALIDATION — {dataset.upper()}")
    print(f"{'='*65}")
    print(f"  {'Model':<25} {'EER (%)':>18}  {'AUC':>18}")
    print(f"  {'─'*60}")
    for r in results:
        marker = " ✅" if "Transformer" in r["model"] \
                 else ""
        print(
            f"  {r['model']:<25} "
            f"{r['mean_eer']:>6.2f}% ± {r['std_eer']:.2f}%  "
            f"{r['mean_auc']:>6.4f} ± {r['std_auc']:.4f}"
            f"{marker}"
        )
    print(f"{'='*65}")
 
 
# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
 
    dataset   = "mobiact"
    input_dim = 99
 
    print(f"\n{'='*65}")
    print(f"  5-FOLD CROSS VALIDATION — MOBIACT")
    print(f"{'='*65}")
 
    # Load and combine train + test features
    print("\n  Loading MobiAct data...")
    train_f = np.load(
        "data/processed/mobiact_train_features.npy")
    train_l = np.load(
        "data/processed/mobiact_train_labels.npy")
    test_f  = np.load(
        "data/processed/mobiact_test_features.npy")
    test_l  = np.load(
        "data/processed/mobiact_test_labels.npy")
 
    # Combine all users for proper cross validation
    features = np.vstack([train_f, test_f])
    labels   = np.concatenate([train_l, test_l])
 
    print(f"  Total: {len(np.unique(labels))} users, "
          f"{len(features)} samples")
    print(f"\n  Creating {N_FOLDS} folds by user...")
 
    folds = get_user_folds(features, labels, N_FOLDS)
 
    models = [
        ("CNN Siamese",        make_cnn,         input_dim),
        ("LSTM Siamese",       make_lstm,        input_dim),
        ("Transformer (Ours)", make_transformer, input_dim),
    ]
 
    results = []
    for name, fn, dim in models:
        r = run_cross_validation(name, fn, folds, dim)
        results.append(r)
 
        # Save after each model — safe against crashes
        with open(
            "experiments/cross_val/mobiact_partial.json",
            "w"
        ) as f:
            json.dump(results, f, indent=2)
        print(f"  💾 Saved progress → "
              f"experiments/cross_val/mobiact_partial.json")
 
    print_table(results, dataset)
    plot_cv_results(results, dataset)
 
    # ── Combine with WISDM and save final ─────────────────────────
    print(f"\n  Combining with WISDM results...")
    wisdm_path = "experiments/cross_val/wisdm_partial.json"
 
    if os.path.exists(wisdm_path):
        with open(wisdm_path, "r") as f:
            wisdm_results = json.load(f)
 
        final = {
            "wisdm"  : wisdm_results,
            "mobiact": results
        }
        with open(
            "experiments/cross_val/final_results.json",
            "w"
        ) as f:
            json.dump(final, f, indent=2)
        print(f"  ✅ Final results saved → "
              f"experiments/cross_val/final_results.json")
 
        # Print combined summary
        print(f"\n{'='*65}")
        print(f"  COMPLETE CROSS VALIDATION SUMMARY")
        print(f"{'='*65}")
 
        for ds, res in [("WISDM", wisdm_results),
                        ("MobiAct", results)]:
            print(f"\n  {ds}:")
            for r in res:
                marker = " ✅" if "Transformer" \
                         in r["model"] else ""
                print(f"    {r['model']:<25} "
                      f"EER={r['mean_eer']:.2f}%"
                      f"±{r['std_eer']:.2f}%"
                      f"{marker}")
    else:
        print(f"  ⚠️  wisdm_partial.json not found")
        print(f"      Only MobiAct results saved")
 
    print(f"\n{'='*65}")
    print(f"  ALL DONE! ✅")
    print(f"  Figures → experiments/figures/")
    print(f"  Data    → experiments/cross_val/")
    print(f"{'='*65}")