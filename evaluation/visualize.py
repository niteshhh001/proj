"""
visualize.py — Generate all paper figures:
  Figure 1: Raw signal comparison (already done in EDA)
  Figure 2: t-SNE user clusters (already done in EDA)
  Figure 3: ROC curves comparison
  Figure 4: Training loss + EER curves
  Figure 5: Similarity score distributions
  Figure 6: Per-user EER bar chart
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import json
import os

sns.set_theme(style="darkgrid")
os.makedirs("experiments/figures", exist_ok=True)


# ── Load models and data ───────────────────────────────────────────
def load_everything():
    from models.siamese_network import SiameseHARNet
    from models.baselines import SiameseLSTM
    from training.train_v2 import (ImprovedSessionDataset,
                                    evaluate_per_user, CONFIG)

    device = torch.device("cpu")

    # Load features
    train_features = np.load("data/processed/train_features.npy")
    train_labels   = np.load("data/processed/train_labels.npy")
    test_features  = np.load("data/processed/test_features.npy")
    test_labels    = np.load("data/processed/test_labels.npy")

    scaler         = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    # Build test dataset
    test_ds = ImprovedSessionDataset(
        test_features, test_labels,
        seq_len=CONFIG["seq_len"],
        pairs_per_user=50,
        augment=False, seed=99
    )
    test_sessions    = test_ds.sessions
    test_sess_labels = test_ds.session_labels

    # Load Transformer
    transformer = SiameseHARNet(input_dim=51, embed_dim=64)
    ckpt = torch.load(
        "experiments/checkpoints/best_transformer_v2.pt",
        map_location="cpu", weights_only=False
    )
    transformer.load_state_dict(ckpt["model_state"])
    transformer.eval()

    # Load LSTM
    lstm = SiameseLSTM(input_dim=51, embed_dim=64)
    ckpt_lstm = torch.load(
        "experiments/checkpoints/best_lstm_v2.pt",
        map_location="cpu", weights_only=False
    )
    lstm.load_state_dict(ckpt_lstm["model_state"])
    lstm.eval()

    return (transformer, lstm, train_features, train_labels,
            test_features, test_labels, test_sessions,
            test_sess_labels, device)


# ── Helper: get similarities from model ───────────────────────────
def get_similarities(model, sessions, session_labels, device):
    model.eval()
    users   = np.unique(session_labels)
    all_sim = []
    all_lbl = []

    with torch.no_grad():
        for user in users:
            u_idx = np.where(session_labels == user)[0]
            o_idx = np.where(session_labels != user)[0]
            if len(u_idx) < 2:
                continue
            for i in range(min(len(u_idx), 10)):
                for j in range(i+1, min(len(u_idx), 10)):
                    s1 = torch.FloatTensor(sessions[u_idx[i]]).unsqueeze(0)
                    s2 = torch.FloatTensor(sessions[u_idx[j]]).unsqueeze(0)
                    sim, _, _ = model(s1, s2)
                    all_sim.append(sim.item())
                    all_lbl.append(1)
            o_sample = np.random.choice(
                o_idx, size=min(20, len(o_idx)), replace=False
            )
            for o in o_sample:
                s1 = torch.FloatTensor(sessions[u_idx[0]]).unsqueeze(0)
                s2 = torch.FloatTensor(sessions[o]).unsqueeze(0)
                sim, _, _ = model(s1, s2)
                all_sim.append(sim.item())
                all_lbl.append(0)

    return np.array(all_sim), np.array(all_lbl)


# ── Figure 3: ROC Curves ───────────────────────────────────────────
def plot_roc_curves(transformer, lstm, train_features, train_labels,
                    test_features, test_labels, test_sessions,
                    test_sess_labels, device):
    print("📊 Generating ROC curves...")

    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    # Transformer ROC
    sim_t, lbl_t = get_similarities(
        transformer, test_sessions, test_sess_labels, device
    )
    fpr_t, tpr_t, _ = roc_curve(lbl_t, sim_t)
    auc_t = auc(fpr_t, tpr_t)

    # LSTM ROC
    sim_l, lbl_l = get_similarities(
        lstm, test_sessions, test_sess_labels, device
    )
    fpr_l, tpr_l, _ = roc_curve(lbl_l, sim_l)
    auc_l = auc(fpr_l, tpr_l)

    # SVM + RF — train on ALL features, evaluate binary genuine/impostor
    all_features = np.vstack([train_features, test_features])
    all_labels   = np.concatenate([train_labels, test_labels])

    svm = SVC(kernel='rbf', C=10, probability=True, random_state=42)
    svm.fit(all_features, all_labels)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(all_features, all_labels)

    svm_sims, svm_lbls = [], []
    rf_sims,  rf_lbls  = [], []

    users = np.unique(test_sess_labels)

    for user in users:
        u_mask = test_labels == user
        o_mask = test_labels != user

        if u_mask.sum() < 2 or o_mask.sum() < 2:
            continue

        svm_idx = list(svm.classes_).index(user)
        rf_idx  = list(rf.classes_).index(user)

        u_feats = test_features[u_mask][:8]
        o_feats = test_features[o_mask][:8]

        for feat in u_feats:
            svm_sims.append(svm.predict_proba([feat])[0][svm_idx])
            svm_lbls.append(1)
            rf_sims.append(rf.predict_proba([feat])[0][rf_idx])
            rf_lbls.append(1)

        for feat in o_feats:
            svm_sims.append(svm.predict_proba([feat])[0][svm_idx])
            svm_lbls.append(0)
            rf_sims.append(rf.predict_proba([feat])[0][rf_idx])
            rf_lbls.append(0)

    fpr_s, tpr_s, _ = roc_curve(np.array(svm_lbls), np.array(svm_sims))
    auc_s = auc(fpr_s, tpr_s)

    fpr_r, tpr_r, _ = roc_curve(np.array(rf_lbls), np.array(rf_sims))
    auc_r = auc(fpr_r, tpr_r)

    # Plot all
    ax.plot(fpr_t, tpr_t, 'b-',  linewidth=2.5,
            label=f'Transformer (Ours) — AUC={auc_t:.4f}')
    ax.plot(fpr_l, tpr_l, 'g--', linewidth=2,
            label=f'LSTM Siamese — AUC={auc_l:.4f}')
    ax.plot(fpr_s, tpr_s, 'r-.', linewidth=2,
            label=f'SVM — AUC={auc_s:.4f}')
    ax.plot(fpr_r, tpr_r, 'm:',  linewidth=2,
            label=f'Random Forest — AUC={auc_r:.4f}')
    ax.plot([0,1], [0,1], 'k--', linewidth=1, alpha=0.5, label='Random')

    ax.set_xlabel("False Positive Rate (FAR)", fontsize=13)
    ax.set_ylabel("True Positive Rate (1 - FRR)", fontsize=13)
    ax.set_title("ROC Curves — Avatar Impersonation Detection",
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig("experiments/figures/fig3_roc_curves.png", dpi=200)
    plt.show()
    print(f"  Transformer AUC : {auc_t:.4f}")
    print(f"  LSTM AUC        : {auc_l:.4f}")
    print(f"  SVM AUC         : {auc_s:.4f}")
    print(f"  RF AUC          : {auc_r:.4f}")
    print("✅ Saved → experiments/figures/fig3_roc_curves.png")

    return {
        "transformer": (fpr_t, tpr_t, auc_t),
        "lstm":        (fpr_l, tpr_l, auc_l),
        "svm":         (fpr_s, tpr_s, auc_s),
        "rf":          (fpr_r, tpr_r, auc_r),
    }
# ── Figure 4: Training Curves ──────────────────────────────────────
def plot_training_curves():
    print("📊 Generating training curves...")

    with open("experiments/training_log_v2.json", "r") as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    losses = [h["loss"]  for h in history]
    eers   = [h["eer"]   for h in history]
    aucs   = [h["auc"]   for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(epochs, losses, 'b-o', markersize=4, linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Training Loss", fontsize=12)
    ax1.set_title("Training Loss Curve", fontsize=13, fontweight='bold')
    ax1.axvline(x=20, color='red', linestyle='--', alpha=0.7,
                label='Best EER (Epoch 20)')
    ax1.legend()

    # EER + AUC curve
    ax2.plot(epochs, [e*100 for e in eers], 'r-o',
             markersize=4, linewidth=2, label='EER (%)')
    ax2_twin = ax2.twinx()
    ax2_twin.plot(epochs, aucs, 'g-s',
                  markersize=4, linewidth=2, label='AUC', alpha=0.8)
    ax2.axvline(x=20, color='blue', linestyle='--', alpha=0.7,
                label='Best checkpoint')
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("EER (%)", fontsize=12, color='red')
    ax2_twin.set_ylabel("AUC", fontsize=12, color='green')
    ax2.set_title("EER & AUC During Training", fontsize=13,
                  fontweight='bold')
    ax2.legend(loc='upper left')
    ax2_twin.legend(loc='upper right')

    plt.suptitle("Transformer Siamese Network — Training Progress",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("experiments/figures/fig4_training_curves.png", dpi=200)
    plt.show()
    print("✅ Saved → experiments/figures/fig4_training_curves.png")

# ── Figure 5: Similarity Distributions ────────────────────────────
def plot_similarity_distributions(transformer, lstm,
                                   test_sessions, test_sess_labels,
                                   device):
    print("📊 Generating similarity distributions...")

    sim_t, lbl_t = get_similarities(
        transformer, test_sessions, test_sess_labels, device
    )
    sim_l, lbl_l = get_similarities(
        lstm, test_sessions, test_sess_labels, device
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Transformer distributions
    ax1.hist(sim_t[lbl_t==1], bins=30, alpha=0.7,
             color='blue', label='Genuine pairs')
    ax1.hist(sim_t[lbl_t==0], bins=30, alpha=0.7,
             color='red',  label='Impostor pairs')
    ax1.set_xlabel("Cosine Similarity", fontsize=12)
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("Transformer — Similarity Distribution",
                  fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.axvline(x=0.0531, color='green', linestyle='--',
                linewidth=2, label=f'EER Threshold')

    # LSTM distributions
    ax2.hist(sim_l[lbl_l==1], bins=30, alpha=0.7,
             color='blue', label='Genuine pairs')
    ax2.hist(sim_l[lbl_l==0], bins=30, alpha=0.7,
             color='red',  label='Impostor pairs')
    ax2.set_xlabel("Cosine Similarity", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("LSTM Siamese — Similarity Distribution",
                  fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)

    plt.suptitle("Genuine vs Impostor Similarity Distributions",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("experiments/figures/fig5_similarity_distributions.png",
                dpi=200)
    plt.show()
    print("✅ Saved → experiments/figures/fig5_similarity_distributions.png")


# ── Figure 6: Per-user EER ─────────────────────────────────────────
def plot_per_user_eer(transformer, test_sessions,
                      test_sess_labels, device):
    print("📊 Generating per-user EER chart...")

    users    = np.unique(test_sess_labels)
    user_eer = []

    transformer.eval()
    with torch.no_grad():
        for user in users:
            u_idx = np.where(test_sess_labels == user)[0]
            o_idx = np.where(test_sess_labels != user)[0]
            if len(u_idx) < 2:
                continue

            sims, lbls = [], []
            for i in range(min(len(u_idx), 8)):
                for j in range(i+1, min(len(u_idx), 8)):
                    s1 = torch.FloatTensor(
                        test_sessions[u_idx[i]]).unsqueeze(0)
                    s2 = torch.FloatTensor(
                        test_sessions[u_idx[j]]).unsqueeze(0)
                    sim, _, _ = transformer(s1, s2)
                    sims.append(sim.item())
                    lbls.append(1)
            o_sample = np.random.choice(
                o_idx, size=min(15, len(o_idx)), replace=False
            )
            for o in o_sample:
                s1 = torch.FloatTensor(
                    test_sessions[u_idx[0]]).unsqueeze(0)
                s2 = torch.FloatTensor(test_sessions[o]).unsqueeze(0)
                sim, _, _ = transformer(s1, s2)
                sims.append(sim.item())
                lbls.append(0)

            sims = np.array(sims)
            lbls = np.array(lbls)
            if len(np.unique(lbls)) < 2:
                continue
            try:
                fpr, tpr, _ = roc_curve(lbls, sims)
                fnr  = 1 - tpr
                idx  = np.argmin(np.abs(fpr - fnr))
                eer  = (fpr[idx] + fnr[idx]) / 2
                user_eer.append((user, eer * 100))
            except Exception:
                continue

    users_plot = [f"U{u}" for u, _ in user_eer]
    eers_plot  = [e for _, e in user_eer]
    colors     = ['green' if e < 10 else 'orange'
                  if e < 20 else 'red' for e in eers_plot]

    plt.figure(figsize=(12, 5))
    bars = plt.bar(users_plot, eers_plot, color=colors, alpha=0.8,
                   edgecolor='black')
    plt.axhline(y=np.mean(eers_plot), color='blue', linestyle='--',
                linewidth=2, label=f'Mean EER: {np.mean(eers_plot):.2f}%')
    plt.axhline(y=5.31, color='red', linestyle='-.',
                linewidth=2, label='Overall EER: 5.31%')
    plt.xlabel("User ID", fontsize=12)
    plt.ylabel("EER (%)", fontsize=12)
    plt.title("Per-User EER — Transformer Siamese Network",
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.xticks(rotation=45)

    # Add value labels on bars
    for bar, val in zip(bars, eers_plot):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig("experiments/figures/fig6_per_user_eer.png", dpi=200)
    plt.show()
    print("✅ Saved → experiments/figures/fig6_per_user_eer.png")


# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🔧 Loading models and data...")
    (transformer, lstm, train_features, train_labels,
     test_features, test_labels, test_sessions,
     test_sess_labels, device) = load_everything()

    print("\n📈 Generating all paper figures...\n")

    plot_training_curves()
    plot_roc_curves(transformer, lstm,
                    train_features, train_labels,
                    test_features, test_labels,
                    test_sessions, test_sess_labels, device)
    plot_similarity_distributions(transformer, lstm,
                                   test_sessions, test_sess_labels,
                                   device)
    plot_per_user_eer(transformer, test_sessions,
                      test_sess_labels, device)

    print("\n" + "="*55)
    print("  ✅ ALL FIGURES GENERATED!")
    print("="*55)
    print("  experiments/figures/fig3_roc_curves.png")
    print("  experiments/figures/fig4_training_curves.png")
    print("  experiments/figures/fig5_similarity_distributions.png")
    print("  experiments/figures/fig6_per_user_eer.png")
    print("="*55)