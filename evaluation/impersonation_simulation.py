

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import json

sns.set_theme(style="darkgrid")
os.makedirs("experiments/figures", exist_ok=True)
os.makedirs("experiments/simulation", exist_ok=True)


# ── Load model and data ────────────────────────────────────────────
def load_model_and_data(dataset="wisdm"):
    from models.siamese_network import SiameseHARNet
    from training.train_v2 import ImprovedSessionDataset, CONFIG

    device = torch.device("cpu")

    if dataset == "wisdm":
        train_features = np.load("data/processed/train_features.npy")
        train_labels   = np.load("data/processed/train_labels.npy")
        test_features  = np.load("data/processed/test_features.npy")
        test_labels    = np.load("data/processed/test_labels.npy")
        input_dim      = 51
        ckpt_path      = "experiments/checkpoints/best_transformer_v2.pt"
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
        ckpt_path      = \
            "experiments/checkpoints/best_transformer_mobiact.pt"

    scaler         = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    # Build test sessions
    test_ds = ImprovedSessionDataset(
        test_features, test_labels,
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 50,
        augment        = False,
        seed           = 99
    )

    # Load transformer
    model = SiameseHARNet(input_dim=input_dim, embed_dim=64)
    ckpt  = torch.load(ckpt_path, map_location="cpu",
                       weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    threshold = float(ckpt.get("threshold", 0.5))

    print(f"✅ Loaded Transformer — "
          f"EER threshold: {threshold:.4f}")

    return (model, test_features, test_labels,
            test_ds.sessions, test_ds.session_labels,
            threshold, device)


# ── Build user profile ─────────────────────────────────────────────
def build_user_profile(model, sessions, session_labels,
                        user, n_profile=5, device="cpu"):
    """
    Build legitimate user profile from first N sessions.
    Profile = mean embedding of N genuine sessions.
    """
    u_idx = np.where(session_labels == user)[0]

    if len(u_idx) < n_profile + 2:
        return None, None

    profile_idx  = u_idx[:n_profile]
    remaining_idx = u_idx[n_profile:]

    profile_embeddings = []
    with torch.no_grad():
        for idx in profile_idx:
            sess = torch.FloatTensor(
                sessions[idx]).unsqueeze(0)
            emb  = model.encode(sess)
            profile_embeddings.append(emb)

    # Mean profile embedding
    profile = torch.stack(profile_embeddings).mean(dim=0)
    profile = F.normalize(profile, p=2, dim=1)

    return profile, remaining_idx


# ── Simulate attack ────────────────────────────────────────────────
def simulate_attack(model, sessions, session_labels,
                    legitimate_user, attacker_user,
                    profile, threshold,
                    n_normal=5, device="cpu"):
    """
    Simulate avatar hijacking:
    - First n_normal sessions: legitimate user
    - Remaining sessions: attacker (impostor)

    Returns timeline of similarity scores and
    detection point.
    """
    leg_idx = np.where(session_labels == legitimate_user)[0]
    att_idx = np.where(session_labels == attacker_user)[0]

    if len(leg_idx) < n_normal + 2 or len(att_idx) < 3:
        return None

    # Normal sessions (before attack)
    normal_sessions  = leg_idx[5:5+n_normal]
    # Attack sessions (impostor takes over)
    attack_sessions  = att_idx[:8]

    timeline      = []
    detected_at   = None
    session_count = 0

    with torch.no_grad():
        # Phase 1: Normal usage
        for idx in normal_sessions:
            sess = torch.FloatTensor(
                sessions[idx]).unsqueeze(0)
            emb  = model.encode(sess)
            emb  = F.normalize(emb, p=2, dim=1)
            sim  = F.cosine_similarity(
                profile, emb, dim=1).item()
            timeline.append({
                "session"  : session_count,
                "similarity": sim,
                "phase"    : "normal",
                "detected" : False
            })
            session_count += 1

        # Phase 2: Attack (impostor takes over)
        attack_start = session_count
        for i, idx in enumerate(attack_sessions):
            sess = torch.FloatTensor(
                sessions[idx]).unsqueeze(0)
            emb  = model.encode(sess)
            emb  = F.normalize(emb, p=2, dim=1)
            sim  = F.cosine_similarity(
                profile, emb, dim=1).item()

            is_detected = sim < threshold

            if is_detected and detected_at is None:
                detected_at = session_count

            timeline.append({
                "session"   : session_count,
                "similarity": sim,
                "phase"     : "attack",
                "detected"  : is_detected
            })
            session_count += 1

    detection_latency = None
    if detected_at is not None:
        detection_latency = detected_at - attack_start

    return {
        "timeline"          : timeline,
        "attack_start"      : attack_start,
        "detected_at"       : detected_at,
        "detection_latency" : detection_latency,
        "legitimate_user"   : legitimate_user,
        "attacker_user"     : attacker_user,
        "detected"          : detected_at is not None
    }


# ── Run full simulation ────────────────────────────────────────────
def run_full_simulation(model, sessions, session_labels,
                         threshold, dataset="wisdm"):
    """
    Run impersonation simulation for all test user pairs.
    """
    users   = np.unique(session_labels)
    results = []

    print(f"\n🎯 Running impersonation simulation "
          f"on {dataset.upper()}...")
    print(f"   Users     : {len(users)}")
    print(f"   Threshold : {threshold:.4f}\n")

    total_attacks  = 0
    total_detected = 0
    latencies      = []

    for leg_user in users:
        # Build profile for legitimate user
        profile, _ = build_user_profile(
            model, sessions, session_labels,
            leg_user, n_profile=5
        )
        if profile is None:
            continue

        # Simulate attack from each other user
        for att_user in users:
            if att_user == leg_user:
                continue

            result = simulate_attack(
                model, sessions, session_labels,
                leg_user, att_user,
                profile, threshold,
                n_normal=5
            )

            if result is None:
                continue

            total_attacks += 1
            if result["detected"]:
                total_detected += 1
                if result["detection_latency"] is not None:
                    latencies.append(
                        result["detection_latency"])

            results.append(result)

    # ── Summary stats ──────────────────────────────────────────────
    detection_rate = total_detected / total_attacks * 100
    avg_latency    = np.mean(latencies) if latencies else 0
    min_latency    = np.min(latencies) if latencies else 0
    max_latency    = np.max(latencies) if latencies else 0

    # Convert sessions to seconds
    # Each session = seq_len=10 windows × 6.4s × 0.5 overlap
    session_duration_sec = 10 * 6.4 * 0.5
    avg_latency_sec      = avg_latency * session_duration_sec
    min_latency_sec      = min_latency * session_duration_sec

    print(f"{'='*55}")
    print(f"  IMPERSONATION SIMULATION RESULTS — {dataset.upper()}")
    print(f"{'='*55}")
    print(f"  Total attack scenarios : {total_attacks}")
    print(f"  Attacks detected       : {total_detected}")
    print(f"  Detection rate         : {detection_rate:.1f}%")
    print(f"  Avg detection latency  : "
          f"{avg_latency:.1f} sessions "
          f"({avg_latency_sec:.1f} seconds)")
    print(f"  Min detection latency  : "
          f"{min_latency:.0f} sessions "
          f"({min_latency_sec:.1f} seconds)")
    print(f"  Max detection latency  : {max_latency:.0f} sessions")
    print(f"{'='*55}")

    return results, {
        "dataset"          : dataset,
        "total_attacks"    : total_attacks,
        "total_detected"   : total_detected,
        "detection_rate"   : detection_rate,
        "avg_latency"      : avg_latency,
        "avg_latency_sec"  : avg_latency_sec,
        "min_latency_sec"  : min_latency_sec,
        "latencies"        : latencies
    }


# ── Figure 7: Attack Timeline ──────────────────────────────────────
def plot_attack_timeline(results, dataset="wisdm"):
    """
    Plot similarity score timeline for example attacks.
    Shows normal → attack → detection moment.
    """
    print("📊 Generating attack timeline figure...")

    # Pick 3 good examples (detected attacks)
    detected = [r for r in results if r["detected"]]
    if len(detected) < 3:
        detected = results[:3]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"Avatar Impersonation Detection — Attack Timeline "
        f"({dataset.upper()})",
        fontsize=14, fontweight='bold'
    )

    for i, (ax, result) in enumerate(
            zip(axes, detected[:3])):
        timeline   = result["timeline"]
        sessions   = [t["session"]    for t in timeline]
        sims       = [t["similarity"] for t in timeline]
        phases     = [t["phase"]      for t in timeline]
        attack_start = result["attack_start"]
        detected_at  = result["detected_at"]

        # Color by phase
        colors = ['steelblue' if p == 'normal'
                  else 'tomato' for p in phases]

        ax.bar(sessions, sims, color=colors,
               alpha=0.8, edgecolor='black', linewidth=0.5)

        # Threshold line
        ax.axhline(y=0.5, color='green',
                   linestyle='--', linewidth=2,
                   label='Detection Threshold')

        # Attack start marker
        ax.axvline(x=attack_start - 0.5,
                   color='red', linestyle='-.',
                   linewidth=2.5, label='Attack Starts')

        # Detection marker
        if detected_at is not None:
            ax.axvline(x=detected_at,
                       color='darkgreen', linestyle=':',
                       linewidth=2.5, label='Attack Detected')

        ax.set_xlabel("Session Number", fontsize=11)
        ax.set_ylabel("Cosine Similarity", fontsize=11)
        ax.set_title(
            f"User {result['legitimate_user']} "
            f"← Impersonated by User "
            f"{result['attacker_user']}",
            fontsize=10
        )
        ax.set_ylim([-0.2, 1.1])
        ax.legend(fontsize=8, loc='lower left')

        # Annotate phases
        ax.text(attack_start / 2, 1.05,
                'Normal', ha='center',
                fontsize=9, color='steelblue',
                fontweight='bold')
        ax.text(attack_start + 1.5, 1.05,
                'Attack', ha='center',
                fontsize=9, color='tomato',
                fontweight='bold')

    plt.tight_layout()
    path = (f"experiments/figures/"
            f"fig7_attack_timeline_{dataset}.png")
    plt.savefig(path, dpi=200)
    plt.show()
    print(f"✅ Saved → {path}")


# ── Figure 8: Detection Rate vs Latency ───────────────────────────
def plot_detection_summary(stats_wisdm, stats_mobi):
    """
    Summary figure comparing detection performance
    on both datasets.
    """
    print("📊 Generating detection summary figure...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Detection rate comparison
    datasets = ['WISDM', 'MobiAct']
    rates    = [stats_wisdm["detection_rate"],
                stats_mobi["detection_rate"]]
    colors   = ['steelblue', 'coral']

    bars = ax1.bar(datasets, rates, color=colors,
                   alpha=0.85, edgecolor='black',
                   width=0.5)
    ax1.set_ylabel("Detection Rate (%)", fontsize=12)
    ax1.set_title("Impersonation Detection Rate",
                  fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 110])
    for bar, rate in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1.5,
                 f'{rate:.1f}%', ha='center',
                 va='bottom', fontsize=13,
                 fontweight='bold')

    # Detection latency comparison
    lat = [stats_wisdm["avg_latency_sec"],
           stats_mobi["avg_latency_sec"]]
    bars2 = ax2.bar(datasets, lat, color=colors,
                    alpha=0.85, edgecolor='black',
                    width=0.5)
    ax2.set_ylabel("Avg Detection Latency (seconds)",
                   fontsize=12)
    ax2.set_title("Average Detection Latency",
                  fontsize=13, fontweight='bold')
    for bar, l in zip(bars2, lat):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f'{l:.1f}s', ha='center',
                 va='bottom', fontsize=13,
                 fontweight='bold')

    plt.suptitle(
        "Avatar Impersonation Simulation Results",
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    path = "experiments/figures/fig8_detection_summary.png"
    plt.savefig(path, dpi=200)
    plt.show()
    print(f"✅ Saved → {path}")


# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🔧 Loading WISDM model and data...")
    (model_w, tf_w, tl_w, sess_w,
     sess_lbl_w, thresh_w, dev_w) = load_model_and_data("wisdm")

    results_w, stats_w = run_full_simulation(
        model_w, sess_w, sess_lbl_w,
        thresh_w, dataset="wisdm"
    )
    plot_attack_timeline(results_w, "wisdm")

    print("\n🔧 Loading MobiAct model and data...")
    (model_m, tf_m, tl_m, sess_m,
     sess_lbl_m, thresh_m, dev_m) = load_model_and_data("mobiact")

    results_m, stats_m = run_full_simulation(
        model_m, sess_m, sess_lbl_m,
        thresh_m, dataset="mobiact"
    )
    plot_attack_timeline(results_m, "mobiact")

    # Combined summary figure
    plot_detection_summary(stats_w, stats_m)

    # Save stats
    with open("experiments/simulation/stats.json", "w") as f:
        stats_w_save = {
            k: v for k, v in stats_w.items()
            if k != "latencies"
        }
        stats_m_save = {
            k: v for k, v in stats_m.items()
            if k != "latencies"
        }
        json.dump({"wisdm": stats_w_save,
                   "mobiact": stats_m_save},
                  f, indent=2)

    print(f"\n{'='*55}")
    print(f"  FINAL SIMULATION SUMMARY")
    print(f"{'='*55}")
    print(f"  WISDM   Detection Rate : "
          f"{stats_w['detection_rate']:.1f}%")
    print(f"  WISDM   Avg Latency    : "
          f"{stats_w['avg_latency_sec']:.1f} seconds")
    print(f"  MobiAct Detection Rate : "
          f"{stats_m['detection_rate']:.1f}%")
    print(f"  MobiAct Avg Latency    : "
          f"{stats_m['avg_latency_sec']:.1f} seconds")
    print(f"{'='*55}")
    print(f"\n✅ Figures saved:")
    print(f"   fig7_attack_timeline_wisdm.png")
    print(f"   fig7_attack_timeline_mobiact.png")
    print(f"   fig8_detection_summary.png")