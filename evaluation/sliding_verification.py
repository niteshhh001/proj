"""
sliding_verification.py — Continuous sliding window verification
Reduces detection latency by verifying after every new window
instead of waiting for complete session boundaries.

Compares 3 approaches:
  1. Batch (current)      — verify per complete session
  2. Sliding Window       — verify after every new window
  3. Sliding + Majority   — flag if K/N windows below threshold
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

sns.set_theme(style="darkgrid")
os.makedirs("experiments/figures", exist_ok=True)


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
        window_sec     = 6.4  # seconds per window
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
        window_sec     = 6.4

    scaler         = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features  = scaler.transform(test_features)

    test_ds_class  = ImprovedSessionDataset
    test_ds = test_ds_class(
        test_features, test_labels,
        seq_len        = CONFIG["seq_len"],
        pairs_per_user = 50,
        augment        = False,
        seed           = 99
    )

    model = SiameseHARNet(input_dim=input_dim, embed_dim=64)
    ckpt  = torch.load(ckpt_path, map_location="cpu",
                       weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    threshold = float(ckpt.get("threshold", 0.5))

    return (model, test_features, test_labels,
            test_ds.sessions, test_ds.session_labels,
            threshold, window_sec)


# ── Build user profile embedding ──────────────────────────────────
def build_profile(model, sessions, session_labels,
                  user, n_profile=5):
    u_idx = np.where(session_labels == user)[0]
    if len(u_idx) < n_profile + 2:
        return None, None

    embeddings = []
    with torch.no_grad():
        for idx in u_idx[:n_profile]:
            sess = torch.FloatTensor(
                sessions[idx]).unsqueeze(0)
            emb  = model.encode(sess)
            embeddings.append(emb)

    profile = torch.stack(embeddings).mean(dim=0)
    profile = F.normalize(profile, p=2, dim=1)
    return profile, u_idx[n_profile:]


# ── Method 1: Batch verification (existing) ───────────────────────
def batch_verification(model, sessions, session_labels,
                        threshold, window_sec):
    """Original approach — verify per complete session."""
    users      = np.unique(session_labels)
    latencies  = []
    detections = 0
    total      = 0

    for leg_user in users:
        profile, remaining = build_profile(
            model, sessions, session_labels, leg_user
        )
        if profile is None:
            continue

        for att_user in users:
            if att_user == leg_user:
                continue

            att_idx = np.where(
                session_labels == att_user)[0]
            if len(att_idx) < 3:
                continue

            total += 1
            with torch.no_grad():
                for i, idx in enumerate(att_idx[:8]):
                    sess = torch.FloatTensor(
                        sessions[idx]).unsqueeze(0)
                    emb  = model.encode(sess)
                    emb  = F.normalize(emb, p=2, dim=1)
                    sim  = F.cosine_similarity(
                        profile, emb, dim=1).item()

                    if sim < threshold:
                        latencies.append(
                            (i + 1) * window_sec)
                        detections += 1
                        break

    det_rate   = detections / total * 100
    avg_lat    = np.mean(latencies) if latencies else 0
    return det_rate, avg_lat, latencies


# ── Method 2: Sliding Window verification ─────────────────────────
def sliding_window_verification(model, sessions,
                                  session_labels,
                                  threshold, window_sec,
                                  buffer_size=3):
    """
    Verify after every new window using rolling buffer.
    Buffer holds last buffer_size individual windows.
    Verification triggered as soon as buffer fills.
    """
    from training.train_v2 import CONFIG
    seq_len    = CONFIG["seq_len"]
    users      = np.unique(session_labels)
    latencies  = []
    detections = 0
    total      = 0

    for leg_user in users:
        profile, _ = build_profile(
            model, sessions, session_labels, leg_user
        )
        if profile is None:
            continue

        for att_user in users:
            if att_user == leg_user:
                continue

            att_idx = np.where(
                session_labels == att_user)[0]
            if len(att_idx) < 3:
                continue

            total   += 1
            detected = False

            # Build rolling buffer of individual windows
            # Each session = seq_len windows stacked
            # We slide one window at a time
            all_windows = []
            for idx in att_idx[:5]:
                # Each session contains seq_len windows
                sess_windows = sessions[idx]  # (seq_len, feat)
                for w in range(seq_len):
                    all_windows.append(sess_windows[w])

            # Slide through windows one at a time
            for i in range(buffer_size,
                           len(all_windows) + 1):
                # Build mini-session from buffer
                buffer = all_windows[
                    max(0, i-buffer_size):i
                ]
                if len(buffer) < buffer_size:
                    continue

                mini_sess = np.array(buffer)  # (buffer, feat)
                # Pad to seq_len if needed
                if len(mini_sess) < seq_len:
                    pad = np.zeros(
                        (seq_len - len(mini_sess),
                         mini_sess.shape[1])
                    )
                    mini_sess = np.vstack([pad, mini_sess])

                with torch.no_grad():
                    sess_t = torch.FloatTensor(
                        mini_sess).unsqueeze(0)
                    emb    = model.encode(sess_t)
                    emb    = F.normalize(emb, p=2, dim=1)
                    sim    = F.cosine_similarity(
                        profile, emb, dim=1).item()

                    if sim < threshold:
                        # Latency = windows processed × window_sec
                        latency = i * (window_sec / seq_len)
                        latencies.append(latency)
                        detections += 1
                        detected    = True
                        break

    det_rate = detections / total * 100
    avg_lat  = np.mean(latencies) if latencies else 0
    return det_rate, avg_lat, latencies


# ── Method 3: Sliding + Majority Voting ───────────────────────────
def sliding_majority_voting(model, sessions,
                              session_labels,
                              threshold, window_sec,
                              buffer_size=3,
                              k_votes=2):
    """
    Flag attack if k_votes out of buffer_size
    consecutive windows are below threshold.
    Reduces false alarms while keeping latency low.
    """
    from training.train_v2 import CONFIG
    seq_len    = CONFIG["seq_len"]
    users      = np.unique(session_labels)
    latencies  = []
    detections = 0
    total      = 0

    for leg_user in users:
        profile, _ = build_profile(
            model, sessions, session_labels, leg_user
        )
        if profile is None:
            continue

        for att_user in users:
            if att_user == leg_user:
                continue

            att_idx = np.where(
                session_labels == att_user)[0]
            if len(att_idx) < 3:
                continue

            total   += 1
            detected = False

            all_windows = []
            for idx in att_idx[:5]:
                sess_windows = sessions[idx]
                for w in range(seq_len):
                    all_windows.append(sess_windows[w])

            vote_buffer = []  # rolling vote history

            for i in range(1, len(all_windows) + 1):
                window = all_windows[i-1]
                # Build context window
                start    = max(0, i - seq_len)
                context  = all_windows[start:i]
                if len(context) < seq_len:
                    pad     = np.zeros(
                        (seq_len - len(context),
                         context[0].shape[0])
                    )
                    context = np.vstack(
                        [pad, np.array(context)])
                else:
                    context = np.array(context[-seq_len:])

                with torch.no_grad():
                    sess_t = torch.FloatTensor(
                        context).unsqueeze(0)
                    emb    = model.encode(sess_t)
                    emb    = F.normalize(emb, p=2, dim=1)
                    sim    = F.cosine_similarity(
                        profile, emb, dim=1).item()

                    vote = 1 if sim < threshold else 0
                    vote_buffer.append(vote)

                    # Keep only last buffer_size votes
                    if len(vote_buffer) > buffer_size:
                        vote_buffer.pop(0)

                    # Trigger if k_votes out of buffer
                    if (len(vote_buffer) == buffer_size and
                            sum(vote_buffer) >= k_votes):
                        latency = i * (window_sec / seq_len)
                        latencies.append(latency)
                        detections += 1
                        detected    = True
                        break

    det_rate = detections / total * 100
    avg_lat  = np.mean(latencies) if latencies else 0
    return det_rate, avg_lat, latencies


# ── Figure: Latency Comparison ────────────────────────────────────
def plot_latency_comparison(results, dataset):
    print(f"📊 Generating latency comparison figure ({dataset})...")

    methods   = [r["method"]   for r in results]
    det_rates = [r["det_rate"] for r in results]
    latencies = [r["avg_lat"]  for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['steelblue', 'coral', 'mediumseagreen']

    # Detection rate
    bars1 = ax1.bar(methods, det_rates,
                    color=colors, alpha=0.85,
                    edgecolor='black', width=0.5)
    ax1.set_ylabel("Detection Rate (%)", fontsize=12)
    ax1.set_title("Detection Rate Comparison",
                  fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 110])
    for bar, val in zip(bars1, det_rates):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f'{val:.1f}%', ha='center',
                 fontsize=12, fontweight='bold')

    # Latency
    bars2 = ax2.bar(methods, latencies,
                    color=colors, alpha=0.85,
                    edgecolor='black', width=0.5)
    ax2.set_ylabel("Avg Detection Latency (s)",
                   fontsize=12)
    ax2.set_title("Detection Latency Comparison",
                  fontsize=13, fontweight='bold')
    for bar, val in zip(bars2, latencies):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.1,
                 f'{val:.1f}s', ha='center',
                 fontsize=12, fontweight='bold')

    plt.suptitle(
        f"Verification Strategy Comparison — "
        f"{dataset.upper()}",
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    path = (f"experiments/figures/"
            f"fig9_latency_comparison_{dataset}.png")
    plt.savefig(path, dpi=200)
    plt.show()
    print(f"✅ Saved → {path}")


# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":

    all_stats = {}

    for dataset in ["wisdm", "mobiact"]:
        print(f"\n{'='*55}")
        print(f"  SLIDING VERIFICATION — {dataset.upper()}")
        print(f"{'='*55}")

        (model, tf, tl, sessions, sess_labels,
         threshold, window_sec) = load_model_and_data(dataset)

        # Method 1 — Batch
        print("\n⏳ Method 1: Batch verification...")
        dr1, al1, _ = batch_verification(
            model, sessions, sess_labels,
            threshold, window_sec
        )
        print(f"   Detection: {dr1:.1f}% | "
              f"Latency: {al1:.1f}s")

        # Method 2 — Sliding Window
        print("\n⏳ Method 2: Sliding window (buffer=3)...")
        dr2, al2, _ = sliding_window_verification(
            model, sessions, sess_labels,
            threshold, window_sec, buffer_size=3
        )
        print(f"   Detection: {dr2:.1f}% | "
              f"Latency: {al2:.1f}s")

        # Method 3 — Sliding + Majority
        print("\n⏳ Method 3: Sliding + majority (2/3)...")
        dr3, al3, _ = sliding_majority_voting(
            model, sessions, sess_labels,
            threshold, window_sec,
            buffer_size=3, k_votes=2
        )
        print(f"   Detection: {dr3:.1f}% | "
              f"Latency: {al3:.1f}s")

        results = [
            {"method": "Batch",           "det_rate": dr1, "avg_lat": al1},
            {"method": "Sliding\nWindow", "det_rate": dr2, "avg_lat": al2},
            {"method": "Sliding+\nVoting","det_rate": dr3, "avg_lat": al3},
        ]

        plot_latency_comparison(results, dataset)

        all_stats[dataset] = results

        print(f"\n{'='*55}")
        print(f"  RESULTS TABLE — {dataset.upper()}")
        print(f"{'='*55}")
        print(f"  {'Method':<20} {'Detection':>10} "
              f"{'Latency':>10}")
        print(f"  {'─'*42}")
        for r in results:
            m = r['method'].replace('\n', ' ')
            print(f"  {m:<20} {r['det_rate']:>9.1f}% "
                  f"{r['avg_lat']:>9.1f}s")
        print(f"{'='*55}")

    # Save stats
    with open("experiments/simulation/latency_stats.json",
              "w") as f:
        json.dump(all_stats, f, indent=2)
    print("\n✅ Saved → experiments/simulation/latency_stats.json")