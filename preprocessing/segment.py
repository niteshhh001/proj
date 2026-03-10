import numpy as np
import pandas as pd
import os


def sliding_window(signal, window_size=128, overlap=0.5):
    """
    Apply sliding window segmentation to a signal array.
    Args:
        signal      : np.array of shape (N, 3)
        window_size : samples per window (128 @ 20Hz ≈ 6.4 seconds)
        overlap     : fraction of overlap between windows
    Returns:
        windows     : np.array of shape (num_windows, window_size, 3)
    """
    step = int(window_size * (1 - overlap))
    windows = []

    for start in range(0, len(signal) - window_size + 1, step):
        windows.append(signal[start : start + window_size])

    return np.array(windows)


def segment_by_user(df, window_size=128, overlap=0.5):
    """
    Segment entire dataframe per user per activity.
    Returns:
        all_windows    : np.array (total_windows, window_size, 3)
        all_labels     : np.array of user_ids
        all_activities : np.array of activity labels
    """
    all_windows    = []
    all_labels     = []
    all_activities = []

    axes  = ['x', 'y', 'z']
    users = sorted(df['user_id'].unique())

    for user in users:
        user_df = df[df['user_id'] == user]

        for activity in user_df['activity'].unique():
            act_df = user_df[user_df['activity'] == activity]
            signal = act_df[axes].values  # shape: (N, 3)

            if len(signal) < window_size:
                continue  # skip if not enough data

            windows = sliding_window(signal, window_size, overlap)

            all_windows.append(windows)
            all_labels.extend([user] * len(windows))
            all_activities.extend([activity] * len(windows))

    all_windows    = np.vstack(all_windows)
    all_labels     = np.array(all_labels)
    all_activities = np.array(all_activities)

    print(f"✅ Total windows   : {len(all_windows)}")
    print(f"📐 Window shape    : {all_windows[0].shape}")
    print(f"👤 Unique users    : {len(np.unique(all_labels))}")
    print(f"🏃 Activities      : {np.unique(all_activities)}")
    print(f"📊 Windows/user    : ~{len(all_windows)//len(np.unique(all_labels))}")

    return all_windows, all_labels, all_activities


if __name__ == "__main__":
    csv_path = "../data/processed/wisdm_clean.csv"

    if not os.path.exists(csv_path):
        print("❌ wisdm_clean.csv not found — run load_wisdm.py first!")
    else:
        print("📂 Loading cleaned data...")
        df = pd.read_csv(csv_path)

        print("🔪 Segmenting into windows...")
        windows, labels, activities = segment_by_user(df)

        os.makedirs("../data/processed", exist_ok=True)
        np.save("../data/processed/windows.npy",    windows)
        np.save("../data/processed/labels.npy",     labels)
        np.save("../data/processed/activities.npy", activities)

        print("✅ Saved → data/processed/windows.npy")
        print("✅ Saved → data/processed/labels.npy")
        print("✅ Saved → data/processed/activities.npy")