import numpy as np
import pandas as pd
import os
from preprocessing.segment import sliding_window


def segment_mobiact(df, window_size=128, overlap=0.5):
    """
    Segment MobiAct data into windows.
    MobiAct has 6 axes (acc + gyro) vs WISDM's 3 (acc only).
    We use all 6 axes for richer features.
    """
    all_windows    = []
    all_labels     = []
    all_activities = []

    axes  = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
    users = sorted(df['user_id'].unique())

    for user in users:
        user_df = df[df['user_id'] == user]

        for activity in user_df['activity'].unique():
            act_df = user_df[user_df['activity'] == activity]
            signal = act_df[axes].values  # shape: (N, 6)

            if len(signal) < window_size:
                continue

            windows = sliding_window(signal, window_size, overlap)

            all_windows.append(windows)
            all_labels.extend([user] * len(windows))
            all_activities.extend([activity] * len(windows))

    all_windows    = np.vstack(all_windows)
    all_labels     = np.array(all_labels)
    all_activities = np.array(all_activities)

    print(f"✅ Total windows   : {len(all_windows):,}")
    print(f"📐 Window shape    : {all_windows[0].shape}")
    print(f"👤 Unique users    : {len(np.unique(all_labels))}")
    print(f"🏃 Activities      : {np.unique(all_activities)}")
    print(f"📊 Windows/user    : ~{len(all_windows)//len(np.unique(all_labels))}")

    return all_windows, all_labels, all_activities


if __name__ == "__main__":
    csv_path = "data/processed/mobiact_clean.csv"

    if not os.path.exists(csv_path):
        print("❌ mobiact_clean.csv not found!")
    else:
        print("📂 Loading MobiAct cleaned data...")
        df = pd.read_csv(csv_path)

        print("🔪 Segmenting into windows...")
        windows, labels, activities = segment_mobiact(df)

        os.makedirs("data/processed", exist_ok=True)
        np.save("data/processed/mobiact_windows.npy",    windows)
        np.save("data/processed/mobiact_labels.npy",     labels)
        np.save("data/processed/mobiact_activities.npy", activities)

        print("✅ Saved → data/processed/mobiact_windows.npy")
        print("✅ Saved → data/processed/mobiact_labels.npy")
        print("✅ Saved → data/processed/mobiact_activities.npy")