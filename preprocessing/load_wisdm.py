import pandas as pd
import numpy as np
import os

def load_wisdm(filepath):
    """
    Load and clean raw WISDM dataset.
    Raw format: user_id, activity, timestamp, x, y, z;
    """
    rows = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip().replace(';', '')
            if not line:
                continue
            parts = line.split(',')
            if len(parts) != 6:
                continue
            try:
                user_id   = int(parts[0])
                activity  = parts[1].strip()
                timestamp = int(parts[2])
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5])
                rows.append([user_id, activity, timestamp, x, y, z])
            except ValueError:
                continue

    df = pd.DataFrame(rows, columns=['user_id', 'activity',
                                      'timestamp', 'x', 'y', 'z'])

    print(f"✅ Loaded {len(df)} samples")
    print(f"👤 Users     : {df['user_id'].nunique()} subjects")
    print(f"🏃 Activities: {df['activity'].unique()}")
    print(f"📊 Shape     : {df.shape}")

    return df


if __name__ == "__main__":
    filepath = "../data/raw/WISDM_ar_v1.1_raw.txt"

    if not os.path.exists(filepath):
        print("❌ Dataset file not found!")
        print("👉 Please download WISDM from:")
        print("   https://www.cis.fordham.edu/wisdm/dataset.php")
        print(f"   and place it at: {filepath}")
    else:
        df = load_wisdm(filepath)
        os.makedirs("../data/processed", exist_ok=True)
        df.to_csv("../data/processed/wisdm_clean.csv", index=False)
        print("✅ Saved → data/processed/wisdm_clean.csv")

