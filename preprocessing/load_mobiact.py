import pandas as pd
import numpy as np
import os
import glob


SELECTED_ACTIVITIES = ['STD', 'WAL', 'JOG', 'STU', 'STN', 'SCH']

ACTIVITY_MAP = {
    'STD': 'Standing',
    'WAL': 'Walking',
    'JOG': 'Jogging',
    'STU': 'Upstairs',
    'STN': 'Downstairs',
    'SCH': 'Sitting'
}


def load_mobiact(data_dir):
    all_dfs = []
    skipped = 0
    total_files = 0

    activity_folders = glob.glob(os.path.join(data_dir, "*"))

    for act_folder in sorted(activity_folders):
        activity_code = os.path.basename(act_folder)

        if activity_code not in SELECTED_ACTIVITIES:
            continue

        csv_files = glob.glob(os.path.join(act_folder, "*.csv"))
        total_files += len(csv_files)

        for csv_file in sorted(csv_files):
            basename = os.path.basename(csv_file)
            parts    = basename.replace("_annotated.csv", "").split("_")

            if len(parts) < 3:
                skipped += 1
                continue

            try:
                subject_id = int(parts[1])
            except ValueError:
                skipped += 1
                continue

            try:
                # ── FAST: read only needed columns ────────────────
                df_file = pd.read_csv(csv_file, usecols=[
                    'acc_x', 'acc_y', 'acc_z',
                    'gyro_x', 'gyro_y', 'gyro_z',
                    'label'
                ])
            except Exception:
                skipped += 1
                continue

            # Filter to target activity only
            df_file = df_file[df_file['label'] == activity_code].copy()

            if len(df_file) < 10:
                skipped += 1
                continue

            # Add metadata columns vectorized (fast)
            df_file['user_id']  = subject_id
            df_file['activity'] = ACTIVITY_MAP[activity_code]
            df_file.drop(columns=['label'], inplace=True)

            all_dfs.append(df_file)

        print(f"  ✅ {activity_code} done — {len(csv_files)} files")

    if not all_dfs:
        print("❌ No data loaded!")
        return pd.DataFrame()

    # Concatenate all at once (much faster than row by row)
    print("\n🔧 Concatenating all files...")
    df = pd.concat(all_dfs, ignore_index=True)

    # Reorder columns
    df = df[['user_id', 'activity',
             'acc_x', 'acc_y', 'acc_z',
             'gyro_x', 'gyro_y', 'gyro_z']]

    print(f"\n✅ Loaded {len(df):,} samples")
    print(f"👤 Users      : {df['user_id'].nunique()} subjects")
    print(f"🏃 Activities : {df['activity'].unique()}")
    print(f"📊 Shape      : {df.shape}")
    print(f"⚠️  Skipped    : {skipped}/{total_files} files")

    return df


if __name__ == "__main__":
    DATA_DIR = r"D:\Projects\8th Sem Project\Project\MobiAct_Dataset_v2.0\MobiAct_Dataset_v2.0\Annotated Data"

    if not os.path.exists(DATA_DIR):
        print(f"❌ Path not found: {DATA_DIR}")
    else:
        print("📂 Loading MobiAct dataset...")
        df = load_mobiact(DATA_DIR)

        if len(df) > 0:
            os.makedirs("data/processed", exist_ok=True)
            out_path = "data/processed/mobiact_clean.csv"
            df.to_csv(out_path, index=False)
            print(f"\n✅ Saved → {out_path}")

            print(f"\n📊 Samples per activity:")
            print(df.groupby('activity').size())

            print(f"\n📊 Samples per user (first 10):")
            print(df.groupby('user_id').size().head(10))