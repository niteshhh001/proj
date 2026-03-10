import numpy as np
import os
from scipy import stats
from scipy.fft import rfft


def extract_features_6axis(window):
    """
    Extract features from a 6-axis window (acc + gyro).
    window: np.array of shape (128, 6)
    
    Returns: feature vector of shape (99,)
    - 15 features × 6 axes = 90 (time + freq domain)
    - 9 cross-axis features
    """
    features = []
    num_axes = window.shape[1]  # 6

    # ── Per-axis features ──────────────────────────────────────────
    for axis in range(num_axes):
        sig = window[:, axis]

        # Time-domain (10 features)
        features.append(np.mean(sig))
        features.append(np.std(sig))
        features.append(np.min(sig))
        features.append(np.max(sig))
        features.append(np.max(sig) - np.min(sig))
        features.append(np.sqrt(np.mean(sig ** 2)))
        features.append(stats.skew(sig))
        features.append(stats.kurtosis(sig))
        features.append(np.sum(np.diff(np.sign(sig)) != 0) / len(sig))
        features.append(np.mean(np.abs(sig - np.mean(sig))))

        # Frequency-domain (5 features)
        fft_vals = np.abs(rfft(sig))
        top3_idx = np.argsort(fft_vals)[-3:]
        features.append(fft_vals[top3_idx[0]])
        features.append(fft_vals[top3_idx[1]])
        features.append(fft_vals[top3_idx[2]])
        features.append(np.sum(fft_vals ** 2) / len(fft_vals))
        psd = fft_vals ** 2
        psd_norm = psd / (np.sum(psd) + 1e-8)
        features.append(-np.sum(psd_norm * np.log(psd_norm + 1e-8)))

    # ── Cross-axis features ────────────────────────────────────────
    # Acc correlations (XY, XZ, YZ)
    features.append(np.corrcoef(window[:, 0], window[:, 1])[0, 1])
    features.append(np.corrcoef(window[:, 0], window[:, 2])[0, 1])
    features.append(np.corrcoef(window[:, 1], window[:, 2])[0, 1])

    # Gyro correlations (XY, XZ, YZ)
    features.append(np.corrcoef(window[:, 3], window[:, 4])[0, 1])
    features.append(np.corrcoef(window[:, 3], window[:, 5])[0, 1])
    features.append(np.corrcoef(window[:, 4], window[:, 5])[0, 1])

    # Acc-Gyro correlation (X, Y, Z axes)
    features.append(np.corrcoef(window[:, 0], window[:, 3])[0, 1])
    features.append(np.corrcoef(window[:, 1], window[:, 4])[0, 1])
    features.append(np.corrcoef(window[:, 2], window[:, 5])[0, 1])

    return np.array(features)


def extract_features_all(windows, batch_size=5000):
    """
    Extract features from all windows in batches.
    windows: np.array of shape (N, 128, 6)
    """
    all_features = []
    total = len(windows)

    for start in range(0, total, batch_size):
        end   = min(start + batch_size, total)
        batch = windows[start:end]

        batch_features = [
            extract_features_6axis(w) for w in batch
        ]
        all_features.extend(batch_features)
        print(f"  Processed {end}/{total} windows...")

    return np.array(all_features)


if __name__ == "__main__":
    windows_path = "data/processed/mobiact_windows.npy"
    labels_path  = "data/processed/mobiact_labels.npy"

    if not os.path.exists(windows_path):
        print("❌ mobiact_windows.npy not found!")
    else:
        windows = np.load(windows_path)
        labels  = np.load(labels_path)

        # ── Train/test split by user (80/20) ──────────────────────
        users      = np.unique(labels)
        np.random.seed(42)
        np.random.shuffle(users)

        split       = int(0.8 * len(users))
        train_users = users[:split]   # 48 users
        test_users  = users[split:]   # 13 users

        train_mask  = np.isin(labels, train_users)
        test_mask   = np.isin(labels, test_users)

        train_windows = windows[train_mask]
        test_windows  = windows[test_mask]

        # ── Normalize ─────────────────────────────────────────────
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()

        # Reshape for scaler (N, 128*6) → fit → reshape back
        n_train = train_windows.shape[0]
        n_test  = test_windows.shape[0]

        train_flat = train_windows.reshape(n_train, -1)
        test_flat  = test_windows.reshape(n_test, -1)

        train_flat = scaler.fit_transform(train_flat)
        test_flat  = scaler.transform(test_flat)

        train_windows = train_flat.reshape(n_train, 128, 6)
        test_windows  = test_flat.reshape(n_test,  128, 6)

        print(f"📊 Train: {train_windows.shape} — {len(train_users)} users")
        print(f"📊 Test : {test_windows.shape}  — {len(test_users)} users")

        print("\n🔧 Extracting train features...")
        train_features = extract_features_all(train_windows)

        print("\n🔧 Extracting test features...")
        test_features  = extract_features_all(test_windows)

        print(f"\n✅ Train features : {train_features.shape}")
        print(f"✅ Test features  : {test_features.shape}")
        print(f"📐 Feature dim    : {train_features.shape[1]}")
        print(f"🔍 NaN in train   : {np.isnan(train_features).sum()}")

        # Clean NaN/Inf
        train_features = np.nan_to_num(
            train_features, nan=0.0, posinf=0.0, neginf=0.0
        )
        test_features = np.nan_to_num(
            test_features, nan=0.0, posinf=0.0, neginf=0.0
        )

        # Save
        np.save("data/processed/mobiact_train_features.npy", train_features)
        np.save("data/processed/mobiact_test_features.npy",  test_features)
        np.save("data/processed/mobiact_train_labels.npy",
                labels[train_mask])
        np.save("data/processed/mobiact_test_labels.npy",
                labels[test_mask])

        print("\n✅ Saved all MobiAct processed files!")
        print(f"   mobiact_train_features.npy")
        print(f"   mobiact_test_features.npy")
        print(f"   mobiact_train_labels.npy")
        print(f"   mobiact_test_labels.npy")