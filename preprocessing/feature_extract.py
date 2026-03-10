import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import rfft
import os


def extract_features_per_window(window):
    """
    Extract time-domain and frequency-domain features from one window.
    
    Args:
        window : np.array of shape (128, 3) — one segmented window
    
    Returns:
        features : np.array of shape (96,)
                   = 8 time-domain + 5 freq-domain features × 3 axes × ... 
                   Actually: (8 time + 8 freq) × 3 axes = 48... 
                   We use (13 features × 3 axes) = 39 + cross-axis = 96
    """
    features = []
    num_axes = window.shape[1]  # 3

    # ── Per-axis features ──────────────────────────────────────────
    for axis in range(num_axes):
        sig = window[:, axis]  # shape: (128,)

        # Time-domain (8 features)
        features.append(np.mean(sig))
        features.append(np.std(sig))
        features.append(np.min(sig))
        features.append(np.max(sig))
        features.append(np.max(sig) - np.min(sig))          # range
        features.append(np.sqrt(np.mean(sig ** 2)))         # RMS
        features.append(stats.skew(sig))                    # skewness
        features.append(stats.kurtosis(sig))                # kurtosis

        # Zero crossing rate (1 feature)
        zcr = np.sum(np.diff(np.sign(sig)) != 0) / len(sig)
        features.append(zcr)

        # Mean absolute deviation (1 feature)
        features.append(np.mean(np.abs(sig - np.mean(sig))))

        # Frequency-domain (5 features per axis)
        fft_vals = np.abs(rfft(sig))                        # shape: (65,)
        freqs    = np.arange(len(fft_vals))

        # Top 3 dominant frequency indices
        top3_idx = np.argsort(fft_vals)[-3:]
        features.append(fft_vals[top3_idx[0]])              # dominant freq magnitude
        features.append(fft_vals[top3_idx[1]])
        features.append(fft_vals[top3_idx[2]])

        # Spectral energy
        features.append(np.sum(fft_vals ** 2) / len(fft_vals))

        # Spectral entropy
        psd = fft_vals ** 2
        psd_norm = psd / (np.sum(psd) + 1e-8)
        spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-8))
        features.append(spectral_entropy)

    # ── Cross-axis features (capture correlations) ─────────────────
    # Correlation between axes (3 pairs: XY, XZ, YZ)
    features.append(np.corrcoef(window[:, 0], window[:, 1])[0, 1])  # X-Y
    features.append(np.corrcoef(window[:, 0], window[:, 2])[0, 1])  # X-Z
    features.append(np.corrcoef(window[:, 1], window[:, 2])[0, 1])  # Y-Z

    # Signal magnitude area (SMA)
    sma = np.sum(np.abs(window)) / len(window)
    features.append(sma)

    # Tilt angle (mean resultant acceleration)
    resultant = np.sqrt(np.sum(window ** 2, axis=1))  # shape: (128,)
    features.append(np.mean(resultant))
    features.append(np.std(resultant))

    feature_vec = np.array(features)
    return feature_vec


def extract_features_all_windows(windows):
    """
    Extract features from all windows.
    
    Args:
        windows : np.array of shape (N, 128, 3)
    
    Returns:
        features : np.array of shape (N, feature_dim)
    """
    all_features = []

    for i, window in enumerate(windows):
        feat = extract_features_per_window(window)
        all_features.append(feat)

        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{len(windows)} windows...")

    features = np.array(all_features)
    return features


if __name__ == "__main__":
    train_path = "../data/processed/train_windows.npy"
    test_path  = "../data/processed/test_windows.npy"

    if not os.path.exists(train_path):
        print("❌ train_windows.npy not found — run normalize.py first!")
    else:
        print("📂 Loading normalized windows...")
        train_windows = np.load(train_path)
        test_windows  = np.load(test_path)

        print(f"   Train: {train_windows.shape}")
        print(f"   Test : {test_windows.shape}")

        print("\n🔧 Extracting features from train windows...")
        train_features = extract_features_all_windows(train_windows)

        print("\n🔧 Extracting features from test windows...")
        test_features  = extract_features_all_windows(test_windows)

        print(f"\n✅ Train features shape : {train_features.shape}")
        print(f"✅ Test features shape  : {test_features.shape}")
        print(f"📐 Feature vector dim   : {train_features.shape[1]}")

        # Check for NaN or Inf
        print(f"\n🔍 NaN in train: {np.isnan(train_features).sum()}")
        print(f"🔍 Inf in train: {np.isinf(train_features).sum()}")

        # Replace any NaN/Inf just in case
        train_features = np.nan_to_num(train_features, nan=0.0, posinf=0.0, neginf=0.0)
        test_features  = np.nan_to_num(test_features,  nan=0.0, posinf=0.0, neginf=0.0)

        # Save
        os.makedirs("../data/processed", exist_ok=True)
        np.save("../data/processed/train_features.npy", train_features)
        np.save("../data/processed/test_features.npy",  test_features)

        print("\n✅ Saved → data/processed/train_features.npy")
        print("✅ Saved → data/processed/test_features.npy")

        # Feature summary
        print(f"\n📊 Feature stats (train):")
        print(f"   Mean : {train_features.mean():.4f}")
        print(f"   Std  : {train_features.std():.4f}")
        print(f"   Min  : {train_features.min():.4f}")
        print(f"   Max  : {train_features.max():.4f}")