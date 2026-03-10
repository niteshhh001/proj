import numpy as np
import os


def compute_normalization_stats(windows_train):
    """
    Compute mean and std on training windows ONLY.
    windows_train: np.array of shape (N, 128, 3)
    """
    mean = windows_train.mean(axis=(0, 1))  # shape: (3,)
    std  = windows_train.std(axis=(0, 1))   # shape: (3,)
    std[std == 0] = 1e-8                    # avoid division by zero
    return mean, std


def normalize(windows, mean, std):
    """
    Apply z-score normalization.
    windows: np.array of shape (N, 128, 3)
    """
    return (windows - mean) / std


if __name__ == "__main__":
    windows_path = "../data/processed/windows.npy"
    labels_path  = "../data/processed/labels.npy"

    if not os.path.exists(windows_path):
        print("❌ windows.npy not found — run segment.py first!")
    else:
        windows = np.load(windows_path)
        labels  = np.load(labels_path)

        # Split by user ID (not by sample) to avoid data leakage
        users       = np.unique(labels)
        np.random.seed(42)
        np.random.shuffle(users)

        split        = int(0.8 * len(users))
        train_users  = users[:split]   # 28 users
        test_users   = users[split:]   # 8 users

        train_mask   = np.isin(labels, train_users)
        test_mask    = np.isin(labels, test_users)

        train_windows = windows[train_mask]
        test_windows  = windows[test_mask]

        # Fit normalization stats on train only
        mean, std = compute_normalization_stats(train_windows)

        train_norm = normalize(train_windows, mean, std)
        test_norm  = normalize(test_windows,  mean, std)

        # Save everything
        os.makedirs("../data/processed", exist_ok=True)
        np.save("../data/processed/train_windows.npy", train_norm)
        np.save("../data/processed/test_windows.npy",  test_norm)
        np.save("../data/processed/train_labels.npy",  labels[train_mask])
        np.save("../data/processed/test_labels.npy",   labels[test_mask])
        np.save("../data/processed/norm_mean.npy",     mean)
        np.save("../data/processed/norm_std.npy",      std)

        print(f"✅ Train windows : {train_norm.shape}  — users: {len(train_users)}")
        print(f"✅ Test windows  : {test_norm.shape}   — users: {len(test_users)}")
        print(f"📊 Norm mean     : {mean.round(4)}")
        print(f"📊 Norm std      : {std.round(4)}")
        print(f"✅ All files saved to data/processed/")