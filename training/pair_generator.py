import numpy as np
import torch
from torch.utils.data import Dataset


class SessionDataset(Dataset):
    """
    Builds (session_A, session_B, label) pairs for Siamese training.

    Each session = sequence of seq_len consecutive feature windows.
    label = 1 → same user (genuine pair)
    label = 0 → different users (impersonation pair)

    Strategy:
        Positive pairs : two different sessions from same user
        Negative pairs : sessions from two different users
        Ratio          : 1:1 (balanced)
    """

    def __init__(self, features, labels, seq_len=10,
                 pairs_per_user=50, seed=42):
        """
        Args:
            features      : np.array (N, 51) — all feature windows
            labels        : np.array (N,)    — user IDs
            seq_len       : windows per session (default 10 = ~64 seconds)
            pairs_per_user: positive pairs to generate per user
            seed          : random seed for reproducibility
        """
        self.seq_len = seq_len
        self.rng     = np.random.default_rng(seed)

        # Build sessions first
        self.sessions, self.session_labels = self._build_sessions(
            features, labels, seq_len
        )

        # Then build pairs from sessions
        self.pairs = self._build_pairs(pairs_per_user)

        print(f"✅ Sessions built      : {len(self.sessions)}")
        print(f"✅ Total pairs         : {len(self.pairs)}")
        pos = sum(1 for _, _, l in self.pairs if l == 1)
        neg = sum(1 for _, _, l in self.pairs if l == 0)
        print(f"   Positive (genuine)  : {pos}")
        print(f"   Negative (impostor) : {neg}")

    def _build_sessions(self, features, labels, seq_len):
        """
        Group consecutive windows into sessions per user.
        Each session = seq_len consecutive windows from one user.
        """
        sessions       = []
        session_labels = []
        users          = np.unique(labels)

        for user in users:
            user_mask     = labels == user
            user_features = features[user_mask]  # (M, 51)

            # Slide over user's windows with no overlap between sessions
            for start in range(0, len(user_features) - seq_len + 1, seq_len):
                session = user_features[start : start + seq_len]  # (seq_len, 51)
                sessions.append(session)
                session_labels.append(user)

        return np.array(sessions), np.array(session_labels)

    def _build_pairs(self, pairs_per_user):
        """
        Build balanced positive and negative pairs.
        """
        pairs = []
        users = np.unique(self.session_labels)

        for user in users:
            user_idx  = np.where(self.session_labels == user)[0]
            other_idx = np.where(self.session_labels != user)[0]

            if len(user_idx) < 2:
                continue

            # Positive pairs (same user)
            n_pos = min(pairs_per_user, len(user_idx) * (len(user_idx) - 1) // 2)
            for _ in range(n_pos):
                i, j = self.rng.choice(user_idx, size=2, replace=False)
                pairs.append((i, j, 1))

            # Negative pairs (different users) — same count for balance
            for _ in range(n_pos):
                i = self.rng.choice(user_idx)
                j = self.rng.choice(other_idx)
                pairs.append((i, j, 0))

        self.rng.shuffle(pairs)
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, label = self.pairs[idx]
        session_a = torch.FloatTensor(self.sessions[i])  # (seq_len, 51)
        session_b = torch.FloatTensor(self.sessions[j])  # (seq_len, 51)
        label     = torch.FloatTensor([label])            # (1,)
        return session_a, session_b, label


if __name__ == "__main__":
    # Load data and test
    import numpy as np

    train_features = np.load("data/processed/train_features.npy")
    train_labels   = np.load("data/processed/train_labels.npy")
    test_features  = np.load("data/processed/test_features.npy")
    test_labels    = np.load("data/processed/test_labels.npy")

    print("Building TRAIN dataset...")
    train_dataset = SessionDataset(train_features, train_labels,
                                   seq_len=10, pairs_per_user=50)

    print("\nBuilding TEST dataset...")
    test_dataset  = SessionDataset(test_features, test_labels,
                                   seq_len=10, pairs_per_user=30)

    # Check one sample
    a, b, label = train_dataset[0]
    print(f"\n📐 Session A shape : {a.shape}")   # (10, 51)
    print(f"📐 Session B shape : {b.shape}")   # (10, 51)
    print(f"🏷️  Label           : {label.item()}")

    # Test DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(train_dataset, batch_size=32,
                        shuffle=True, num_workers=0)
    batch_a, batch_b, batch_labels = next(iter(loader))
    print(f"\n✅ Batch A shape   : {batch_a.shape}")    # (32, 10, 51)
    print(f"✅ Batch B shape   : {batch_b.shape}")    # (32, 10, 51)
    print(f"✅ Batch labels    : {batch_labels.shape}")# (32, 1)