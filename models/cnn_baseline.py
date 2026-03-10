"""
cnn_baseline.py — CNN Siamese Network baseline
Simple 1D CNN encoder within Siamese framework
Works with both WISDM (51-dim) and MobiAct (99-dim) features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNEncoder(nn.Module):
    """
    1D CNN encoder for feature sequences.
    Input : (batch, seq_len, input_dim)
    Output: (batch, embed_dim) — L2 normalized
    """
    def __init__(self, input_dim=51, embed_dim=64):
        super(CNNEncoder, self).__init__()

        self.input_proj = nn.Linear(input_dim, 128)

        # 1D CNN layers (treat seq_len as time dimension)
        self.conv1 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=3, padding=1)

        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(256)

        self.dropout = nn.Dropout(0.3)

        # Projection head
        self.proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, embed_dim)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = F.relu(self.input_proj(x))  # (batch, seq_len, 128)
        x = x.transpose(1, 2)           # (batch, 128, seq_len)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout(x)

        # Global average pooling
        x = x.mean(dim=2)               # (batch, 256)

        x = self.proj(x)                # (batch, embed_dim)
        x = F.normalize(x, p=2, dim=1) # L2 normalize
        return x


class SiameseCNN(nn.Module):
    """
    Siamese CNN Network for user verification.
    Shared CNN encoder compares two sessions.
    """
    def __init__(self, input_dim=51, embed_dim=64):
        super(SiameseCNN, self).__init__()
        self.encoder = CNNEncoder(input_dim, embed_dim)

    def forward(self, x1, x2):
        emb1 = self.encoder(x1)
        emb2 = self.encoder(x2)
        sim  = F.cosine_similarity(emb1, emb2, dim=1)
        return sim, emb1, emb2

    def encode(self, x):
        return self.encoder(x)


if __name__ == "__main__":
    # Test with WISDM dims
    model_wisdm = SiameseCNN(input_dim=51, embed_dim=64)
    x1 = torch.randn(8, 10, 51)
    x2 = torch.randn(8, 10, 51)
    sim, e1, e2 = model_wisdm(x1, x2)
    params = sum(p.numel() for p in model_wisdm.parameters())
    print(f"✅ WISDM  — sim: {sim.shape} | emb: {e1.shape} | params: {params:,}")

    # Test with MobiAct dims
    model_mobi = SiameseCNN(input_dim=99, embed_dim=64)
    x1 = torch.randn(8, 10, 99)
    x2 = torch.randn(8, 10, 99)
    sim, e1, e2 = model_mobi(x1, x2)
    params = sum(p.numel() for p in model_mobi.parameters())
    print(f"✅ MobiAct — sim: {sim.shape} | emb: {e1.shape} | params: {params:,}")