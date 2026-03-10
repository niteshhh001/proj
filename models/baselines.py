import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import torch
import torch.nn as nn


# ── Baseline 1: SVM ───────────────────────────────────────────────
class SVMBaseline:
    """
    SVM trained on handcrafted features for user identification.
    Used as Baseline 1 in the paper.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = SVC(kernel='rbf', C=10, gamma='scale',
                          probability=True, random_state=42)

    def fit(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        print("✅ SVM trained")

    def predict(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_proba(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict_proba(X_scaled)


# ── Baseline 2: Random Forest ─────────────────────────────────────
class RandomForestBaseline:
    """
    Random Forest on handcrafted features.
    Used as Baseline 2 in the paper.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = RandomForestClassifier(
            n_estimators = 200,
            max_depth    = None,
            random_state = 42,
            n_jobs       = -1
        )

    def fit(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        print("✅ Random Forest trained")

    def predict(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_proba(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict_proba(X_scaled)


# ── Baseline 3: LSTM Siamese ──────────────────────────────────────
class LSTMEncoder(nn.Module):
    """
    LSTM-based encoder as Baseline 3.
    Same Siamese setup but with LSTM instead of Transformer.
    """
    def __init__(self, input_dim=51, hidden_dim=128, 
                 num_layers=2, embed_dim=64, dropout=0.2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout,
            bidirectional = True   # bidirectional for richer context
        )

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, embed_dim),  # *2 for bidirectional
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        out, (hn, _) = self.lstm(x)
        # Use last hidden state from both directions
        hn_fwd = hn[-2]  # forward last layer
        hn_bwd = hn[-1]  # backward last layer
        hn_cat = torch.cat([hn_fwd, hn_bwd], dim=-1)  # (batch, hidden*2)
        emb = self.proj(hn_cat)
        return nn.functional.normalize(emb, p=2, dim=-1)


class SiameseLSTM(nn.Module):
    def __init__(self, input_dim=51, embed_dim=64):
        super().__init__()
        self.encoder = LSTMEncoder(input_dim=input_dim, 
                                    embed_dim=embed_dim)

    def forward(self, x1, x2):
        emb1 = self.encoder(x1)
        emb2 = self.encoder(x2)
        similarity = (emb1 * emb2).sum(dim=-1)
        return similarity, emb1, emb2


if __name__ == "__main__":
    # Test LSTM baseline
    model = SiameseLSTM(input_dim=51)
    x1 = torch.randn(16, 10, 51)
    x2 = torch.randn(16, 10, 51)
    sim, e1, e2 = model(x1, x2)
    print(f"✅ LSTM Siamese output : {sim.shape}")
    lstm_params = sum(p.numel() for p in model.parameters())
    print(f"📊 LSTM parameters    : {lstm_params:,}")