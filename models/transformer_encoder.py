import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """
    Learnable positional encoding.
    Adds position information to the input sequence so the
    transformer knows the order of windows in a session.
    """
    def __init__(self, d_model, max_len=50, dropout=0.1):
        super().__init__()
        self.dropout  = nn.Dropout(p=dropout)
        self.encoding = nn.Parameter(torch.randn(1, max_len, d_model))

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.encoding[:, :x.size(1), :]
        return self.dropout(x)


class HARTransformerEncoder(nn.Module):
    """
    Transformer encoder that takes a sequence of HAR feature vectors
    and produces a single user embedding.

    Input  : (batch, seq_len, input_dim)
             seq_len  = number of consecutive windows (default 10)
             input_dim = feature vector size (51)

    Output : (batch, embed_dim)
              a fixed-size user identity embedding
    """
    def __init__(
        self,
        input_dim  = 51,    # our feature vector size
        d_model    = 128,   # transformer hidden size
        nhead      = 4,     # attention heads
        num_layers = 3,     # transformer layers
        dim_ff     = 256,   # feedforward dim
        dropout    = 0.1,
        embed_dim  = 64     # final embedding size
    ):
        super().__init__()

        # Project input features to d_model
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        # Transformer encoder stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model        = d_model,
            nhead          = nhead,
            dim_feedforward= dim_ff,
            dropout        = dropout,
            batch_first    = True,   # (batch, seq, feat) format
            norm_first     = True    # pre-norm → more stable training
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = num_layers,
            enable_nested_tensor=False
        )

        # Projection head → final embedding
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, embed_dim)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)       # → (batch, seq_len, d_model)
        x = self.pos_enc(x)          # → (batch, seq_len, d_model)
        x = self.transformer(x)      # → (batch, seq_len, d_model)
        x = x.mean(dim=1)            # mean pool → (batch, d_model)
        x = self.proj_head(x)        # → (batch, embed_dim)
        return x


if __name__ == "__main__":
    # Quick sanity check
    model = HARTransformerEncoder(input_dim=51)
    dummy = torch.randn(32, 10, 51)  # batch=32, seq=10, features=51
    out   = model(dummy)
    print(f"✅ Encoder output shape : {out.shape}")  # should be (32, 64)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Total parameters     : {total_params:,}")