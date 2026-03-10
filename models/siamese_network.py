import torch
import torch.nn as nn
import torch.nn.functional as F
from models.transformer_encoder import HARTransformerEncoder


class SiameseHARNet(nn.Module):
    """
    Siamese Network for avatar impersonation detection.
    
    Takes two HAR sessions and determines if they belong
    to the same user (genuine) or different users (impersonator).
    
    Both branches share the exact same encoder weights.
    """
    def __init__(self, input_dim=51, embed_dim=64):
        super().__init__()
        
        # Single shared encoder — both sessions go through same weights
        self.encoder = HARTransformerEncoder(
            input_dim  = input_dim,
            d_model    = 128,
            nhead      = 4,
            num_layers = 3,
            dim_ff     = 256,
            dropout    = 0.1,
            embed_dim  = embed_dim
        )

    def encode(self, x):
        """Encode a session into a normalized embedding."""
        emb = self.encoder(x)
        return F.normalize(emb, p=2, dim=-1)  # L2 normalize

    def forward(self, x1, x2):
        """
        Args:
            x1 : (batch, seq_len, input_dim) — session A
            x2 : (batch, seq_len, input_dim) — session B
        
        Returns:
            similarity : (batch,) cosine similarity scores [-1, 1]
            emb1       : (batch, embed_dim) normalized embedding A
            emb2       : (batch, embed_dim) normalized embedding B
        """
        emb1 = self.encode(x1)
        emb2 = self.encode(x2)

        # Cosine similarity (dot product of L2-normalized vectors)
        similarity = (emb1 * emb2).sum(dim=-1)

        return similarity, emb1, emb2

    def get_embedding(self, x):
        """Get embedding for a single session (inference time)."""
        return self.encode(x)


if __name__ == "__main__":
    model = SiameseHARNet(input_dim=51, embed_dim=64)

    # Simulate two sessions
    session_A = torch.randn(16, 10, 51)  # batch=16, seq=10, feat=51
    session_B = torch.randn(16, 10, 51)

    sim, emb1, emb2 = model(session_A, session_B)

    print(f"✅ Similarity shape  : {sim.shape}")    # (16,)
    print(f"✅ Embedding shape   : {emb1.shape}")   # (16, 64)
    print(f"📊 Similarity range : [{sim.min():.3f}, {sim.max():.3f}]")
    print(f"📊 Embedding norm   : {emb1.norm(dim=-1).mean():.4f}")  # should be ~1.0

    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Total parameters : {total_params:,}")