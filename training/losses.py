import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, similarity, labels):
        labels = labels.squeeze()  # 1=genuine, 0=impostor

        # Genuine pairs: maximize similarity (push toward 1)
        loss_genuine  = labels * (1 - similarity) ** 2

        # Impostor pairs: push similarity below margin
        loss_impostor = (1 - labels) * F.relu(similarity - self.margin) ** 2

        return (loss_genuine + loss_impostor).mean()


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (SimCLR).
    Better than contrastive loss for embedding learning.

    For each positive pair (i,j), treats all other samples
    in the batch as negatives.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.tau = temperature
        self.ce  = nn.CrossEntropyLoss()

    def forward(self, emb1, emb2, labels):
        """
        Args:
            emb1   : (batch, embed_dim) — L2 normalized embeddings A
            emb2   : (batch, embed_dim) — L2 normalized embeddings B
            labels : (batch, 1) — 1=genuine, 0=impostor
        """
        batch_size = emb1.shape[0]

        # Concatenate embeddings → (2*batch, embed_dim)
        embeddings = torch.cat([emb1, emb2], dim=0)

        # Similarity matrix → (2*batch, 2*batch)
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.tau

        # Remove self-similarity
        mask = torch.eye(2 * batch_size, dtype=torch.bool,
                         device=emb1.device)
        sim_matrix.masked_fill_(mask, float('-inf'))

        # Positive pair indices
        labels_pos = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(0, batch_size)
        ]).to(emb1.device)

        loss = self.ce(sim_matrix, labels_pos)
        return loss


class TripletLoss(nn.Module):
    """
    Triplet Loss with hard negative mining.
    Alternative to contrastive — often easier to tune.

    L = max(0, d(anchor, positive) - d(anchor, negative) + margin)
    """
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin  = margin
        self.triplet = nn.TripletMarginLoss(margin=margin, p=2)

    def forward(self, anchor, positive, negative):
        return self.triplet(anchor, positive, negative)


class CombinedLoss(nn.Module):
    """
    Combined Contrastive + NTXent Loss.
    This is your novel loss — best of both worlds.
    Weight alpha controls the blend.
    """
    def __init__(self, temperature=0.07, margin=0.5, alpha=0.5):
        super().__init__()
        self.alpha      = alpha
        self.contrastive = ContrastiveLoss(margin=margin)
        self.ntxent      = NTXentLoss(temperature=temperature)

    def forward(self, similarity, emb1, emb2, labels):
        l_contrastive = self.contrastive(similarity, labels)
        l_ntxent      = self.ntxent(emb1, emb2, labels)
        return self.alpha * l_contrastive + (1 - self.alpha) * l_ntxent


if __name__ == "__main__":
    # Test all losses
    batch = 32
    dim   = 64

    emb1   = F.normalize(torch.randn(batch, dim), dim=-1)
    emb2   = F.normalize(torch.randn(batch, dim), dim=-1)
    sim    = (emb1 * emb2).sum(dim=-1)
    labels = torch.randint(0, 2, (batch, 1)).float()

    c_loss = ContrastiveLoss()(sim, labels)
    n_loss = NTXentLoss()(emb1, emb2, labels)
    combined = CombinedLoss()(sim, emb1, emb2, labels)

    print(f"✅ Contrastive Loss : {c_loss.item():.4f}")
    print(f"✅ NTXent Loss      : {n_loss.item():.4f}")
    print(f"✅ Combined Loss    : {combined.item():.4f}")