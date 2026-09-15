"""Predictor models for edge prediction in heterogeneous graphs."""

import torch
import torch.nn.functional as F
from dgl import DGLHeteroGraph
from dgl.nn import EdgePredictor
from sklearn.metrics import accuracy_score, auc, precision_recall_curve
from torch import nn

from spatiGNN.config.config import DROPOUT_RATE_3, USE_WEIGHT


class DotPredictor(nn.Module):
    """Dot product predictor for edge prediction."""
        
    def __init__(self, h_feats: int):
        """Initialize the dot predictor.
        
        Args:
            h_feats: Hidden feature dimension

        """
        super().__init__()
        self.W1 = nn.Linear(h_feats, h_feats // 4)
        self.W2 = nn.Linear(h_feats // 4, h_feats // 16)
        self.dropout = nn.Dropout(p=DROPOUT_RATE_3)
        
    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        """Compute dot product similarity between node embeddings.
        
        Args:
            h_u: Source node embeddings
            h_v: Target node embeddings

        Returns:
            Similarity scores between node pairs

        """
        score_u = F.relu(self.W1(h_u))
        score_u = self.dropout(score_u)
        score_v = F.relu(self.W1(h_v))
        score_v = self.dropout(score_v)
        score_u = F.relu(self.W2(score_u))
        # score_u = self.dropout(score_u)
        score_v = F.relu(self.W2(score_v))
        # score_v = self.dropout(score_v)
        
        # return torch.sum(h_u * h_v, dim=1) / (
            # torch.norm(h_u, dim=1) * torch.norm(h_v, dim=1)
        # )
        
        return F.cosine_similarity(score_u, score_v)


class MLPPredictor(nn.Module):
    """MLP-based predictor for edge prediction."""

    def __init__(self, h_feats: int):
        """Initialize the MLP predictor.

        Args:
            h_feats: Hidden feature dimension

        """
        super().__init__()
        self.W1 = nn.Linear(h_feats * 2, h_feats)
        # self.W2 = nn.Linear(h_feats, 1)
        # self.W2 = nn.Linear(h_feats, h_feats // 2)
        # if USE_WEIGHT == False:
            # self.W3 = nn.Linear(h_feats // 2, 2)
        # else:
            # self.W3 = nn.Linear(h_feats // 2, 1)
        # self.W3 = nn.Linear(h_feats // 2, 1)
        self.W2 = nn.Linear(h_feats, 1)
        self.dropout = nn.Dropout(p=DROPOUT_RATE_3)

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP predictor.

        Args:
            h_u: Source node embeddings
            h_v: Target node embeddings

        Returns:
            Edge prediction scores

        """
        score = torch.cat([h_u, h_v], 1)
        score = F.relu(self.W1(score))
        score = self.dropout(score)
        # score = F.relu(self.W2(score))
        # score = self.dropout(score)
        # score = self.W3(score)
        score = self.W2(score)
        
        return score.squeeze()


class EdgePred(nn.Module):
    """Edge prediction model with learnable threshold."""

    def __init__(self, in_features: int, h_features: int):
        """Initialize the edge prediction model.

        Args:
            in_features: Input feature dimension
            h_features: Hidden feature dimension

        """
        super().__init__()
        self.predictor = EdgePredictor("cos")
        self.W1 = nn.Linear(in_features, h_features)
        self.W2 = nn.Linear(in_features, h_features)
        self.t = nn.Parameter(torch.Tensor([1.0]))
        self.cutoff = 0.5

    def forward(self, g: DGLHeteroGraph, h: torch.Tensor) -> torch.Tensor:
        """Forward pass of the edge prediction model.

        Args:
            g: Heterogeneous graph
            h: Node embeddings

        Returns:
            Edge prediction scores

        """
        u, v = g.edges()
        h_u = self.W1(F.relu(h[u.long()]))
        h_v = self.W2(F.relu(h[v.long()]))
        score = self.act(self.predictor(h_u, h_v))
        
        return score.squeeze()

    def act(self, score: torch.Tensor) -> torch.Tensor:
        """Apply parameterized sigmoid activation.

        Args:
            score: Raw prediction scores

        Returns:
            Activated scores

        """
        
        return torch.sigmoid(self.t * score)

    def compute_auc(self, pos_score: torch.Tensor, neg_score: torch.Tensor) -> tuple:
        """Compute accuracy and AUPR for edge prediction.

        Args:
            pos_score: Scores for positive edges
            neg_score: Scores for negative edges

        Returns:
            Tuple of (accuracy, AUPR)

        """
        scores = torch.cat([pos_score, neg_score]).cpu().detach().numpy()
        labels = torch.cat(
            [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])],
        ).numpy()

        precision, recall, thresholds = precision_recall_curve(labels, scores)
        auc_precision_recall = auc(recall, precision)

        return accuracy_score(labels, scores > self.cutoff), auc_precision_recall
