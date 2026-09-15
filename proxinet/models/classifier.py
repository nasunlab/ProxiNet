import torch
import torch.nn.functional as F
from dgl import DGLHeteroGraph
from dgl.nn import EdgePredictor
from sklearn.metrics import accuracy_score, auc, precision_recall_curve
from torch import nn

from spatiGNN.config.config import DROPOUT_RATE_3


class Classifier(nn.Module):
    """Classifer for classes prediction."""

    def __init__(self, h_feats: int, num_classes: int):
        """Initialize the Embedder.

        Args:
            h_feats: Hidden feature dimension
            num_classes: Number of classes to predict

        """
        super().__init__()
        self.W1 = nn.Linear(h_feats, h_feats // 2)
        self.W2 = nn.Linear(h_feats // 2, num_classes)
        self.dropout = nn.Dropout(p=DROPOUT_RATE_3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Embedder.

        Args:
            h: Node embeddings in hidden dimension

        Returns:
            Node coordinates in 2D space

        """
        score = F.relu(self.W1(h))
        score = self.dropout(score)
        score = self.W2(score)
         
        return score.squeeze()
