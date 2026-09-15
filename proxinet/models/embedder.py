import torch
import torch.nn.functional as F
from dgl import DGLHeteroGraph
from dgl.nn import EdgePredictor
from sklearn.metrics import accuracy_score, auc, precision_recall_curve
from torch import nn

from spatiGNN.config.config import DROPOUT_RATE_3


class Embedder(nn.Module):
    """Embedder for coordinates prediction."""

    def __init__(self, h_feats: int):
        """Initialize the Embedder.

        Args:
            h_feats: Hidden feature dimension

        """
        super().__init__()
        self.W1 = nn.Linear(h_feats, h_feats // 2)
        self.W2 = nn.Linear(h_feats // 2, h_feats // 4)
        self.W3 = nn.Linear(h_feats // 4, h_feats // 8)
        self.W4 = nn.Linear(h_feats // 8, h_feats // 16)
        self.W5 = nn.Linear(h_feats // 16, 2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Embedder.

        Args:
            h: Node embeddings in hidden dimension

        Returns:
            Node coordinates in 2D space

        """
        score = F.relu(self.W1(h))
        score = F.relu(self.W2(score))
        score = F.relu(self.W3(score))
        score = F.relu(self.W4(score))
        score = self.W5(score)
        
        return score.squeeze()


class Embedder_Residual(nn.Module):
    """Embedder for coordinates prediction."""

    def __init__(self, h_feats: int):
        """Initialize the Embedder.

        Args:
            h_feats: Hidden feature dimension

        """
        super().__init__()
        self.W1 = nn.Linear(h_feats, h_feats)
        self.W2 = nn.Linear(h_feats, h_feats // 8)
        self.W3 = nn.Linear(h_feats // 8, h_feats // 8)
        self.W4 = nn.Linear(h_feats // 8, h_feats // 64)
        self.W5 = nn.Linear(h_feats // 64, h_feats // 64)
        self.W6 = nn.Linear(h_feats // 64, 2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Embedder.

        Args:
            h: Node embeddings in hidden dimension

        Returns:
            Node coordinates in 2D space

        """
        res = h
        score = F.relu(self.W1(h))
        score = F.relu(self.W2(score + res))
        res = score
        score_1 = F.relu(self.W3(score))
        score_1 = F.relu(self.W4(score_1 + res))
        res = score_1
        score_2 = F.relu(self.W5(score_1))
        score_2 = self.W6(score_2 + res)
        
        return score_2.squeeze()


class Embedder_Convolutional(nn.Module):
    """Embedder for coordinates prediction."""

    def __init__(self, h_feats: int):
        """Initialize the Embedder.

        Args:
            h_feats: Hidden feature dimension

        """
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 8, 3, stride=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.Conv1d(8, 4, 3, stride=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
            nn.Conv1d(4, 2, 3, stride=2),
            nn.ReLU(),
            nn.MaxPool1d(5, stride=2),
        )
        self.flatten = nn.Flatten()
        self.W1 = nn.Linear(self.get_output_dim(h_feats), 2)
        
    def get_output_dim(self, input_dim):
        x = torch.randn(1, 1, input_dim)
        x = self.conv_layers(x)
        
        return x.view(x.size(0), -1).size(1)
    
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Embedder.

        Args:
            h: Node embeddings in hidden dimension

        Returns:
            Node coordinates in 2D space

        """
        score = self.conv_layers(torch.unsqueeze(h, 1))
        score = self.flatten(score)
        score = self.W1(score)
        
        return score.squeeze()
