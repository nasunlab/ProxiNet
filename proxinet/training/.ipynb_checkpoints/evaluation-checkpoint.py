"""Evaluation module for computing metrics and model performance."""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from dgl import DGLHeteroGraph
from sklearn.metrics import accuracy_score, auc, precision_recall_curve

from spatiGNN.config.config import DEVICE


def compute_loss(pos_score: torch.Tensor, neg_score: torch.Tensor) -> torch.Tensor:
    """Compute binary cross entropy loss for edge prediction.

    Args:
        pos_score: Scores for positive edges
        neg_score: Scores for negative edges

    Returns:
        Binary cross entropy loss

    """
    scores = torch.cat([pos_score, neg_score])
    labels = torch.cat(
        [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])],
    ).to(DEVICE)
    return F.binary_cross_entropy_with_logits(scores, labels)


def compute_auc(
    pos_score: torch.Tensor,
    neg_score: torch.Tensor,
) -> Tuple[float, float]:
    """Compute accuracy and AUPR for edge prediction.

    Args:
        pos_score: Scores for positive edges
        neg_score: Scores for negative edges

    Returns:
        Tuple of (accuracy, AUPR)

    """
    if isinstance(pos_score, np.ndarray):
        pos_score = torch.from_numpy(pos_score)
    if isinstance(neg_score, np.ndarray):
        neg_score = torch.from_numpy(neg_score)

    scores = torch.cat([pos_score, neg_score]).cpu().detach().numpy()
    labels = torch.cat(
        [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])],
    ).numpy()

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_precision_recall = auc(recall, precision)

    return accuracy_score(labels, scores > 0.5), auc_precision_recall


def evaluate_model(
    model: torch.nn.Module,
    predictor: torch.nn.Module,
    graph: DGLHeteroGraph,
    pos_edges: Tuple[torch.Tensor, torch.Tensor],
    neg_edges: Tuple[torch.Tensor, torch.Tensor],
) -> Dict[str, float]:
    """Evaluate model performance on a graph.

    Args:
        model: Graph neural network model
        predictor: Edge prediction model
        graph: Heterogeneous graph
        pos_edges: Tuple of (source, target) tensors for positive edges
        neg_edges: Tuple of (source, target) tensors for negative edges

    Returns:
        Dictionary containing evaluation metrics

    """
    model.eval()
    predictor.eval()

    with torch.no_grad():
        h = model(graph, graph.ndata["feat"])["cell"]

        # Get embeddings for positive edges
        h_p_u = h[pos_edges[0].long()]
        h_p_v = h[pos_edges[1].long()]
        pos_score = predictor(h_p_u, h_p_v)

        # Get embeddings for negative edges
        h_n_u = h[neg_edges[0].long()]
        h_n_v = h[neg_edges[1].long()]
        neg_score = predictor(h_n_u, h_n_v)

        # Compute metrics
        accuracy, aupr = compute_auc(pos_score, neg_score)
        loss = compute_loss(pos_score, neg_score)

        return {"loss": loss.item(), "accuracy": accuracy, "aupr": aupr}


def log_metrics(
    metrics: Dict[str, float],
    epoch: int,
    dataset_name: str,
    log_file: str,
) -> None:
    """Log evaluation metrics to file.

    Args:
        metrics: Dictionary of metrics to log
        epoch: Current epoch number
        dataset_name: Name of the dataset
        log_file: Path to log file

    """
    with open(log_file, "a") as f:
        print(
            epoch,
            dataset_name,
            "AUC",
            "AUPR",
            (metrics["accuracy"], metrics["aupr"]),
            "loss: " + str(metrics["loss"]),
            file=f,
            flush=True,
        )
        print(
            epoch,
            dataset_name,
            "AUC",
            "AUPR",
            (metrics["accuracy"], metrics["aupr"]),
            "loss: " + str(metrics["loss"]),
        )
