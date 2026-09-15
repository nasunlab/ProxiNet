"""Helper functions for graph neural network training and evaluation."""

import logging
import os
from typing import Dict, List, Optional, Tuple

import dgl
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from spatiGNN.config.config import DEVICE, GENE_2_GENE

logger = logging.getLogger(__name__)


def batch_negative_edge(
    g: dgl.DGLHeteroGraph,
    dataset_key: str,
    batchsize: int,
    edges_2_from: Dict[str, List[int]],
    edges_2_to: Dict[str, List[int]],
    edges_dict: Dict[str, Dict[int, List[int]]],
    metadata: pd.DataFrame,
    groups: Dict[str, List[str]],
) -> Tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
]:
    """Generate batches of positive and negative edges for training.

    Args:
        g: Heterogeneous graph
        dataset_key: Key identifying the dataset
        batchsize: Size of each batch
        edges_2_from: Dictionary mapping dataset keys to source node indices
        edges_2_to: Dictionary mapping dataset keys to target node indices
        edges_dict: Dictionary mapping dataset keys to adjacency lists
        metadata: DataFrame containing metadata
        groups: Dictionary mapping dataset keys to lists of group identifiers

    Returns:
        Tuple of (positive source nodes, positive target nodes,
                negative source nodes, negative target nodes) as batches

    """
    # Ensure input edge indices are torch tensors and correct type
    u_from = torch.tensor(edges_2_from[dataset_key], dtype=torch.long)  # Use torch.long
    v_to = torch.tensor(edges_2_to[dataset_key], dtype=torch.long)  # Use torch.long

    # Combine forward and reverse edges
    u = torch.cat([u_from, v_to])
    v = torch.cat([v_to, u_from])

    eids = np.arange(len(u))  # Use combined length
    eids = np.random.permutation(eids)
    pos_u, pos_v = u[eids], v[eids]  # Already torch.long tensors

    # Generate negative edges
    if g.number_of_nodes("cell") < 100:
        # For small graphs, generate all possible negative edges
        adj = sp.coo_matrix(
            (np.ones(len(u)), (u.cpu().numpy(), v.cpu().numpy())),
            shape=(
                len(metadata[metadata["label"] == dataset_key]),
                len(metadata[metadata["label"] == dataset_key]),
            ),
        )

        adj_neg = (
            1 - adj.todense() - np.eye(len(metadata[metadata["label"] == dataset_key]))
        )
        neg_u, neg_v = np.where(adj_neg != 0)

        neg_eids = np.random.choice(
            len(neg_u),
            len(edges_2_from[dataset_key] + edges_2_to[dataset_key]),
        )
        neg_u, neg_v = neg_u[neg_eids], neg_v[neg_eids]
    else:
        # For large graphs, sample negative edges
        neg_u = np.array([])
        neg_v = np.array([])
        attempts = 0
        max_attempts = 10 * len(
            u,
        )  # Set a limit, e.g., 10x the number of positive edges

        target_neg_count = len(u)  # We need as many negative edges as positive edges

        while len(neg_u) < target_neg_count:
            if attempts >= max_attempts:
                logger.warning(
                    f"Negative sampling reached max attempts ({max_attempts}) for {dataset_key}. Using {len(neg_u)} negative edges instead of {target_neg_count}.",
                )
                break  # Exit loop if max attempts reached

            # Determine how many more negative edges are needed
            need = target_neg_count - len(neg_u)

            # Generate and cast new negative edges
            new_neg_u = np.random.choice(
                g.number_of_nodes("cell"),
                need,
            ).astype(
                np.int32,
            )  # <-- Cast to int32
            new_neg_v = np.random.choice(
                g.number_of_nodes("cell"),
                need,
            ).astype(
                np.int32,
            )  # <-- Cast to int32

            neg_u = np.concatenate((neg_u, new_neg_u))
            neg_v = np.concatenate((neg_v, new_neg_v))

            # --- Simplified check loop ---
            indices_to_check = range(
                len(neg_u) - need,
                len(neg_u),
            )  # Only check newly added indices
            valid = np.ones(len(neg_u), dtype=bool)

            for j in indices_to_check:
                # Ensure keys exist before checking membership
                if neg_u[j] in edges_dict[dataset_key] and neg_v[j] in edges_dict[
                    dataset_key
                ].get(neg_u[j], []):
                    valid[j] = False  # Mark invalid if edge exists
                elif neg_u[j] == neg_v[j]:
                    valid[j] = False  # Mark invalid if self-loop

            # Filter out invalid edges
            neg_u = neg_u[valid]
            neg_v = neg_v[valid]
            # --- End simplified check loop ---

            attempts += (
                need  # Increment attempts by the number needed in this iteration
            )

            # Remove existing edges and self-loops # <-- Keep old loop logic commented out for reference
            # for j in range(len(neg_u)):

    # Create batches
    # Convert final negative indices to torch.long before splitting
    neg_u, neg_v = torch.tensor(neg_u, dtype=torch.long), torch.tensor(
        neg_v,
        dtype=torch.long,
    )
    if batchsize > len(pos_u):
        logger.warning(
            f"Batch size ({batchsize}) > number of positive edges ({len(pos_u)}). Reducing batch size.",
        )
        batchsize = len(pos_u)
    pos_size = batchsize // 2
    neg_size = batchsize - pos_size
    # neg_size *= 1

    pos_split_u, pos_split_v = torch.split(pos_u, pos_size), torch.split(
        pos_v,
        pos_size,
    )
    neg_split_u, neg_split_v = torch.split(neg_u, neg_size), torch.split(
        neg_v,
        neg_size,
    )

    return pos_split_u, pos_split_v, neg_split_u, neg_split_v


def create_graph(
    data_dict: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    num_nodes_dict: Dict[str, int],
    matrix: np.ndarray,
    nonzero: Tuple[np.ndarray, np.ndarray],
    index_gene1: list[int],
) -> dgl.DGLHeteroGraph:
    """Create a heterogeneous graph from data dictionary using precomputed indices.

    Args:
        data_dict: Dictionary mapping edge types to (source, target) tensors.
        num_nodes_dict: Dictionary mapping node types to number of nodes.
        matrix: Expression matrix (NumPy array, used for weights and cell features).
        nonzero: Tuple of (row, col) indices for non-zero gene-cell elements.
        index_gene1: List of gene indices for gene-gene edges.

    Returns:
        Heterogeneous graph on the specified device.

    """
    # Use the provided device or default to CPU if None
    logger.info(f"Creating DGL graph on device: {DEVICE}")

    # Ensure indices in data_dict are on the target device
    # (Assuming prepare_graph_data already returns tensors)
    # It's safer to move them if needed, although constructing on device is better
    processed_data_dict = {}
    for etype, (src, dst) in data_dict.items():
        processed_data_dict[etype] = (src.to(DEVICE), dst.to(DEVICE))

    graph = dgl.heterograph(
        processed_data_dict,
        num_nodes_dict=num_nodes_dict,
        device=DEVICE,  # Construct graph directly on the target device
    )

    # Assign node features, ensuring they are on the correct device
    num_genes = num_nodes_dict.get("gene", 0)
    num_cells = num_nodes_dict.get("cell", 0)

    if num_genes > 0:
        graph.nodes["gene"].data["feat"] = torch.arange(
            num_genes,
            dtype=torch.long,
            device=DEVICE,  # Use torch.long (int64)
        )
    if num_cells > 0 and matrix.shape[1] == num_cells:
        # Ensure matrix is correctly transposed and typed (float32 is common for features)
        graph.nodes["cell"].data["feat"] = torch.tensor(
            matrix.T,
            dtype=torch.float32,
            device=DEVICE,
        )
    elif num_cells > 0:
        logger.warning(
            f"Matrix column count ({matrix.shape[1]}) does not match num_cells ({num_cells}). Cell features not assigned.",
        )

    # Assign edge weights using the passed nonzero indices
    num_gene2cell_edges = graph.num_edges("gene2cell")
    if len(nonzero[0]) == num_gene2cell_edges:
        edge_weights = torch.tensor(matrix[nonzero], dtype=torch.float32, device=DEVICE)
        graph.edges["gene2cell"].data["w"] = edge_weights
        graph.edges["cell2gene"].data["w"] = edge_weights  # Assign to reverse edges too
    else:
        logger.error(
            f"Mismatch assigning gene-cell weights: Nonzero length ({len(nonzero[0])}) != graph edges ({num_gene2cell_edges}). Weights not assigned.",
        )

    # Assign gene-gene edge weights if enabled and edges exist
    if (
        GENE_2_GENE
        and index_gene1 is not None
        and ("gene", "gene2gene", "gene") in graph.canonical_etypes
    ):
        num_gene2gene_edges = graph.num_edges("gene2gene")
        if len(index_gene1) == num_gene2gene_edges:
            # Use ones as weights for gene-gene edges, matching previous logic
            graph.edges["gene2gene"].data["w"] = torch.ones(
                len(index_gene1),
                dtype=torch.float32,
                device=DEVICE,
            )
        else:
            logger.error(
                f"Mismatch assigning gene-gene weights: Index length ({len(index_gene1)}) != graph edges ({num_gene2gene_edges}). Weights not assigned.",
            )

    logger.info("Finished creating DGL graph and assigning features/weights.")

    # Sanity check
    try:
        if "feat" in graph.nodes["gene"].data:
            assert (
                graph.nodes["gene"].data["feat"].dtype == torch.long
            ), f"Gene features must be torch.long (int64), got {graph.nodes['gene'].data['feat'].dtype}"
        if "w" in graph.edges["gene2cell"].data:
            assert (
                graph.num_edges("gene2cell")
                == graph.edges["gene2cell"].data["w"].shape[0]
            )
        if GENE_2_GENE and ("gene", "gene2gene", "gene") in graph.canonical_etypes:
            if "w" not in graph.edges["gene2gene"].data:
                num_g2g_edges = graph.num_edges("gene2gene")
                logging.warning(
                    f"Creating zero 'w' tensor for {num_g2g_edges} gene2gene edges as it was missing.",
                )
                graph.edges["gene2gene"].data["w"] = torch.zeros(
                    num_g2g_edges,
                    dtype=torch.float32,
                    device=DEVICE,
                )
            assert (
                graph.num_edges("gene2gene")
                == graph.edges["gene2gene"].data["w"].shape[0]
            )
    except AssertionError as e:
        logger.error(f"Sanity check failed: {e}", exc_info=True)
    except KeyError as e:
        logger.error(
            f"Sanity check failed: Missing expected edge type or weight data ('w'): {e}",
            exc_info=True,
        )

    return graph


def save_checkpoint(
    checkpoint_path: str,
    epoch: int,
    model: torch.nn.Module,
    predictor: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> None:
    """Save model, predictor, optimizer, and scaler state to a single file.

    Args:
        checkpoint_path: Path to save the checkpoint file.
        epoch: Current epoch number (completed epoch).
        model: Graph neural network model.
        predictor: Edge prediction model.
        optimizer: Optimizer instance.
        scaler: GradScaler instance.

    """
    # Unwrap model/predictor if they were compiled with torch.compile
    # Access the original model's state_dict via _orig_mod
    model_state_dict = getattr(model, "_orig_mod", model).state_dict()
    predictor_state_dict = getattr(predictor, "_orig_mod", predictor).state_dict()

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model_state_dict,
        "predictor_state_dict": predictor_state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
        logger.info(
            f"Checkpoint saved successfully to {checkpoint_path} for epoch {epoch}",
        )
    except Exception as e:
        logger.error(
            f"Failed to save checkpoint to {checkpoint_path}: {e}",
            exc_info=True,
        )


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    predictor: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    device: torch.device = DEVICE,
) -> int:
    """Load state from a checkpoint file.

    Args:
        checkpoint_path: Path to the checkpoint file.
        model: Graph neural network model instance.
        predictor: Edge prediction model instance.
        optimizer: Optimizer instance (optional).
        scaler: GradScaler instance (optional).
        device: Device to load the checkpoint onto.

    Returns:
        The epoch number loaded from the checkpoint (or 0 if loading fails).

    """
    start_epoch = 0
    if not os.path.exists(checkpoint_path):
        logger.warning(
            f"Checkpoint file not found: {checkpoint_path}. Starting from scratch.",
        )
        return start_epoch

    try:
        logger.info(f"Loading checkpoint from {checkpoint_path}...")
        # Load checkpoint onto the specified device
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # --- Load Model and Predictor ---
        # Handle potential issues with torch.compile state dicts
        # Try loading directly first
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
            predictor.load_state_dict(checkpoint["predictor_state_dict"])
        except RuntimeError as e:
            logger.warning(
                f"Direct state_dict load failed (possibly due to torch.compile): {e}",
            )
            logger.info("Attempting to load into _orig_mod...")
            # If model was compiled, load into the original underlying module
            if hasattr(model, "_orig_mod"):
                model._orig_mod.load_state_dict(checkpoint["model_state_dict"])
            else:
                logger.error("Could not load model state_dict (not compiled?).")
                raise e  # Re-raise if we can't load it
            if hasattr(predictor, "_orig_mod"):
                predictor._orig_mod.load_state_dict(checkpoint["predictor_state_dict"])
            else:
                logger.error("Could not load predictor state_dict (not compiled?).")
                raise e  # Re-raise

        # --- Load Optimizer ---
        if optimizer and "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                logger.info("Optimizer state loaded successfully.")
            except Exception as e:
                logger.warning(
                    f"Could not load optimizer state: {e}. Optimizer state may be reset.",
                    exc_info=True,
                )
        elif optimizer:
            logger.warning(
                "Optimizer state not found in checkpoint. Optimizer state will be reset.",
            )

        # --- Load Scaler ---
        if scaler and "scaler_state_dict" in checkpoint:
            try:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
                logger.info("GradScaler state loaded successfully.")
            except Exception as e:
                logger.warning(
                    f"Could not load GradScaler state: {e}. Scaler state may be reset.",
                    exc_info=True,
                )
        elif scaler:
            logger.warning(
                "GradScaler state not found in checkpoint. Scaler state will be reset.",
            )

        # --- Load Epoch ---
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"]
            logger.info(
                f"Checkpoint loaded successfully. Resuming from epoch {start_epoch + 1}",
            )
        else:
            logger.warning(
                "Epoch number not found in checkpoint. Starting from epoch 0.",
            )

    except FileNotFoundError:
        logger.warning(
            f"Checkpoint file not found: {checkpoint_path}. Starting from scratch.",
        )
    except Exception as e:
        logger.error(
            f"Failed to load checkpoint from {checkpoint_path}: {e}",
            exc_info=True,
        )
        logger.warning("Starting training from scratch due to checkpoint load failure.")
        start_epoch = 0  # Reset epoch if loading failed critically

    return start_epoch  # Return epoch number to resume from


def get_feat_dict_on_device(
    g: dgl.DGLGraph,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Moves the feature tensors for each node type in a heterograph to the specified device.

    Args:
        g: The DGL heterogeneous graph.
        device: The target torch device.

    Returns:
        A dictionary mapping node types to their feature tensors on the target device.

    """
    # Check if 'feat' exists for the node type before accessing it
    return {
        ntype: g.nodes[ntype].data["feat"].to(device)
        for ntype in g.ntypes
        if "feat" in g.nodes[ntype].data
    }


# You can add other helper functions here as needed.
