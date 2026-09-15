"""Evaluation module for computing metrics and model performance."""

from typing import Dict, Tuple
import logging
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
from dgl import DGLHeteroGraph
from sklearn.metrics import accuracy_score, auc, precision_recall_curve, roc_curve
from tqdm import tqdm

from spatiGNN.config.config import DEVICE, MERFISH_DIR, STARMAP_DIR, SLIDESEQ_DIR, USE_WEIGHT, CELL_TYPE

from spatiGNN.utils.helpers import batch_negative_edge, batch_negative_edge_with_weight

# --- Logging Setup ---
logger = logging.getLogger(__name__)  # Use logger instance
# --- End Logging Setup ---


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
    pos_weight = torch.tensor([1.0]).to(DEVICE)

    # return F.binary_cross_entropy(scores, labels)
    # return F.binary_cross_entropy_with_logits(scores, labels)
    return F.binary_cross_entropy_with_logits(scores, labels, pos_weight=pos_weight)


def compute_loss_weight(pos_score: torch.Tensor, neg_score: torch.Tensor, pos_weights: torch.Tensor, neg_weights: torch.Tensor) -> torch.Tensor:
    """Compute mean squared error loss for edge prediction.

    Args:
        pos_score: Scores for positive edges
        neg_score: Scores for negative edges
        pos_weights: Weights for positive edges
        neg_weights: Weights for negative edges

    Returns:
        Mean squared error loss

    """
    
    scores = torch.cat([pos_score, neg_score])
    # labels = torch.cat(
        # [pos_weights, torch.full([neg_score.shape[0]], 20.0).to(DEVICE)],
    # )
    # labels = torch.cat([pos_weights, neg_weights])
    # labels = torch.cat([pos_weights, neg_weights]) / 500.0
    labels = torch.cat([F.sigmoid(pos_weights - 20.0), F.sigmoid(neg_weights - 20.0)])
    weight = torch.cat([torch.full([pos_score.shape[0]], 1.0).to(DEVICE), torch.full([neg_score.shape[0]], 1.0).to(DEVICE)])
    
    return torch.mean(weight * F.mse_loss(scores, labels))
    # return F.mse_loss(scores, labels)
    
    
def compute_auc(
    pos_score: torch.Tensor,
    neg_score: torch.Tensor,
) -> Tuple[float, float, float]:
    """Compute accuracy AUPR, AUROC for edge prediction.

    Args:
        pos_score: Scores for positive edges
        neg_score: Scores for negative edges

    Returns:
        Tuple of (accuracy, AUPR, AUROC)

    """
    
    if isinstance(pos_score, np.ndarray):
        pos_score = torch.from_numpy(pos_score)
    if isinstance(neg_score, np.ndarray):
        neg_score = torch.from_numpy(neg_score)

    scores = torch.cat([torch.sigmoid(pos_score), torch.sigmoid(neg_score)]).cpu().detach().numpy()
    labels = torch.cat(
        [torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])],
    ).numpy()

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_precision_recall = auc(recall, precision)

    fpr, tpr, t = roc_curve(labels, scores)
    auc_roc = auc(fpr, tpr)
    
    return accuracy_score(labels, scores > 0.5), auc_precision_recall, auc_roc


def compute_auc_weight(
    pos_score: torch.Tensor,
    neg_score: torch.Tensor,
) -> Tuple[float, float, float]:
    """Compute accuracy AUPR, AUROC for edge prediction.

    Args:
        pos_score: Scores for positive edges
        neg_score: Scores for negative edges

    Returns:
        Tuple of (accuracy, AUPR, AUROC)

    """
    
    if isinstance(pos_score, np.ndarray):
        pos_score = torch.from_numpy(pos_score)
    if isinstance(neg_score, np.ndarray):
        neg_score = torch.from_numpy(neg_score)

    scores = torch.cat([pos_score <= 0.5, neg_score <= 0.5]).cpu().detach().numpy()
    # scores = torch.cat([pos_score <= 20.0, neg_score <= 20.0]).cpu().detach().numpy()
    labels = torch.cat([torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])]).numpy()

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_precision_recall = auc(recall, precision)

    fpr, tpr, t = roc_curve(labels, scores)
    auc_roc = auc(fpr, tpr)
    
    return accuracy_score(labels, scores > 0.5), auc_precision_recall, auc_roc
    

def compute_loss_coordinates(predicted_coordinates: torch.Tensor, true_coordinates: torch.Tensor) -> torch.Tensor:
    """Compute mean squared error loss for coodinates prediction.

    Args:
        predicted_coordinates: Coordinates predicted by the Embedder
        true_coordinates: The ground truth coordinates from the metadata
    
    Returns:
        Mean squared error loss

    """
    scores = torch.cdist(predicted_coordinates, predicted_coordinates, p=2.0)
    labels = torch.cdist(true_coordinates, true_coordinates, p=2.0)
    
    return F.mse_loss(scores, labels)


def compute_loss_classification(predicted_classes: torch.Tensor, true_classes: torch.Tensor) -> torch.Tensor:
    """Compute cross entropy loss for classes prediction.

    Args:
        predicted_classes: Classes predicted by the Classifier
        true_classes: The ground truth classes from the metadata
    
    Returns:
        Cross entropy loss

    """
    
    return F.cross_entropy(predicted_classes, true_classes.squeeze())


def evaluate_model(
    model: torch.nn.Module,
    predictor: torch.nn.Module,
    graphs: DGLHeteroGraph,
    # pos_edges: Tuple[torch.Tensor, torch.Tensor],
    # neg_edges: Tuple[torch.Tensor, torch.Tensor],
    edges_2_from,
    edges_2_to,
    edges_w,
    edges_dict,
    metadata,
    groups,
    DEVICE,
    BATCH_SIZE,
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

    epoch_losses = []
    epoch_accuracies = []
    epoch_auprs = []
    epoch_aurocs = []
    
    # --- Evaluating phase for the current epoch ---
    # Shuffle the keys to process graphs in a different order each epoch
    shuffled_keys = list(graphs.keys())
    np.random.shuffle(shuffled_keys)
    logger.info(
        f"Processing {len(shuffled_keys)} evaluating graphs...",
    )

    # --- Wrap graph loop with tqdm (leave=False) ---
    graph_iterator = tqdm(
        shuffled_keys,
        desc=f"Evaluating",
        leave=False,
    )
    
    for graph_key in graph_iterator:
        # --- End tqdm wrap ---
        graph = graphs[graph_key]
        
        # Extract the dataset_key and group_key from the combined key
        # Assumes format "dataset_group" e.g., "merfish_Zhuang-ABCA-1001"
        try:
            # Find the first underscore
            first_underscore_idx = graph_key.find("_")
            if first_underscore_idx != -1:
                dataset_key = graph_key[:first_underscore_idx]
                group_key = graph_key[first_underscore_idx + 1 :]
            else:
                # Handle cases where key format might be different (fallback)
                dataset_key = "unknown"  # Or derive differently if possible
                group_key = graph_key
                logger.warning(
                    f"Could not parse dataset_key and group_key from combined key: {graph_key}. Using fallback.",
                )
            
            # Access the nested data using the parsed keys
            edge_from = edges_2_from.get(dataset_key, {}).get(group_key)
            edge_to = edges_2_to.get(dataset_key, {}).get(group_key)
            edge_w = edges_w.get(dataset_key, {}).get(group_key)
            edge_dict = edges_dict.get(dataset_key, {}).get(group_key)
            meta = metadata.get(
                dataset_key,
            )  # Metadata might be per dataset
            group_data = groups.get(dataset_key, {}).get(group_key)
            
            try:
                parquet_filename = "all_coordinates.parquet"
                if dataset_key == "merfish":
                    parquet_path = os.path.join(MERFISH_DIR, parquet_filename)
                elif dataset_key == "starmap":
                    parquet_path = os.path.join(STARMAP_DIR, parquet_filename)
                elif dataset_key == "slideseq":
                    parquet_path = os.path.join(SLIDESEQ_DIR, parquet_filename)
                coordinates = pd.read_parquet(parquet_path)
            except:
                coordinates = []

            # Check if any required data is missing
            if any(
                x is None
                for x in [edge_from, edge_to, edge_dict, meta, group_data]
            ):
                logger.warning(
                    f"Missing auxiliary data for key {graph_key} (dataset: {dataset_key}, group: {group_key}). Skipping graph.",
                )
                continue
                
        except Exception as e:
            logger.error(
                f"Error accessing auxiliary data for key {graph_key}: {e}. Skipping graph.",
                exc_info=True,
            )
            continue
            
        model.eval()
        predictor.eval()
    
        all_pos_scores = []
        all_neg_scores = []
        losses = []
        
        try:
            # --- Wrap lists into dicts for batch_negative_edge ---
            wrapped_from = {graph_key: edge_from}
            wrapped_to = {graph_key: edge_to}
            wrapped_w = {graph_key: edge_w}
            wrapped_dict = {graph_key: edge_dict}
            wrapped_groups = {graph_key: group_data}
            # --- End wrapping ---

            # pos_u, pos_v, neg_u, neg_v = batch_negative_edge(
                # graph,
                # graph_key,  # Pass the specific key/name if needed by batch_negative_edge logic
                # BATCH_SIZE,
                # wrapped_from,  # <-- NEW: Pass wrapped dicts
                # wrapped_to,
                # wrapped_dict,
                # meta,  # metadata is already a DataFrame, no need to wrap
                # wrapped_groups,
                # )
            pos_u, pos_v, neg_u, neg_v, pos_weight, neg_weight = batch_negative_edge_with_weight(
                graph,
                graph_key,  # Pass the specific key/name if needed by batch_negative_edge logic
                BATCH_SIZE,
                wrapped_from,  # <-- NEW: Pass wrapped dicts
                wrapped_to,
                wrapped_w,
                wrapped_dict,
                meta,  # metadata is already a DataFrame, no need to wrap
                wrapped_groups,
                coordinates,
                )
            
        except Exception as e:
            logger.error(
                f"Error during batch_negative_edge for {dataset_key}: {e}",
                exc_info=True,
            )
            
            # Return empty/default metrics if batching fails for this graph
            return {"loss": float("nan"), "accuracy": 0.0, "aupr": 0.0, "auroc": 0.0}

        # for p_u, p_v, n_u, n_v in zip(pos_u, pos_v, neg_u, neg_v):
        for p_u, p_v, n_u, n_v, pos_w, neg_w in zip(pos_u, pos_v, neg_u, neg_v, pos_weight, neg_weight):
            p_u, p_v = p_u.to(DEVICE), p_v.to(DEVICE)
            n_u, n_v = n_u.to(DEVICE), n_v.to(DEVICE)
            pos_w = pos_w.to(DEVICE)
            neg_w = neg_w.to(DEVICE)
            
            with torch.no_grad():
                h = model(graph, graph.ndata["feat"])["cell"]

                # Get embeddings for positive edges
                # h_p_u = h[pos_edges[0].long()]
                # h_p_v = h[pos_edges[1].long()]
                h_p_u = h[p_u]
                h_p_v = h[p_v]
                pos_score = predictor(h_p_u, h_p_v)

                # Get embeddings for negative edges
                # h_n_u = h[neg_edges[0].long()]
                # h_n_v = h[neg_edges[1].long()]
                h_n_u = h[n_u]
                h_n_v = h[n_v]
                neg_score = predictor(h_n_u, h_n_v)

                # Compute metrics
                # accuracy, aupr = compute_auc(pos_score, neg_score)
                if USE_WEIGHT == False:
                    loss = compute_loss(pos_score, neg_score)
                else:
                    loss = compute_loss_weight(pos_score, neg_score, pos_w, neg_w)
            
            # Collect metrics (use scores before potential sigmoid for stability if needed)
            losses.append(loss.item())
            # Use sigmoid scores for AUC calculation if compute_auc expects probabilities
            pos_score_prob = torch.sigmoid(pos_score)
            neg_score_prob = torch.sigmoid(neg_score)
            # all_pos_scores.append(pos_score_prob.cpu().detach().numpy())
            # all_neg_scores.append(neg_score_prob.cpu().detach().numpy())
            all_pos_scores.append(pos_score.cpu().detach().numpy())
            all_neg_scores.append(neg_score.cpu().detach().numpy())
        
        # Concatenate scores after the loop for efficiency
        if not all_pos_scores or not all_neg_scores:
            logger.warning(
                f"No positive or negative scores collected for graph {dataset_key}. Skipping AUC calculation.",
            )
            accuracy, aupr, auroc = 0.0, 0.0, 0.0  # Or handle as appropriate
        else:
            all_pos = np.concatenate(all_pos_scores)
            all_neg = np.concatenate(all_neg_scores)
            # Compute epoch metrics
            if USE_WEIGHT == False:
                accuracy, aupr, auroc = compute_auc(all_pos, all_neg)
            else:
                accuracy, aupr, auroc = compute_auc_weight(all_pos, all_neg)
            
        # print("Pos:")
        # print(all_pos)
        # print("Neg:")
        # print(all_neg)
        avg_loss = np.mean(losses) if losses else float("nan")
        
        # Collect metrics
        if not np.isnan(avg_loss):
            epoch_losses.append(avg_loss)
        epoch_accuracies.append(accuracy)
        epoch_auprs.append(aupr)
        epoch_aurocs.append(auroc)
        
    # --- Calculate and log average epoch metrics ---
    avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
    avg_epoch_acc = np.mean(epoch_accuracies) if epoch_accuracies else 0.0
    avg_epoch_aupr = np.mean(epoch_auprs) if epoch_auprs else 0.0
    avg_epoch_auroc = np.mean(epoch_aurocs) if epoch_aurocs else 0.0
        
    return {"loss": avg_epoch_loss, "accuracy": avg_epoch_acc, "aupr": avg_epoch_aupr, "auroc": avg_epoch_auroc}
    #return {"loss": loss.item(), "accuracy": accuracy, "aupr": aupr}

    
def evaluate_embedder(
    embedder: torch.nn.Module,
    model: torch.nn.Module,
    graphs: DGLHeteroGraph,
    metadata,
    groups,
    DEVICE,
    BATCH_SIZE,
) -> Dict[str, float]:
    """Evaluate embedder performance on a graph.

    Args:
        embedder: Coordinates embedding model
        model: Graph neural network model
        graph: Heterogeneous graph

    Returns:
        Dictionary containing evaluation metrics

    """
    
    epoch_losses = []
    
    # --- Evaluating phase for the current epoch ---
    # Shuffle the keys to process graphs in a different order each epoch
    shuffled_keys = list(graphs.keys())
    np.random.shuffle(shuffled_keys)
    logger.info(
        f"Processing {len(shuffled_keys)} evaluating graphs...",
    )

    # --- Wrap graph loop with tqdm (leave=False) ---
    graph_iterator = tqdm(
        shuffled_keys,
        desc=f"Evaluating",
        leave=False,
    )
    
    for graph_key in graph_iterator:
        # --- End tqdm wrap ---
        graph = graphs[graph_key]
        
        # Extract the dataset_key and group_key from the combined key
        # Assumes format "dataset_group" e.g., "merfish_Zhuang-ABCA-1001"
        try:
            # Find the first underscore
            first_underscore_idx = graph_key.find("_")
            if first_underscore_idx != -1:
                dataset_key = graph_key[:first_underscore_idx]
                group_key = graph_key[first_underscore_idx + 1 :]
            else:
                # Handle cases where key format might be different (fallback)
                dataset_key = "unknown"  # Or derive differently if possible
                group_key = graph_key
                logger.warning(
                    f"Could not parse dataset_key and group_key from combined key: {graph_key}. Using fallback.",
                )
            
            meta = metadata.get(dataset_key)  # Metadata might be per dataset
            group_data = groups.get(dataset_key, {}).get(group_key)
            
            try:
                parquet_filename = "all_coordinates.parquet"
                if dataset_key == "merfish":
                    parquet_path = os.path.join(MERFISH_DIR, parquet_filename)
                elif dataset_key == "starmap":
                    parquet_path = os.path.join(STARMAP_DIR, parquet_filename)
                elif dataset_key == "slideseq":
                    parquet_path = os.path.join(SLIDESEQ_DIR, parquet_filename)
                coordinates = pd.read_parquet(parquet_path)
            except:
                coordinates = []

            # Check if any required data is missing
            if any(
                x is None
                for x in [meta, group_data]
            ):
                logger.warning(
                    f"Missing auxiliary data for key {graph_key} (dataset: {dataset_key}, group: {group_key}). Skipping graph.",
                )
                continue
                
        except Exception as e:
            logger.error(
                f"Error accessing auxiliary data for key {graph_key}: {e}. Skipping graph.",
                exc_info=True,
            )
            continue
            
        embedder.eval()
        model.eval()

        losses = []
        
        with torch.no_grad():
            h = model(graph, graph.ndata["feat"])["cell"]

        try:
            sorted_names = np.sort(np.asarray(group_data, dtype="U"))
            sorted_indices = np.argsort(np.asarray(group_data, dtype="U"))
            
            labels = coordinates[coordinates["group_key"] == group_key][["x", "y"]].to_numpy() / 1000.0
            dataset = TensorDataset(h, torch.from_numpy(labels[sorted_indices]))
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
            
        except Exception as e:
            logger.error(
                f"Error during batch_negative_edge for {dataset_key}: {e}",
                exc_info=True,
            )
            
            # Return empty/default metrics if batching fails for this graph
            return {"loss": float("nan")}

        # for p_u, p_v, n_u, n_v in zip(pos_u, pos_v, neg_u, neg_v):
        for batch_cells, batch_labels in loader: 
            batch_cells, batch_labels = batch_cells.to(DEVICE), batch_labels.to(DEVICE)
            
            with torch.no_grad():
                scores = embedder(batch_cells)

                loss = compute_loss_coordinates(scores, batch_labels.float())
            
            # Collect metrics (use scores before potential sigmoid for stability if needed)
            losses.append(loss.item())
            
        avg_loss = np.mean(losses) if losses else float("nan")
        
        # Collect metrics
        if not np.isnan(avg_loss):
            epoch_losses.append(avg_loss)
        
    # --- Calculate and log average epoch metrics ---
    avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        
    return {"loss": avg_epoch_loss}


def evaluate_classifier(
    classifier: torch.nn.Module,
    model: torch.nn.Module,
    graphs: DGLHeteroGraph,
    metadata,
    groups,
    DEVICE,
    BATCH_SIZE,
) -> Dict[str, float]:
    """Evaluate classifier performance on a graph.

    Args:
        classifier: Cell type classifying model
        model: Graph neural network model
        graph: Heterogeneous graph

    Returns:
        Dictionary containing evaluation metrics

    """
    
    epoch_losses = []
    
    # --- Evaluating phase for the current epoch ---
    # Shuffle the keys to process graphs in a different order each epoch
    shuffled_keys = list(graphs.keys())
    np.random.shuffle(shuffled_keys)
    logger.info(
        f"Processing {len(shuffled_keys)} evaluating graphs...",
    )

    # --- Wrap graph loop with tqdm (leave=False) ---
    graph_iterator = tqdm(
        shuffled_keys,
        desc=f"Evaluating",
        leave=False,
    )
    
    for graph_key in graph_iterator:
        # --- End tqdm wrap ---
        graph = graphs[graph_key]
        
        # Extract the dataset_key and group_key from the combined key
        # Assumes format "dataset_group" e.g., "merfish_Zhuang-ABCA-1001"
        try:
            # Find the first underscore
            first_underscore_idx = graph_key.find("_")
            if first_underscore_idx != -1:
                dataset_key = graph_key[:first_underscore_idx]
                group_key = graph_key[first_underscore_idx + 1 :]
            else:
                # Handle cases where key format might be different (fallback)
                dataset_key = "unknown"  # Or derive differently if possible
                group_key = graph_key
                logger.warning(
                    f"Could not parse dataset_key and group_key from combined key: {graph_key}. Using fallback.",
                )
            
            meta = metadata.get(dataset_key)  # Metadata might be per dataset
            group_data = groups.get(dataset_key, {}).get(group_key)
            
            try:
                parquet_filename = "all_coordinates_class_and_subclass.parquet"
                if dataset_key == "merfish":
                    parquet_path = os.path.join(MERFISH_DIR, parquet_filename)
                elif dataset_key == "starmap":
                    parquet_path = os.path.join(STARMAP_DIR, parquet_filename)
                elif dataset_key == "slideseq":
                    parquet_path = os.path.join(SLIDESEQ_DIR, parquet_filename)
                coordinates = pd.read_parquet(parquet_path)
                coordinates["index"] = coordinates[CELL_TYPE].str.split(" ").str[0].astype(int) - 1
            except:
                coordinates = []

            # Check if any required data is missing
            if any(
                x is None
                for x in [meta, group_data]
            ):
                logger.warning(
                    f"Missing auxiliary data for key {graph_key} (dataset: {dataset_key}, group: {group_key}). Skipping graph.",
                )
                continue
                
        except Exception as e:
            logger.error(
                f"Error accessing auxiliary data for key {graph_key}: {e}. Skipping graph.",
                exc_info=True,
            )
            continue
            
        classifier.eval()
        model.eval()

        losses = []
        
        with torch.no_grad():
            h = model(graph, graph.ndata["feat"])["cell"]

        try:
            sorted_names = np.sort(np.asarray(group_data, dtype="U"))
            sorted_indices = np.argsort(np.asarray(group_data, dtype="U"))
            
            first_underscore_idx = dataset_key.find("_")
            labels = coordinates[coordinates["group_key"] == group_key][["index"]].to_numpy()
            dataset = TensorDataset(h, torch.from_numpy(labels[sorted_indices]))
                                 
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
            
        except Exception as e:
            logger.error(
                f"Error during batch_negative_edge for {dataset_key}: {e}",
                exc_info=True,
            )
            
            # Return empty/default metrics if batching fails for this graph
            return {"loss": float("nan")}

        # for p_u, p_v, n_u, n_v in zip(pos_u, pos_v, neg_u, neg_v):
        for batch_cells, batch_labels in loader: 
            batch_cells, batch_labels = batch_cells.to(DEVICE), batch_labels.to(DEVICE)
            
            with torch.no_grad():
                scores = classifier(batch_cells)

                loss = compute_loss_classification(scores, batch_labels.long())
            
            # Collect metrics (use scores before potential sigmoid for stability if needed)
            losses.append(loss.item())
            
        avg_loss = np.mean(losses) if losses else float("nan")
        
        # Collect metrics
        if not np.isnan(avg_loss):
            epoch_losses.append(avg_loss)
        
    # --- Calculate and log average epoch metrics ---
    avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        
    return {"loss": avg_epoch_loss}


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
