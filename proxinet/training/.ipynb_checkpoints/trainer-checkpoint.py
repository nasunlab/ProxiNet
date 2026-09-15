"""Trainer class for graph neural network models."""

import itertools

# --- Logging Setup (Get logger configured in main.py) ---
import logging
import time
from typing import Dict, List, Optional

import dgl
import numpy as np
import pandas as pd
import torch
from torch import optim
import wandb  # <-- Add wandb import

# Added for AMP and FusedAdam
# from torch.cuda.amp import GradScaler, autocast # Deprecated
from torch.amp import GradScaler, autocast  # Use torch.amp
from tqdm import tqdm

from spatiGNN.config.config import (
    BATCH_SIZE,
    DEVICE,
    LEARNING_RATE,
    NUM_EPOCHS,
    RESUME_TRAINING,
    START_EPOCH,
    USE_AMP,
    USE_TORCH_COMPILE,
    get_checkpoint_path,
)

# NOTE: Moved helpers import down to avoid potential circular dependencies if helpers needs logging
# from spatiGNN.utils.helpers import (
#     batch_negative_edge,
#     create_graph,
#     save_checkpoint,
#     load_checkpoint,
# )
from spatiGNN.training.evaluation import (
    compute_auc,
    compute_loss,
    evaluate_model,
)

logger = logging.getLogger(__name__)  # Use logger instance
# --- End Logging Setup ---

# --- Import helpers AFTER logging is set up ---
from spatiGNN.utils.helpers import (
    batch_negative_edge,
    get_feat_dict_on_device,
    load_checkpoint,
    save_checkpoint,
)


class Trainer:
    """Trainer class for graph neural network models."""

    def __init__(
        self,
        model: torch.nn.Module,
        predictor: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        log_file: Optional[str] = None,  # Keep log_file arg for compatibility if needed
        wandb_run: Optional[
            wandb.sdk.wandb_run.Run
        ] = None,  # <-- Add wandb_run parameter
    ):
        """Initialize the trainer.

        Args:
            model: Graph neural network model
            predictor: Edge prediction model
            optimizer: Optimizer for model training (Optional, will default)
            log_file: Path to log file (Now primarily handled by logging module)
            wandb_run: Optional Weights & Biases run object for logging.

        """
        # --- Store wandb run object ---
        self.wandb_run = wandb_run
        # --- End store wandb run object ---

        # --- Conditionally Apply torch.compile ---
        if USE_TORCH_COMPILE:
            # Check PyTorch version >= 2.0
            torch_major_version = int(torch.__version__.split(".")[0])
            if torch_major_version >= 2:
                logger.info(
                    "Attempting to apply torch.compile to model and predictor...",
                )
                try:
                    # Use mode="reduce-overhead" for potentially faster compile times
                    compiled_model = torch.compile(
                        model.to(DEVICE),
                        mode="reduce-overhead",
                    )
                    compiled_predictor = torch.compile(
                        predictor.to(DEVICE),
                        mode="reduce-overhead",
                    )
                    self.model = compiled_model
                    self.predictor = compiled_predictor
                    logger.info("torch.compile applied successfully.")
                except Exception as e:
                    logger.warning(
                        f"torch.compile failed: {e}. Using original models.",
                        exc_info=True,
                    )
                    self.model = model.to(DEVICE)
                    self.predictor = predictor.to(DEVICE)
            else:
                logger.warning(
                    f"PyTorch version {torch.__version__} < 2.0. Skipping torch.compile.",
                )
                self.model = model.to(DEVICE)
                self.predictor = predictor.to(DEVICE)
        else:
            logger.info("torch.compile is disabled via config. Using original models.")
            self.model = model.to(DEVICE)
            self.predictor = predictor.to(DEVICE)
        # --- End torch.compile ---

        logger.info("Initializing optimizer...")
        # --- Optimizer Setup (Conditional FusedAdam) ---
        # Create parameter iterator/list
        # Store as a list immediately to avoid exhaustion issues
        param_list = list(
            itertools.chain(self.model.parameters(), self.predictor.parameters()),
        )

        # Use standard Adam
        if optimizer is None:
            self.optimizer = optim.Adam(param_list, lr=LEARNING_RATE)  # Use the list
        else:
            self.optimizer = optimizer
        logger.info(
            f"Using standard torch.optim.Adam optimizer with LR: {LEARNING_RATE}",
        )
        # --- End Optimizer Setup ---

        # --- AMP GradScaler Setup ---
        # Initialize scaler BEFORE loading checkpoint
        self.use_amp = USE_AMP  # Or determine based on DEVICE.type == 'cuda' and config
        self.scaler = GradScaler(enabled=self.use_amp)
        logger.info(f"AMP GradScaler enabled: {self.scaler.is_enabled()}")
        # --- End GradScaler Setup ---

        # Use logger passed from main or get default logger
        self.log_file = log_file  # Keep for potential direct logging if needed, but prefer logging module

        # Initialize start_epoch before loading checkpoint
        self.start_epoch = 0

        # Load checkpoint if resuming training
        logger.info(f"Resume training flag set to: {RESUME_TRAINING}")
        if RESUME_TRAINING:
            # Use the epoch specified in config to load the correct checkpoint
            # Note: START_EPOCH in config usually means the epoch *to start from*,
            # so we load the checkpoint saved *after* START_EPOCH-1 completed.
            # However, current get_model_paths uses START_EPOCH directly.
            # Let's assume START_EPOCH means the epoch number *to load*.
            load_epoch = START_EPOCH
            checkpoint_path_to_load = get_checkpoint_path(load_epoch)
            logger.info(
                f"Attempting to resume training by loading checkpoint: {checkpoint_path_to_load}",
            )

            # Load state into model, predictor, optimizer, and scaler
            # load_checkpoint now returns the epoch number to start from (epoch saved + 1)
            loaded_epoch = load_checkpoint(
                checkpoint_path_to_load,
                self.model,
                self.predictor,
                self.optimizer,
                self.scaler,
                DEVICE,
            )
            # Start from the next epoch after the loaded one
            self.start_epoch = (
                loaded_epoch  # load_checkpoint returns the epoch number saved
            )

        logger.info(f"Trainer initialized. Starting from epoch {self.start_epoch + 1}")

    def train_epoch(
        self,
        graph: dgl.DGLHeteroGraph,
        dataset_key: str,  # Now expects single dataset key
        edges_2_from: List[int],  # Now expects list for the dataset_key
        edges_2_to: List[int],  # Now expects list for the dataset_key
        edges_dict: Dict[int, List[int]],  # Now expects dict for the dataset_key
        metadata: pd.DataFrame,  # Now expects DataFrame for the dataset_key
        groups: Dict[str, List[str]],  # Now expects dict for the dataset_key
        # Removed dictionary wrappings for args based on how train() calls it
    ) -> Dict[str, float]:
        """Train for one epoch on a specific graph.

        Args:
            graph: Heterogeneous graph for the current dataset/sample.
            dataset_key: Key identifying the graph/dataset sample (e.g., "merfish_Zhuang-ABCA-1001").
            edges_2_from: Source node indices for this graph.
            edges_2_to: Target node indices for this graph.
            edges_dict: Adjacency list for this graph.
            metadata: DataFrame containing metadata relevant to this graph/dataset.
            groups: Dictionary mapping group identifiers within this graph.

        Returns:
            Dictionary containing training metrics for this graph.

        """
        self.model.train()
        self.predictor.train()

        all_pos_scores = []
        all_neg_scores = []
        losses = []

        # Ensure graph features are on the correct device
        # This might be redundant if create_graph already does this
        graph = graph.to(DEVICE)
        # features = graph.ndata["feat"].to(DEVICE) # Make sure features are on device <-- OLD: Causes AttributeError for HeteroGraph
        features = get_feat_dict_on_device(
            graph,
            DEVICE,
        )  # <-- NEW: Use helper for HeteroGraph

        # Generate batches for the current graph
        # batch_negative_edge might need adjustment if it expects dataset dicts
        # Assuming batch_negative_edge works with a single graph and its associated data
        try:
            # --- Wrap lists into dicts for batch_negative_edge ---
            wrapped_from = {dataset_key: edges_2_from}
            wrapped_to = {dataset_key: edges_2_to}
            wrapped_dict = {dataset_key: edges_dict}
            wrapped_groups = {dataset_key: groups}
            # --- End wrapping ---

            pos_u, pos_v, neg_u, neg_v = batch_negative_edge(
                graph,
                dataset_key,  # Pass the specific key/name if needed by batch_negative_edge logic
                BATCH_SIZE,
                # edges_2_from, # Pass lists directly <-- OLD
                # edges_2_to,
                # edges_dict,
                # metadata, # Pass DataFrame directly
                # groups, # Pass dict directly
                wrapped_from,  # <-- NEW: Pass wrapped dicts
                wrapped_to,
                wrapped_dict,
                metadata,  # metadata is already a DataFrame, no need to wrap
                wrapped_groups,
            )
        except Exception as e:
            logger.error(
                f"Error during batch_negative_edge for {dataset_key}: {e}",
                exc_info=True,
            )
            # Return empty/default metrics if batching fails for this graph
            return {"loss": float("nan"), "accuracy": 0.0, "aupr": 0.0}

        # --- Minibatch Logging (Before model forward pass) ---
        # Check if DEBUG is enabled
        if logger.isEnabledFor(logging.DEBUG):
            # Ensure features is a dictionary and contains expected keys
            cell_shape = (
                features.get("cell", torch.empty(0)).shape
                if isinstance(features, dict)
                else "N/A"
            )
            gene_shape = (
                features.get("gene", torch.empty(0)).shape
                if isinstance(features, dict)
                else "N/A"
            )
            logging.debug(
                "[%s] graph n_cell=%s  n_gene=%s  feats_cell=%s  feats_gene=%s",
                dataset_key,
                str(graph.number_of_nodes("cell")),
                str(graph.number_of_nodes("gene")),
                str(cell_shape),
                str(gene_shape),
            )
        # --- End Minibatch Logging ---

        # ******** ADD DTYPE LOGGING BEFORE MODEL CALL ********
        if logger.isEnabledFor(logging.DEBUG):
            gene_feat_dtype = (
                features.get("gene", torch.empty(0)).dtype
                if isinstance(features, dict)
                else "N/A"
            )
            cell_feat_dtype = (
                features.get("cell", torch.empty(0)).dtype
                if isinstance(features, dict)
                else "N/A"
            )
            logging.debug(
                f"Before model call: features['gene'].dtype={gene_feat_dtype}, features['cell'].dtype={cell_feat_dtype}",
            )
        # ******** END DTYPE LOGGING ********

        # Train on batches
        for p_u, p_v, n_u, n_v in zip(pos_u, pos_v, neg_u, neg_v):
            # Ensure edge indices are tensors and on the correct device
            # These should already be torch.long from batch_negative_edge changes
            p_u, p_v = p_u.to(DEVICE), p_v.to(DEVICE)
            n_u, n_v = n_u.to(DEVICE), n_v.to(DEVICE)
            # Double check dtype just in case - REMOVED redundant tensor creation
            # p_u, p_v = torch.tensor(p_u, dtype=torch.long, device=DEVICE), torch.tensor(p_v, dtype=torch.long, device=DEVICE)
            # n_u, n_v = torch.tensor(n_u, dtype=torch.long, device=DEVICE), torch.tensor(n_v, dtype=torch.long, device=DEVICE)

            # --- AMP Autocast Modification ---
            # Temporarily disable autocast for the GNN model forward pass
            # to avoid FP16 issues with sparse operations in older DGL/PyTorch versions.
            with autocast(device_type=DEVICE.type, enabled=False):
                # Forward pass through model in FP32
                h_dict = self.model(graph, features)  # Pass the dict
                h = h_dict["cell"]  # Extract the relevant tensor, now in FP32

            # Re-enable autocast (if scaler is enabled) for predictor and loss calculation
            with autocast(device_type=DEVICE.type, enabled=self.use_amp):
                # Get embeddings for positive edges (h is FP32, predictor might cast internally)
                h_p_u = h[p_u]
                h_p_v = h[p_v]
                pos_score = self.predictor(h_p_u, h_p_v)

                # Get embeddings for negative edges
                h_n_u = h[n_u]
                h_n_v = h[n_v]
                neg_score = self.predictor(h_n_u, h_n_v)

                # Compute loss (inside autocast context)
                loss = compute_loss(pos_score, neg_score)
            # --- End Autocast Modification ---

            # --- Backward Error Logging ---
            try:
                # Backward pass with gradient scaling
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                # Gradient clipping (optional, but can help stability)
                # self.scaler.unscale_(self.optimizer) # Unscale before clipping
                # torch.nn.utils.clip_grad_norm_(itertools.chain(self.model.parameters(), self.predictor.parameters()), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            except RuntimeError as e:
                if "setStorage" in str(e) or "zero-strided" in str(e):
                    last_h_cell_shape = (
                        h.get("cell", None).shape
                        if isinstance(h, dict) and "cell" in h
                        else None
                    )
                    last_h_cell_stride = (
                        h.get("cell", None).stride()
                        if isinstance(h, dict)
                        and "cell" in h
                        and hasattr(h["cell"], "stride")
                        else None
                    )
                    # Check if loss is finite
                    loss_finite = (
                        torch.isfinite(loss).item() if loss is not None else "N/A"
                    )
                    logging.exception(
                        "Backward failed: loss=%f  graph_key=%s  last_h_cell=%s  stride=%s  "  # Added graph key
                        "grad_ok=%s",
                        loss.item() if loss is not None else float("nan"),
                        dataset_key,  # Log the specific graph key causing the error
                        last_h_cell_shape,  # Log shape of h['cell'] if available
                        last_h_cell_stride,  # Log stride of h['cell'] if available
                        loss_finite,
                    )
                    # Potentially log other relevant info like h['gene'] etc.
                raise  # Re-raise the exception after logging
            # --- End Backward Error Logging ---

            # Collect metrics (use scores before potential sigmoid for stability if needed)
            losses.append(loss.item())
            # Use sigmoid scores for AUC calculation if compute_auc expects probabilities
            pos_score_prob = torch.sigmoid(pos_score)
            neg_score_prob = torch.sigmoid(neg_score)
            all_pos_scores.append(pos_score_prob.cpu().detach().numpy())
            all_neg_scores.append(neg_score_prob.cpu().detach().numpy())

        # Concatenate scores after the loop for efficiency
        if not all_pos_scores or not all_neg_scores:
            logger.warning(
                f"No positive or negative scores collected for graph {dataset_key}. Skipping AUC calculation.",
            )
            accuracy, aupr = 0.0, 0.0  # Or handle as appropriate
        else:
            all_pos = np.concatenate(all_pos_scores)
            all_neg = np.concatenate(all_neg_scores)
            # Compute epoch metrics
            accuracy, aupr = compute_auc(all_pos, all_neg)

        avg_loss = np.mean(losses) if losses else float("nan")
        return {"loss": avg_loss, "accuracy": accuracy, "aupr": aupr}

    def train(
        self,
        train_graphs: Dict[str, dgl.DGLHeteroGraph],
        val_graphs: Dict[str, dgl.DGLHeteroGraph],  # Add val_graphs
        test_graphs: Dict[str, dgl.DGLHeteroGraph],
        edges_2_from: Dict[
            str,
            Dict[str, List[int]],
        ],  # Nested dict structure from main
        edges_2_to: Dict[str, Dict[str, List[int]]],  # Nested dict structure from main
        edges_dict: Dict[
            str,
            Dict[str, Dict[int, List[int]]],
        ],  # Nested dict structure from main
        metadata: Dict[str, pd.DataFrame],  # Nested dict structure from main
        groups: Dict[str, Dict[str, List[str]]],  # Nested dict structure from main
    ) -> None:
        """Train the model on multiple datasets/graphs.

        Args:
            train_graphs: Dictionary mapping combined dataset_group keys to training graphs.
            val_graphs: Dictionary mapping combined dataset_group keys to validation graphs.
            test_graphs: Dictionary mapping combined dataset_group keys to test graphs.
            edges_2_from: Nested dict mapping dataset -> group -> source node indices.
            edges_2_to: Nested dict mapping dataset -> group -> target node indices.
            edges_dict: Nested dict mapping dataset -> group -> adjacency lists.
            metadata: Nested dict mapping dataset -> group -> metadata.
            groups: Nested dict mapping dataset -> group -> cell lists.

        """
        # Use the start_epoch determined during initialization
        logger.info(
            f"Starting training loop from epoch {self.start_epoch + 1} up to {NUM_EPOCHS}",
        )

        # --- Placeholder for best validation metric tracking ---
        best_val_metric = 0.0  # Or float('inf') if lower is better
        epochs_no_improve = 0
        patience = 10  # Example: Stop after 10 epochs with no improvement
        # --- End Placeholder ---

        try:
            # --- Use logger ---
            logger.info(f"Start training from epoch {self.start_epoch + 1}...")

            # --- Wrap epoch loop with tqdm ---
            epoch_iterator = tqdm(range(self.start_epoch, NUM_EPOCHS), desc="Epochs")
            for epoch in epoch_iterator:
                # --- End tqdm wrap ---
                logger.info(f"--- Starting Epoch {epoch + 1}/{NUM_EPOCHS} ---")
                epoch_start_time = time.time()
                epoch_losses = []
                epoch_accuracies = []
                epoch_auprs = []

                # --- Log epoch start to wandb ---
                if self.wandb_run:
                    self.wandb_run.log({"epoch": epoch + 1})  # Log 1-based epoch
                # --- End wandb log ---

                # --- Training phase for the current epoch ---
                # Shuffle the keys to process graphs in a different order each epoch
                shuffled_train_keys = list(train_graphs.keys())
                np.random.shuffle(shuffled_train_keys)
                logger.info(
                    f"Processing {len(shuffled_train_keys)} training graphs for epoch {epoch + 1}...",
                )

                # --- Wrap graph loop with tqdm (leave=False) ---
                graph_iterator = tqdm(
                    shuffled_train_keys,
                    desc=f"Epoch {epoch+1} Training",
                    leave=False,
                )
                for graph_key in graph_iterator:
                    # --- End tqdm wrap ---
                    graph = train_graphs[graph_key]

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
                        edge_dict = edges_dict.get(dataset_key, {}).get(group_key)
                        meta = metadata.get(
                            dataset_key,
                        )  # Metadata might be per dataset
                        group_data = groups.get(dataset_key, {}).get(group_key)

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

                    # --- Run training step for one graph ---
                    train_metrics = self.train_epoch(
                        graph,
                        graph_key,  # Pass the combined key or specific part if needed
                        edge_from,
                        edge_to,
                        edge_dict,
                        meta,
                        group_data,
                    )

                    # Collect metrics
                    if not np.isnan(train_metrics["loss"]):
                        epoch_losses.append(train_metrics["loss"])
                    epoch_accuracies.append(train_metrics["accuracy"])
                    epoch_auprs.append(train_metrics["aupr"])

                    # Update graph progress bar description (optional)
                    graph_iterator.set_postfix(
                        loss=f"{train_metrics['loss']:.4f}",
                        acc=f"{train_metrics['accuracy']:.3f}",
                    )
                # --- End Training phase for epoch ---

                # --- Calculate and log average epoch metrics ---
                avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
                avg_epoch_acc = np.mean(epoch_accuracies) if epoch_accuracies else 0.0
                avg_epoch_aupr = np.mean(epoch_auprs) if epoch_auprs else 0.0
                epoch_end_time = time.time()
                logger.info(
                    f"Epoch {epoch + 1} Train Summary | Loss: {avg_epoch_loss:.4f}, Acc: {avg_epoch_acc:.3f}, AUPR: {avg_epoch_aupr:.3f}, Time: {epoch_end_time - epoch_start_time:.2f}s",
                )

                # --- Wandb Logging (Train Epoch Summary) ---
                if self.wandb_run:
                    self.wandb_run.log(
                        {
                            "train/avg_epoch_loss": avg_epoch_loss,
                            "train/avg_epoch_acc": avg_epoch_acc,  # Using accuracy from compute_auc
                            "train/avg_epoch_aupr": avg_epoch_aupr,
                            "epoch": epoch + 1,  # Log 1-based epoch number
                        }
                    )
                # --- End Wandb Logging ---

                # --- Evaluation phase (on validation set) ---
                # Evaluate every epoch or less frequently based on desired frequency
                # if (epoch + 1) % EVAL_FREQ == 0 or epoch == NUM_EPOCHS - 1:
                if val_graphs:  # Only evaluate if val_graphs exist
                    logger.info(f"--- Starting Validation for Epoch {epoch + 1} ---")
                    eval_start_time = time.time()

                    avg_val_loss, avg_val_acc, avg_val_aupr = evaluate_model(
                        self.model,
                        self.predictor,
                        val_graphs,  # Use validation graphs
                        edges_2_from,
                        edges_2_to,
                        edges_dict,
                        metadata,
                        groups,
                        DEVICE,
                        BATCH_SIZE,
                    )
                    eval_end_time = time.time()
                    logger.info(
                        f"Epoch {epoch + 1} Val Summary | Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.3f}, AUPR: {avg_val_aupr:.3f}, Time: {eval_end_time - eval_start_time:.2f}s",
                    )

                    # --- Wandb Logging (Validation Epoch Summary) ---
                    if self.wandb_run:
                        self.wandb_run.log(
                            {
                                "val/avg_epoch_loss": avg_val_loss,
                                "val/avg_epoch_acc": avg_val_acc,
                                "val/avg_epoch_aupr": avg_val_aupr,
                                "epoch": epoch + 1,  # Log 1-based epoch number
                            }
                        )
                    # --- End Wandb Logging ---

                    # --- Early Stopping Check (Example using AUPR) ---
                    current_val_metric = (
                        avg_val_aupr  # Choose metric (e.g., AUPR, -Loss)
                    )
                    if current_val_metric > best_val_metric:
                        best_val_metric = current_val_metric
                        epochs_no_improve = 0
                        # Optionally save the best model checkpoint here
                        best_checkpoint_path = get_checkpoint_path("best")
                        save_checkpoint(
                            epoch + 1,
                            self.model,
                            self.predictor,
                            self.optimizer,
                            self.scaler,
                            best_checkpoint_path,
                        )
                        logger.info(
                            f"New best validation metric ({best_val_metric:.4f}). Saved best model checkpoint.",
                        )
                    else:
                        epochs_no_improve += 1
                        logger.info(
                            f"Validation metric did not improve for {epochs_no_improve} epochs.",
                        )

                    if epochs_no_improve >= patience:
                        logger.warning(
                            f"Early stopping triggered after {patience} epochs without validation improvement.",
                        )
                        break  # Exit the epoch loop
                    # --- End Early Stopping Check ---

                else:
                    logger.warning(
                        "No validation graphs provided. Skipping validation step.",
                    )
                # --- End Evaluation phase ---

                # --- Save Checkpoint (Regularly, e.g., every epoch) ---
                checkpoint_path = get_checkpoint_path(epoch + 1)
                save_checkpoint(
                    epoch + 1,
                    self.model,
                    self.predictor,
                    self.optimizer,
                    self.scaler,
                    checkpoint_path,
                )
                # Keep logging regular saves, but best model is saved separately if desired
                logger.info(
                    f"Checkpoint saved for epoch {epoch + 1} to {checkpoint_path}",
                )
                # --- End Checkpoint Save ---

                # Update main epoch progress bar description
                epoch_iterator.set_postfix(
                    loss=f"{avg_epoch_loss:.4f}",
                    acc=f"{avg_epoch_acc:.3f}",
                    aupr=f"{avg_epoch_aupr:.3f}",
                    val_aupr=f"{avg_val_aupr:.3f}",
                )

            logger.info("--- Training Finished ---")

            # --- Final Test Evaluation (after training loop) ---
            if test_graphs:
                logger.info("--- Starting Final Test Evaluation ---")
                # Ensure model/predictor are in eval mode
                self.model.eval()
                self.predictor.eval()
                # Use the evaluation function
                test_loss, test_acc, test_aupr = evaluate_model(
                    self.model,
                    self.predictor,
                    test_graphs,
                    edges_2_from,  # Pass the full nested dicts
                    edges_2_to,
                    edges_dict,
                    metadata,
                    groups,
                    DEVICE,
                    BATCH_SIZE,
                )
                logger.info(
                    f"Final Test Summary | Loss: {test_loss:.4f}, Acc: {test_acc:.3f}, AUPR: {test_aupr:.3f}"
                )
                # --- Wandb Logging (Final Test Summary) ---
                if self.wandb_run:
                    self.wandb_run.summary["test/final_loss"] = test_loss
                    self.wandb_run.summary["test/final_acc"] = test_acc
                    self.wandb_run.summary["test/final_aupr"] = test_aupr
                    logger.info("Logged final test metrics to wandb summary.")
                # --- End Wandb Logging ---
            else:
                logger.info("No test graphs provided. Skipping final test evaluation.")
            # --- End Final Test Evaluation ---

        except KeyboardInterrupt:
            logger.warning("Training interrupted by user.")
            # Optionally save a final checkpoint on interruption
            # checkpoint_path = get_checkpoint_path("interrupted")
            # save_checkpoint(epoch, self.model, self.predictor, self.optimizer, self.scaler, checkpoint_path)
            # logger.info(f"Interim checkpoint saved to {checkpoint_path}")
        except Exception as e:
            logger.critical(
                f"An unexpected error occurred during training: {e}",
                exc_info=True,
            )
            # Potentially save checkpoint before exiting due to error
            # checkpoint_path = get_checkpoint_path("error")
            # save_checkpoint(epoch, self.model, self.predictor, self.optimizer, self.scaler, checkpoint_path)
            # logger.info(f"Error checkpoint saved to {checkpoint_path}")
        finally:
            # Clean up resources if needed (e.g., close files)
            pass
