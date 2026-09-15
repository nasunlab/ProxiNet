import itertools

# --- Logging Setup (Get logger configured in main.py) ---
import logging
import os
import time
from typing import Dict, List, Optional

import dgl
import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.utils.data import TensorDataset, DataLoader
import wandb  # <-- Add wandb import

# Added for AMP and FusedAdam
# from torch.cuda.amp import GradScaler, autocast # Deprecated
from torch.amp import GradScaler, autocast  # Use torch.amp
from tqdm import tqdm

from spatiGNN.config.config import (
    BATCH_SIZE,
    DEVICE,
    LEARNING_RATE,
    L1_RATE,
    L2_RATE,
    NUM_EPOCHS,
    RESUME_TRAINING,
    START_EPOCH,
    USE_AMP,
    USE_TORCH_COMPILE,
    get_checkpoint_path,
    get_checkpoint_path_inference,
    GENE_2_GENE,
    USE_WEIGHT,
    MODEL_PATH,
    MERFISH_DIR,
    STARMAP_DIR,
    SLIDESEQ_DIR,
    TRAIN_WITH_INFERENCE,
)

from spatiGNN.training.evaluation import (
    compute_loss_coordinates,
    evaluate_embedder,
)

# --- Logging Setup ---
logger = logging.getLogger(__name__)  # Use logger instance
# --- End Logging Setup ---

# --- Import helpers AFTER logging is set up ---
from spatiGNN.utils.helpers import (
    get_feat_dict_on_device,
    load_checkpoint,
    load_inference_checkpoint,
    save_inference_checkpoint,
)


class Inferencer:
    """Inferencer class for graph neural network models."""
    
    def __init__(
        self,
        embedder: torch.nn.Module,
        model: torch.nn.Module,
        predictor: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        log_file: Optional[str] = None,
        wandb_run: Optional[
            wandb.sdk.wandb_run.Run
        ] = None,  # <-- Add wandb_run parameter
    ):
        """Initialize the inferencer.
        
        Args:
            embedder: Coordinates embedding model
            model: Graph neural network model
            predictor: Edge prediction model
            optimizer: Optimizer for model training (Optional, will default)
            log_file: Path to log file (Now primarily handled by logging module)
            wandb_run: Optional Weights & Biases run object for logging.
        
        """
        
        # --- Store wandb run object ---
        self.wandb_run = wandb_run
        # --- End store wandb run object ---
        
        self.embedder = embedder.to(DEVICE)
        self.model = model.to(DEVICE)
        self.predictor = predictor.to(DEVICE)
        
        logger.info("Initializing optimizer...")
        # --- Optimizer Setup (Conditional FusedAdam) ---
        # Create parameter iterator/list
        if TRAIN_WITH_INFERENCE:
            param_list = list(
                itertools.chain(self.model.parameters(), self.embedder.parameters())
            )
        else:
            param_list = list(itertools.chain(self.embedder.parameters()))
        
        # Use standard Adam
        if optimizer is None:
            self.optimizer = optim.Adam(param_list, lr=LEARNING_RATE, weight_decay=L2_RATE)
        else:
            self.optimizer = optimizer
        logger.info(
            f"Using standard torch.optim.Adam optimizer with LR: {LEARNING_RATE}",
        )
        # --- End Optimizer Setup ---

        # --- AMP GradScaler Setup ---
        # Initialize scaler BEFORE loading checkpoint   
        self.use_amp = USE_AMP
        self.scaler = GradScaler(enabled=self.use_amp)
        logger.info(f"AMP GradeScaler enabled: {self.scaler.is_enabled()}")
        # --- End GradScaler Setup ---
        
        # Use logger passed from main or get default logger
        self.log_file = log_file
        
        # Initialize start_epoch before loading checkpoint
        self.start_epoch = 0
        
        if not TRAIN_WITH_INFERENCE:
            # Load state into model, predictor, optimizer and scaler
            load_epoch = START_EPOCH
            checkpoint_path_to_load = get_checkpoint_path(load_epoch)
            _ = load_checkpoint(
                checkpoint_path_to_load,
                self.model,
                self.predictor,
                self.optimizer,
                self.scaler,
                DEVICE,
            )
        
        # Load checkpoint if resuming training
        logger.info("Resume training flag set to: {RESUME_TRAINING}")
        if RESUME_TRAINING:
            # Use the epoch specified in config to load the correct checkpoint
            load_epoch = START_EPOCH
            checkpoint_path_to_load = get_checkpoint_path_inference(load_epoch)
            logger.info(
                f"Attempting to resume training by loading checkpoint: {checkpoint_path_to_load}",
            )
            
            # Load state into embedder, optimizer, and scaler
            # load_checkpoint now returns the epoch number to start from (epoch saved + 1)
            loaded_epoch = load_inference_checkpoint(
                checkpoint_path_to_load,
                self.model,
                self.embedder,
                self.optimizer,
                self.scaler,
                DEVICE,
            )
            
            # Start from the next epoch after the loaded one
            self.start_epoch = (
                loaded_epoch
            )
        
        logger.info(f"Inferencer initialized. Starting from epoch {self.start_epoch + 1}")
    
    def train_epoch(
        self,
        graph: dgl.DGLHeteroGraph,
        dataset_key: str,  # Now expects single dataset key
        metadata: pd.DataFrame,  # Now expects DataFrame for the dataset_key
        groups: Dict[str, List[str]],  # Now expects dict for the dataset_key
        coordinates: pd.DataFrame,
    ) -> Dict[str, float]:
        """Train for one epoch on a specific graph.
        
        Args:
            graph: Heterogeneous graph for the current dataset/sample.
            dataset_key: Key identifying the graph/dataset sample (e.g., "merfish_Zhuang-ABCA-1001").
            metadata: DataFrame containing metadata relevant to this graph/dataset.
            groups: Dictionary mapping group identifiers within this graph.
            coordinates: DataFrame containing cooridantes of each cell.
        
        Returns:
            Dictionary containing training metrics for this graph.
        
        """
        self.embedder.train()        
        if TRAIN_WITH_INFERENCE:
            self.model.train()
            # Ensure graph features are on the correct device
            # This might be redundant if create_graph already does this
            graph = graph.to(DEVICE)
            features = get_feat_dict_on_device(graph, DEVICE)
        else:
            self.model.eval()
            with torch.no_grad():
                h = self.model(graph, graph.ndata["feat"])["cell"]
        
        all_pos_scores = []
        all_neg_scores = []
        losses = []
        
        # Generate batches for the current graph
        try:
            sorted_names = np.sort(np.asarray(groups, dtype="U"))
            sorted_indices = np.argsort(np.asarray(groups, dtype="U"))
            
            first_underscore_idx = dataset_key.find("_")
            labels = coordinates[coordinates["group_key"] == dataset_key[first_underscore_idx + 1:]][["x", "y"]].to_numpy() / 1000.0
            dataset = TensorDataset(torch.arange(len(labels)), torch.from_numpy(labels[sorted_indices]))
                                 
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
            
        except Exception as e:
            logger.error(
                f"Error during batch cells for {dataset_key}: {e}",
                exc_info=True,
            )
            # Return empty/default metrics if batching fails for this graph
            return {"loss": float("nan")}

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
        for batch_cells, batch_labels in loader:         
            # Ensure edge indices are tensors and on the correct device
            batch_cells, batch_labels = batch_cells.to(DEVICE), batch_labels.to(DEVICE)
            
            if TRAIN_WITH_INFERENCE:
                # --- AMP Autocast Modification ---
                # Temporarily disable autocast for the GNN model forward pass
                # to avoid FP16 issues with sparse operations in older DGL/PyTorch versions.
                with autocast(device_type=DEVICE.type, enabled=False):
                    # Forward pass through model in FP32
                    h_dict = self.model(graph, features)  # Pass the dict
                    h = h_dict["cell"]  # Extract the relevant tensor, now in FP32
            
            # Re-enable autocast (if scaler is enabled) for embedder and loss calculation
            with autocast(device_type=DEVICE.type, enabled=self.use_amp):
                # Get coordinates for cells (h is FP32, predictor might cast internally)
                batch_h = h[batch_cells]
                scores = self.embedder(batch_h)
 
                # Compute loss (inside autocast context
                loss = compute_loss_coordinates(scores, batch_labels.float())
                l1_norm_1 = sum(p.abs().sum() for p in self.model.parameters())
                l1_norm_2 = sum(p.abs().sum() for p in self.embedder.parameters())
                if TRAIN_WITH_INFERENCE:
                    loss += L1_RATE * (l1_norm_1 + l1_norm_2)
                else:
                    loss += L1_RATE * l1_norm_2
            # --- End Autocast Modification ---

            # --- Backward Error Logging ---
            try:
                # Backward pass with gradient scaling
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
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

        avg_loss = np.mean(losses) if losses else float("nan")
        
        return {"loss": avg_loss}
        
    def train(
        self,
        train_graphs: Dict[str, dgl.DGLHeteroGraph],
        val_graphs: Dict[str, dgl.DGLHeteroGraph],
        test_graphs: Dict[str, dgl.DGLHeteroGraph],
        metadata: Dict[str, pd.DataFrame],  # Nested dict structure from main
        groups: Dict[str, Dict[str, List[str]]],  # Nested dict structure from main
    ) -> None:
        """Train the model on multiple datasets/graphs.
        
        Args:
            train_graphs: Dictionary mapping combined dataset_group keys to training graphs.
            val_graphs: Dictionary mapping combined dataset_group keys to validation graphs.
            test_graphs: Dictionary mapping combined dataset_group keys to test graphs.
            metadata: Nested dict mapping dataset -> group -> metadata.
            groups: Nested dict mapping dataset -> group -> cell lists.
        
        """
        # Use the start_epoch determined during initialization
        logger.info(
            f"Starting training loop from epoch {self.start_epoch + 1} up to {NUM_EPOCHS}",
        )

        # --- Placeholder for best validation metric tracking ---
        best_val_metric = float("inf")  # Or float('inf') if lower is better
        epochs_no_improve = 0
        patience = 50 # Example: Stop after 10 epochs with no improvement
        # --- End Placeholder ---

        try:
            # --- Use logger ---
            logger.info(f"Start training from epoch {self.start_epoch + 1}...")
            train_losses = []
            val_losses = []

            # --- Wrap epoch loop with tqdm ---
            epoch_iterator = tqdm(range(self.start_epoch, NUM_EPOCHS), desc="Epochs")
            for epoch in epoch_iterator:
                # --- End tqdm wrap ---
                logger.info(f"--- Starting Epoch {epoch + 1}/{NUM_EPOCHS} ---")
                epoch_start_time = time.time()
                epoch_losses = []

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
                    desc=f"Epoch {epoch + 1} Training",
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
                            dataset_key = "unknown"
                            group_key = graph_key
                            logger.warning(
                                f"Could not parse dataset_key and group_key from combined key: {graph_key}. Using fallback.",
                            )

                        # Access the nested data using the parsed keys
                        meta = metadata.get(dataset_key)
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

                    # --- Run training step for one graph ---
                    train_metrics = self.train_epoch(
                        graph,
                        graph_key,
                        meta,
                        group_data,
                        coordinates,
                    )

                    # Collect metrics
                    if not np.isnan(train_metrics["loss"]):
                        epoch_losses.append(train_metrics["loss"])

                    # Update graph progress bar description (optional)
                    graph_iterator.set_postfix(
                        loss=f"{train_metrics['loss']:.4f}",
                    )
                # --- End Training phase for epoch ---

                # --- Calculate and log average epoch metrics ---
                avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
                train_losses.append(avg_epoch_loss)
                epoch_end_time = time.time()
                logger.info(
                    f"Epoch {epoch + 1} Train Summary | Loss: {avg_epoch_loss:.4f}, Time: {epoch_end_time - epoch_start_time:.2f}s",
                )

                # --- Wandb Logging (Train Epoch Summary) ---
                if self.wandb_run:
                    self.wandb_run.log(
                        {
                            "train/avg_epoch_loss": avg_epoch_loss,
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

                    evaluate_metrics = evaluate_embedder(
                        self.embedder,
                        self.model,
                        val_graphs,  # Use validation graphs
                        metadata,
                        groups,
                        DEVICE,
                        BATCH_SIZE,
                    )
                    
                    # Collect metrics
                    avg_val_loss = evaluate_metrics["loss"]
                    val_losses.append(avg_val_loss)
                    
                    eval_end_time = time.time()
                    logger.info(
                        f"Epoch {epoch + 1} Val Summary | Loss: {avg_val_loss:.4f}, Time: {eval_end_time - eval_start_time:.2f}s",
                    )

                    # --- Wandb Logging (Validation Epoch Summary) ---
                    if self.wandb_run:
                        self.wandb_run.log(
                            {
                                "val/avg_epoch_loss": avg_val_loss,
                                "epoch": epoch + 1,  # Log 1-based epoch number
                            }
                        )
                    # --- End Wandb Logging ---

                    # --- Early Stopping Check (Example using AUPR) ---
                    current_val_metric = (
                        avg_val_loss
                    )
                    if current_val_metric < best_val_metric:
                        best_val_metric = current_val_metric
                        epochs_no_improve = 0
                        # Optionally save the best model checkpoint here
                        best_checkpoint_path = get_checkpoint_path_inference("best")
                        save_inference_checkpoint(
                            best_checkpoint_path,
                            epoch + 1,
                            self.model,
                            self.embedder,
                            self.optimizer,
                            self.scaler,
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

                # Update main epoch progress bar description
                epoch_iterator.set_postfix(
                    loss=f"{avg_epoch_loss:.4f}",
                    val_loss=f"{avg_val_loss:.4f}",
                )
                
                # Export training and validation curves
                if (epoch + 1) % 10 == 0:
                    if GENE_2_GENE == True:
                        tag_1 = "g2g"
                    else:
                        tag_1 = "no_g2g"
                    if USE_WEIGHT == True:
                        tag_2 = "_w"
                    else:
                        tag_2 = ""
                    np.save(os.path.join(MODEL_PATH, f"train_inference_losses_{tag_1}{tag_2}.npy"), train_losses)
                    np.save(os.path.join(MODEL_PATH, f"validation_inference_losses_{tag_1}{tag_2}.npy"), val_losses)
            
                    import matplotlib.pyplot as plt
                    fig = plt.figure()
                    plt.plot(np.arange(len(train_losses)), train_losses, color="b", label="Train")
                    plt.plot(np.arange(len(val_losses)), val_losses, color="r", label="Validation")
                    plt.xlabel("Epochs")
                    plt.ylabel("Losses")
                    plt.savefig(os.path.join(MODEL_PATH, f"training_validation_inference_losses_{tag_1}{tag_2}.png"), dpi=600)

            logger.info("--- Training Finished ---")
                          
            # --- Final Test Evaluation (after training loop) ---
            if test_graphs:
                logger.info("--- Starting Final Test Evaluation ---")
                # Ensure embedder are in eval mode
                self.embedder.eval()
                self.model.eval()
                # Use the evaluation function
                test_metrics = evaluate_embedder(
                    self.embedder,
                    self.model,
                    test_graphs,
                    metadata,
                    groups,
                    DEVICE,
                    BATCH_SIZE,
                )
                
                # Collect metrics
                test_loss = test_metrics["loss"]
                
                logger.info(
                    f"Final Test Summary | Loss: {test_loss:.4f}"
                )
                # --- Wandb Logging (Final Test Summary) ---
                if self.wandb_run:
                    self.wandb_run.summary["test/final_loss"] = test_loss
                    logger.info("Logged final test metrics to wandb summary.")
                # --- End Wandb Logging ---
            else:
                logger.info("No test graphs provided. Skipping final test evaluation.")
            # --- End Final Test Evaluation ---

        except KeyboardInterrupt:
            logger.warning("Training interrupted by user.")
            # Optionally save a final checkpoint on interruption
            checkpoint_path = get_checkpoint_path_inference("interrupted")
            save_inference_checkpoint(checkpoint_path, epoch, self.model, self.embedder, self.optimizer, self.scaler)
            logger.info(f"Interim checkpoint saved to {checkpoint_path}")
        except Exception as e:
            logger.critical(
                f"An unexpected error occurred during training: {e}",
                exc_info=True,
            )
            # Potentially save checkpoint before exiting due to error
            checkpoint_path = get_checkpoint_path_inference("error")
            save_inference_checkpoint(checkpoint_path, epoch, self.model, self.embedder, self.optimizer, self.scaler)
            logger.info(f"Error checkpoint saved to {checkpoint_path}")
        finally:
            # Clean up resources if needed (e.g., close files)
            pass
