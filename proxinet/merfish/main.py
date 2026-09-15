"""Main script for training graph neural network models."""

import os
import torch
import warnings
import pandas as pd
from typing import Dict, Tuple, List
import logging  # Added logging
import random  # Added for seeding
import numpy as np  # Added for seeding
import dgl  # Added for seeding
from tqdm import tqdm
import dgl.backend.pytorch.sparse as dgl_sparse
import psutil  # Added for logging
import platform  # Added for logging
from dgl.nn.pytorch.conv import SAGEConv  # Added for hook
import time  # Added for timing
import wandb  # <-- Add wandb import

# Enable deterministic behavior
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from ..config.config import (
    DEVICE,
    HIDDEN_FEATURES,
    GENE_2_GENE,
    FULL_GENE,
    LOG_DIR,
    get_log_file,
    RANDOM_SEED,  # Import the seed
    MERFISH_DIR,  # Ensure MERFISH_DIR is imported here
    STARMAP_DIR,  # Ensure STARMAP_DIR is imported here
    SLIDESEQ_DIR,  # Ensure SLIDESEQ_DIR is imported here
    LOGGING_LEVEL,  # Import the logging level
    LEARNING_RATE,  # Import the learning rate
    NUM_EPOCHS,  # Import the number of epochs
    TRAIN,
    TRAIN_WITH_INFERENCE,
    # TRAIN_WITH_IMPUTATION,
    # CELL_TYPE,
)
from ..utils.data_processing import (
    load_total_genes,
    load_cell_connected_genes,
    load_gene_pairs,
    load_bad_genes,
    process_merfish_data,
    # process_starmap_data, # Remove starmap
    # process_slideseq_data, # Remove slideseq
    load_expression_data,
    prepare_graph_data,
    get_sliced_expression_path,  # Import the generalized helper
)
from ..models.graphsage import GraphSAGE, GraphSAGE_gc, GraphSAGE_imp
from ..models.predictors import MLPPredictor, DotPredictor
from ..models.embedder import Embedder
from ..models.classifier import Classifier
from ..training.trainer import Trainer
from ..training.inferencer import Inferencer
from ..training.imputer import Imputer
from ..utils.helpers import create_graph

# --- Define Cache Paths --- NEW CACHING STRATEGY ---
# Base directory for caching graphs within the merfish data folder
if FULL_GENE == False:
    BASE_CACHE_DIR = os.path.join(MERFISH_DIR, "graph_cache")
else:
    BASE_CACHE_DIR = os.path.join(MERFISH_DIR, "graph_cache_full")
TRAIN_CACHE_DIR = os.path.join(BASE_CACHE_DIR, "train")
TEST_CACHE_DIR = os.path.join(BASE_CACHE_DIR, "test")
VAL_CACHE_DIR = os.path.join(BASE_CACHE_DIR, "val")  # Define VAL_CACHE_DIR

# Create cache directories if they don't exist
os.makedirs(TRAIN_CACHE_DIR, exist_ok=True)
os.makedirs(TEST_CACHE_DIR, exist_ok=True)
os.makedirs(VAL_CACHE_DIR, exist_ok=True)  # Create VAL_CACHE_DIR

CACHE_SUFFIX = "g2g" if GENE_2_GENE else "no_g2g"
# --- End Cache Paths ---

# --- Logging Setup ---
log_file_path = os.path.join(LOG_DIR, get_log_file())
logging.basicConfig(
    level=LOGGING_LEVEL,  # Keep default level INFO, can be changed via args/config
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file_path),
        logging.StreamHandler(),  # Log to console as well
    ],
)
# --- End Logging Setup ---


# --- Reproducibility Setup ---
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    # Ensure deterministic behavior
    # Note: Setting deterministic algorithms can impact performance.
    # It might also require specific versions of CUDA.
    # Check PyTorch documentation for details: https://pytorch.org/docs/stable/notes/randomness.html
    torch.use_deterministic_algorithms(True)
    # Set environment variable for CUDA determinism (optional, might be needed for full reproducibility)
    # os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8" # Example, consult docs
    logging.info(f"Set random seed to {seed} and enabled deterministic algorithms.")


set_seed(RANDOM_SEED)
# --- End Reproducibility Setup ---

# --- Wandb Initialization ---
# Initialize a new wandb run
# Replace 'spatiGNN-merfish' with your desired project name
# You might want to add entity='your_wandb_username_or_team'
try:
    run = wandb.init(
        project="spatiGNN-merfish",
        config={
            "learning_rate": LEARNING_RATE,  # Placeholder - Add LR from config or args
            "architecture": "GraphSAGE" if not GENE_2_GENE else "GraphSAGE_gc",
            "dataset": "MERFISH",
            "epochs": NUM_EPOCHS,  # Placeholder - Add epochs from config or args
            "batch_size": None,  # Placeholder - Add batch_size from config or args
            "hidden_features": HIDDEN_FEATURES,
            "gene_2_gene": GENE_2_GENE,
            "random_seed": RANDOM_SEED,
            "device": str(DEVICE),  # Log device as string
            # Add other hyperparameters or config details here
        },
    )
    logging.info(f"Wandb run initialized: {run.name} - {run.url}")
except Exception as e:
    logging.error(f"Failed to initialize wandb: {e}", exc_info=True)
    run = None  # Set run to None if initialization fails
# --- End Wandb Initialization ---

# --- DGL 2.5 sparse gather bug workaround --- REMOVED, assumed resolved or handled elsewhere ---
logger = logging.getLogger(
    __name__
)  # Assuming logger is setup elsewhere, or setup here

# --- Startup Logging ---
# Needs to be after logging is configured and seed is set
logging.debug(
    "Env: torch=%s  dgl=%s  cuda=%s  device=%s  seed=%d  pid=%d  mem=%s MB  platform=%s",
    torch.__version__,
    dgl.__version__,
    torch.version.cuda,
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    RANDOM_SEED,
    os.getpid(),
    psutil.Process(os.getpid()).memory_info().rss // 1024**2,
    platform.platform(),
)
# --- End Startup Logging ---


def main():
    """Main training function."""
    # Suppress warnings (can be logged instead if preferred)
    warnings.filterwarnings("ignore")
    logging.info("Warnings suppressed.")  # Log instead of just doing it silently

    # Log configuration details
    logging.info("--- Configuration ---")
    logging.info(f"Device: {DEVICE}")
    logging.info(f"Random Seed: {RANDOM_SEED}")
    logging.info(f"Hidden Features: {HIDDEN_FEATURES}")
    logging.info(f"Gene-Gene Edges: {GENE_2_GENE}")
    logging.info(f"Log File: {log_file_path}")
    logging.info(
        f"Graph Cache Dirs: Train='{TRAIN_CACHE_DIR}', Val='{VAL_CACHE_DIR}', Test='{TEST_CACHE_DIR}'"
    )
    # Add other relevant config parameters from config.py here (LR, Batch Size, Epochs etc.)
    logging.info("---------------------")

    # --- Log config to wandb if initialized ---
    if run:
        wandb.config.update(
            {
                "log_file": log_file_path,
                "train_cache_dir": TRAIN_CACHE_DIR,
                "val_cache_dir": VAL_CACHE_DIR,
                "test_cache_dir": TEST_CACHE_DIR,
                # Update placeholders if LR/Epochs/BatchSize are available here
                # wandb.config.update({"learning_rate": YOUR_LR_VARIABLE})
                # wandb.config.update({"epochs": YOUR_EPOCHS_VARIABLE})
                # wandb.config.update({"batch_size": YOUR_BATCH_SIZE_VARIABLE})
            },
            allow_val_change=True,
        )  # Allow updating placeholders later if needed
    # --- End Wandb Config Logging ---

    # Load common data
    logging.info("Loading common data...")  # Replaced print with logging
    total_genes = load_total_genes()
    cell_connected_gene = load_cell_connected_genes()
    gene_pairs = load_gene_pairs()
    bad_genes = load_bad_genes()  # Now used

    # Process datasets individually
    logging.info("Processing datasets...")  # Replaced print
    # Assume process_*_data functions return:
    # (df, edges_2_from, edges_2_to, edges_dict, train_keys, test_keys, groups, metadata)
    # Adjust unpacking based on actual return signature of data_processing functions
    try:
        merfish_components = process_merfish_data()
        # starmap_components = process_starmap_data() # Remove starmap
        # slideseq_components = process_slideseq_data() # Remove slideseq
        logging.info("Merfish dataset processed successfully.")
    except Exception as e:
        logging.error(f"Error processing Merfish dataset: {e}", exc_info=True)
        
        return  # Exit if core data processing fails

    datasets_info = {
        "merfish": merfish_components,
        # "starmap": starmap_components, # Remove starmap
        # "slideseq": slideseq_components, # Remove slideseq
    }

    # Initialize model and predictor
    logging.info("Initializing models...")  # Replaced print
    if GENE_2_GENE:
        model = GraphSAGE_gc(len(total_genes), HIDDEN_FEATURES).to(DEVICE)
        logging.info("Using GraphSAGE_gc (with gene-gene edges).")
    else:
        model = GraphSAGE(len(total_genes), HIDDEN_FEATURES).to(DEVICE)
        logging.info("Using GraphSAGE (without gene-gene edges).")
    predictor = MLPPredictor(HIDDEN_FEATURES).to(DEVICE)
    # predictor = DotPredictor(HIDDEN_FEATURES).to(DEVICE)
    logging.info("Model and predictor initialized.")

    # --- Optional: DGL SAGEConv Backward Hook --- REMOVED FOR BREVITY, assume hooks are handled if needed ---

    # Initialize trainer
    logging.info("Initializing trainer...")  # Replaced print
    trainer = Trainer(
        model=model,
        predictor=predictor,
        log_file=log_file_path,  # Use the same log file path
        # --- Pass wandb run to Trainer ---
        wandb_run=run,  # <--- Make sure this line is present and uncommented
    )
    logging.info("Trainer initialized.")

    # Prepare training, validation, and testing data
    logging.info("Preparing graph data for training, validation, and testing...")
    train_graphs = {}
    val_graphs = {}
    test_graphs = {}

    # --- Keep the initialization of auxiliary data dicts --- Needed for Trainer
    all_edges_2_from = {}
    all_edges_2_to = {}
    all_edges_w = {}
    all_edges_dict = {}
    all_metadata = {}
    all_groups = {}

    # Add timing for graph preparation
    start_time = time.time()

    # Only process Merfish
    dataset_key = "merfish"
    components = datasets_info.get(dataset_key)

    if components:
        logging.info(f"--- Processing dataset: {dataset_key} ---")
        # Unpack components for the current dataset (now includes val_keys)
        try:
            (
                df,  # This is the loaded parquet df for MERFISH, or None for others
                edges_from,  # Dict keyed by group_key
                edges_to,  # Dict keyed by group_key
                edges_w, # Dict keyed by group_key
                edge_d,  # Dict keyed by group_key
                train_keys,  # List of group keys
                val_keys,  # List of validation keys
                test_keys,  # List of group keys
                dataset_groups,  # Dict keyed by group_key
                dataset_metadata,  # DataFrame for the dataset
            ) = components
        except ValueError as e:
            logging.error(
                f"Error unpacking components for {dataset_key}: {e}. Expected 9 components, got {len(components)}. Skipping dataset.",
                exc_info=True,
            )
            
            return  # Stop if components are wrong
        except TypeError as e:  # Catch if components is None or not iterable
            logging.error(
                f"Components for {dataset_key} are invalid or None: {e}. Skipping dataset.",
                exc_info=True,
            )
            
            return  # Stop if components are wrong

        # Store auxiliary data directly for the Trainer
        all_edges_2_from[dataset_key] = edges_from
        all_edges_2_to[dataset_key] = edges_to
        all_edges_w[dataset_key] = edges_w
        all_edges_dict[dataset_key] = edge_d
        all_metadata[dataset_key] = dataset_metadata
        all_groups[dataset_key] = dataset_groups

        # Process all keys (train + val + test) for this dataset
        all_keys = list(train_keys) + list(val_keys) + list(test_keys)
        logging.info(
            f"Found {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys for {dataset_key}."
        )

        num_graphs_prepared = 0
        # --- Wrap loop with tqdm ---
        for group_key in tqdm(all_keys, desc=f"Preparing graphs for {dataset_key}"):
            # --- End tqdm wrap ---
            # Skip bad genes/keys
            if group_key in bad_genes:
                logging.warning(f"Skipping bad key {group_key} in {dataset_key}")
                continue

            # --- Per-graph Cache Logic - Updated Paths ---
            combined_key = (
                f"{dataset_key}_{group_key}"  # Unique key for train/test dicts
            )
            graph_cache_filename = f"graph_{combined_key}_{CACHE_SUFFIX}.bin"

            # Determine cache directory based on split
            if group_key in train_keys:
                target_cache_dir = TRAIN_CACHE_DIR
            elif group_key in val_keys:  # Check val keys
                target_cache_dir = VAL_CACHE_DIR  # Use defined VAL_CACHE_DIR
            elif group_key in test_keys:
                target_cache_dir = TEST_CACHE_DIR
            else:
                logging.warning(
                    f"Key {group_key} not in train, val, or test split. Skipping caching."
                )
                target_cache_dir = None  # Don't cache if not in a split

            graph_cache_path = None
            if target_cache_dir:
                graph_cache_path = os.path.join(target_cache_dir, graph_cache_filename)

            graph_loaded = False
            if graph_cache_path and os.path.exists(graph_cache_path):
                try:
                    logging.debug(
                        f"Attempting to load cached graph: {graph_cache_path}"
                    )
                    loaded_graph_list, _ = dgl.load_graphs(graph_cache_path)
                    if loaded_graph_list:
                        graph = loaded_graph_list[0].to(DEVICE)
                        if graph.nodes["gene"].data["feat"].dtype != torch.long:
                            logging.warning(
                                f"Cached graph {group_key} has incorrect gene feature dtype ({graph.nodes['gene'].data['feat'].dtype}). Casting to torch.long (int64)."
                            )
                            graph.nodes["gene"].data["feat"] = (
                                graph.nodes["gene"].data["feat"].long()
                            )
                        graph_loaded = True
                        logging.debug(
                            f"Successfully loaded cached graph for {combined_key} from {target_cache_dir.split(os.sep)[-1]} cache"
                        )
                    else:
                        logging.warning(
                            f"Cache file {graph_cache_path} was empty or invalid."
                        )
                except Exception as e:
                    logging.warning(
                        f"Failed to load graph from cache {graph_cache_path}: {e}. Rebuilding.",
                        exc_info=True,
                    )
            # --- End Cache Check ---

            if not graph_loaded:
                # --- Graph Creation Logic (if not loaded from cache) ---
                # Get expression data path - Updated logic
                try:
                    expression_path = get_sliced_expression_path(MERFISH_DIR, group_key)
                    if not expression_path.exists():
                        logging.warning(
                            f"Expression file not found via helper for key {group_key} at {expression_path}. Skipping graph."
                        )
                        continue
                    expression_path_str = str(expression_path)
                except Exception as e:
                    logging.error(
                        f"Error getting expression path for key '{group_key}': {e}. Skipping graph.",
                        exc_info=True,
                    )
                    continue

                expression = load_expression_data(expression_path_str, total_genes)
                if expression.empty:
                    logging.warning(
                        f"Loaded empty expression data for {group_key}. Skipping graph construction."
                    )
                    continue

                cells_for_group = dataset_groups.get(group_key)
                if not cells_for_group:
                    logging.warning(
                        f"No cells found in groups dictionary for key {group_key}. Skipping graph construction."
                    )
                    continue

                try:
                    logging.debug(f"Preparing graph data structure for {group_key}")
                    # ******** UPDATED prepare_graph_data call ********
                    # Unpack 5 items, including nonzero
                    data_dict, matrix, nonzero, index_gene1, _ = prepare_graph_data(
                        expression,
                        cells_for_group,
                        cell_connected_gene,
                        gene_pairs,
                    )
                    # ******** END UPDATE ********

                    logging.debug(
                        f"Creating graph object for {dataset_key} - {group_key}"
                    )
                    # ******** UPDATED create_graph call ********
                    # Pass index_gene1 tensor (H-1 fix) and nonzero
                    graph = create_graph(
                        data_dict,
                        {"gene": matrix.shape[0], "cell": matrix.shape[1]},
                        matrix,
                        nonzero,  # Pass the nonzero tuple
                        index_gene1,  # Pass the actual tensor (H-1 fix)
                    )
                    # ******** END UPDATE ********
                    num_graphs_prepared += 1  # Count only newly prepared graphs

                    # --- Save the newly created graph to cache ---
                    if (
                        graph_cache_path
                    ):  # Only save if a path was determined (i.e., in train/test split)
                        try:
                            # Save graph (ensure it's suitable for saving, DGL handles device)
                            dgl.save_graphs(graph_cache_path, [graph])
                            logging.debug(
                                f"Saved newly created graph to cache: {graph_cache_path}"
                            )
                        except Exception as e:
                            logging.warning(
                                f"Failed to save graph {combined_key} to cache {graph_cache_path}: {e}",
                                exc_info=True,
                            )
                    # --- End Save Graph ---

                except Exception as e:
                    logging.error(
                        f"Failed to prepare graph structure for {group_key}: {e}",
                        exc_info=True,
                    )
                    continue  # Skip this specific graph on error
                # --- End Graph Creation Logic ---
            else:
                # Graph was loaded from cache, ensure it's on the correct device
                graph = graph.to(DEVICE)

            # Assign graph (either loaded or newly created) to train or test dictionary
            if group_key in train_keys:
                train_graphs[combined_key] = graph
                logging.debug(f"Assigned {combined_key} to train_graphs")
            elif group_key in val_keys:
                val_graphs[combined_key] = graph  # Assign to val_graphs
                logging.debug(f"Assigned {combined_key} to val_graphs")
            elif group_key in test_keys:
                test_graphs[combined_key] = graph
                logging.debug(f"Assigned {combined_key} to test_graphs")
            # else: # Already logged warning about not being in split
            #     pass

        # Log count of *newly prepared* graphs
        logging.info(
            f"Newly prepared {num_graphs_prepared} graphs for {dataset_key}. Others loaded from cache."
        )

    end_time = time.time()
    logging.info(f"Total graph preparation time: {end_time - start_time:.2f} seconds.")
    logging.info(
        f"Prepared/Loaded {len(train_graphs)} train, {len(val_graphs)} val, {len(test_graphs)} test graphs in total."
    )  # Adjusted log message

    # --- REMOVED Bulk Saving Logic ---

    # Train model using the Trainer class
    logging.info("Starting training...")
    if not train_graphs:
        logging.error("No training graphs were prepared or loaded. Exiting.")
        
        return

    if TRAIN and not TRAIN_WITH_INFERENCE and not TRAIN_WITH_IMPUTATION:
        try:
            # Pass val_graphs to the trainer
            trainer.train(
                train_graphs=train_graphs,
                val_graphs=val_graphs,  # Pass validation graphs
                test_graphs=test_graphs,
                edges_2_from=all_edges_2_from,
                edges_2_to=all_edges_2_to,
                edges_w=all_edges_w,
                edges_dict=all_edges_dict,
                metadata=all_metadata,  # Pass populated metadata
                groups=all_groups,  # Pass populated groups
            )
            logging.info("Training completed successfully!")
        except Exception as e:
            logging.critical(f"Critical error during training: {e}", exc_info=True)
            # --- Ensure wandb finishes even on error ---
            if run:
                wandb.finish(exit_code=1)  # Indicate failure

            return  # Exit after logging critical error
    
    # Initialize embedder
    logging.info("Initializing embedder...")  # Replaced print
    embedder = Embedder(HIDDEN_FEATURES).to(DEVICE)
    logging.info("Embedder initialized.")

    # Initialize inferencer
    logging.info("Initializing inferencer...")  # Replaced print
    inferencer = Inferencer(
        embedder=embedder,
        model=model,
        predictor=predictor,
        log_file=log_file_path,  # Use the same log file path
        # --- Pass wandb run to Inferencer ---
        wandb_run=run,  # <--- Make sure this line is present and uncommented
    )
    logging.info("Inferencer initialized.")
    
    if TRAIN_WITH_INFERENCE:
        try:
            inferencer.train(
                train_graphs=train_graphs,
                val_graphs=val_graphs,  # Pass validation graphs
                test_graphs=test_graphs,
                metadata=all_metadata,  # Pass populated metadata
                groups=all_groups,  # Pass populated groups
            )
            logging.info("Inference completed successfully!")
        except Exception as e:
            logging.critical(f"Critical error during training: {e}", exc_info=True)
            # --- Ensure wandb finishes even on error ---
            if run:
                wandb.finish(exit_code=1)  # Indicate failure

            return  # Exit after logging critical error
        
    # Initialize classfier
    # logging.info("Initializing classifer...")  # Replaced print
    # parquet_filename = "all_coordinates_class_and_subclass.parquet"
    # parquet_path = os.path.join(MERFISH_DIR, parquet_filename)
    # coordinates = pd.read_parquet(parquet_path)
    # coordinates["index"] = coordinates[CELL_TYPE].str.split(" ").str[0].astype(int)
    # num_classes = coordinates["index"].max()
    # classifier = Classifier(HIDDEN_FEATURES, num_classes).to(DEVICE)
    # logging.info("Classifier initialized.")

    # Initialize imputer
    # logging.info("Initializing imputer...")  # Replaced print
    # imputer = Imputer(
        # classifier=classifier,
        # model=model,
        # predictor=predictor,
        # log_file=log_file_path,  # Use the same log file path
        # --- Pass wandb run to Imputer ---
        # wandb_run=run,  # <--- Make sure this line is present and uncommented
    # )
    # logging.info("Imputer initialized.")
    
    # if TRAIN_WITH_IMPUTATION:
        # try:
            # imputer.train(
                # train_graphs=train_graphs,
                # val_graphs=val_graphs,  # Pass validation graphs
                # test_graphs=test_graphs,
                # metadata=all_metadata,  # Pass populated metadata
                # groups=all_groups,  # Pass populated groups
            # )
            # logging.info("Imputation completed successfully!")
        # except Exception as e:
            # logging.critical(f"Critical error during training: {e}", exc_info=True)
            # --- Ensure wandb finishes even on error ---
            # if run:
                # wandb.finish(exit_code=1)  # Indicate failure

            # return  # Exit after logging critical error

    # --- Finish wandb run normally ---
    if run:
        wandb.finish()
        logging.info("Wandb run finished.")


if __name__ == "__main__":
    main()
