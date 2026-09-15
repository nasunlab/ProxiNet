"""Main script for training graph neural network models."""

import logging  # Added logging
import os
import random  # Added for seeding
import warnings

import dgl  # Added for seeding
import numpy as np  # Added for seeding
import pandas as pd
import torch
from models.graphsage import GraphSAGE, GraphSAGE_gc
from models.predictors import MLPPredictor
from training.trainer import Trainer
from utils.data_processing import (
    load_bad_genes,
    load_cell_connected_genes,
    load_expression_data,
    load_gene_pairs,
    load_total_genes,
    prepare_graph_data,
    process_merfish_data,
    process_slideseq_data,
    process_starmap_data,
)
from utils.helpers import create_graph

from config.config import (
    DEVICE,
    GENE_2_GENE,
    HIDDEN_FEATURES,
    LOG_DIR,
    RANDOM_SEED,  # Import the seed
    # Removed unused FEATURE_SIZE import
    get_log_file,
)

# --- Define Cache Paths ---
CACHE_DIR = os.path.join(
    LOG_DIR,
    "graph_cache",
)  # Store cached graphs in a sub-directory
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_SUFFIX = "g2g" if GENE_2_GENE else "no_g2g"
TRAIN_GRAPH_CACHE_PATH = os.path.join(CACHE_DIR, f"train_graphs_{CACHE_SUFFIX}.bin")
TEST_GRAPH_CACHE_PATH = os.path.join(CACHE_DIR, f"test_graphs_{CACHE_SUFFIX}.bin")
GRAPH_KEYS_CACHE_PATH = os.path.join(
    CACHE_DIR,
    f"graph_keys_{CACHE_SUFFIX}.pkl",
)  # To store keys associated with graphs
# --- End Cache Paths ---

# --- Logging Setup ---
log_file_path = os.path.join(LOG_DIR, get_log_file())
logging.basicConfig(
    level=logging.INFO,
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
    # Add other relevant config parameters from config.py here (LR, Batch Size, Epochs etc.)
    logging.info("---------------------")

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
        starmap_components = process_starmap_data()
        slideseq_components = process_slideseq_data()
        logging.info("Datasets processed successfully.")
    except Exception as e:
        logging.error(f"Error processing datasets: {e}", exc_info=True)
        return  # Exit if core data processing fails

    datasets_info = {
        "merfish": merfish_components,
        "starmap": starmap_components,
        "slideseq": slideseq_components,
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
    logging.info("Model and predictor initialized.")

    # Initialize trainer
    logging.info("Initializing trainer...")  # Replaced print
    trainer = Trainer(
        model=model,
        predictor=predictor,
        log_file=log_file_path,  # Use the same log file path
    )
    logging.info("Trainer initialized.")

    # Prepare training and testing data across all datasets
    logging.info("Preparing graph data for training and testing...")
    train_graphs = {}
    test_graphs = {}

    # --- Attempt to load cached graphs ---
    graphs_loaded_from_cache = False
    if (
        os.path.exists(TRAIN_GRAPH_CACHE_PATH)
        and os.path.exists(TEST_GRAPH_CACHE_PATH)
        and os.path.exists(GRAPH_KEYS_CACHE_PATH)
    ):
        try:
            logging.info(f"Attempting to load cached graphs from {CACHE_DIR}...")
            loaded_train_graphs_list, _ = dgl.load_graphs(TRAIN_GRAPH_CACHE_PATH)
            loaded_test_graphs_list, _ = dgl.load_graphs(TEST_GRAPH_CACHE_PATH)
            # Load the keys
            with open(GRAPH_KEYS_CACHE_PATH, "rb") as f:
                import pickle

                cached_keys = pickle.load(f)
                train_keys_list = cached_keys["train_keys"]
                test_keys_list = cached_keys["test_keys"]

            # Reconstruct the dictionaries
            if len(loaded_train_graphs_list) == len(train_keys_list) and len(
                loaded_test_graphs_list,
            ) == len(test_keys_list):
                train_graphs = {
                    key: graph.to(DEVICE)
                    for key, graph in zip(train_keys_list, loaded_train_graphs_list)
                }
                test_graphs = {
                    key: graph.to(DEVICE)
                    for key, graph in zip(test_keys_list, loaded_test_graphs_list)
                }
                logging.info("Successfully loaded graphs from cache.")
                graphs_loaded_from_cache = True
            else:
                logging.warning(
                    "Mismatch between cached graphs and keys. Rebuilding graphs.",
                )

        except Exception as e:
            logging.warning(
                f"Failed to load graphs from cache: {e}. Rebuilding graphs.",
                exc_info=True,
            )
            train_graphs = {}  # Reset in case of partial load failure
            test_graphs = {}
    else:
        logging.info("No cached graphs found. Proceeding with graph construction.")
    # --- End loading cached graphs ---

    # Only run graph preparation if not loaded from cache
    if not graphs_loaded_from_cache:
        # These dictionaries are only needed if building graphs
        all_edges_2_from = {}
        all_edges_2_to = {}
        all_edges_dict = {}
        all_metadata = {}
        all_groups = {}

        # Add timing for graph preparation
        import time

        start_time = time.time()

        for dataset_key, components in datasets_info.items():
            logging.info(f"--- Processing dataset: {dataset_key} ---")
            # Unpack components for the current dataset
            # Adjust indices based on the actual return tuple structure
            try:
                (
                    df,
                    edges_from,
                    edges_to,
                    edge_d,
                    train_keys,
                    test_keys,
                    dataset_groups,
                    dataset_metadata,
                ) = components
            except ValueError as e:
                logging.error(
                    f"Error unpacking components for {dataset_key}: {e}. Expected 8 components, got {len(components)}. Skipping dataset.",
                    exc_info=True,
                )
                continue  # Skip this dataset if unpacking fails
            except TypeError as e:  # Catch if components is None or not iterable
                logging.error(
                    f"Components for {dataset_key} are invalid or None: {e}. Skipping dataset.",
                    exc_info=True,
                )
                continue

            # Populate dictionaries passed to the trainer (only needed if graph needs training)
            all_edges_2_from[dataset_key] = edges_from
            all_edges_2_to[dataset_key] = edges_to
            all_edges_dict[dataset_key] = edge_d
            all_metadata[dataset_key] = dataset_metadata
            all_groups[dataset_key] = dataset_groups

            # Process all keys (train + test) for this dataset
            all_keys = list(train_keys) + list(test_keys)
            logging.info(
                f"Found {len(train_keys)} train keys and {len(test_keys)} test keys for {dataset_key}.",
            )

            num_graphs_prepared = 0
            for group_key in all_keys:
                # Skip bad genes/keys
                if group_key in bad_genes:
                    logging.warning(f"Skipping bad key {group_key} in {dataset_key}")
                    continue

                # Load expression data based on dataset type
                expression = None  # Initialize expression to None
                try:
                    logging.debug(
                        f"Loading expression for {dataset_key} - {group_key}",
                    )  # Use debug level for verbose logs
                    # --- Simplified Path Logic (assuming base directories in config) ---
                    # TODO: Refactor path generation to use config paths + relative structure
                    # Example structure (needs refinement based on actual paths):
                    # base_dir = MERFISH_DATA_DIR if dataset_key == "merfish" else ...
                    # expression_path = os.path.join(base_dir, "processed", f"{group_key}_expression.h5ad") # Or .csv
                    # This section needs careful adjustment based on the actual data layout.
                    # Using the original hardcoded paths for now, but marked for refactoring.
                    if dataset_key == "merfish":
                        # Ensure paths match your structure
                        name = "data_transmit/" + group_key.split("/")[-1]
                        expression_path = (
                            f"/home/bineva/Merfish/{name}_total_genes.h5ad"
                        )
                        expression = load_expression_data(expression_path, total_genes)
                    elif dataset_key == "starmap":
                        # Ensure paths match your structure
                        expression_path = f"/home/bineva/STARmapPLUS.Nature2023/{group_key}processed_total_expression_pd.csv"
                        expression = pd.read_csv(expression_path, index_col=0)
                        # Ensure index is uppercase and aligned with total_genes
                        expression.index = expression.index.str.upper()
                        expression = expression.reindex(total_genes).fillna(
                            0,
                        )  # Align and fill missing
                    elif dataset_key == "slideseq":
                        # Ensure paths match your structure
                        base_name = group_key[: group_key.find("dist10")]
                        expression_path = (
                            f"/home/bineva/imputation/{base_name}_total_genes.h5ad"
                        )
                        expression = load_expression_data(expression_path, total_genes)
                    else:
                        logging.warning(f"Unknown dataset key: {dataset_key}")
                        continue
                    # --- End Path Logic ---
                except FileNotFoundError:
                    logging.warning(  # Changed to warning as it might be expected for some keys
                        f"Expression file not found for {dataset_key} - {group_key}: {expression_path}",
                    )
                    continue
                except Exception as e:
                    logging.error(
                        f"Error loading expression for {dataset_key} - {group_key}: {e}",
                        exc_info=True,
                    )
                    continue

                if expression is None:  # Check if expression loading failed silently
                    logging.warning(
                        f"Expression data is None for {dataset_key} - {group_key}. Skipping graph preparation.",
                    )
                    continue

                # Prepare graph data using the specific group's cell list
                cells_for_group = dataset_groups.get(group_key)
                if cells_for_group is None:
                    logging.warning(
                        f"Group key {group_key} not found in groups for {dataset_key}. Skipping graph preparation.",
                    )
                    continue
                if not cells_for_group:  # Check if the list is empty
                    logging.warning(
                        f"Cell list for group key {group_key} ({dataset_key}) is empty. Skipping graph preparation.",
                    )
                    continue

                try:
                    logging.debug(
                        f"Preparing graph data for {dataset_key} - {group_key}",
                    )
                    data_dict, matrix, index_gene1, index_gene2 = prepare_graph_data(
                        expression,
                        cells_for_group,  # Pass the list of cells for the specific group
                        cell_connected_gene,
                        gene_pairs,
                        GENE_2_GENE,
                    )

                    # Create graph
                    logging.debug(
                        f"Creating graph object for {dataset_key} - {group_key}",
                    )
                    graph = create_graph(
                        data_dict,
                        {"gene": matrix.shape[0], "cell": matrix.shape[1]},
                        matrix,
                        matrix.nonzero(),  # Pass nonzero indices directly
                        index_gene1,
                        index_gene2,
                        GENE_2_GENE,
                        DEVICE,  # Pass device
                    )
                    num_graphs_prepared += 1
                except Exception as e:
                    logging.error(
                        f"Error preparing/creating graph for {dataset_key} - {group_key}: {e}",
                        exc_info=True,
                    )
                    continue  # Skip this specific graph on error

                # Assign graph to train or test dictionary
                combined_key = f"{dataset_key}_{group_key}"  # Use a unique key
                if group_key in train_keys:
                    train_graphs[combined_key] = graph
                    logging.debug(f"Added {combined_key} to train_graphs")  # Use debug
                elif group_key in test_keys:
                    test_graphs[combined_key] = graph
                    logging.debug(f"Added {combined_key} to test_graphs")  # Use debug
                else:
                    logging.warning(  # Changed print to logging
                        f"Key {group_key} not found in train or test keys for {dataset_key}",
                    )
            logging.info(f"Prepared {num_graphs_prepared} graphs for {dataset_key}.")

        end_time = time.time()
        logging.info(
            f"Total graph preparation time: {end_time - start_time:.2f} seconds.",
        )
        logging.info(
            f"Prepared {len(train_graphs)} training graphs and {len(test_graphs)} testing graphs in total.",
        )

        # --- Save graphs to cache if they were built ---
        if train_graphs or test_graphs:  # Only save if graphs were actually created
            try:
                logging.info(f"Saving constructed graphs to cache: {CACHE_DIR}...")
                # Ensure graphs are on CPU before saving if desired, DGL handles device saving too
                train_graphs_list = list(train_graphs.values())
                test_graphs_list = list(test_graphs.values())
                train_keys_list = list(train_graphs.keys())
                test_keys_list = list(test_graphs.keys())

                dgl.save_graphs(TRAIN_GRAPH_CACHE_PATH, train_graphs_list)
                dgl.save_graphs(TEST_GRAPH_CACHE_PATH, test_graphs_list)
                # Save the keys
                with open(GRAPH_KEYS_CACHE_PATH, "wb") as f:
                    import pickle

                    keys_to_save = {
                        "train_keys": train_keys_list,
                        "test_keys": test_keys_list,
                    }
                    pickle.dump(keys_to_save, f)
                logging.info("Graphs saved to cache successfully.")
            except Exception as e:
                logging.warning(f"Failed to save graphs to cache: {e}.", exc_info=True)
        # --- End saving graphs ---
    else:
        # If graphs were loaded from cache, we still need the auxiliary data for the trainer
        # This data might need to be reloaded or cached separately as well.
        # For now, assuming Trainer might not need these if graphs are pre-built,
        # or that it handles loading them internally if needed. This might require Trainer adjustments.
        logging.info(
            "Skipping graph construction loop as graphs were loaded from cache.",
        )
        logging.warning(
            "Auxiliary data (edges, metadata, groups) was not loaded/built. Ensure Trainer logic handles this if needed.",
        )
        # Placeholder: Set aux data to empty dicts if Trainer expects them
        all_edges_2_from = {}
        all_edges_2_to = {}
        all_edges_dict = {}
        all_metadata = {}
        all_groups = {}

    # Train model using the Trainer class
    logging.info("Starting training...")
    if not train_graphs:
        logging.error(
            "No training graphs were prepared. Exiting.",
        )  # Changed print to logging error
        return

    try:
        trainer.train(
            train_graphs=train_graphs,
            test_graphs=test_graphs,
            edges_2_from=all_edges_2_from,
            edges_2_to=all_edges_2_to,
            edges_dict=all_edges_dict,
            metadata=all_metadata,  # Pass populated metadata
            groups=all_groups,  # Pass populated groups
        )
        logging.info("Training completed successfully!")  # Replaced print
    except Exception as e:
        logging.critical(
            f"Critical error during training: {e}",
            exc_info=True,
        )  # Log critical errors

    # print("Training completed!")


if __name__ == "__main__":
    main()
