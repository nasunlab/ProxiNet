"""Data processing module for handling different datasets (Merfish, Starmap, Slideseq)."""

# --- End imports ---
import itertools  # Add missing import

# --- Add logging and tqdm ---
import logging
import os
import pickle
from collections import defaultdict
from pathlib import Path  # Add Path import
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Added for parquet reading
import pyarrow.parquet as pq
import scanpy
import torch
from tqdm import tqdm

from ..config.config import (
    BAD_GENES_PATH,
    CELL_CONNECTED_GENE_PATH,
    CHEA_PAIRS_PATH,
    KEGG_PAIRS_PATH,
    MERFISH_DIR,
    SLIDESEQ_DIR,
    STARMAP_DIR,
    MERFISH_REGION_DIR,
    XENIUM_DIR,
    STEREOSEQ_DIR,
    TOTAL_GENES_PATH,
    GENE_2_GENE,
    FULL_GENE,
    FULL_CELL,
)


def load_total_genes() -> List[str]:
    """Load the list of total genes from pickle file.

    NOTE: Original path: /home/bineva/index/total_genes.pkl
    """
    
    logging.info(f"Loading total genes from {TOTAL_GENES_PATH}...")
    with open(TOTAL_GENES_PATH, "rb") as f:
        genes = pickle.load(f)
    logging.info(f"Loaded {len(genes)} total genes.")
    
    return genes


def load_cell_connected_genes() -> pd.DataFrame:
    """Load cell connected genes from CSV file.

    NOTE: Original path: /home/bineva/mouse.genes_link2cells.txt
    """
    
    logging.info(f"Loading cell-connected genes from {CELL_CONNECTED_GENE_PATH}...")
    cell_connected_gene = pd.read_csv(CELL_CONNECTED_GENE_PATH, header=None)
    cell_connected_gene[0] = cell_connected_gene[0].str.upper()
    logging.info(f"Loaded {len(cell_connected_gene)} cell-connected gene links.")
    
    return cell_connected_gene


def load_gene_pairs() -> pd.DataFrame:
    """Load gene pairs from KEGG and ChEA datasets.

    NOTE: Pairs Original path: /home/bineva/KEGG_2019_Mouse.signaling.gene_gene.txt
    NOTE: Pairs1 Original path: /home/bineva/ChEA_2022.mouse.gene_gene.txt
    """
    
    logging.info(f"Loading KEGG gene pairs from {KEGG_PAIRS_PATH}...")
    pairs = pd.read_csv(KEGG_PAIRS_PATH, delimiter="	")
    logging.info(f"Loading ChEA gene pairs from {CHEA_PAIRS_PATH}...")
    pairs1 = pd.read_csv(CHEA_PAIRS_PATH, delimiter="	")
    pairs = pd.concat([pairs, pairs1], ignore_index=True)
    pairs["gene2"] = pairs["gene2"].str.upper()
    pairs["gene1"] = pairs["gene1"].str.upper()
    logging.info(f"Loaded and combined {len(pairs)} gene pairs.")
    
    return pairs


def load_bad_genes() -> List[str]:
    """Load list of bad genes from pickle file.

    NOTE: Original path: /home/bineva/index/bad.pkl
    """
    
    logging.info(f"Loading bad genes list from {BAD_GENES_PATH}...")
    with open(BAD_GENES_PATH, "rb") as f:
        bad_genes = pickle.load(f)
    logging.info(f"Loaded {len(bad_genes)} bad genes.")
    
    return bad_genes


def create_edge_dicts_from_parquet_fast(
    all_edges_df: pd.DataFrame,
    groups: Dict[str, List[str]],
) -> Tuple[
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, Dict[int, List[int]]],
]:
    """Vectorised version: no per-row Python loops. Creates edge dictionaries
    from a single DataFrame containing all edges.

    Args:
        all_edges_df: DataFrame containing all edges for a dataset.
                      Expected columns: 'cell1', 'cell2', 'group_key'.
        groups:       Dict mapping each group_key to its list of cell names.

    Returns:
        edges_from:  Dict[group_key, List[source_indices]]
        edges_to:    Dict[group_key, List[dest_indices]]
        edges_dict:  Dict[group_key, Dict[node_idx, List[neighbours]]]

    """
    
    logging.info("Building flat (group, cell) → local_index map…")
    flat_map: Dict[Tuple[str, str], int] = {}
    for group, names in tqdm(groups.items(), desc="Building flat map"):
        sorted_names = np.sort(np.asarray(names, dtype="U"))
        for local_idx, cell_name in enumerate(sorted_names):
            flat_map[(group, cell_name)] = local_idx
    logging.debug(f"  → {len(flat_map)} entries in flat_map")

    logging.info("Vectorizing cell1/cell2 → indices lookups…")
    grp_arr = all_edges_df["group_key"].astype(str).values
    c1_arr = all_edges_df["cell1"].astype(str).values
    c2_arr = all_edges_df["cell2"].astype(str).values

    # canonical ordering so (A,B) and (B,A) collapse
    lower = np.minimum(c1_arr, c2_arr)
    upper = np.maximum(c1_arr, c2_arr)

    src_tuples = list(zip(grp_arr, lower))
    dst_tuples = list(zip(grp_arr, upper))

    src_idx = np.fromiter(
        (flat_map.get(t, -1) for t in src_tuples),
        dtype=np.int32,
        count=len(src_tuples),
    )
    dst_idx = np.fromiter(
        (flat_map.get(t, -1) for t in dst_tuples),
        dtype=np.int32,
        count=len(dst_tuples),
    )

    # drop any row where either end is missing
    valid = (src_idx >= 0) & (dst_idx >= 0)
    dropped = (~valid).sum()
    if dropped:
        logging.warning(
            f"Dropped {dropped} edges due to missing cells in 'groups' map.",
        )
    src_idx = src_idx[valid]
    dst_idx = dst_idx[valid]
    grp_arr = grp_arr[valid]

    logging.info("Assembling return dictionaries…")
    edges_from: Dict[str, List[int]] = defaultdict(list)
    edges_to: Dict[str, List[int]] = defaultdict(list)
    edges_dict: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))

    for group, s, d in tqdm(
        zip(grp_arr, src_idx, dst_idx),
        total=len(src_idx),
        desc="Building edge dicts",
    ):
        si, di = int(s), int(d)
        edges_from[group].append(si)
        edges_to[group].append(di)
        # undirected adjacency
        edges_dict[group][si].append(di)
        edges_dict[group][di].append(si)

    # freeze the nested defaultdicts into normal dicts
    final_edges_dict = {g: dict(adj) for g, adj in edges_dict.items()}

    return dict(edges_from), dict(edges_to), final_edges_dict


def create_edge_dicts_from_parquet_fast_with_weight(
    all_edges_df: pd.DataFrame,
    groups: Dict[str, List[str]],
) -> Tuple[
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
]:
    """Vectorised version: no per-row Python loops. Creates edge dictionaries
    from a single DataFrame containing all edges.

    Args:
        all_edges_df: DataFrame containing all edges for a dataset.
                      Expected columns: 'cell1', 'cell2', 'group_key'.
        groups:       Dict mapping each group_key to its list of cell names.

    Returns:
        edges_from:  Dict[group_key, List[source_indices]]
        edges_to:    Dict[group_key, List[dest_indices]]
        edges_w: Dict[group_key, List[weights]]
        edges_dict:  Dict[group_key, Dict[node_idx, List[neighbours]]]

    """
    
    logging.info("Building flat (group, cell) → local_index map…")
    flat_map: Dict[Tuple[str, str], int] = {}
    for group, names in tqdm(groups.items(), desc="Building flat map"):
        sorted_names = np.sort(np.asarray(names, dtype="U"))
        for local_idx, cell_name in enumerate(sorted_names):
            flat_map[(group, cell_name)] = local_idx
    logging.debug(f"  → {len(flat_map)} entries in flat_map")

    logging.info("Vectorizing cell1/cell2 → indices lookups…")
    grp_arr = all_edges_df["group_key"].astype(str).values
    c1_arr = all_edges_df["cell1"].astype(str).values
    c2_arr = all_edges_df["cell2"].astype(str).values
    w_arr = all_edges_df["dist"].astype(float).values

    # canonical ordering so (A,B) and (B,A) collapse
    lower = np.minimum(c1_arr, c2_arr)
    upper = np.maximum(c1_arr, c2_arr)

    src_tuples = list(zip(grp_arr, lower))
    dst_tuples = list(zip(grp_arr, upper))

    src_idx = np.fromiter(
        (flat_map.get(t, -1) for t in src_tuples),
        dtype=np.int32,
        count=len(src_tuples),
    )
    dst_idx = np.fromiter(
        (flat_map.get(t, -1) for t in dst_tuples),
        dtype=np.int32,
        count=len(dst_tuples),
    )

    # drop any row where either end is missing
    valid = (src_idx >= 0) & (dst_idx >= 0)
    dropped = (~valid).sum()
    if dropped:
        logging.warning(
            f"Dropped {dropped} edges due to missing cells in 'groups' map.",
        )
    src_idx = src_idx[valid]
    dst_idx = dst_idx[valid]
    w_arr = w_arr[valid]
    grp_arr = grp_arr[valid]

    logging.info("Assembling return dictionaries…")
    edges_from: Dict[str, List[int]] = defaultdict(list)
    edges_to: Dict[str, List[int]] = defaultdict(list)
    edges_w: Dict[str, List[float]] = defaultdict(list)
    edges_dict: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))

    for group, s, d, w in tqdm(
        zip(grp_arr, src_idx, dst_idx, w_arr),
        total=len(src_idx),
        desc="Building edge dicts",
    ):
        si, di, wi = int(s), int(d), float(w)
        edges_from[group].append(si)
        edges_to[group].append(di)
        edges_w[group].append(wi)
        # undirected adjacency
        edges_dict[group][si].append(di)
        edges_dict[group][di].append(si)

    # freeze the nested defaultdicts into normal dicts
    final_edges_dict = {g: dict(adj) for g, adj in edges_dict.items()}
    
    return dict(edges_from), dict(edges_to), dict(edges_w), final_edges_dict
    
    
def process_dataset_from_parquet(
    data_dir: str,
    metadata: pd.DataFrame,
    parquet_filename: str = "all_edges_weight.parquet",
    # Removed file_pattern, expected_shape, path_prefix as they are not used
) -> Tuple[
    Optional[pd.DataFrame],  # Return the loaded DataFrame or None
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],  # Still return groups derived from metadata
]:
    """Process a dataset by loading edges from a single Parquet file.

    Args:
        data_dir: Base directory containing the Parquet file.
        metadata: DataFrame containing metadata with at least columns "NAME" and "label".
        parquet_filename: Name of the consolidated Parquet file (default: "all_edges.parquet").

    Returns:
        A tuple containing:
         - all_edges_df: DataFrame loaded from Parquet, or None if loading fails.
         - edges_2_from: Dictionary mapping keys to lists of source indices.
         - edges_2_to: Dictionary mapping keys to lists of destination indices.
         - edges_dict: Nested dictionary of edge connections.
         - groups: Dictionary grouping sample names by their label (derived from metadata).

    """
    
    all_edges_df = None
    edges_2_from = {}
    edges_2_to = {}
    edges_dict = {}
    groups = defaultdict(list)

    parquet_path = os.path.join(data_dir, parquet_filename)

    # --- Load consolidated edges from Parquet ---
    if not os.path.exists(parquet_path):
        logging.error(f"Parquet file not found: {parquet_path}")  # Use logging
        # Return empty dicts and None DataFrame
        return None, {}, {}, {}, {}

    try:
        logging.info(
            f"Loading consolidated edges from {parquet_path}...",
        )  # Use logging
        # Use pyarrow for potentially better performance/memory handling
        table = pq.read_table(parquet_path)
        all_edges_df = table.to_pandas()
        logging.info(f"Loaded {len(all_edges_df)} edges from Parquet.")  # Use logging
        # Validate required columns
        required_cols = ["cell1", "cell2", "group_key"]
        if not all(col in all_edges_df.columns for col in required_cols):
            missing_cols = [
                col for col in required_cols if col not in all_edges_df.columns
            ]
            logging.error(
                f"Parquet file {parquet_path} missing required columns: {missing_cols}",
            )  # Use logging
            return None, {}, {}, {}, {}

    except Exception as e:
        logging.error(
            f"Error loading or processing Parquet file {parquet_path}: {e}",
            exc_info=True,
        )  # Use logging, add exc_info
        return None, {}, {}, {}, {}
    # --- End Loading ---

    # --- Derive groups from metadata (same logic as before) ---
    logging.info("Deriving groups from metadata...")
    # Create a label dictionary mapping sample names to their label.
    # label_dict = {
    #     metadata["NAME"].iloc[i]: metadata["label"].iloc[i]
    #     for i in tqdm(range(len(metadata)), desc="Deriving groups from metadata")
    # }
    label_dict = dict(zip(metadata["NAME"].values, metadata["label"].values))

    # Group sample names by label.
    for name, lab in label_dict.items():
        groups[lab].append(name)
    # --- End Group Derivation ---
    logging.info(f"Derived {len(groups)} groups from metadata.")

    # --- Create edge dictionaries using the new function ---
    edges_2_from, edges_2_to, edges_dict = create_edge_dicts_from_parquet_fast(
        all_edges_df,
        dict(groups),
    )
    # --- End Edge Dict Creation ---

    # Return the loaded df along with the dicts
    return (
        all_edges_df,
        dict(edges_2_from),
        dict(edges_2_to),
        dict(edges_dict),
        dict(groups),
    )


def process_dataset_from_parquet_with_weight(
    data_dir: str,
    metadata: pd.DataFrame,
    parquet_filename: str = "all_edges_weight.parquet",
    # Removed file_pattern, expected_shape, path_prefix as they are not used
) -> Tuple[
    Optional[pd.DataFrame],  # Return the loaded DataFrame or None
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],  # Still return groups derived from metadata
]:
    """Process a dataset by loading edges from a single Parquet file.

    Args:
        data_dir: Base directory containing the Parquet file.
        metadata: DataFrame containing metadata with at least columns "NAME" and "label".
        parquet_filename: Name of the consolidated Parquet file (default: "all_edges.parquet").

    Returns:
        A tuple containing:
         - all_edges_df: DataFrame loaded from Parquet, or None if loading fails.
         - edges_2_from: Dictionary mapping keys to lists of source indices.
         - edges_2_to: Dictionary mapping keys to lists of destination indices.
         - edges_w: Dictionary mapping keys to lists of edge weights.
         - edges_dict: Nested dictionary of edge connections.
         - groups: Dictionary grouping sample names by their label (derived from metadata).

    """
    
    all_edges_df = None
    edges_2_from = {}
    edges_2_to = {}
    edges_w = {}
    edges_dict = {}
    groups = defaultdict(list)

    parquet_path = os.path.join(data_dir, parquet_filename)

    # --- Load consolidated edges from Parquet ---
    if not os.path.exists(parquet_path):
        logging.error(f"Parquet file not found: {parquet_path}")  # Use logging
        # Return empty dicts and None DataFrame
        return None, {}, {}, {}, {}, {}

    try:
        logging.info(
            f"Loading consolidated edges from {parquet_path}...",
        )  # Use logging
        # Use pyarrow for potentially better performance/memory handling
        table = pq.read_table(parquet_path)
        all_edges_df = table.to_pandas()
        logging.info(f"Loaded {len(all_edges_df)} edges from Parquet.")  # Use logging
        # Validate required columns
        required_cols = ["cell1", "cell2", "dist", "group_key"]
        if not all(col in all_edges_df.columns for col in required_cols):
            missing_cols = [
                col for col in required_cols if col not in all_edges_df.columns
            ]
            logging.error(
                f"Parquet file {parquet_path} missing required columns: {missing_cols}",
            )  # Use logging
            return None, {}, {}, {}, {}, {}

    except Exception as e:
        logging.error(
            f"Error loading or processing Parquet file {parquet_path}: {e}",
            exc_info=True,
        )  # Use logging, add exc_info
        return None, {}, {}, {}, {}, {}
    # --- End Loading ---

    # --- Derive groups from metadata (same logic as before) ---
    logging.info("Deriving groups from metadata...")
    # Create a label dictionary mapping sample names to their label.
    # label_dict = {
    #     metadata["NAME"].iloc[i]: metadata["label"].iloc[i]
    #     for i in tqdm(range(len(metadata)), desc="Deriving groups from metadata")
    # }
    label_dict = dict(zip(metadata["NAME"].values, metadata["label"].values))

    # Group sample names by label.
    for name, lab in label_dict.items():
        groups[lab].append(name)
    # --- End Group Derivation ---
    logging.info(f"Derived {len(groups)} groups from metadata.")

    # --- Create edge dictionaries using the new function ---
    edges_2_from, edges_2_to, edges_w, edges_dict = create_edge_dicts_from_parquet_fast_with_weight(
        all_edges_df,
        dict(groups),
    )
    # --- End Edge Dict Creation ---

    # Return the loaded df along with the dicts
    return (
        all_edges_df,
        dict(edges_2_from),
        dict(edges_2_to),
        dict(edges_w),
        dict(edges_dict),
        dict(groups),
    ) 


def process_merfish_data() -> Tuple[
    Optional[pd.DataFrame],
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],
    List[str],  # train keys
    List[str],  # test keys
    Dict[str, List[str]],  # groups (redefined from process_dataset)
    pd.DataFrame,  # metadata
]:
    """Process the Merfish dataset using a consolidated Parquet file.

    Expects `all_edges.parquet` and `metadata.pkl` in {MERFISH_DIR}/
    Also loads train/test split information if `split_manifest.csv` exists.
    """
    
    logging.info(f"--- Starting Merfish Data Processing from {MERFISH_DIR} ---")
    metadata_path = os.path.join(MERFISH_DIR, "metadata.pkl")
    logging.info(f"Loading Merfish metadata from {metadata_path}...")
    metadata = pd.read_pickle(metadata_path)
    logging.info("Merfish metadata loaded.")

    # Use the new function to load from Parquet
    # all_edges_df, edges_2_from, edges_2_to, edges_dict, groups = (
        # process_dataset_from_parquet(
            # MERFISH_DIR,
            # metadata,
            # parquet_filename="all_edges.parquet",
        # )
    # )
    
    if FULL_CELL == True:
        edgefile = "all_edges_weight_full.parquet"
    else:
        edgefile = "all_edges_weight.parquet"
    all_edges_df, edges_2_from, edges_2_to, edges_w, edges_dict, groups = (
        process_dataset_from_parquet_with_weight(
            MERFISH_DIR,
            metadata,
            parquet_filename=edgefile,
        )
    )

    # --- Load Train/Val/Test Split ---
    train_keys, val_keys, test_keys = [], [], []
    manifest_path = os.path.join(MERFISH_DIR, "split_manifest.csv")
    # manifest_path = os.path.join(MERFISH_DIR, "split_manifest_test.csv")
    all_group_keys = list(groups.keys())  # Get all keys present in the data
    try:
        logging.info(f"Attempting to load train/val/test split from {manifest_path}...")
        manifest = pd.read_csv(manifest_path)
        manifest["split"] = manifest["split"].astype(str).str.lower()

        # Extract keys for each split
        train_keys = manifest[manifest["split"] == "train"]["sample_id"].tolist()
        val_keys = manifest[manifest["split"] == "val"]["sample_id"].tolist()
        test_keys = manifest[manifest["split"] == "test"]["sample_id"].tolist()

        # Filter keys to only include those actually present in the loaded data groups
        train_keys = [k for k in train_keys if k in all_group_keys]
        val_keys = [k for k in val_keys if k in all_group_keys]
        test_keys = [k for k in test_keys if k in all_group_keys]

        logging.info(
            f"Loaded split from manifest: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
        )

        # Basic validation: Ensure no overlap between splits
        if (
            (set(train_keys) & set(val_keys))
            or (set(train_keys) & set(test_keys))
            or (set(val_keys) & set(test_keys))
        ):
            logging.warning(
                "Overlap detected between train/val/test splits from manifest!",
            )
            # Depending on policy, could raise error or just warn

    except FileNotFoundError:
        logging.warning(
            f"Split manifest {manifest_path} not found. Performing default random 80/10/10 split.",
        )
        # Fallback to random split
        from sklearn.model_selection import train_test_split

        from spatiGNN.config.config import (  # Assume VAL_FRACTION exists
            RANDOM_SEED,
            TRAIN_FRACTION,
            VAL_FRACTION,
        )

        if all_group_keys:
            if len(all_group_keys) < 3:  # Need at least 3 samples for 3-way split
                logging.exception(
                    f"Cannot perform 3-way split with only {len(all_group_keys)} samples. Adjust fractions or manifest.",
                )
                # Assign all to train, empty val/test as a fallback?
                train_keys = all_group_keys
                val_keys, test_keys = [], []
            else:
                # Calculate split sizes
                test_size = 1.0 - TRAIN_FRACTION - VAL_FRACTION
                val_relative_size = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)

                if test_size <= 0 or val_relative_size <= 0 or val_relative_size >= 1:
                    logging.exception(
                        f"Invalid train/val fractions ({TRAIN_FRACTION}/{VAL_FRACTION}). Cannot perform split.",
                    )
                    train_keys = all_group_keys  # Fallback: all to train
                    val_keys, test_keys = [], []
                else:
                    # Split into train+val and test
                    train_val_keys, test_keys = train_test_split(
                        all_group_keys,
                        test_size=test_size,
                        random_state=RANDOM_SEED,
                    )
                    # Split train+val into train and val
                    train_keys, val_keys = train_test_split(
                        train_val_keys,
                        test_size=val_relative_size,  # Relative to train_val set
                        random_state=RANDOM_SEED,  # Use same seed for consistency
                    )
                    logging.info(
                        f"Performed random split: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
                    )
        else:
            logging.warning("No group keys found to perform split.")
            train_keys, val_keys, test_keys = [], [], []

    except Exception as e:
        logging.error(
            f"Error loading or processing split manifest {manifest_path}: {e}. Using empty splits.",
            exc_info=True,
        )
        train_keys, val_keys, test_keys = [], [], []
    # --- End Split Loading ---

    # Adjust return tuple to include val_keys
    # New signature: -> Tuple[..., List[str], List[str], List[str], ...]
    logging.info("--- Finished Merfish Data Processing ---")
    return (
        all_edges_df,
        edges_2_from,
        edges_2_to,
        edges_w,
        edges_dict,
        train_keys,
        val_keys,
        test_keys,
        groups,
        metadata,
    )


def process_starmap_data() -> Tuple[
    Optional[pd.DataFrame],
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],
    List[str],  # train keys
    List[str],  # test keys
    Dict[str, List[str]],  # groups (redefined from process_dataset)
    pd.DataFrame,  # metadata
]:
    
    """Process the Starmap dataset using a consolidated Parquet file.
    
    Expects `all_edges_weight.parquet` and `metadata.pkl` in {STARMAP_DIR}/
    Also loads train/test split information if `split_manifest.csv` exists.
    """
    
    logging.info(f"--- Starting Starmap Data Processing from {STARMAP_DIR} ---")
    metadata_path = os.path.join(STARMAP_DIR, "metadata.pkl")
    logging.info(f"Loading Starmap metadata from {metadata_path}...")
    metadata = pd.read_pickle(metadata_path)
    logging.info("Starmap metadata loaded.")

    if FULL_CELL == True:
        edgefile = "all_edges_weight_full.parquet"
    else:
        edgefile = "all_edges_weight.parquet"
    all_edges_df, edges_2_from, edges_2_to, edges_w, edges_dict, groups = (
        process_dataset_from_parquet_with_weight(
            STARMAP_DIR,
            metadata,
            parquet_filename=edgefile,
        )
    )
    
    # --- Load Train/Val/Test Split ---
    train_keys, val_keys, test_keys = [], [], []
    manifest_path = os.path.join(STARMAP_DIR, "split_manifest.csv")
    all_group_keys = list(groups.keys())  # Get all keys present in the data
    try:
        logging.info(f"Attempting to load train/val/test split from {manifest_path}...")
        manifest = pd.read_csv(manifest_path)
        manifest["split"] = manifest["split"].astype(str).str.lower()

        # Extract keys for each split
        train_keys = manifest[manifest["split"] == "train"]["sample_id"].tolist()
        val_keys = manifest[manifest["split"] == "val"]["sample_id"].tolist()
        test_keys = manifest[manifest["split"] == "test"]["sample_id"].tolist()

        # Filter keys to only include those actually present in the loaded data groups
        train_keys = [k for k in train_keys if k in all_group_keys]
        val_keys = [k for k in val_keys if k in all_group_keys]
        test_keys = [k for k in test_keys if k in all_group_keys]

        logging.info(
            f"Loaded split from manifest: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
        )

        # Basic validation: Ensure no overlap between splits
        if (
            (set(train_keys) & set(val_keys))
            or (set(train_keys) & set(test_keys))
            or (set(val_keys) & set(test_keys))
        ):
            logging.warning(
                "Overlap detected between train/val/test splits from manifest!",
            )
            # Depending on policy, could raise error or just warn

    except FileNotFoundError:
        logging.warning(
            f"Split manifest {manifest_path} not found. Performing default random 80/10/10 split.",
        )
        # Fallback to random split
        from sklearn.model_selection import train_test_split

        from spatiGNN.config.config import (  # Assume VAL_FRACTION exists
            RANDOM_SEED,
            TRAIN_FRACTION,
            VAL_FRACTION,
        )

        if all_group_keys:
            if len(all_group_keys) < 3:  # Need at least 3 samples for 3-way split
                logging.exception(
                    f"Cannot perform 3-way split with only {len(all_group_keys)} samples. Adjust fractions or manifest.",
                )
                # Assign all to train, empty val/test as a fallback?
                train_keys = all_group_keys
                val_keys, test_keys = [], []
            else:
                # Calculate split sizes
                test_size = 1.0 - TRAIN_FRACTION - VAL_FRACTION
                val_relative_size = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)

                if test_size <= 0 or val_relative_size <= 0 or val_relative_size >= 1:
                    logging.exception(
                        f"Invalid train/val fractions ({TRAIN_FRACTION}/{VAL_FRACTION}). Cannot perform split.",
                    )
                    train_keys = all_group_keys  # Fallback: all to train
                    val_keys, test_keys = [], []
                else:
                    # Split into train+val and test
                    train_val_keys, test_keys = train_test_split(
                        all_group_keys,
                        test_size=test_size,
                        random_state=RANDOM_SEED,
                    )
                    # Split train+val into train and val
                    train_keys, val_keys = train_test_split(
                        train_val_keys,
                        test_size=val_relative_size,  # Relative to train_val set
                        random_state=RANDOM_SEED,  # Use same seed for consistency
                    )
                    logging.info(
                        f"Performed random split: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
                    )
        else:
            logging.warning("No group keys found to perform split.")
            train_keys, val_keys, test_keys = [], [], []

    except Exception as e:
        logging.error(
            f"Error loading or processing split manifest {manifest_path}: {e}. Using empty splits.",
            exc_info=True,
        )
        train_keys, val_keys, test_keys = [], [], []
    # --- End Split Loading ---
    
    logging.info("--- Finished Starmap Data Processing ---")
    return (
        all_edges_df,
        edges_2_from,
        edges_2_to,
        edges_w,
        edges_dict,
        train_keys,
        val_keys,
        test_keys,
        groups,
        metadata,
    )


def process_slideseq_data() -> Tuple[
    Optional[pd.DataFrame],
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],
    List[str],  # train keys
    List[str],  # test keys
    Dict[str, List[str]],  # groups (redefined from process_dataset)
    pd.DataFrame,  # metadata
]:
    
    """Process the Slideseq dataset using a consolidated Parquet file.
    
    Expects `all_edges_weight.parquet` and `metadata.pkl` in {SLIDESEQ_DIR}/
    Also loads train/test split information if `split_manifest.csv` exists.
    """
    
    logging.info(f"--- Starting Slideseq Data Processing from {SLIDESEQ_DIR} ---")
    metadata_path = os.path.join(SLIDESEQ_DIR, "metadata.pkl")
    logging.info(f"Loading Slideseq metadata from {metadata_path}...")
    metadata = pd.read_pickle(metadata_path)
    logging.info("Slideseq metadata loaded.")

    if FULL_CELL == True:
        edgefile = "all_edges_weight_full.parquet"
    else:
        edgefile = "all_edges_weight.parquet"
    all_edges_df, edges_2_from, edges_2_to, edges_w, edges_dict, groups = (
        process_dataset_from_parquet_with_weight(
            SLIDESEQ_DIR,
            metadata,
            parquet_filename=edgefile,
        )
    )
    
    # --- Load Train/Val/Test Split ---
    train_keys, val_keys, test_keys = [], [], []
    manifest_path = os.path.join(SLIDESEQ_DIR, "split_manifest.csv")
    all_group_keys = list(groups.keys())  # Get all keys present in the data
    try:
        logging.info(f"Attempting to load train/val/test split from {manifest_path}...")
        manifest = pd.read_csv(manifest_path)
        manifest["split"] = manifest["split"].astype(str).str.lower()

        # Extract keys for each split
        train_keys = manifest[manifest["split"] == "train"]["sample_id"].tolist()
        val_keys = manifest[manifest["split"] == "val"]["sample_id"].tolist()
        test_keys = manifest[manifest["split"] == "test"]["sample_id"].tolist()

        # Filter keys to only include those actually present in the loaded data groups
        train_keys = [k for k in train_keys if k in all_group_keys]
        val_keys = [k for k in val_keys if k in all_group_keys]
        test_keys = [k for k in test_keys if k in all_group_keys]

        logging.info(
            f"Loaded split from manifest: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
        )

        # Basic validation: Ensure no overlap between splits
        if (
            (set(train_keys) & set(val_keys))
            or (set(train_keys) & set(test_keys))
            or (set(val_keys) & set(test_keys))
        ):
            logging.warning(
                "Overlap detected between train/val/test splits from manifest!",
            )
            # Depending on policy, could raise error or just warn

    except FileNotFoundError:
        logging.warning(
            f"Split manifest {manifest_path} not found. Performing default random 80/10/10 split.",
        )
        # Fallback to random split
        from sklearn.model_selection import train_test_split

        from spatiGNN.config.config import (  # Assume VAL_FRACTION exists
            RANDOM_SEED,
            TRAIN_FRACTION,
            VAL_FRACTION,
        )

        if all_group_keys:
            if len(all_group_keys) < 3:  # Need at least 3 samples for 3-way split
                logging.exception(
                    f"Cannot perform 3-way split with only {len(all_group_keys)} samples. Adjust fractions or manifest.",
                )
                # Assign all to train, empty val/test as a fallback?
                train_keys = all_group_keys
                val_keys, test_keys = [], []
            else:
                # Calculate split sizes
                test_size = 1.0 - TRAIN_FRACTION - VAL_FRACTION
                val_relative_size = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)

                if test_size <= 0 or val_relative_size <= 0 or val_relative_size >= 1:
                    logging.exception(
                        f"Invalid train/val fractions ({TRAIN_FRACTION}/{VAL_FRACTION}). Cannot perform split.",
                    )
                    train_keys = all_group_keys  # Fallback: all to train
                    val_keys, test_keys = [], []
                else:
                    # Split into train+val and test
                    train_val_keys, test_keys = train_test_split(
                        all_group_keys,
                        test_size=test_size,
                        random_state=RANDOM_SEED,
                    )
                    # Split train+val into train and val
                    train_keys, val_keys = train_test_split(
                        train_val_keys,
                        test_size=val_relative_size,  # Relative to train_val set
                        random_state=RANDOM_SEED,  # Use same seed for consistency
                    )
                    logging.info(
                        f"Performed random split: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
                    )
        else:
            logging.warning("No group keys found to perform split.")
            train_keys, val_keys, test_keys = [], [], []

    except Exception as e:
        logging.error(
            f"Error loading or processing split manifest {manifest_path}: {e}. Using empty splits.",
            exc_info=True,
        )
        train_keys, val_keys, test_keys = [], [], []
    # --- End Split Loading ---
    
    logging.info("--- Finished Slideseq Data Processing ---")
    return (
        all_edges_df,
        edges_2_from,
        edges_2_to,
        edges_w,
        edges_dict,
        train_keys,
        val_keys,
        test_keys,
        groups,
        metadata,
    )


def process_merfish_by_region_data() -> Tuple[
    Optional[pd.DataFrame],
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],
    List[str],  # train keys
    List[str],  # test keys
    Dict[str, List[str]],  # groups (redefined from process_dataset)
    pd.DataFrame,  # metadata
]:
    """Process the Merfish dataset using a consolidated Parquet file.

    Expects `all_edges.parquet` and `metadata.pkl` in {MERFISH_DIR}/
    Also loads train/test split information if `split_manifest.csv` exists.
    """
    
    logging.info(f"--- Starting Merfish Data Processing from {MERFISH_DIR} ---")
    metadata_path = os.path.join(MERFISH_REGION_DIR, "metadata.pkl")
    logging.info(f"Loading Merfish metadata from {metadata_path}...")
    metadata = pd.read_pickle(metadata_path)
    logging.info("Merfish metadata loaded.")

    # Use the new function to load from Parquet
    # all_edges_df, edges_2_from, edges_2_to, edges_dict, groups = (
        # process_dataset_from_parquet(
            # MERFISH_DIR,
            # metadata,
            # parquet_filename="all_edges.parquet",
        # )
    # )
    
    if FULL_CELL == True:
        edgefile = "all_edges_weight_full.parquet"
    else:
        edgefile = "all_edges_weight.parquet"
    all_edges_df, edges_2_from, edges_2_to, edges_w, edges_dict, groups = (
        process_dataset_from_parquet_with_weight(
            MERFISH_REGION_DIR,
            metadata,
            parquet_filename=edgefile,
        )
    )

    # --- Load Train/Val/Test Split ---
    train_keys, val_keys, test_keys = [], [], []
    manifest_path = os.path.join(MERFISH_REGION_DIR, "split_manifest.csv")
    # manifest_path = os.path.join(MERFISH_DIR, "split_manifest_test.csv")
    all_group_keys = list(groups.keys())  # Get all keys present in the data
    try:
        logging.info(f"Attempting to load train/val/test split from {manifest_path}...")
        manifest = pd.read_csv(manifest_path)
        manifest["split"] = manifest["split"].astype(str).str.lower()

        # Extract keys for each split
        train_keys = manifest[manifest["split"] == "train"]["sample_id"].tolist()
        val_keys = manifest[manifest["split"] == "val"]["sample_id"].tolist()
        test_keys = manifest[manifest["split"] == "test"]["sample_id"].tolist()

        # Filter keys to only include those actually present in the loaded data groups
        train_keys = [k for k in train_keys if k in all_group_keys]
        val_keys = [k for k in val_keys if k in all_group_keys]
        test_keys = [k for k in test_keys if k in all_group_keys]

        logging.info(
            f"Loaded split from manifest: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
        )

        # Basic validation: Ensure no overlap between splits
        if (
            (set(train_keys) & set(val_keys))
            or (set(train_keys) & set(test_keys))
            or (set(val_keys) & set(test_keys))
        ):
            logging.warning(
                "Overlap detected between train/val/test splits from manifest!",
            )
            # Depending on policy, could raise error or just warn

    except FileNotFoundError:
        logging.warning(
            f"Split manifest {manifest_path} not found. Performing default random 80/10/10 split.",
        )
        # Fallback to random split
        from sklearn.model_selection import train_test_split

        from spatiGNN.config.config import (  # Assume VAL_FRACTION exists
            RANDOM_SEED,
            TRAIN_FRACTION,
            VAL_FRACTION,
        )

        if all_group_keys:
            if len(all_group_keys) < 3:  # Need at least 3 samples for 3-way split
                logging.exception(
                    f"Cannot perform 3-way split with only {len(all_group_keys)} samples. Adjust fractions or manifest.",
                )
                # Assign all to train, empty val/test as a fallback?
                train_keys = all_group_keys
                val_keys, test_keys = [], []
            else:
                # Calculate split sizes
                test_size = 1.0 - TRAIN_FRACTION - VAL_FRACTION
                val_relative_size = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)

                if test_size <= 0 or val_relative_size <= 0 or val_relative_size >= 1:
                    logging.exception(
                        f"Invalid train/val fractions ({TRAIN_FRACTION}/{VAL_FRACTION}). Cannot perform split.",
                    )
                    train_keys = all_group_keys  # Fallback: all to train
                    val_keys, test_keys = [], []
                else:
                    # Split into train+val and test
                    train_val_keys, test_keys = train_test_split(
                        all_group_keys,
                        test_size=test_size,
                        random_state=RANDOM_SEED,
                    )
                    # Split train+val into train and val
                    train_keys, val_keys = train_test_split(
                        train_val_keys,
                        test_size=val_relative_size,  # Relative to train_val set
                        random_state=RANDOM_SEED,  # Use same seed for consistency
                    )
                    logging.info(
                        f"Performed random split: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
                    )
        else:
            logging.warning("No group keys found to perform split.")
            train_keys, val_keys, test_keys = [], [], []

    except Exception as e:
        logging.error(
            f"Error loading or processing split manifest {manifest_path}: {e}. Using empty splits.",
            exc_info=True,
        )
        train_keys, val_keys, test_keys = [], [], []
    # --- End Split Loading ---

    # Adjust return tuple to include val_keys
    # New signature: -> Tuple[..., List[str], List[str], List[str], ...]
    logging.info("--- Finished Merfish Data Processing ---")
    return (
        all_edges_df,
        edges_2_from,
        edges_2_to,
        edges_w,
        edges_dict,
        train_keys,
        val_keys,
        test_keys,
        groups,
        metadata,
    )


def process_xenium_data() -> Tuple[
    Optional[pd.DataFrame],
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],
    List[str],  # train keys
    List[str],  # test keys
    Dict[str, List[str]],  # groups (redefined from process_dataset)
    pd.DataFrame,  # metadata
]:
    """Process the Xenium dataset using a consolidated Parquet file.

    Expects `all_edges.parquet` and `metadata.pkl` in {XENIUM_DIR}/
    Also loads train/test split information if `split_manifest.csv` exists.
    """
    
    logging.info(f"--- Starting Xenium Data Processing from {XENIUM_DIR} ---")
    metadata_path = os.path.join(XENIUM_DIR, "metadata.pkl")
    logging.info(f"Loading Xenium metadata from {metadata_path}...")
    metadata = pd.read_pickle(metadata_path)
    logging.info("Xenium metadata loaded.")

    # Use the new function to load from Parquet
    # all_edges_df, edges_2_from, edges_2_to, edges_dict, groups = (
        # process_dataset_from_parquet(
            # MERFISH_DIR,
            # metadata,
            # parquet_filename="all_edges.parquet",
        # )
    # )
    
    if FULL_CELL == True:
        edgefile = "all_edges_weight_full.parquet"
    else:
        edgefile = "all_edges_weight.parquet"
    all_edges_df, edges_2_from, edges_2_to, edges_w, edges_dict, groups = (
        process_dataset_from_parquet_with_weight(
            XENIUM_DIR,
            metadata,
            parquet_filename=edgefile,
        )
    )

    # --- Load Train/Val/Test Split ---
    train_keys, val_keys, test_keys = [], [], []
    manifest_path = os.path.join(XENIUM_DIR, "split_manifest.csv")
    all_group_keys = list(groups.keys())  # Get all keys present in the data
    try:
        logging.info(f"Attempting to load train/val/test split from {manifest_path}...")
        manifest = pd.read_csv(manifest_path)
        manifest["split"] = manifest["split"].astype(str).str.lower()

        # Extract keys for each split
        train_keys = manifest[manifest["split"] == "train"]["sample_id"].tolist()
        val_keys = manifest[manifest["split"] == "val"]["sample_id"].tolist()
        test_keys = manifest[manifest["split"] == "test"]["sample_id"].tolist()

        # Filter keys to only include those actually present in the loaded data groups
        train_keys = [k for k in train_keys if k in all_group_keys]
        val_keys = [k for k in val_keys if k in all_group_keys]
        test_keys = [k for k in test_keys if k in all_group_keys]

        logging.info(
            f"Loaded split from manifest: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
        )

        # Basic validation: Ensure no overlap between splits
        if (
            (set(train_keys) & set(val_keys))
            or (set(train_keys) & set(test_keys))
            or (set(val_keys) & set(test_keys))
        ):
            logging.warning(
                "Overlap detected between train/val/test splits from manifest!",
            )
            # Depending on policy, could raise error or just warn

    except FileNotFoundError:
        logging.warning(
            f"Split manifest {manifest_path} not found. Performing default random 80/10/10 split.",
        )
        # Fallback to random split
        from sklearn.model_selection import train_test_split

        from spatiGNN.config.config import (  # Assume VAL_FRACTION exists
            RANDOM_SEED,
            TRAIN_FRACTION,
            VAL_FRACTION,
        )

        if all_group_keys:
            if len(all_group_keys) < 3:  # Need at least 3 samples for 3-way split
                logging.exception(
                    f"Cannot perform 3-way split with only {len(all_group_keys)} samples. Adjust fractions or manifest.",
                )
                # Assign all to train, empty val/test as a fallback?
                train_keys = all_group_keys
                val_keys, test_keys = [], []
            else:
                # Calculate split sizes
                test_size = 1.0 - TRAIN_FRACTION - VAL_FRACTION
                val_relative_size = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)

                if test_size <= 0 or val_relative_size <= 0 or val_relative_size >= 1:
                    logging.exception(
                        f"Invalid train/val fractions ({TRAIN_FRACTION}/{VAL_FRACTION}). Cannot perform split.",
                    )
                    train_keys = all_group_keys  # Fallback: all to train
                    val_keys, test_keys = [], []
                else:
                    # Split into train+val and test
                    train_val_keys, test_keys = train_test_split(
                        all_group_keys,
                        test_size=test_size,
                        random_state=RANDOM_SEED,
                    )
                    # Split train+val into train and val
                    train_keys, val_keys = train_test_split(
                        train_val_keys,
                        test_size=val_relative_size,  # Relative to train_val set
                        random_state=RANDOM_SEED,  # Use same seed for consistency
                    )
                    logging.info(
                        f"Performed random split: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
                    )
        else:
            logging.warning("No group keys found to perform split.")
            train_keys, val_keys, test_keys = [], [], []

    except Exception as e:
        logging.error(
            f"Error loading or processing split manifest {manifest_path}: {e}. Using empty splits.",
            exc_info=True,
        )
        train_keys, val_keys, test_keys = [], [], []
    # --- End Split Loading ---

    # Adjust return tuple to include val_keys
    # New signature: -> Tuple[..., List[str], List[str], List[str], ...]
    logging.info("--- Finished Merfish Data Processing ---")
    return (
        all_edges_df,
        edges_2_from,
        edges_2_to,
        edges_w,
        edges_dict,
        train_keys,
        val_keys,
        test_keys,
        groups,
        metadata,
    )


def process_stereoseq_data() -> Tuple[
    Optional[pd.DataFrame],
    Dict[str, List[int]],
    Dict[str, List[int]],
    Dict[str, List[float]],
    Dict[str, Dict[int, List[int]]],
    Dict[str, List[str]],
    List[str],  # train keys
    List[str],  # test keys
    Dict[str, List[str]],  # groups (redefined from process_dataset)
    pd.DataFrame,  # metadata
]:
    """Process the stereoseq dataset using a consolidated Parquet file.

    Expects `all_edges.parquet` and `metadata.pkl` in {STEREOSEQ_DIR}/
    Also loads train/test split information if `split_manifest.csv` exists.
    """
    
    logging.info(f"--- Starting Stereo-seq Data Processing from {STEREOSEQ_DIR} ---")
    metadata_path = os.path.join(STEREOSEQ_DIR, "metadata.pkl")
    logging.info(f"Loading Stereo-seq metadata from {metadata_path}...")
    metadata = pd.read_pickle(metadata_path)
    logging.info("Stereo-seq metadata loaded.")

    # Use the new function to load from Parquet
    # all_edges_df, edges_2_from, edges_2_to, edges_dict, groups = (
        # process_dataset_from_parquet(
            # MERFISH_DIR,
            # metadata,
            # parquet_filename="all_edges.parquet",
        # )
    # )
    
    if FULL_CELL == True:
        edgefile = "all_edges_weight_full.parquet"
    else:
        edgefile = "all_edges_weight.parquet"
    all_edges_df, edges_2_from, edges_2_to, edges_w, edges_dict, groups = (
        process_dataset_from_parquet_with_weight(
            STEREOSEQ_DIR,
            metadata,
            parquet_filename=edgefile,
        )
    )

    # --- Load Train/Val/Test Split ---
    train_keys, val_keys, test_keys = [], [], []
    manifest_path = os.path.join(STEREOSEQ_DIR, "split_manifest.csv")
    all_group_keys = list(groups.keys())  # Get all keys present in the data
    try:
        logging.info(f"Attempting to load train/val/test split from {manifest_path}...")
        manifest = pd.read_csv(manifest_path)
        manifest["split"] = manifest["split"].astype(str).str.lower()

        # Extract keys for each split
        train_keys = manifest[manifest["split"] == "train"]["sample_id"].tolist()
        val_keys = manifest[manifest["split"] == "val"]["sample_id"].tolist()
        test_keys = manifest[manifest["split"] == "test"]["sample_id"].tolist()

        # Filter keys to only include those actually present in the loaded data groups
        train_keys = [k for k in train_keys if k in all_group_keys]
        val_keys = [k for k in val_keys if k in all_group_keys]
        test_keys = [k for k in test_keys if k in all_group_keys]

        logging.info(
            f"Loaded split from manifest: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
        )

        # Basic validation: Ensure no overlap between splits
        if (
            (set(train_keys) & set(val_keys))
            or (set(train_keys) & set(test_keys))
            or (set(val_keys) & set(test_keys))
        ):
            logging.warning(
                "Overlap detected between train/val/test splits from manifest!",
            )
            # Depending on policy, could raise error or just warn

    except FileNotFoundError:
        logging.warning(
            f"Split manifest {manifest_path} not found. Performing default random 80/10/10 split.",
        )
        # Fallback to random split
        from sklearn.model_selection import train_test_split

        from spatiGNN.config.config import (  # Assume VAL_FRACTION exists
            RANDOM_SEED,
            TRAIN_FRACTION,
            VAL_FRACTION,
        )

        if all_group_keys:
            if len(all_group_keys) < 3:  # Need at least 3 samples for 3-way split
                logging.exception(
                    f"Cannot perform 3-way split with only {len(all_group_keys)} samples. Adjust fractions or manifest.",
                )
                # Assign all to train, empty val/test as a fallback?
                train_keys = all_group_keys
                val_keys, test_keys = [], []
            else:
                # Calculate split sizes
                test_size = 1.0 - TRAIN_FRACTION - VAL_FRACTION
                val_relative_size = VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION)

                if test_size <= 0 or val_relative_size <= 0 or val_relative_size >= 1:
                    logging.exception(
                        f"Invalid train/val fractions ({TRAIN_FRACTION}/{VAL_FRACTION}). Cannot perform split.",
                    )
                    train_keys = all_group_keys  # Fallback: all to train
                    val_keys, test_keys = [], []
                else:
                    # Split into train+val and test
                    train_val_keys, test_keys = train_test_split(
                        all_group_keys,
                        test_size=test_size,
                        random_state=RANDOM_SEED,
                    )
                    # Split train+val into train and val
                    train_keys, val_keys = train_test_split(
                        train_val_keys,
                        test_size=val_relative_size,  # Relative to train_val set
                        random_state=RANDOM_SEED,  # Use same seed for consistency
                    )
                    logging.info(
                        f"Performed random split: {len(train_keys)} train, {len(val_keys)} val, {len(test_keys)} test keys.",
                    )
        else:
            logging.warning("No group keys found to perform split.")
            train_keys, val_keys, test_keys = [], [], []

    except Exception as e:
        logging.error(
            f"Error loading or processing split manifest {manifest_path}: {e}. Using empty splits.",
            exc_info=True,
        )
        train_keys, val_keys, test_keys = [], [], []
    # --- End Split Loading ---

    # Adjust return tuple to include val_keys
    # New signature: -> Tuple[..., List[str], List[str], List[str], ...]
    logging.info("--- Finished Merfish Data Processing ---")
    return (
        all_edges_df,
        edges_2_from,
        edges_2_to,
        edges_w,
        edges_dict,
        train_keys,
        val_keys,
        test_keys,
        groups,
        metadata,
    )

    
def get_sliced_expression_path(base_data_dir: str | Path, group_key: str) -> Path:
    """Return path to a pre-sliced h5ad file for a given group key, assuming a standard subfolder.

    Assumes sliced files are in `<base_data_dir>/gene_exp_matrix_sliced/<group_key>.h5ad`
    """
    # Convert base_data_dir to Path object if it's a string
    if isinstance(base_data_dir, str):
        base_data_dir = Path(base_data_dir)

    sliced_dir = base_data_dir / "gene_exp_matrix_sliced"
    path = sliced_dir / f"{group_key}.h5ad"
    # path = SLICED_DIR / f"{group_key}.h5ad"
    # Optional: Add a check if the file exists
    # if not path.exists():
    #     logging.warning(f"Sliced expression file not found for key {group_key} at {path}")
    #     # Depending on desired behavior, could return None or raise error
    
    return path


def load_expression_data(
    file_path: str,
    total_genes: List[str],
    target_sum: float = 1e4,
) -> pd.DataFrame:
    """Load and preprocess expression data from h5ad file.

    Args:
        file_path: Path to h5ad file containing expression data
        total_genes: List of genes to subset the expression matrix to
        target_sum: Target sum for total count normalization (default: 1e4)

    """
    logging.debug(f"Loading expression data from {file_path}...")
    # Use backed='r' for memory-mapped reading
    # X = scanpy.read_h5ad(file_path, backed='r+') # Remove backed mode
    try:
        adata = scanpy.read_h5ad(file_path)  # Load fully into memory
        logging.debug(f"Successfully loaded {file_path} into memory.")
    except FileNotFoundError:
        logging.exception(f"Expression file not found: {file_path}")
        # Return an empty DataFrame or raise an error, depending on desired handling
        return pd.DataFrame(index=total_genes).fillna(0)
    except Exception as e:
        logging.error(f"Error loading expression file {file_path}: {e}", exc_info=True)
        # Return an empty DataFrame or raise an error
        return pd.DataFrame(index=total_genes).fillna(0)

    logging.debug("Normalizing total counts...")
    # scanpy.pp.normalize_total(X, target_sum=target_sum) # Use adata
    scanpy.pp.normalize_total(adata, target_sum=target_sum)
    logging.debug("Applying log1p transformation...")
    # scanpy.pp.log1p(X) # Use adata
    scanpy.pp.log1p(adata)
    # Convert to DataFrame - this will load data into memory if not already
    # If memory is still an issue, subsequent processing might need chunking/iteration
    logging.debug("Converting to DataFrame and transposing...")
    # expression = X.to_df().T # Use adata
    # Set gene_symbol as index
    try:
        adata.var.set_index("gene_symbol", inplace=True)
    except:
        pass   
    try:
        adata.var.set_index("features", inplace=True)
    except:
        pass
    expression = adata.to_df().T
    expression.index = expression.index.str.upper()

    # allow genes that are present in `total_genes` but absent in this slice
    # -> they are created with all-zero expression so shapes stay consistent
    logging.debug(
        f"Reindexing expression matrix to {len(total_genes)} total genes and filling NaNs...",
    )
    expression = expression.reindex(total_genes).fillna(0)

    # Check if expression matrix is all zeros after reindexing
    if expression.values.nonzero()[0].size == 0:
        logging.error(
            "Expression matrix is all zeros after reindexing. This may indicate a problem with the data or gene list."
        )
        raise ValueError("Expression matrix is all zeros after reindexing")

    logging.debug(f"Finished loading expression data. Shape: {expression.shape}") 
    
    return expression


def prepare_graph_data(
    expression: pd.DataFrame,
    cells_for_group: List[str],  # Pass the specific list of cells for this graph
    cell_connected_gene: pd.DataFrame,
    gene_pairs: pd.DataFrame,
) -> Tuple[
    Dict[str, Any],
    np.ndarray,
    Tuple[np.ndarray, np.ndarray],
    List[int],
    List[int],
]:
    """Prepare data for building a heterogeneous graph.

    Args:
        expression: DataFrame of gene expression (genes as index, cells as columns).
        cells_for_group: List of cell identifiers for the current graph group.
        cell_connected_gene: DataFrame linking genes to cells.
        gene_pairs: DataFrame of gene-gene interactions.

    Returns:
        A tuple containing:
            - data_dict: Dictionary for dgl.heterograph.
            - matrix: Processed expression matrix (NumPy array).
            - nonzero: Tuple of (row_indices, col_indices) for non-zero entries in the matrix.
            - index_gene1: List of source gene indices for gene-gene edges.
            - index_gene2: List of target gene indices for gene-gene edges.

    """
    logging.info("Preparing graph data...")

    # Ensure expression index is uppercase for consistency
    if not expression.index.is_unique:
        logging.warning(
            "Duplicate gene identifiers found in expression index. Keeping first occurrence.",
        )
        expression = expression[~expression.index.duplicated(keep="first")]
    expression.index = expression.index.str.upper()

    # Filter expression matrix to include only cells for the current group
    # Ensure columns are strings if cell identifiers are strings
    expression_cols_str = expression.columns.astype(str)
    cells_for_group_str = [str(c) for c in cells_for_group]

    # Preserve the original ordering from metadata when selecting columns
    expression_cols_lookup = set(expression_cols_str)
    # Align column ordering with the sorted order used to build the edge indices
    common_cells = sorted(c for c in cells_for_group_str if c in expression_cols_lookup)
    
    if len(common_cells) < len(cells_for_group_str):
        missing = sum(1 for c in cells_for_group_str if c not in expression_cols_lookup)
        logging.warning(
            f"Could not find expression data for {missing} out of {len(cells_for_group_str)} cells in the group. Using {len(common_cells)} cells.",
        )
        if not common_cells:
            logging.error(
                "No cells from the group found in the expression data. Cannot create graph.",
            )
            # Return empty structures or raise an error
            return {}, np.array([]), (np.array([]), np.array([])), [], []

    matrix = expression[common_cells]  # Use the intersection

    # Ensure cell_connected_gene uses uppercase gene names
    cell_connected_gene[0] = cell_connected_gene[0].str.upper()
    genes_to_keep = cell_connected_gene[0].unique()  # Genes known to connect to cells

    # Filter matrix rows based on cell_connected_gene (optional, based on config/logic)
    # if GENE_2_CELL: # Assuming GENE_2_CELL is a global config or passed argument
    #     logging.info("Filtering expression matrix to include only genes connected to cells.")
    #     # Find genes in the matrix that are also in genes_to_keep
    #     matrix_genes = matrix.index
    #     valid_genes = matrix_genes.intersection(genes_to_keep)
    #     matrix = matrix.loc[valid_genes]
    # else:
    #     logging.info("Not filtering expression by cell-connected genes.")

    # Ensure gene_pairs use uppercase gene names
    gene_pairs["gene1"] = gene_pairs["gene1"].str.upper()
    gene_pairs["gene2"] = gene_pairs["gene2"].str.upper()

    # --- Prepare Gene-Gene Edges ---
    logging.info("Processing gene-gene pairs...")
    index_gene1 = []
    index_gene2 = []
    present_genes = matrix.index  # Genes present in the current expression matrix
    gene_to_idx = {gene: idx for idx, gene in enumerate(present_genes)}

    # Filter pairs where both genes are present in the matrix
    valid_pairs = gene_pairs[
        gene_pairs["gene1"].isin(present_genes)
        & gene_pairs["gene2"].isin(present_genes)
    ]

    # Get indices efficiently
    index_gene1 = valid_pairs["gene1"].map(gene_to_idx).tolist()
    index_gene2 = valid_pairs["gene2"].map(gene_to_idx).tolist()
    logging.info(f"Found {len(index_gene1)} valid gene-gene edges for this graph.")

    # --- Convert Matrix and Find Non-Zero ---
    matrix = matrix.values  # Convert to NumPy array AFTER filtering and indexing
    # matrix = 1 / (1 + np.exp(-matrix)) # Sigmoid transform of the matrix
    if FULL_GENE == True:
        matrix[matrix == 0.0] = 1e-2
    nonzero = matrix.nonzero()  # Compute nonzero indices AFTER all filtering
    logging.info(f"Expression matrix shape after processing: {matrix.shape}")
    logging.info(f"Number of non-zero gene-cell interactions: {len(nonzero[0])}")

    # --- Create Data Dictionary for DGL ---
    logging.info("Creating data dictionary for DGL graph...")
    # Convert indices to tensors (use int64 for potential GPU usage)
    row_idx_tensor = torch.tensor(nonzero[0], dtype=torch.int64)
    col_idx_tensor = torch.tensor(nonzero[1], dtype=torch.int64)
    g1_idx_tensor = torch.tensor(index_gene1, dtype=torch.int64)
    g2_idx_tensor = torch.tensor(index_gene2, dtype=torch.int64)

    data_dict = {
        ("gene", "cell2gene", "cell"): (row_idx_tensor, col_idx_tensor),
        ("cell", "gene2cell", "gene"): (col_idx_tensor, row_idx_tensor),
    }
    # Only add gene2gene if edges exist
    # if index_gene1:
    if index_gene1 and GENE_2_GENE:
        data_dict[("gene", "gene2gene", "gene")] = (g1_idx_tensor, g2_idx_tensor)
    else:
        logging.warning("No gene-gene edges found or provided for this graph.")

    logging.info("Graph data preparation complete.")
    # Return the necessary components including the computed nonzero indices
    
    return data_dict, matrix, nonzero, index_gene1, index_gene2
