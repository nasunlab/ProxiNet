import os
import pandas as pd
from sklearn.neighbors import KDTree
from sklearn.metrics import accuracy_score, auc, precision_recall_curve, roc_curve
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple
from scipy.spatial.distance import jensenshannon, cdist
from tqdm import tqdm
from scipy.stats import spearmanr
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
try:
    import dgl
    from dgl import DGLHeteroGraph
except:
    pass


USE_WEIGHT = False
DEVICE = "cpu"
MERFISH_DIR = os.path.join("./spatiGNN_migration", "spatiGNN", "data", "merfish_data")
STARMAP_DIR = os.path.join("./spatiGNN_migration", "spatiGNN", "data", "starmap_data")
SLIDESEQ_DIR = os.path.join("./spatiGNN_migration", "spatiGNN", "data", "slideseq_data")


def get_jensenshannon(prediction_counts, truth_counts, unique_cell_names):
    
    """Calculate Jensen-Shannon distance between two distributions. Adapted from https://github.com/HKU-BAL/CellContrast.
    
    Arg:
        prediction_counts: Predicted cell type distribrion
        truth_counts: Ground truth cell type distribution
        unique_cell_names: Cell type categories
    Returns:
        jsd: Jensen-Shannon distance
        
    """
  
    prediction_datasets = []
    for cell_name in unique_cell_names:
        if(cell_name in prediction_counts):
            prediction_datasets.append(prediction_counts[cell_name])
        else:
            prediction_datasets.append(0)
            
    
    truth_datasets = []
    for cell_name in unique_cell_names:
        if(cell_name in truth_counts):
            truth_datasets.append(truth_counts[cell_name])
        else:
            truth_datasets.append(0)
    prediction_datasets = np.asarray(prediction_datasets)
    truth_datasets = np.asarray(truth_datasets)
    
    prediction_datasets = prediction_datasets/prediction_datasets.sum()
    truth_datasets = truth_datasets/truth_datasets.sum()
    
    jsd = jensenshannon(prediction_datasets, truth_datasets)
    
    return jsd


def calJSD(truth_sorted_ind, predicted_sorted_ind, all_cell_types, neighbor_num=200):
    
    """Calculate Jensen-Shannon Distance. Adapted from https://github.com/HKU-BAL/CellContrast.
    
    Args:
        truth_sorted_ind: Sorted indices of ground truth distances
        predicted_sorted_ind: Sorted indices of predicted distances
        all_cell_types: Cell type categories
        neighbor_num: Number of nearest neighbors used to calculate the distances
    
    Returns:
        jsd_list: List of JSD values for all cells
    
    """
    
    cell_type_set = set(all_cell_types)
    jsd_list = []
    
    for index, neighbor_idx in enumerate(predicted_sorted_ind):
        

        cur_truth_neighbor_idx = truth_sorted_ind[index][1:neighbor_num + 1]
        cur_predict_neighbor_idx = neighbor_idx[1:neighbor_num + 1]
        
        truth_neighbor_cell_types = np.take(all_cell_types, cur_truth_neighbor_idx)
        truth_counts = Counter(truth_neighbor_cell_types)
       
        predict_neighbor_cell_types = np.take(all_cell_types, cur_predict_neighbor_idx)
        predict_counts = Counter(predict_neighbor_cell_types)
        
        cur_jsd = get_jensenshannon(predict_counts, truth_counts, cell_type_set)
       
        jsd_list.append(cur_jsd) 
        
  
    return jsd_list


def calSpearmanRank(mat1, mat2):
    
    """Calculate statistics of Spearman's correlation coefficient. Adapted from https://github.com/HKU-BAL/CellContrast.
    
    Args:
        mat1: Predicted pair-wise distances of cells
        mat2: Truth pair-wise distances of cells
        
    Retunrs:
        spearman_corr: Spearman's correlatio coefficient
        spearman_p: P-value associated with SCC
    
    """
    
    spearman_corr = []
    spearman_p = []
    for i in tqdm(range(mat1.shape[0])):
        
        x = mat1[i]
        y = mat2[i]
    
        corr, pval = spearmanr(x, y)
        spearman_corr.append(corr)
        spearman_p.append(pval)
        
    return spearman_corr, spearman_p


def batch_negative_edge(
    N: int,
    dataset_key: str,
    batchsize: int,
    edges_2_from: Dict[str, List[int]],
    edges_2_to: Dict[str, List[int]],
    edges_dict: Dict[str, Dict[int, List[int]]],
) -> Tuple[
    List[int],
    List[int],
    List[int],
    List[int],
]:
    """Generate batches of positive and negative edges for training.

    Args:
        N: Number of cells
        dataset_key: Key identifying the dataset
        batchsize: Size of each batch
        edges_2_from: Dictionary mapping dataset keys to source node indices
        edges_2_to: Dictionary mapping dataset keys to target node indices
        edges_dict: Dictionary mapping dataset keys to adjacency lists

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
    ratio = 1
    
    neg_u = np.array([])
    neg_v = np.array([])
    attempts = 0
    max_attempts = 10 * len(
        u,
    )  # Set a limit, e.g., 10x the number of positive edges

    target_neg_count = len(u)  # We need as many negative edges as positive edges

    while len(neg_u) < target_neg_count:
        if attempts >= max_attempts:
            print(
                f"Negative sampling reached max attempts ({max_attempts}) for {dataset_key}. Using {len(neg_u)} negative edges instead of {target_neg_count}.",
            )
            break  # Exit loop if max attempts reached

        # Determine how many more negative edges are needed
        need = target_neg_count - len(neg_u)

        # Generate and cast new negative edges
        new_neg_u = np.random.choice(
            N,
            need,
        ).astype(
            np.int32,
        )  # <-- Cast to int32
        new_neg_v = np.random.choice(
            N,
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
        print(
            f"Batch size ({batchsize}) > number of positive edges ({len(pos_u)}). Reducing batch size.",
        )
        batchsize = len(pos_u)
    # pos_size = batchsize // 2
    pos_size = int(batchsize / (ratio + 1) * ratio)
    # neg_size = batchsize - pos_size
    neg_size = int(batchsize / (ratio + 1) * 1)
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


def batch_negative_edge_with_weight(
    # g: dgl.DGLHeteroGraph,
    g,
    dataset_key: str,
    batchsize: int,
    edges_2_from: Dict[str, List[int]],
    edges_2_to: Dict[str, List[int]],
    edges_w: Dict[str, List[float]],
    edges_dict: Dict[str, Dict[int, List[int]]],
    metadata: pd.DataFrame,
    groups: Dict[str, List[str]],
    coordinates: pd.DataFrame,
) -> Tuple[
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.Tensor]
]:
    """Generate batches of edges with weights for training.
    
    Args:
        g: Heterogeneous graph
        dataset_key: Key identifying the dataset
        batchsize: Size of each batch
        edges_2_from: Dictionary mapping dataset keys to source node indices
        edges_2_to: Dictionary mapping dataset keys to target node indices
        edges_w: Dictionary mapping dataset keys to edge weights
        edges_dict: Dictionary mapping dataset keys to adjacency lists
        metadata: DataFrame containing metadata
        groups: Dictionary mapping dataset keys to lists of group identifiers
        coordinates: DataFrame containing coordinates of each cell

    Returns:
        Tuple of (positive source nodes, positive target nodes,
                negative source nodes, negative target nodes, weights) as batches
    
    """

    # Ensure input edge indices are torch tensors and correct type
    u_from = torch.tensor(edges_2_from[dataset_key], dtype=torch.long)  # Use torch.long
    v_to = torch.tensor(edges_2_to[dataset_key], dtype=torch.long)  # Use torch.long
    w = torch.tensor(edges_w[dataset_key], dtype=torch.float)

    # Combine forward and reverse edges
    u = torch.cat([u_from, v_to])
    v = torch.cat([v_to, u_from])
    w = torch.cat([w, w])

    eids = np.arange(len(u))  # Use combined length
    eids = np.random.permutation(eids)
    pos_u, pos_v = u[eids], v[eids]  # Already torch.long tensors
    pos_w = w[eids]

    # Generate negative edges
    ratio = 1
    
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
        max_attempts = 10 * len(u)  # Set a limit, e.g., 10x the number of positive edges

        target_neg_count = len(u)  # We need as many negative edges as positive edges

        while len(neg_u) < target_neg_count:
            if attempts >= max_attempts:
                print(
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
            
            # if FULL_CELL == False:
                # sorted_group = np.sort(np.asarray(groups[dataset_key], dtype="U"))
                # first_underscore_idx = dataset_key.find("_")
                # cell_type = coordinates[coordinates["group_key"] == dataset_key[first_underscore_idx + 1:]]
                # for j in indices_to_check:
                    # ct_u = cell_type[cell_type["cell"] == sorted_group[int(neg_u[j])]]["class"].iloc[0]
                    # ct_v = cell_type[cell_type["cell"] == sorted_group[int(neg_v[j])]]["class"].iloc[0]
                    # if ct_u == ct_v or ct_u == "nan" or ct_v == "nan":
                        # valid[j] = False

            # Filter out invalid edges
            neg_u = neg_u[valid]
            neg_v = neg_v[valid]
            # --- End simplified check loop ---

            attempts += (
                need  # Increment attempts by the number needed in this iteration
            )
    
    try:
        first_underscore_idx = dataset_key.find("_")
        neg_w = batch_pair_distance(coordinates[coordinates["group_key"] == dataset_key[first_underscore_idx + 1:]], groups[dataset_key], neg_u, neg_v)
    except:
        neg_w = np.array([])
    # Create batches
    # Convert final negative indices to torch.long before splitting
    neg_u, neg_v = torch.tensor(neg_u, dtype=torch.long), torch.tensor(neg_v, dtype=torch.long)
    neg_w = torch.tensor(neg_w, dtype=torch.float)
    if batchsize > len(pos_u):
        print(
            f"Batch size ({batchsize}) > number of positive edges ({len(pos_u)}). Reducing batch size.",
        )
        batchsize = len(pos_u)

    pos_size = int(batchsize / (ratio + 1) * ratio)
    neg_size = int(batchsize / (ratio + 1) * 1)

    pos_split_u, pos_split_v = torch.split(pos_u, pos_size), torch.split(pos_v, pos_size)
    pos_w_split = torch.split(pos_w, pos_size)
    neg_split_u, neg_split_v = torch.split(neg_u, neg_size), torch.split(neg_v, neg_size)
    neg_w_split = torch.split(neg_w, neg_size)
    
    return pos_split_u, pos_split_v, neg_split_u, neg_split_v, pos_w_split, neg_w_split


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
    
    flat_map: Dict[Tuple[str, str], int] = {}
    for group, names in tqdm(groups.items(), desc="Building flat map"):
        sorted_names = np.sort(np.asarray(names, dtype="U"))
        for local_idx, cell_name in enumerate(sorted_names):
            flat_map[(group, cell_name)] = local_idx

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
        print(
            f"Dropped {dropped} edges due to missing cells in 'groups' map.",
        )
    src_idx = src_idx[valid]
    dst_idx = dst_idx[valid]
    grp_arr = grp_arr[valid]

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
    
    print("Building flat (group, cell) → local_index map…")
    flat_map: Dict[Tuple[str, str], int] = {}
    for group, names in tqdm(groups.items(), desc="Building flat map"):
        sorted_names = np.sort(np.asarray(names, dtype="U"))
        for local_idx, cell_name in enumerate(sorted_names):
            flat_map[(group, cell_name)] = local_idx
    print(f"  → {len(flat_map)} entries in flat_map")

    print("Vectorizing cell1/cell2 → indices lookups…")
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
        print(
            f"Dropped {dropped} edges due to missing cells in 'groups' map.",
        )
    src_idx = src_idx[valid]
    dst_idx = dst_idx[valid]
    w_arr = w_arr[valid]
    grp_arr = grp_arr[valid]

    print("Assembling return dictionaries…")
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

    return F.binary_cross_entropy_with_logits(scores, labels, pos_weight=pos_weight)


def compute_auc(
    pos_score: List[float],
    neg_score: List[float],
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

    scores = torch.cat([pos_score, neg_score]).cpu().detach().numpy()
    labels = torch.cat([torch.ones(pos_score.shape[0]), torch.zeros(neg_score.shape[0])]).numpy()

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auc_precision_recall = auc(recall, precision)

    fpr, tpr, t = roc_curve(labels, scores)
    auc_roc = auc(fpr, tpr)
    
    return accuracy_score(labels, scores > 0.5), auc_precision_recall, auc_roc


def rescaling(coordinates, true_coordinates):
    
    """Rescale the predicted coordinates to ground truth ranges.
        
    Args:
        coordinates: The predicted coordinates
        true_coordinates: The ground truth coordinates
    Returns:
        rescaled_coordinates: The rescaled coordinates by ranges
    
    """
    
    max_coor = np.max(coordinates, axis=0)
    min_coor = np.min(coordinates, axis=0)
    range_max = np.max(true_coordinates, axis=0)
    range_min = np.min(true_coordinates, axis=0)

    rescaled_coordinates = (coordinates - min_coor) / (max_coor - coordinates) * (range_max - range_min) + range_min

    return rescaled_coordinates


def calAUC(coordinates, true_coordinates, pos_u, pos_v, neg_u, neg_v):
    
    """Evaluation matrics of batched positive edges and negative edges.
    
    Args:
        coordinates: The predicted coordinates
        true_coordinates: The ground truth coordinates
        pos_u: Indices for positive edge sender
        pos_v: Indices for positive edge receiver
        neg_u: Indices for negative edge sender
        neg_v: Indices for negative edge receiver
    Returns:
        accuracy: ACC metric
        aupr: AUPR metric
        auroc: AUROC metric
        all_pos: all outputs for postive edges
        all_neg: all outputs for negative edges
    
    """
    
    all_pos_scores = []
    all_neg_scores = []
    # rescaled_coordinates = rescaling(coordinates, true_coordinates)
    rescaled_coordinates = coordinates
    
    for p_u, p_v, n_u, n_v in zip(pos_u, pos_v, neg_u, neg_v):
        pos_score = np.diag(cdist(rescaled_coordinates[p_u.numpy()], rescaled_coordinates[p_v.numpy()]))
        pos_score = (pos_score <= 0.02).astype(float)
        neg_score = np.diag(cdist(rescaled_coordinates[n_u.numpy()], rescaled_coordinates[n_v.numpy()]))
        neg_score = (neg_score <= 0.02).astype(float)

        all_pos_scores.append(pos_score)
        all_neg_scores.append(neg_score)

    all_pos = np.concatenate(all_pos_scores)
    all_neg = np.concatenate(all_neg_scores)
    accuracy, aupr, auroc = compute_auc(all_pos, all_neg)

    return accuracy, aupr, auroc, all_pos, all_neg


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
    # graphs: DGLHeteroGraph,
    graphs,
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
    print(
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
                print(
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
                print(
                    f"Missing auxiliary data for key {graph_key} (dataset: {dataset_key}, group: {group_key}). Skipping graph.",
                )
                continue
                
        except Exception as e:
            print(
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
            
            # Return empty/default metrics if batching fails for this graph
            return {"loss": float("nan"), "accuracy": 0.0, "aupr": 0.0, "auroc": 0.0}

        for p_u, p_v, n_u, n_v, pos_w, neg_w in zip(pos_u, pos_v, neg_u, neg_v, pos_weight, neg_weight):
            p_u, p_v = p_u.to(DEVICE), p_v.to(DEVICE)
            n_u, n_v = n_u.to(DEVICE), n_v.to(DEVICE)
            pos_w = pos_w.to(DEVICE)
            neg_w = neg_w.to(DEVICE)
            
            with torch.no_grad():
                h = model(graph, graph.ndata["feat"])["cell"]

                # Get embeddings for positive edges
                h_p_u = h[p_u]
                h_p_v = h[p_v]
                pos_score = predictor(h_p_u, h_p_v)

                # Get embeddings for negative edges
                h_n_u = h[n_u]
                h_n_v = h[n_v]
                neg_score = predictor(h_n_u, h_n_v)

                # Compute metrics
                if USE_WEIGHT == False:
                    loss = compute_loss(pos_score, neg_score)
                else:
                    loss = compute_loss_weight(pos_score, neg_score, pos_w, neg_w)
            
            # Collect metrics (use scores before potential sigmoid for stability if needed)
            losses.append(loss.item())
            # Use sigmoid scores for AUC calculation if compute_auc expects probabilities
            pos_score_prob = torch.sigmoid(pos_score)
            neg_score_prob = torch.sigmoid(neg_score)
            all_pos_scores.append(pos_score.cpu().detach().numpy())
            all_neg_scores.append(neg_score.cpu().detach().numpy())
        
        # Concatenate scores after the loop for efficiency
        if not all_pos_scores or not all_neg_scores:
            print(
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
        
    return {"loss": avg_epoch_loss, "accuracy": avg_epoch_acc, "aupr": avg_epoch_aupr, "auroc": avg_epoch_auroc, "all_loss": epoch_losses, "all_accuracy": epoch_accuracies, "all_aupr": epoch_auprs, "all_auroc": epoch_aurocs}