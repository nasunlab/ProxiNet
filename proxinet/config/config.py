"""
Configuration settings for the graph neural network project.
"""

import os
import torch
from typing import Optional
import pathlib
import logging

LOGGING_LEVEL = logging.INFO

# Find the project root directory (assuming config.py is in spatiGNN/config/)
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
# PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2] # Alternative using pathlib

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data directories (relative to project root)
DATASET = "merfish"
# DATASET = "starmap"
# DATASET = "slideseq"
MERFISH_DIR = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "merfish_data")
STARMAP_DIR = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "starmap_data")
SLIDESEQ_DIR = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "slideseq_data")  # Example if Slideseq data is moved
MERFISH_REGION_DIR = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "merfish_region_data")

# --- Add Merfish sliced directory ---
# MERFISH_GENE_EXP_DIR = pathlib.Path(MERFISH_DIR) / "gene_exp_matrix"
# MERFISH_SLICED_DIR = pathlib.Path(MERFISH_DIR) / "gene_exp_matrix_sliced"
# --- End add ---

# Model configuration
FEATURE_SIZE = None  # Will be set after loading total_genes
HIDDEN_FEATURES = 256
# HIDDEN_FEATURES = 64
# DROPOUT_RATE_1 = 0.8
DROPOUT_RATE_1 = 0.25
# DROPOUT_RATE_2 = 0.5
DROPOUT_RATE_2 = 0.25
DROPOUT_RATE_3 = 0.25
# LEARNING_RATE = 1e-4
LEARNING_RATE = 1e-5
L1_RATE = 1e-5
L2_RATE = 1e-5
BATCH_SIZE = 1024
# BATCH_SIZE = 5120
NUM_EPOCHS = 300
# NUM_EPOCHS = 1000

# Training configuration
# RESUME_TRAINING = False
RESUME_TRAINING = True
START_EPOCH = 'best'
# MODEL_PATH = pathlib.Path("trained_models")
MODEL_PATH = pathlib.Path(f"trained_models_{DATASET}")
# MODEL_PATH = pathlib.Path(f"trained_models_slideseq_to_{DATASET}")
# MODEL_PATH = pathlib.Path(f"trained_inferencers_{DATASET}")
TRAIN = True
# TRAIN = False
# TRAIN_WITH_INFERENCE = True
TRAIN_WITH_INFERENCE = False

# Feature flags
# GENE_2_GENE = True
GENE_2_GENE = False
GENE_2_CELL = True
USE_TORCH_COMPILE = False  # Enable/disable torch.compile (requires PyTorch 2.x+), Need Triton to be installed
USE_AMP = False  # Enable/disable Automatic Mixed Precision (requires CUDA, recommended DGL >= 2.5.1)
USE_WEIGHT = False
FULL_GENE = False
# FULL_CELL = True
FULL_CELL = False

# ------------------------------------------------------------------
# Train / validation / test split
# ------------------------------------------------------------------
# Fraction of *groups / samples* that go to each split.
TRAIN_FRACTION = 0.7
VAL_FRACTION = 0.1  # set to 0.0 if you don't want a val-split
TEST_FRACTION = 0.2  # must sum to 1.0 with the two lines above

# Reproducibility
RANDOM_SEED = 42  # Default seed for reproducibility

# If True, preserve the class/brain-section distribution in every split
STRATIFY_BY_LABEL = True
# ------------------------------------------------------------------

# File paths (relative to project root)
# Assuming these files are directly in spatiGNN/data/
TOTAL_GENES_PATH = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "total_genes.pkl")
# TOTAL_GENES_PATH = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "total_genes_imputation.pkl")
CELL_CONNECTED_GENE_PATH = os.path.join(
    PROJECT_ROOT,
    "spatiGNN",
    "data",
    # "ensembl_mapped",
    # "mouse.genes_link2cells_ensembl.txt",
    "mouse.genes_link2cells.txt",
)
KEGG_PAIRS_PATH = os.path.join(
    PROJECT_ROOT,
    "spatiGNN",
    "data",
    # "ensembl_mapped",
    # "KEGG_2019_Mouse.signaling.gene_gene_ensembl.txt",
    "KEGG_2019_Mouse.signaling.gene_gene.txt",
)
CHEA_PAIRS_PATH = os.path.join(
    PROJECT_ROOT,
    "spatiGNN",
    "data",
    # "ensembl_mapped",
    # "ChEA_2022.mouse.gene_gene_ensembl.txt",
    "ChEA_2022.mouse.gene_gene.txt",
)
BAD_GENES_PATH = os.path.join(PROJECT_ROOT, "spatiGNN", "data", "bad.pkl")

# Logging configuration (Update path if necessary)
LOG_DIR = "logs"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

LOG_FILE = (
    "log_hetrogenes_original_total.txt"  # Will be modified based on GENE_2_GENE flag
)


def get_log_file():
    """Get the appropriate log file name based on model configuration."""
    
    if GENE_2_GENE:
        return "log_hetrogenes_g_link_total.txt"
    
    return "log_hetrogenes_original_total.txt"


def get_model_paths(epoch):
    """Get the model and predictor save paths based on configuration."""
    
    if GENE_2_GENE:
        model_path = f"model_hetro_g_link_total_{epoch}.pt"
        pred_path = f"pred_hetro_g_link_total_{epoch}.pt"
    else:
        model_path = f"model_hetro_original_total_{epoch}.pt"
        pred_path = f"pred_hetro_original_total_{epoch}.pt"
        
    return model_path, pred_path


def get_checkpoint_path(epoch) -> str:
    """Get the consolidated checkpoint save path.

    Args:
        epoch: The epoch number. If None, returns path for the latest checkpoint. If 0, returns path for initial state (if any).

    Returns:
        Path to the checkpoint file.
    """
    
    # Define base filename pattern based on config
    base_name = ("hetrogenes_g_link_total" if GENE_2_GENE else "hetrogenes_original_total")
    tag_name = ("continuous" if USE_WEIGHT else "binary") 
    filename = f"ckpt_{base_name}_{tag_name}_{epoch}.pt"
    
    # Ensure MODEL_PATH directory exists (defined in config)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    
    return str(MODEL_PATH / filename)


def get_checkpoint_path_inference(epoch) -> str:
    """Get the consolidated checkpoint save path.

    Args:
        epoch: The epoch number. If None, returns path for the latest checkpoint. If 0, returns path for initial state (if any).

    Returns:
        Path to the checkpoint file.
    """
    
    # Define base filename pattern based on config
    base_name = ("hetrogenes_inference_g_link_total" if GENE_2_GENE else "hetrogenes_inference_original_total")
    filename = f"ckpt_{base_name}_{epoch}.pt"
    
    # Ensure MODEL_PATH directory exists (defined in config)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    
    return str(MODEL_PATH / filename)


def get_checkpoint_path_imputation(epoch) -> str:
    """Get the consolidated checkpoint save path.

    Args:
        epoch: The epoch number. If None, returns path for the latest checkpoint. If 0, returns path for initial state (if any).

    Returns:
        Path to the checkpoint file.
    """
    
    # Define base filename pattern based on config
    base_name = ("hetrogenes_imputation_g_link_total" if GENE_2_GENE else "hetrogenes_imputation_original_total")
    filename = f"ckpt_{base_name}_{epoch}.pt"
    
    # Ensure MODEL_PATH directory exists (defined in config)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    
    return str(MODEL_PATH / filename)
