# ProxiNet: A Heterogeneous Graph Neural Network for Inferring Spatial Organization of the Brain from Single-Cell Transcriptomics

This package implements full framework of ProxiNet which includes a main module (ProxiGNN) and two downstream processers (Predictor and Embedder). It provides flexible setting of parameters as well as choices of training samples. The following guide provides instructions from setting up ProxiNet, preparing input to running the package locally.

## Prerequisites

Before you begin, ensure your system has the following installed:

- **Conda**: Miniconda3 or Anaconda3 (https://docs.conda.io/en/latest/miniconda.html)
- **NVIDIA GPU drivers** (version 470+ recommended for CUDA 12.4 support)
- **Python 3.11** (will be installed via conda)

### GPU Requirements (Optional but Recommended)

For GPU acceleration, ensure you have:
- **CUDA**: 12.4 compatible drivers

## Installation and Setup

### 1. Download Project Files

Download the project files to your desired location:

```bash
# Linux/macOS
git clone https://github.com/nasunlab/ProxiNet.git
cd ProxiNet
```

### 2. Verify GPU Support (Optional)

If you plan to use GPU acceleration, verify your setup:

```bash
# Check NVIDIA driver installation
nvidia-smi

# Verify CUDA installation (if available)
nvcc --version
```

### 3. Create Conda Environment

Create the conda environment using the provided `environment.yml` file:

```bash
conda env create -f environment.yml
```

This will create an environment named `proxinet-env` with all required dependencies.

### 4. Activate the Environment

Activate the newly created environment:

```bash
conda activate proxinet-env
```

### 5. Verify Installation

Test that the environment is properly set up:

```bash
# Test Python and basic imports
python -c "import torch, dgl, pandas, numpy; print('All packages imported successfully')"

# Test GPU access (if available)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}' if torch.cuda.is_available() else 'CPU-only mode')"
```

### 6. Running the Application

With the environment activated, run the main script:

```bash
python -m proxinet.merfish.main
```

## Input Preparation

All input files should be included in a single directory (`merfish_data/` in this example) and be placed under `proxinet/data/`.

### 1. Gene Expression Matrices

### 2. Positive Cell Pairs

### 3. Train, Validation and Test Split

### 4. Metadata

### 5. Coordinates

## Configuration

All hyper-parameters are stored in the configuration file `proxinet/config/config.py`.

## Project Structure

The minimal project structure includes:

```
ProxiNet/
├── environment.yml                     # Conda environment specification
├── proxinet/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── config.py                   # Configuration settings
│   ├── data/                           # Essential data files
│   │   ├── bad.pkl
│   │   ├── total_genes.pkl
│   │   ├── mouse.genes_link2cells.txt
│   │   ├── KEGG_2019_Mouse.signaling.gene_gene.txt
│   │   ├── ChEA_2022.mouse.gene_gene.txt
│   │   └── merfish_data/
│   │       ├── metadata.pkl
│   │       ├── all_edges.parquet
│   │       ├── split_manifest.csv
│   │       ├── gene_exp_matrix_sliced/
│   │       └── graph_cache/            # Optional cache directory
│   ├── merfish/
│   │   ├── __init__.py
│   │   └── main.py                     # Main application entry point
│   ├── models/
│   │   ├── __init__.py
│   │   ├── graphsage.py
│   │   ├── predictors.py
│   │   └── embedder.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── evaluation.py
│   │   └── inferencer.py
│   └── utils/
│       ├── __init__.py
│       ├── data_processing.py
│       └── helpers.py
```

## Additional Notes

- **First Run**: Initial execution may take longer as the system caches graph data
- **Data Persistence**: Graph cache in `proxinet/data/merfish_data/graph_cache/` speeds up subsequent runs
- **Logging**: Check `proxinet/logs/` directory for execution logs
- **Configuration**: Modify settings in `proxinet/config/config.py` as needed
