# SpatiGNN Migration Guide

This guide provides instructions for setting up and running the spatiGNN project locally using conda environment.

## Prerequisites

Before you begin, ensure your system has the following installed:

- **Conda**: Miniconda3 or Anaconda3 (https://docs.conda.io/en/latest/miniconda.html)
- **NVIDIA GPU drivers** (version 470+ recommended for CUDA 12.4 support)
- **Python 3.11** (will be installed via conda)

### GPU Requirements (Optional but Recommended)

For GPU acceleration, ensure you have:
- **CUDA**: 12.4 compatible drivers

## Installation and Setup

### 1. Extract Project Files

Extract the downloaded zip file to your desired location:

```bash
# Linux/macOS
unzip spatiGNN_migration.zip
cd spatiGNN_migration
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

This will create an environment named `spatiGNN-env` with all required dependencies.

### 4. Activate the Environment

Activate the newly created environment:

```bash
conda activate spatiGNN-env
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
python -m spatiGNN.merfish.main
```

## Project Structure

The minimal project structure includes:

```
spatiGNN_migration/
├── environment.yml                     # Conda environment specification
├── spatiGNN/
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
│   │   └── predictors.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── evaluation.py
│   └── utils/
│       ├── __init__.py
│       ├── data_processing.py
│       └── helpers.py
```

## Environment Management

### Deactivating the Environment
```bash
conda deactivate
```

### Removing the Environment
```bash
conda env remove -n spatiGNN-env
```

### Updating Dependencies
```bash
# Activate environment first
conda activate spatiGNN-env

# Update all packages
conda update --all

# Or update specific packages
conda update torch dgl pandas
```


## Additional Notes

- **First Run**: Initial execution may take longer as the system caches graph data
- **Data Persistence**: Graph cache in `spatiGNN/data/merfish_data/graph_cache/` speeds up subsequent runs
- **Logging**: Check `spatiGNN/logs/` directory for execution logs
- **Configuration**: Modify settings in `spatiGNN/config/config.py` as needed