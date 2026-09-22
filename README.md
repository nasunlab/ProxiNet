# ProxiNet: A Heterogeneous Graph Neural Network for Inferring Spatial Organization of the Brain from Single-Cell Transcriptomics

This package implements full framework of ProxiNet which includes a main module (ProxiGNN) and two downstream processers (Predictor and Embedder). It provides flexible setting of parameters as well as choices of training samples. The following guide provides instructions from setting up ProxiNet, preparing input to running the package locally.

<img width="2402" height="1063" alt="ProxiNet" src="https://github.com/user-attachments/assets/5962a641-3d1b-4715-971f-547efbfcbc97" />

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

All input files should be included in a single directory (`merfish_data/` in this example) and be placed under `proxinet/data/`. The files used for MERFISH training exluding gene expression matrices has been uploaded to Zenodo. We also included the scripts used to pre-generate these files in the `jupyter_notebooks/`.

### 1. Gene Expression Matrices
Gene expression matrices should be saved in AnnData object `.h5ad` under a folder named `gene_exp_matrix_sliced/` with each individual file recording raw expression for a sample. In the MERFISH case we expect the file names to be `Zhuang-ABCA-1001.h5ad`, `Zhuang-ABCA-1002.h5ad`, ...

### 2. Positive Cell Pairs
All cell pairs meeting the proximity threshold are pre-calculated and saved in a file named "all_edges_weight.parquet" for faster data preparation.

### 3. Train, Validation and Test Split
A file named `split_manifest.csv` labels which sample belongs to the train group, the validation group or the test group. ProxiNet will automatically sampled a split if the file is not provided.

### 4. Metadata
A metadata file records the hierarchy of cell labels and their sample labels. The information are saved in a file named `metadata.pkl`.

### 5. Coordinates
This file is required if training with inference mode is turned on. The file named `all_coordinates.parquet` contains all spatial coordinates for all the samples.

### 6. Graph Cache
Graph caches speed up repeated runs and are generated in the `graph_cache/` folder at the first run. Preprocessing is optional.

## Configuration

All hyper-parameters are stored in the configuration file `proxinet/config/config.py`. Important parameters include:
- **MERFISH_DIR**: The directory holds all input datasets for MERFISH samples (default as `proxinet/data/MERFISH_data/`). For STARMap samples or Slide-seq samples, please use other paths like STARMAP_DIR or SLIDESEQ_DIR pointed to created folder.
- **LEARNING_RATE**: The initial learning rate (default as 1e-4).
- **RESUME_TRAINING**: Whether the run is continue training on a saved model.
- **MODEL_PATH**: The directory used to save the model file (default as `proxinet/trained_models_MERFISH/`).
- **TRAIN**: The basic mode for proximity prediction.
- **TRAIN_WITH_INFERENCE**: The extended mode for coordinate inference.
- **GENE_2_GENE**: Whether the graphs include gene to gene links.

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
│   │       ├── all_edges_weight.parquet
│   │       ├── split_manifest.csv
│   │       ├── all_coordinates.parquet # Optional coordinate file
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

## Trained Models
Pre-trained models (models in prediction mode trained with all postive cell pairs and only postive cell pairs belonging to different subclass, a model in inference mode trained with all cells' coordinates) will be uploaded to Zenodo.

## Additional Notes

- **First Run**: Initial execution may take longer as the system caches graph data
- **Data Persistence**: Graph cache in `proxinet/data/merfish_data/graph_cache/` speeds up subsequent runs
- **Logging**: Check `proxinet/logs/` directory for execution logs
- **Configuration**: Modify settings in `proxinet/config/config.py` as needed
- **Data Folder**: Create a separate data folder in `proxinet/data/` if another dataset is needed
- **Downstream Analysis**: Check `jupyter_notebooks/` for any supporting scripts or jupyter notebooks used to perform downstream analysis
