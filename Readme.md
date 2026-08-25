# GNN-Based Fraud Detection Pipeline

This project builds a heterogeneous graph from transaction and identity data, trains a graph neural network (GNN) for fraud detection, and runs inference using the trained model.

The project is containerized with Docker so that preprocessing, training, testing, and inference use the same Python and dependency environment on different machines.

## Pipeline overview

```text
Raw transaction and identity CSV files
        ↓
Part 0: File merging
        ↓
Part 1: Feature preprocessing
        ↓
generated_pipelines/preprocessing_pipeline.pkl
        ↓
Part 2: Heterogeneous graph construction
        ↓
artifacts/graph.pkl
        ↓
Part 3: Model training and testing
        ↓
artifacts/best_model.pt
        ↓
Inference
        ↓
Predictions
```

## Project structure

```text
.
├── Dockerfile
├── requirements-base.txt
├── requirements-cpu.txt
├── src/
│   ├── __init__.py
│   ├── part0_filemerger.py
│   ├── part1_preprocessingData.py
│   ├── part2_graphConstruction.py
│   ├── part3_model.py
│   ├── preprocess_build_graph.py
│   ├── training_testing.py
│   └── inference.py
├── dataset/                 # External raw input data; not included in the image
├── generated_pipelines/           # Generated preprocessing-pipeline pickle
├── artifacts/               # Generated graph and trained model
```

## Requirements

- Docker Desktop
- A machine with sufficient available memory for preprocessing and graph construction
- The required dataset files

The Docker image uses Python 3.11 and CPU-only PyTorch. It does not require CUDA or an NVIDIA GPU.

## Dataset setup

Create a runtime directory anywhere on your computer:

```bash
mkdir -p fraud-project-runtime/dataset
mkdir -p fraud-project-runtime/generated_pipelines
mkdir -p fraud-project-runtime/artifacts
cd fraud-project-runtime
```

Place the raw dataset files in `dataset/`:

```text
dataset/
├── train_transaction.csv
├── train_identity.csv
├── test_transaction.csv
└── test_identity.csv
```

The folders below should initially be empty:

```text
generated_pipelines/
artifacts/
```
They are populated when the pipeline runs.

## Build the Docker image

From the source-project directory containing `Dockerfile`, `requirements-base.txt`, `requirements-cpu.txt`, and `src/`, build the image:

```bash
docker build -t gnn-fraud-detection:cpu .
```

Confirm the CPU-only installation:

```bash
docker run --rm gnn-fraud-detection:cpu \
  python -c "import torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Expected output includes:

```text
CUDA available: False
```

## Run preprocessing and graph construction

Run this command from the runtime directory containing `dataset/`, `generated_pipelines/`, and `artifacts/`:

```bash
docker run --rm \
  -v "$PWD/dataset:/app/dataset" \
  -v "$PWD/generated_pipelines:/app/generated_pipelines" \
  -v "$PWD/artifacts:/app/artifacts" \
  gnn-fraud-detection:cpu \
  python -u -m src.preprocess_build_graph
```

This stage:

- Reads raw CSV files from `dataset/`
- Merges transaction and identity data
- Fits and saves the preprocessing pipeline
- Builds the heterogeneous graph
- Saves generated outputs to host-mounted folders

Expected outputs include:

```text
pipelines_src/
└── preprocessing_pipeline.pkl

artifacts/
└── graph.pkl
```

## Run training and testing

After `artifacts/graph.pkl` has been created, run:

```bash
docker run --rm \
  -v "$PWD/dataset:/app/dataset" \
  -v "$PWD/generated_pipelines:/app/generated_pipelines:ro" \
  -v "$PWD/artifacts:/app/artifacts" \
  gnn-fraud-detection:cpu \
  python -u -m src.training_testing
```

This stage loads `graph.pkl`, trains the model defined in `src/part3_model.py`, tests it, and writes the trained model checkpoint to `artifacts/`.

Expected output:

```text
artifacts/
├── graph.pkl
└── best_model.pt
```

## Run inference

Create an output folder if needed:

Run inference after `graph.pkl` and `best_model.pt` exist:

```bash
docker run --rm \
  -v "$PWD/dataset:/app/dataset:ro" \
  -v "$PWD/generated_pipelines:/app/generated_pipelines:ro" \
  -v "$PWD/artifacts:/app/artifacts:ro" \
  gnn-fraud-detection:cpu \
  python -u -m src.inference
```

Inference reads the prepared graph/model artifacts and make the predicition on the test dataset stored in the `dataset/`.

## Docker data mounts

The Docker image contains:

```text
Python 3.11
Python dependencies
Source code in src/
```

The raw dataset and generated files are kept outside the image and mounted at runtime:

| Host directory | Container directory | Purpose |
|---|---|---|
| `dataset/` | `/app/dataset` | Raw input CSV files |
| `generated_pipelines/` | `/app/generated_pipelines` | Saved preprocessing pipeline |
| `artifacts/` | `/app/artifacts` | Graph and trained model |

The `:ro` suffix means read-only. It is used when a container should read data but not change it.

## Troubleshooting

### Container exits with code 137

This indicates the container was killed due to insufficient memory. On macOS, increase Docker Desktop memory allocation:

1. Open Docker Desktop.
2. Open **Settings** → **Resources**.
3. Increase allocated memory.
4. Select **Apply & Restart**.

Graph construction can require substantial memory because it processes large dataframes and builds a graph in memory. So, running inference will take much space as it would build table and graph in-memory. So, its best to run the inference on host computer rather on docker.


## Dependency files

`requirements-base.txt` contains common project packages, for example:

```text
numpy==2.4.6
pandas==3.0.3
scikit-learn==1.8.0
torch-geometric==2.7.0
```

`requirements-cpu.txt` installs CPU-only PyTorch and includes the base requirements:

```text
--index-url https://download.pytorch.org/whl/cpu
--extra-index-url https://pypi.org/simple

torch==2.12.0
-r requirements-base.txt
```

CPU-only PyTorch keeps the image substantially smaller by avoiding NVIDIA CUDA libraries.

