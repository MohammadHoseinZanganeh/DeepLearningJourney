# High-Resolution Remote Sensing Image Captioning Based on Structured Attention

This repository contains the implementation of the paper **"High-Resolution Remote Sensing Image Captioning Based on Structured Attention"** by Zhao, Shi & Zou (IEEE TGRS 2022). The project implements a structured attention mechanism for remote sensing image captioning using the UCM-Captions dataset.

## Overview

The model uses a ResNet-50 encoder to extract visual features and an LSTM decoder with structured attention to generate captions. The structured attention mechanism uses region proposals (Selective Search) instead of uniform grid features, allowing the model to focus on semantically meaningful regions in remote sensing images.

## Project Structure

```
project_root/
├── config/
│   ├── config.yaml          # Main configuration file (all run parameters)
│   └── logging.yaml         # Logging configuration
├── data/
│   ├── data_loader.py       # Dataset loading, preprocessing, feature caching
│   └── dataset/
│       ├── images/          # Raw images (imgs/*.tif)- Download all 2100 images and put them here()
│       ├── cache/           # Precomputed features and vocabulary
│       └── dataset.json     # Annotations (Karpathy-style split)
├── models/
│   ├── model.py             # StructuredAttentionCaptioningModel + loss functions
│   └── saved_models/        # Trained checkpoints (auto-named from config)
├── scripts/
│   ├── main.py              # End-to-end pipeline runner (wires train -> evaluate -> visualize -> report)
│   ├── train.py             # Training loop
│   ├── evaluate.py          # Evaluation (BLEU, METEOR, ROUGE-L, CIDEr-D)
│   └── visualize.py         # Per-run diagnostics + Fig. 7 / Fig. 8 style figures
├── utils/
│   ├── metrics.py           # Evaluation metrics (no Java dependency)
│   └── visualization.py     # Plotting functions (Fig. 3, 7, 8 style)
├── outputs/
│   └── results/             # All results, plots, and visualizations
├── logs/                    # Log files
└── exploratory.ipynb        # Data exploration notebook
```

## Installation

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (recommended, but CPU is supported)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd <project-directory>

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK resources (for METEOR)
python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt'); nltk.download('omw-1.4')"
```

### Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pyyaml>=6.0
opencv-python>=4.7.0
matplotlib>=3.6.0
pillow>=9.4.0
nltk>=3.8.0
pycocoevalcap>=1.0
thop>=0.1.1
scikit-image>=0.19.0
```

## Dataset: UCM-Captions

The UCM-Captions dataset contains 2,100 remote sensing images across 21 categories (100 images per category), each with 5 captions. Annotations use the Karpathy-style JSON format, and images are split 80/10/10 by `imgid % 10`.
The dataset is downloaded from the public MEGA link using the official MEGAcmd tool and then extracted using unrar. Use the code below:
```python
# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Create destination folder
import os
destination_folder = '/content/drive/MyDrive/Dataset'
os.makedirs(destination_folder, exist_ok=True)

# 3. Install the OFFICIAL MEGAcmd tool
print("Installing official MEGAcmd...")
!wget -q -nc https://mega.nz/linux/repo/xUbuntu_22.04/amd64/megacmd-xUbuntu_22.04_amd64.deb
!apt-get install -y -qq ./megacmd-xUbuntu_22.04_amd64.deb

# 4. Download the dataset using mega-get
print("\nStarting download... You should see progress below:")
url = "https://mega.nz/folder/wCpSzSoS#RXzIlrv--TDt3ENZdKN8JA"

# The mega-get command handles folders perfectly
!mega-get '{url}' '{destination_folder}'

print("\nDownload complete! Check your Google Drive.")
# 1. Install the unrar tool
!pip install unrar

import os
import glob

# 2. Define our directories
dataset_dir = '/content/drive/MyDrive/Dataset'
extract_dir = '/content/drive/MyDrive/data/dataset/images/'

# Create the folder where the extracted files will go
os.makedirs(extract_dir, exist_ok=True)

# 3. Search for the .rar file(s) we just downloaded
rar_files = glob.glob(f"{dataset_dir}/**/*.rar", recursive=True)

if not rar_files:
    print("No .rar files found! Please check your Google Drive to see where it saved.")
else:
    for rar_file in rar_files:
        print(f"Found: {rar_file}")
        print("Extracting now... (This might take a few minutes for large files)")

        # 4. Extract the file using the unrar tool
        # 'x' keeps the folder structure intact
        # '-y' automatically answers "yes" to any prompts
        !unrar x -y "{rar_file}" "{extract_dir}"

        print("\nExtraction complete! Files are saved in the 'Extracted_Data' folder.")
```

### Dataset Structure

The `dataset.json` file follows this format:

```json
{
  "images": [{
    "filename": "1.tif",
    "split": "train",
    "sentences": [{"raw": "There is a piece of farmland .", ...}, ...],
    "sentids": [0, 1, 2, 3, 4],
    "imgid": 0
  }, ...]
}
```

### Dataset Statistics

| Split | Images | Captions |
|-------|--------|----------|
| Train | 6      | 30       |
| Val   | 1      | 5        |
| Test  | 1      | 5        |

> **Note**: The table above describes the sample images in the repository. The [reported results](RESULTS.md) use all 2,100 images (1,680 / 210 / 210).

## Configuration

All run parameters are controlled via `config/config.yaml` (no command-line arguments):

### Key Configuration Sections

```yaml
paths:
  raw_images_dir: "data/dataset/images/imgs"
  annotations_file: "data/dataset/dataset.json"
  cache_dir: "data/dataset/cache"
  checkpoints_dir: "models/saved_models"

run:
  quick_test: false          # true: fast 1-epoch smoke test
  also_train_baseline: true  # true: also train grid attention baseline

model:
  attention_mode: "structured"  # "structured" or "grid"
  feature_dim: 2048
  embedding_dim: 512
  hidden_dim: 512

proposals:
  num_regions: 8  # N in the paper (Sec. III-C)

loss:
  use_dsr: true   # doubly stochastic regularization (Eq. 10)
  use_avr: true   # attention variance regularization (Eq. 11)

training:
  batch_size: 64
  num_epochs: 2   # paper: 100; reduced for UCM-Captions
  decoder_lr: 0.0004
```

### Run Name Generation

Checkpoints are automatically named based on configuration:

```
{attention_mode}_N{num_regions}_emb{embedding_dim}_hid{hidden_dim}_dsr{use_dsr}_avr{use_avr}_best.pt
```

Example: `structured_N8_emb512_hid512_dsr1_avr1_best.pt`

## Usage

### Running the Full Pipeline

```bash
python scripts/main.py
```

This executes the complete pipeline:
1. Trains the model according to `config.yaml`
2. Evaluates on the test split (BLEU-1..4, METEOR, ROUGE-L, CIDEr-D)
3. Generates visualizations (qualitative grid, attention comparison)
4. Saves results to `outputs/results/`

### Quick Test (Smoke Test)

To validate the entire pipeline quickly, set in `config.yaml`:
```yaml
run:
  quick_test: true
```

This runs 1 epoch on a small subset of samples (configurable via `quick_test: num_samples`).

### Training Only

```bash
python scripts/train.py
```

### Evaluation Only

```bash
python scripts/evaluate.py
```

Evaluation always uses the checkpoint matching the current `config.yaml` settings. The checkpoint filename is derived from the model configuration via `build_run_name()`.

## Evaluation Metrics

The implementation provides the following captioning quality metrics (matching the paper's Sec. III-A-2):

- **BLEU-1..4**: n-gram precision scores (using `pycocoevalcap`)
- **METEOR**: Based on exact, stem, and synonym matching (implemented from scratch, no Java dependency)
- **ROUGE-L**: Longest Common Subsequence (using `pycocoevalcap`)
- **CIDEr-D**: Consensus-based image description evaluation (using `pycocoevalcap`)

## Results

Test-set scores on UCM-Captions (CIDEr-D on its 0–10 scale):

| Model | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|
| Grid attention (baseline) | 50.76 | 68.76 | 58.68 | 2.2412 |
| **Structured attention** | **53.20** | **72.73** | **60.97** | **2.2521** |

![Qualitative comparison of captions](outputs/results/qualitative_grid_both_analyzed.png)

Full metrics, computational cost, training curves and limitations are in [RESULTS.md](RESULTS.md).

## Visualization Outputs

The pipeline automatically generates several figures:

1. **Training curves**: `{run_name}_curves.png`
2. **Region proposals**: `region_proposals.png` (Fig. 3 style)
3. **Qualitative comparison grid**: `comparison_image_final.png` (Fig. 7 style)
4. **Attention comparison grid**: `attention_comparison_final.png` (Fig. 8 style)
5. **Per-run visualizations**: Saved in `outputs/results/{run_name}_visualizations/`

## Model Architecture

### Encoder (ResNet-50)
- Pre-trained on ImageNet
- Outputs feature maps of shape `[C, H/32, W/32]` (2048 × 7 × 7 for 224x224 input)
- Can be frozen or fine-tuned (controlled by `encoder.freeze`)

### Structured Attention
- Uses an approximation of Selective Search to generate N region proposals per image
- Region features are extracted by structured (masked) pooling on the feature map
- Attention weights are computed over these N regions (Eq. 6-8)

### Decoder (LSTM)
- One-layer LSTM with 512 hidden units
- Word embeddings of dimension 512
- Teacher forcing during training

### Loss Functions
- Cross-entropy loss (captioning loss)
- Doubly Stochastic Regularization (Eq. 10): encourages uniform attention over time
- Attention Variance Regularization (Eq. 11): encourages sparse attention within each timestep

## Outputs and Results

All results are saved to `outputs/results/`:

| File | Description |
|------|-------------|
| `{run_name}_curves.png` | Training/validation loss curves |
| `quality_scores.json` | Captioning quality scores for all runs |
| `compute_profiles.json` | Compute profile (parameters, FLOPs, speed) |
| `comparison_image_final.png` | Qualitative comparison grid (Fig. 7 style) |
| `attention_comparison_final.png` | Attention comparison grid (Fig. 8 style) |
| `{run_name}_results.json` | Full evaluation results (run-specific) |
| `{run_name}_visualizations/` | Per-run visual diagnostics |

## Command-Line Reference

All scripts take no command-line arguments. Configuration is solely via `config/config.yaml`.

```bash
python scripts/main.py          # Full pipeline (train + eval + figures)
python scripts/train.py         # Training only
python scripts/evaluate.py      # Evaluation only
python -m jupyter notebook exploratory.ipynb  # Data exploration
```

## Troubleshooting

### Common Issues

1. **NLTK Resource Missing**: Download required NLTK resources:
   ```bash
   python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt'); nltk.download('omw-1.4')"
   ```

2. **Checkpoint Not Found**: The checkpoint filename is derived from `config.yaml`. If the model hasn't been trained with the current configuration, run `python scripts/train.py` first.

3. **CUDA Out of Memory**: Reduce `batch_size` or `num_regions` in `config.yaml`.

## License

This project is for academic/research purposes. Please cite the original paper if using this code.

```
@article{zhao2022high,
  title={High-Resolution Remote Sensing Image Captioning Based on Structured Attention},
  author={Zhao, Shi and Zou},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2022}
}
```

## Acknowledgments

This implementation is based on the paper "High-Resolution Remote Sensing Image Captioning Based on Structured Attention" and uses the UCM-Captions dataset.