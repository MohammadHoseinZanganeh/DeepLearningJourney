# Deep Learning Journey

[![GitHub repo](https://img.shields.io/badge/GitHub-DeepLearningJourney-blue?logo=github)](https://github.com/MohammadHoseinZanganeh/DeepLearningJourney)
![Languages](https://img.shields.io/badge/Python%20%26%20Jupyter-DeepLearning-orange)

A collection of practical deep-learning projects covering foundational neural networks, computer vision, recurrent architectures, transformers, speech processing, optimization, segmentation, and image captioning.

## Projects

| Project | Topics | Main technologies |
| --- | --- | --- |
| [Project 1 — MLP](Project01-MLP) | NumPy backpropagation, MNIST classification, momentum, regularization, early stopping | Python, NumPy |
| [Project 2 — CNN](Project02-CNN) | Residual, Inception, ResNeXt, transfer learning | PyTorch, torchvision, scikit-learn |
| [Project 3 — U-Net](Project03-UNet) | Football semantic segmentation, skip connections, upsampling strategies, BatchNorm | PyTorch, OpenCV, Pillow |
| [Project 4 — RNN & ViT](Project04-RNN-ViT) | BiRNN/BiLSTM/BiGRU named entity recognition, Vision Transformer | PyTorch, Hugging Face, CoNLL-2003, CIFAR-10 |
| [Project 5 — Speech & Optimization](Project05-Speech-and-Optimization) | Speech emotion recognition, mel-spectrogram CNN, HuBERT MLP, SGD/Adam/RMSProp | PyTorch, Transformers, torchaudio, CREMA-D |
| [Satellite Image Captioning](Project-satellite-image-captioning) | Structured attention, remote-sensing captioning, attention visualization | PyTorch, ResNet-50, LSTM, UCM-Captions |

## Highlights

- Manual implementation of neural-network forward passes and backpropagation
- Comparative experiments across modern CNN building blocks and U-Net configurations
- Sequence models and named entity recognition with RNN variants
- From-scratch Vision Transformer training and attention-map inspection
- Speech emotion recognition using spectrogram and pretrained-HuBERT features
- Optimization experiments on the Rosenbrock function
- Remote-sensing image captioning with structured and grid attention

## Repository Structure

```text
DeepLearningJourney/
├── Project01-MLP/
├── Project02-CNN/
├── Project03-UNet/
├── Project04-RNN-ViT/
├── Project05-Speech-and-Optimization/
├── Project-satellite-image-captioning/
└── README.md
```

Each project is organized independently, generally containing `config/`, `data/`, `models/`, `notebooks/`, `scripts/`, `utils/`, and a project-specific `README.md` or `requirements.txt`.

## Getting Started

### Prerequisites

- Python 3.8 or newer
- `pip` and virtual-environment support
- PyTorch-compatible hardware is recommended for training
- A CUDA-enabled GPU can accelerate the PyTorch projects

### Clone

```bash
git clone https://github.com/MohammadHoseinZanganeh/DeepLearningJourney.git
cd DeepLearningJourney
```

### Run a Project

Choose a project and install its dependencies:

```bash
cd Project02-CNN/homework_code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/main.py
```

Most projects provide project-specific setup and command instructions in their own README files. Dataset paths, hyperparameters, checkpoint locations, and execution options are commonly configured in a project's `config/` directory.

> **Note:** Some datasets are downloaded, generated, or expected to be placed manually according to the project documentation. Confirm the dataset instructions before running a project.

## Common Stack

- **Deep learning:** PyTorch, torchvision, Transformers
- **Numerical computing:** NumPy, pandas, SciPy
- **Visualization:** Matplotlib, seaborn, OpenCV, Pillow
- **Machine learning:** scikit-learn
- **Configuration:** YAML
- **Experiment interface:** Python scripts and Jupyter notebooks

## Project Documentation

- [Project 1 — MLP](Project01-MLP/homework_code/README.md)
- [Project 2 — CNN](Project02-CNN/homework_code/Readme.md)
- [Project 3 — U-Net](Project03-UNet/homework_code/README.md)
- [Project 4 — RNN & ViT](Project04-RNN-ViT/homework_code/README.md)
- [Project 5 — Speech & Optimization](Project05-Speech-and-Optimization/homework_code/README.md)
- [Satellite Image Captioning](Project-satellite-image-captioning/README.md)
- [Satellite Captioning Results](Project-satellite-image-captioning/RESULTS.md)

## License

No license file is currently included in this repository. All rights remain with the repository owner unless a license is explicitly added.
