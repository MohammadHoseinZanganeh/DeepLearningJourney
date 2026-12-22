"""Training loop for the structured-attention captioning model.

Usage (from the project root, i.e. the directory containing ``config/``)::

    python scripts/train.py

There are no command-line arguments. Every run parameter -- which
attention mode to train, whether to run the fast smoke test, batch size,
loss weights, etc. -- is controlled by editing ``config/config.yaml``
only (``run.quick_test`` replaces the old ``--quick_test`` flag,
``model.attention_mode`` replaces the old ``--attention_mode`` flag).
``config["run"]["quick_test"]: true`` trains on a handful of samples for
one epoch so the whole pipeline can be validated in well under a minute,
as required for TA evaluation.
"""

from __future__ import annotations

import logging
import logging.config
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import CaptioningDataset, Vocabulary, load_annotations, precompute_dataset_features
from models.model import CaptioningLoss, StructuredAttentionCaptioningModel

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
LOGGING_CONFIG_PATH = PROJECT_ROOT / "config" / "logging.yaml"

logger = logging.getLogger(__name__)


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Loads the YAML configuration file.

    Args:
        config_path: Path to ``config.yaml``. Defaults to the project's
            single ``config/config.yaml`` -- there is no mechanism to
            point this at a different file from the command line; edit
            that file directly to change any run parameter.

    Returns:
        The parsed configuration as a nested dict.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(logging_config_path: Path = LOGGING_CONFIG_PATH) -> None:
    """Configures logging from ``config/logging.yaml``, creating ``logs/`` if needed.

    Args:
        logging_config_path: Path to ``logging.yaml``.
    """
    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
    with open(logging_config_path, "r", encoding="utf-8") as f:
        log_config = yaml.safe_load(f)
    log_config["handlers"]["file"]["filename"] = str(PROJECT_ROOT / "logs" / "run.log")
    logging.config.dictConfig(log_config)


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for reproducibility.

    Args:
        seed: Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_run_name(config: dict) -> str:
    """Builds a filesystem-safe name that encodes exactly the config knobs that change model behavior.

    Used to name checkpoints, result JSONs, and training-curve plots so
    that runs with different settings (attention mode, region count,
    architecture sizes, which loss regularizers are on) never silently
    overwrite each other, and so a saved file's name alone tells you what
    it is -- e.g. ``structured_N8_emb512_hid512_dsr1_avr1_best.pt``.

    Args:
        config: Parsed configuration dict.

    Returns:
        A run name string, safe to use as a filename stem.
    """
    model_cfg = config["model"]
    loss_cfg = config["loss"]
    parts = [model_cfg["attention_mode"]]
    if model_cfg["attention_mode"] == "structured":
        parts.append(f"N{config['proposals']['num_regions']}")
    parts.append(f"emb{model_cfg['embedding_dim']}")
    parts.append(f"hid{model_cfg['hidden_dim']}")
    parts.append(f"dsr{int(loss_cfg['use_dsr'])}")
    parts.append(f"avr{int(loss_cfg['use_avr'])}")
    return "_".join(parts)


def prepare_data(config: dict, quick_test: bool) -> Tuple[Vocabulary, DataLoader, DataLoader]:
    """Builds (or loads) the vocabulary and precomputed-feature dataloaders.

    Args:
        config: Parsed configuration dict.
        quick_test: If True, subsets train/val to ``config["quick_test"]["num_samples"]``
            examples each, for a fast end-to-end smoke test.

    Returns:
        Tuple of ``(vocab, train_loader, val_loader)``.
    """
    paths = config["paths"]
    raw_images_dir = PROJECT_ROOT / paths["raw_images_dir"]
    annotations_file = PROJECT_ROOT / paths["annotations_file"]
    cache_dir = PROJECT_ROOT / paths["cache_dir"]
    vocab_file = PROJECT_ROOT / paths["vocab_file"]

    splits = load_annotations(annotations_file)

    vocab_path = Path(vocab_file)
    if vocab_path.exists():
        vocab = Vocabulary.load(vocab_path)
        logger.info("Loaded existing vocabulary (%d words) from %s", len(vocab), vocab_path)
    else:
        all_train_captions = [s for rec in splits["train"] for s in rec["sentences"]]
        vocab = Vocabulary(min_word_freq=config["dataset"]["min_word_freq"]).build(all_train_captions)
        vocab.save(vocab_path)

    all_records = splits["train"] + splits["val"] + splits["test"]
    precompute_dataset_features(
        image_records=all_records,
        raw_images_dir=raw_images_dir,
        cache_dir=cache_dir,
        image_size=config["dataset"]["image_size"],
        num_proposals=config["proposals"]["num_regions"],
        proposal_scale=config["proposals"]["scale"],
        proposal_sigma=config["proposals"]["sigma"],
        proposal_min_size=config["proposals"]["min_size"],
        encoder_pretrained=config["encoder"]["pretrained"],
        encoder_freeze=config["encoder"]["freeze"],
    )

    attention_mode = config["model"]["attention_mode"]
    train_dataset = CaptioningDataset(
        splits["train"], cache_dir, vocab, config["dataset"]["max_caption_length"], attention_mode
    )
    val_dataset = CaptioningDataset(
        splits["val"], cache_dir, vocab, config["dataset"]["max_caption_length"], attention_mode
    )

    batch_size = config["training"]["batch_size"]
    if quick_test:
        n = config["quick_test"]["num_samples"]
        train_dataset = Subset(train_dataset, list(range(min(n, len(train_dataset)))))
        val_dataset = Subset(val_dataset, list(range(min(n, len(val_dataset)))))
        batch_size = config["quick_test"]["batch_size"]

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=config["training"]["num_workers"]
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=config["training"]["num_workers"]
    )
    return vocab, train_loader, val_loader


def run_epoch(
    model: StructuredAttentionCaptioningModel,
    dataloader: DataLoader,
    loss_fn: CaptioningLoss,
    device: torch.device,
    pad_idx: int,
    optimizer: torch.optim.Optimizer = None,
    grad_clip: float = 5.0,
) -> float:
    """Runs one epoch of training (if ``optimizer`` is given) or validation.

    Args:
        model: The captioning model.
        dataloader: Batches of ``(region_features, captions)``.
        loss_fn: The regularized captioning loss (Eq. 9-11).
        device: Device to run on.
        pad_idx: Vocabulary index of ``<pad>``, ignored by the CE term.
        optimizer: If provided, gradients are computed and applied
            (training mode); if ``None``, runs in ``torch.no_grad()``
            (validation mode).
        grad_clip: Max gradient norm (paper does not specify a value;
            5.0 is a common, safe default for LSTM captioning models).

    Returns:
        The average total loss over the epoch.
    """
    is_train = optimizer is not None
    model.train(mode=is_train)
    total_loss, num_batches = 0.0, 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for region_features, captions in dataloader:
            region_features = region_features.to(device)
            captions = captions.to(device)

            outputs = model(region_features, captions)
            loss, _components = loss_fn(outputs.logits, captions[:, 1:], outputs.alphas, pad_idx)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()
            num_batches += 1

    return total_loss / max(num_batches, 1)


def train(config: dict, quick_test: bool = False) -> Dict[str, list]:
    """Runs the full training loop and saves the best checkpoint.

    The checkpoint (and everything else this run produces) is named after
    :func:`build_run_name`, so different configs never collide.

    Args:
        config: Parsed configuration dict.
        quick_test: If True, runs a 1-epoch smoke test on a tiny subset
            (see :func:`prepare_data`) instead of full training.

    Returns:
        Dict with ``"train_loss"`` and ``"val_loss"`` lists (one entry per
        epoch), for plotting via ``utils/visualization.plot_training_curves``.
    """
    set_seed(config["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    vocab, train_loader, val_loader = prepare_data(config, quick_test)
    pad_idx = vocab.word2idx["<pad>"]

    model = StructuredAttentionCaptioningModel(
        vocab_size=len(vocab),
        feature_dim=config["model"]["feature_dim"],
        embedding_dim=config["model"]["embedding_dim"],
        attention_dim=config["model"]["attention_dim"],
        hidden_dim=config["model"]["hidden_dim"],
    ).to(device)

    loss_fn = CaptioningLoss(
        use_dsr=config["loss"]["use_dsr"],
        use_avr=config["loss"]["use_avr"],
        beta=config["loss"]["beta"],
        gamma=config["loss"]["gamma"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["decoder_lr"])

    num_epochs = config["quick_test"]["num_epochs"] if quick_test else config["training"]["num_epochs"]
    patience = config["training"]["early_stopping_patience"]
    best_val_loss, epochs_without_improvement = float("inf"), 0
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}

    run_name = build_run_name(config)
    checkpoints_dir = PROJECT_ROOT / config["paths"]["checkpoints_dir"]
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"

    for epoch in range(1, num_epochs + 1):
        train_loss = run_epoch(
            model, train_loader, loss_fn, device, pad_idx, optimizer, config["training"]["grad_clip"]
        )
        val_loss = run_epoch(model, val_loader, loss_fn, device, pad_idx, optimizer=None)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        logger.info("[%s] Epoch %d/%d | train_loss=%.4f | val_loss=%.4f", run_name, epoch, num_epochs, train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss, epochs_without_improvement = val_loss, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "vocab_size": len(vocab),
                    "run_name": run_name,
                },
                checkpoint_path,
            )
            logger.info("New best checkpoint saved to %s", checkpoint_path)
        else:
            epochs_without_improvement += 1
            if not quick_test and epochs_without_improvement >= patience:
                logger.info("Early stopping (no improvement for %d epochs)", patience)
                break

    return history


def main() -> None:
    """Entry point: loads ``config/config.yaml`` and trains exactly the run it describes."""
    config = load_config()
    setup_logging()
    run_name = build_run_name(config)
    quick_test = config["run"]["quick_test"]
    logger.info("Starting training run '%s' (quick_test=%s)", run_name, quick_test)
    train(config, quick_test=quick_test)


if __name__ == "__main__":
    main()
