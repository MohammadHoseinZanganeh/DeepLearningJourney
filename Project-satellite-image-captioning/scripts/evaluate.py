"""Evaluates a trained checkpoint: beam-search captions + BLEU/METEOR/ROUGE-L/CIDEr-D + Table VIII compute profile.

Usage (from the project root)::

    python scripts/evaluate.py

There are no command-line arguments. This script always evaluates the
checkpoint matching the model config currently in ``config/config.yaml``
(the checkpoint filename is derived from that config by
``scripts.train.build_run_name`` -- the same function used to name it
when it was saved). To evaluate a different trained model, edit
``config.yaml`` to match that model's settings (``model.attention_mode``,
``proposals.num_regions``, ``model.embedding_dim``, ``model.hidden_dim``,
``loss.use_dsr``, ``loss.use_avr``) and rerun; do not pass a path on the
command line.

Reports both the paper's captioning-quality tables (BLEU-1..4, METEOR,
ROUGE-L, CIDEr-D, Sec. III-A-2) and its compute-profile table
(#parameters, FLOPs, training-step time, inference speed -- Table VIII,
Sec. III-F).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import Vocabulary, extract_raw_sentence, load_annotations
from models.model import CaptioningLoss, StructuredAttentionCaptioningModel
from scripts.train import build_run_name, load_config, setup_logging
from utils.metrics import (
    benchmark_speed,
    count_macs,
    count_parameters,
    evaluate_captions,
    format_profile_table,
    format_scores_table,
)

logger = logging.getLogger(__name__)


def load_model_from_checkpoint(
    checkpoint_path: Path, vocab_size: int, device: torch.device
) -> StructuredAttentionCaptioningModel:
    """Reconstructs a model and loads trained weights from a checkpoint.

    Args:
        checkpoint_path: Path to a ``.pt`` file saved by ``scripts/train.py``.
        vocab_size: Vocabulary size (must match the checkpoint's).
        device: Device to load the model onto.

    Returns:
        The model in ``eval()`` mode.

    Raises:
        FileNotFoundError: If no checkpoint exists at ``checkpoint_path``
            (most likely: the current ``config.yaml`` describes a model
            that hasn't been trained yet -- run ``scripts/train.py`` first).
        ValueError: If the checkpoint's stored vocabulary size does not
            match ``vocab_size``.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}. This filename is derived from the "
            "model settings currently in config/config.yaml -- either train that "
            "exact configuration first (scripts/train.py), or edit config.yaml to "
            "match an already-trained run."
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["vocab_size"] != vocab_size:
        raise ValueError(
            f"Checkpoint was trained with vocab_size={checkpoint['vocab_size']}, "
            f"but the loaded vocabulary has {vocab_size} words."
        )
    model_config = checkpoint["config"]["model"]
    model = StructuredAttentionCaptioningModel(
        vocab_size=vocab_size,
        feature_dim=model_config["feature_dim"],
        embedding_dim=model_config["embedding_dim"],
        attention_dim=model_config["attention_dim"],
        hidden_dim=model_config["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def generate_captions_for_split(
    model: StructuredAttentionCaptioningModel,
    image_records: List[dict],
    cache_dir: Path,
    vocab: Vocabulary,
    attention_mode: str,
    beam_size: int,
    max_len: int,
    device: torch.device,
) -> Dict[str, List[str]]:
    """Generates one beam-searched caption per image.

    Args:
        model: A trained, ``eval()``-mode model.
        image_records: Records (with ``filename``) for the split being
            evaluated, e.g. ``splits["test"]``.
        cache_dir: Directory with the ``.pt`` files from
            ``precompute_dataset_features``.
        vocab: The vocabulary used to train ``model``.
        attention_mode: ``"structured"`` or ``"grid"`` -- selects which
            cached feature set to feed the model.
        beam_size: Beam width for :meth:`CaptionDecoder.generate_beam_search`.
        max_len: Maximum generated caption length.
        device: Device to run generation on.

    Returns:
        Dict mapping each image's filename to a length-1 list containing
        its generated caption (the list-wrapping matches the format
        ``pycocoevalcap`` expects for hypotheses).
    """
    start_idx, end_idx = vocab.word2idx["<start>"], vocab.word2idx["<end>"]
    key = "structured_features" if attention_mode == "structured" else "grid_features"

    hypotheses: Dict[str, List[str]] = {}
    for record in image_records:
        filename = record["filename"]
        cached = torch.load(cache_dir / f"{Path(filename).stem}.pt", weights_only=True)
        region_features = cached[key].unsqueeze(0).to(device)

        word_ids = model.caption_image(region_features, start_idx, end_idx, beam_size, max_len)
        hypotheses[filename] = [vocab.decode(word_ids)]
    return hypotheses


def generate_model_predictions(
    config: dict,
    checkpoints_dir: Path,
    run_name: str,
    target_filename: str = None
) -> Dict[str, Dict[str, str]]:
    """Load a trained checkpoint and generate captions robustly using evaluate.py logic."""
    logger.info("Generating model predictions for run: %s", run_name)
    predictions = {}

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        paths = config["paths"]

        vocab = Vocabulary.load(PROJECT_ROOT / paths["vocab_file"])
        splits = load_annotations(PROJECT_ROOT / paths["annotations_file"])

        target_records = []
        if target_filename:
            for split_name, records in splits.items():
                if isinstance(records, list):
                    for r in records:
                        if Path(r["filename"]).stem == Path(target_filename).stem:
                            target_records.append(r)

        if not target_records:
            logger.warning(f"Image {target_filename} not found in splits.")
            return {target_filename: {"generated": "Error: Image not found in evaluation dataset.", "reference": "N/A"}}

        checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return {target_filename: {"generated": "Model not trained (checkpoint not found).", "reference": "N/A"}}

        model = load_model_from_checkpoint(checkpoint_path, len(vocab), device)

        # Use evaluate.py's native generation logic
        hypotheses = generate_captions_for_split(
            model,
            target_records,
            PROJECT_ROOT / paths["cache_dir"],
            vocab,
            config["model"]["attention_mode"],
            beam_size=config["inference"]["beam_size"],
            max_len=config["dataset"]["max_caption_length"],
            device=device
        )

        for record in target_records:
            fname = record["filename"]
            gen = hypotheses.get(fname, ["No prediction generated"])[0]

            raw_sents = record.get("sentences", [])
            ref = extract_raw_sentence(raw_sents[0]) if raw_sents else "N/A"
            predictions[fname] = {"generated": gen, "reference": ref}

    except Exception as e:
        logger.error(f"Error predicting {target_filename} for {run_name}: {e}", exc_info=True)
        if target_filename:
            predictions[target_filename] = {"generated": f"Error during generation: {str(e)}", "reference": "N/A"}

    return predictions


def build_references(image_records: List[dict]) -> Dict[str, List[str]]:
    """Builds the ground-truth references dict expected by ``utils/metrics.py``.

    Args:
        image_records: Records (with ``filename`` and ``sentences``).

    Returns:
        Dict mapping each image's filename to its list of (typically 5)
        raw ground-truth captions.
    """
    return {record["filename"]: list(record["sentences"]) for record in image_records}


def build_compute_profile(
    model: StructuredAttentionCaptioningModel,
    config: dict,
    vocab_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Benchmarks parameter count, FLOPs, training-step time, and inference speed (Table VIII).

    FLOPs and the training-step timing use the whole caption sequence
    (i.e. one full teacher-forced forward+backward over
    ``dataset.max_caption_length`` timesteps), matching how the paper
    reports per-image cost. Inference speed times a single-image beam
    search, the actual code path used at test time.

    Args:
        model: The model to profile (``eval()``/``train()`` mode is
            switched internally as needed; its mode is not restored).
        config: Parsed configuration dict (for region-feature dimensions,
            caption length, and beam size).
        vocab_size: Vocabulary size, for building dummy input captions.
        device: Device to run the benchmark on.

    Returns:
        Dict with keys ``"num_parameters"``, ``"flops"``,
        ``"train_step_seconds"``, and ``"inference_images_per_second"``.
    """
    attention_mode = config["model"]["attention_mode"]
    if attention_mode == "structured":
        num_regions = config["proposals"]["num_regions"]
    else:
        feature_map_size = config["dataset"]["image_size"] // 32  # ResNet-50's total stride
        num_regions = feature_map_size * feature_map_size

    feature_dim = config["model"]["feature_dim"]
    seq_len = config["dataset"]["max_caption_length"]

    dummy_region_features = torch.randn(1, num_regions, feature_dim, device=device)
    dummy_captions = torch.randint(0, vocab_size, (1, seq_len), device=device)

    num_parameters = count_parameters(model)
    flops = 2 * count_macs(model.decoder, (dummy_region_features, dummy_captions))

    loss_fn = CaptioningLoss(
        use_dsr=config["loss"]["use_dsr"], use_avr=config["loss"]["use_avr"], beta=config["loss"]["beta"], gamma=config["loss"]["gamma"]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    pad_idx = 0

    def _train_step() -> None:
        optimizer.zero_grad()
        outputs = model(dummy_region_features, dummy_captions)
        loss, _ = loss_fn(outputs.logits, dummy_captions[:, 1:], outputs.alphas, pad_idx)
        loss.backward()
        optimizer.step()

    train_step_seconds, _ = benchmark_speed(_train_step, num_warmup=2, num_trials=5)

    model.eval()
    beam_size = config["inference"]["beam_size"]

    def _infer_step() -> None:
        with torch.no_grad():
            model.caption_image(dummy_region_features, start_idx=1, end_idx=2, beam_size=beam_size, max_len=seq_len)

    _, inference_images_per_second = benchmark_speed(_infer_step, num_warmup=2, num_trials=5)

    return {
        "num_parameters": num_parameters,
        "flops": flops,
        "train_step_seconds": train_step_seconds,
        "inference_images_per_second": inference_images_per_second,
    }


def evaluate(config: dict, split: str = "test", quick_test: bool = False) -> dict:
    """Runs the full evaluation pipeline: captions, quality metrics, and the compute profile.

    Args:
        config: Parsed configuration dict. The checkpoint evaluated is
            whichever one matches this config's model settings (see
            :func:`scripts.train.build_run_name`).
        split: Which split to evaluate on (``"val"`` or ``"test"``).
        quick_test: If True, only evaluates on
            ``config["quick_test"]["num_samples"]`` images.

    Returns:
        Dict with keys ``"scores"`` (metric name -> value),
        ``"captions"`` (filename -> generated caption), and
        ``"profile"`` (Table VIII stats, see :func:`build_compute_profile`).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = config["paths"]
    run_name = build_run_name(config)

    vocab = Vocabulary.load(PROJECT_ROOT / paths["vocab_file"])
    splits = load_annotations(PROJECT_ROOT / paths["annotations_file"])
    records = splits[split]
    if quick_test:
        records = records[: config["quick_test"]["num_samples"]]

    checkpoints_dir = PROJECT_ROOT / paths["checkpoints_dir"]
    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    model = load_model_from_checkpoint(checkpoint_path, len(vocab), device)
    attention_mode = config["model"]["attention_mode"]

    hypotheses = generate_captions_for_split(
        model,
        records,
        PROJECT_ROOT / paths["cache_dir"],
        vocab,
        attention_mode,
        beam_size=config["inference"]["beam_size"],
        max_len=config["dataset"]["max_caption_length"],
        device=device,
    )
    references = build_references(records)
    scores = evaluate_captions(references, hypotheses)
    profile = build_compute_profile(model, config, len(vocab), device)

    logger.info("Evaluation results for run '%s' (%s split):", run_name, split)
    for metric, value in scores.items():
        logger.info("  %s: %.4f", metric, value)
    logger.info("Compute profile: %s", profile)

    return {"run_name": run_name, "scores": scores, "captions": {k: v[0] for k, v in hypotheses.items()}, "profile": profile}


def main() -> None:
    """Entry point: evaluates whichever run matches the current ``config/config.yaml``."""
    config = load_config()
    setup_logging()

    results = evaluate(config, split="test", quick_test=config["run"]["quick_test"])
    run_name = results["run_name"]

    print(format_scores_table({run_name: results["scores"]}))
    print()
    print(format_profile_table({run_name: results["profile"]}))

    checkpoints_dir = PROJECT_ROOT / config["paths"]["checkpoints_dir"]
    output_path = checkpoints_dir / f"{run_name}_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved results to %s", output_path)


if __name__ == "__main__":
    main()
