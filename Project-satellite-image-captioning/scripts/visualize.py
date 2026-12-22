"""Figure generation for trained checkpoints: per-run diagnostics plus the paper's Fig. 7 / Fig. 8 style grids.

This module is one stage of the pipeline driven by ``scripts/main.py``
(train -> evaluate -> visualize). It only orchestrates: image / feature
loading lives in ``data/data_loader.py``, model loading in
``scripts/evaluate.py``, and all drawing in ``utils/visualization.py``.

Usage (from the project root)::

    python -m scripts.main
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import (
    Vocabulary,
    compute_region_masks,
    create_sample_image_from_data,
    extract_raw_sentence,
    fallback_grid_masks,
    load_sample_image,
    select_qualitative_samples,
)
from scripts.evaluate import load_model_from_checkpoint
from scripts.train import build_run_name
from utils.visualization import (
    LEGEND_PALETTE,
    build_legend_for_caption,
    extract_object_masks,
    plot_attention_comparison_grid,
    plot_attention_overlay,
    plot_object_mask,
    plot_qualitative_grid,
    plot_region_proposals,
)

# Qualitative-figure sizing (paper's Fig. 7 uses a 2x4 grid; Fig. 8 uses 6 columns).
FIG7_NUM_SAMPLES = 8
FIG7_NCOLS = 4
FIG8_NUM_SAMPLES = 6

logger = logging.getLogger(__name__)


def load_model_and_vocab(
    config: dict, checkpoints_dir: Path, attention_mode: str, device: torch.device
) -> Tuple[Optional[Vocabulary], Optional[torch.nn.Module]]:
    """Loads the vocabulary and a trained checkpoint for ``attention_mode``, or ``(None, None)`` if unavailable."""
    run_config = copy.deepcopy(config)
    run_config["model"]["attention_mode"] = attention_mode
    run_name = build_run_name(run_config)

    paths = config["paths"]
    vocab_path = PROJECT_ROOT / paths["vocab_file"]
    if not vocab_path.exists():
        logger.warning("Vocabulary file not found: %s", vocab_path)
        return None, None

    vocab = Vocabulary.load(vocab_path)
    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    if not checkpoint_path.exists():
        logger.warning("Checkpoint not found for '%s': %s", run_name, checkpoint_path)
        return vocab, None

    try:
        model = load_model_from_checkpoint(checkpoint_path, len(vocab), device)
    except Exception as e:
        logger.warning("Failed to load checkpoint '%s': %s", checkpoint_path, e)
        return vocab, None
    return vocab, model


def generate_caption_with_alphas(
    model: torch.nn.Module,
    vocab: Vocabulary,
    region_features: torch.Tensor,
    beam_size: int,
    max_len: int,
    device: torch.device,
) -> Tuple[List[str], Optional[np.ndarray]]:
    """Beam-searches a caption, then teacher-forces it back through the model to recover per-word attention.

    Beam search (:meth:`StructuredAttentionCaptioningModel.caption_image`)
    gives the best-quality caption but does not return attention weights.
    Re-running that exact word sequence through the model's teacher-forced
    ``forward`` recovers the attention weight used to predict each word,
    with no approximation (the model is deterministic given fixed inputs).

    Returns:
        ``(words, alphas)`` where ``words`` excludes special tokens and
        ``alphas`` has shape ``[len(words), N]`` (``None`` if generation
        produced an empty caption).
    """
    start_idx, end_idx = vocab.word2idx["<start>"], vocab.word2idx["<end>"]
    word_ids = model.caption_image(region_features, start_idx, end_idx, beam_size=beam_size, max_len=max_len)
    if not word_ids:
        return [], None

    words = vocab.decode(word_ids).split()
    alphas = teacher_force_alphas(model, start_idx, region_features, word_ids, device)
    if alphas is None:
        return words, None
    return words, torch.from_numpy(alphas[: len(words)])


def teacher_force_alphas(
    model: torch.nn.Module,
    start_idx: int,
    region_features: torch.Tensor,
    word_ids: Sequence[int],
    device: torch.device,
) -> Optional[np.ndarray]:
    """Runs a fixed word sequence through ``model``'s teacher-forced forward pass to recover attention weights.

    Used to compare how *another* trained model (e.g. the grid-attention
    baseline) would have attended while producing the exact same caption
    words as the primary model -- this is what makes the two attention
    rows in the Fig. 8-style comparison directly comparable.

    Returns:
        ``alphas`` of shape ``[len(word_ids), N]``, or ``None`` on failure.
    """
    try:
        input_ids = [start_idx] + list(int(w) for w in word_ids)
        captions_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            outputs = model.decoder(region_features, captions_tensor)
        return outputs.alphas.squeeze(0).cpu().numpy()
    except Exception as e:
        logger.warning("Teacher-forced attention extraction failed: %s", e)
        return None


def generate_qualitative_comparison_figure(
    config: dict,
    output_dir: Path,
    annotations: Dict[str, Any],
    n_samples: int = FIG7_NUM_SAMPLES,
    ncols: int = FIG7_NCOLS,
) -> None:
    """Builds the Fig. 7-style qualitative grid: N images, each with (a)/(b)/(c) captions underneath.

    Uses real test-split images and the actual trained checkpoints (beam
    search) for the baseline (grid attention) and proposed (structured
    attention) captions. If a checkpoint isn't trained yet, that model's
    caption line renders as a neutral, clearly-labelled placeholder
    instead of breaking the figure layout.

    Args:
        config: Parsed configuration dict.
        output_dir: Directory the final PNG is saved into.
        annotations: Parsed annotations JSON.
        n_samples: Number of images in the grid (paper's Fig. 7: 8).
        ncols: Number of grid columns (paper's Fig. 7: 4, i.e. 2x4).
    """
    logger.info("Generating qualitative comparison grid (Fig. 7 style)...")
    checkpoints_dir = PROJECT_ROOT / config["paths"]["checkpoints_dir"]
    raw_images_dir = PROJECT_ROOT / config["paths"]["raw_images_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = select_qualitative_samples(annotations, raw_images_dir, n_samples)
    if not samples:
        logger.warning("No sample images available; skipping qualitative comparison grid.")
        return

    structured_vocab, structured_model = load_model_and_vocab(config, checkpoints_dir, "structured", device)
    grid_vocab, grid_model = load_model_and_vocab(config, checkpoints_dir, "grid", device)
    cache_dir = PROJECT_ROOT / config["paths"]["cache_dir"]
    beam_size = config["inference"]["beam_size"]
    max_len = config["dataset"]["max_caption_length"]

    def _predict(model, vocab, key: str, filename: str) -> str:
        if model is None or vocab is None:
            return "Model not trained (checkpoint not found)."
        cache_path = cache_dir / f"{Path(filename).stem}.pt"
        if not cache_path.exists():
            return "No prediction available (features not cached)."
        try:
            cached = torch.load(cache_path, map_location=device, weights_only=True)
            region_features = cached[key].unsqueeze(0).to(device)
            start_idx, end_idx = vocab.word2idx["<start>"], vocab.word2idx["<end>"]
            word_ids = model.caption_image(region_features, start_idx, end_idx, beam_size=beam_size, max_len=max_len)
            decoded = vocab.decode(word_ids) if word_ids else ""
            return decoded if decoded.strip() else "No prediction generated (empty caption)."
        except Exception as e:
            logger.warning("Prediction failed for %s: %s", filename, e)
            return f"Error during generation: {e}"

    grid_samples = []
    for sample in samples:
        baseline_caption = _predict(grid_model, grid_vocab, "grid_features", sample["filename"])
        proposed_caption = _predict(structured_model, structured_vocab, "structured_features", sample["filename"])
        grid_samples.append(
            {
                "image": sample["image"],
                "gt_captions": sample["gt_captions"],
                "baseline_caption": baseline_caption,
                "proposed_caption": proposed_caption,
            }
        )

    save_path = output_dir / "comparison_image_final.png"
    fig = plot_qualitative_grid(grid_samples, ncols=ncols, save_path=save_path)
    plt.close(fig)
    logger.info("Qualitative comparison grid saved to: %s", save_path)


def generate_attention_comparison_figure(
    config: dict,
    output_dir: Path,
    annotations: Dict[str, Any],
    n_samples: int = FIG8_NUM_SAMPLES,
    cell_img_size: int = 220,
) -> None:
    """Builds the Fig. 8-style attention comparison: input / soft-attention / structured-attention rows.

    For each sample, a caption is beam-searched with the proposed
    (structured) model, then that exact word sequence is teacher-forced
    through both the structured and grid (baseline) models to recover
    directly comparable per-word attention weights for each. Requires
    both checkpoints and cached features to be present; images without
    them are skipped (with a warning) rather than filled with synthetic
    attention, since synthetic weights would misrepresent the model.

    Args:
        config: Parsed configuration dict.
        output_dir: Directory the final PNG is saved into.
        annotations: Parsed annotations JSON.
        n_samples: Number of columns (paper's Fig. 8: 6).
        cell_img_size: Display resolution each sample is rendered at.
    """
    logger.info("Generating attention comparison grid (Fig. 8 style)...")
    checkpoints_dir = PROJECT_ROOT / config["paths"]["checkpoints_dir"]
    cache_dir = PROJECT_ROOT / config["paths"]["cache_dir"]
    raw_images_dir = PROJECT_ROOT / config["paths"]["raw_images_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    beam_size = config["inference"]["beam_size"]
    max_len = config["dataset"]["max_caption_length"]

    structured_vocab, structured_model = load_model_and_vocab(config, checkpoints_dir, "structured", device)
    grid_vocab, grid_model = load_model_and_vocab(config, checkpoints_dir, "grid", device)

    if structured_model is None or grid_model is None:
        logger.warning(
            "Both the structured and grid checkpoints are needed for the attention comparison "
            "figure (Fig. 8 style) -- skipping (structured=%s, grid=%s).",
            structured_model is not None,
            grid_model is not None,
        )
        return

    candidates = select_qualitative_samples(annotations, raw_images_dir, n_samples * 3)
    plot_samples = []

    for sample in candidates:
        if len(plot_samples) >= n_samples:
            break
        filename = sample["filename"]
        cache_path = cache_dir / f"{Path(filename).stem}.pt"
        if not cache_path.exists():
            continue
        try:
            cached = torch.load(cache_path, map_location=device, weights_only=True)
            structured_features = cached["structured_features"].unsqueeze(0).to(device)
            grid_features = cached["grid_features"].unsqueeze(0).to(device)
            grid_shape = tuple(cached["grid_shape"])

            words, structured_alphas = generate_caption_with_alphas(
                structured_model, structured_vocab, structured_features, beam_size, max_len, device
            )
            if not words or structured_alphas is None:
                continue

            start_idx = structured_vocab.word2idx["<start>"]
            word_ids = [structured_vocab.word2idx.get(w, structured_vocab.word2idx["<unk>"]) for w in words]
            soft_alphas = teacher_force_alphas(grid_model, start_idx, grid_features, word_ids, device)
            if soft_alphas is None:
                continue
            soft_alphas = soft_alphas[: len(words)]

            image_resized = cv2.resize(
                sample["image"][..., :3], (cell_img_size, cell_img_size), interpolation=cv2.INTER_AREA
            )
            region_masks = compute_region_masks(image_resized, config["proposals"])
            legend = build_legend_for_caption(words, LEGEND_PALETTE)
            if not legend:
                continue

            plot_samples.append(
                {
                    "image": image_resized,
                    "words": words,
                    "soft_alphas": soft_alphas,
                    "grid_shape": grid_shape,
                    "structured_alphas": structured_alphas,
                    "region_masks": region_masks,
                    "noun_colors": legend,
                }
            )
        except Exception as e:
            logger.warning("Skipping %s in attention comparison figure: %s", filename, e)

    if not plot_samples:
        logger.warning("No usable samples for the attention comparison figure; skipping.")
        return

    save_path = output_dir / "attention_comparison_final.png"
    fig = plot_attention_comparison_grid(plot_samples, cell_img_size=cell_img_size, save_path=save_path)
    plt.close(fig)
    logger.info("Attention comparison grid saved to: %s", save_path)


def _write_sample_captions(annotations: Dict[str, Any], captions_file: Path) -> None:
    """Writes the first 10 annotation entries and their reference captions to a text file."""
    with open(captions_file, "w", encoding="utf-8") as f:
        f.write("SAMPLE CAPTIONS FROM ANNOTATIONS\n")
        f.write("=" * 70 + "\n\n")
        for img in annotations.get("images", [])[:10]:
            filename = img.get("filename", "unknown")
            split = img.get("split", "unknown")
            sentences = img.get("sentences", [])
            f.write(f"Image: {filename}\n")
            f.write(f"Split: {split}\n")
            f.write(f"Captions:\n")
            for i, sent in enumerate(sentences, 1):
                caption_text = extract_raw_sentence(sent)
                f.write(f"  {i}. {caption_text}\n")
            f.write("\n" + "-" * 50 + "\n\n")


def generate_visualizations_with_captions(
    config: dict,
    output_dir: Path,
    run_name: str,
    annotations: Dict[str, Any],
    sample_data: Optional[Dict[str, Any]] = None,
    image: Optional[np.ndarray] = None,
    image_filename: str = "sample_00.jpg",
) -> None:
    """Generate per-run diagnostic visualizations (real region proposals + real attention, when available).

    Unlike earlier versions of this function, no synthetic/random caption
    or attention weights are ever plotted: a caption is real only if the
    checkpoint being visualized (``run_name``) actually produced it (via
    beam search over its own cached features), and the per-word attention
    overlay/object masks are the exact attention weights recovered for
    that real caption. If the checkpoint or cached features aren't
    available yet, those two outputs are skipped (with a log message)
    rather than filled with placeholder data -- only the region-proposal
    plot (which needs no trained model) is always produced.
    """
    logger.info("Generating visualizations with captions for run: %s", run_name)

    viz_dir = output_dir / f"{run_name}_visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    if image is None:
        image = load_sample_image(PROJECT_ROOT / config["paths"]["raw_images_dir"], image_filename)

    if image is None and sample_data:
        image = create_sample_image_from_data(sample_data)

    if image is None:
        logger.warning("Cannot generate visualizations: No image available")
        return

    logger.info("Generating region proposals visualization...")
    region_masks = compute_region_masks(image, config["proposals"])
    fig = plot_region_proposals(
        image,
        region_masks[: min(5, len(region_masks))],
        save_path=viz_dir / "region_proposals.png",
    )
    plt.close(fig)

    # Real per-word attention overlay + object masks, only if this run's
    # checkpoint and cached features are actually available.
    attention_mode = config["model"]["attention_mode"]
    checkpoints_dir = PROJECT_ROOT / config["paths"]["checkpoints_dir"]
    cache_dir = PROJECT_ROOT / config["paths"]["cache_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab, model = load_model_and_vocab(config, checkpoints_dir, attention_mode, device)
    cache_path = cache_dir / f"{Path(image_filename).stem}.pt"
    feature_key = "structured_features" if attention_mode == "structured" else "grid_features"

    if model is None or vocab is None or not cache_path.exists():
        logger.info(
            "Skipping attention overlay / object masks for '%s' -- checkpoint or cached "
            "features not available yet.",
            run_name,
        )
    else:
        try:
            cached = torch.load(cache_path, map_location=device, weights_only=True)
            region_features = cached[feature_key].unsqueeze(0).to(device)
            words, alphas = generate_caption_with_alphas(
                model,
                vocab,
                region_features,
                beam_size=config["inference"]["beam_size"],
                max_len=config["dataset"]["max_caption_length"],
                device=device,
            )

            if words and alphas is not None:
                # Attention weights are over this cache's own regions (grid cells for
                # "grid" mode, real irregular proposals for "structured" mode) -- for
                # "grid" mode we regenerate matching-shape rectangular cells so the
                # overlay lines up 1:1 with each attention weight.
                if attention_mode == "structured":
                    overlay_masks = region_masks if len(region_masks) == alphas.shape[1] else compute_region_masks(image, config["proposals"])
                else:
                    gh, gw = cached["grid_shape"]
                    overlay_masks = fallback_grid_masks(image, gh * gw) if gh * gw != len(region_masks) else region_masks

                logger.info("Generating attention overlay visualization...")
                fig = plot_attention_overlay(
                    image, overlay_masks, words, alphas, save_path=viz_dir / "attention_overlay.png"
                )
                plt.close(fig)

                logger.info("Generating object masks...")
                noun_vocabulary = list(build_legend_for_caption(words, LEGEND_PALETTE).keys())
                object_masks = extract_object_masks(words, alphas, overlay_masks, noun_vocabulary, threshold=0.3)
                for noun, mask in object_masks.items():
                    fig = plot_object_mask(image, mask, noun, save_path=viz_dir / f"object_mask_{noun}.png")
                    plt.close(fig)
            else:
                logger.info("Beam search produced an empty caption for '%s'; skipping attention plots.", run_name)
        except Exception as e:
            logger.warning("Could not generate real attention overlay for '%s': %s", run_name, e)

    if annotations:
        _write_sample_captions(annotations, viz_dir / "sample_captions.txt")

    logger.info("Visualizations saved to: %s", viz_dir)
