"""Main script: runs the entire pipeline end to end, driven entirely by ``config/config.yaml``.

The pipeline only wires the project's modules together::

    data/data_loader.py   -> annotations, sample images, cached features
    scripts/train.py      -> train each attention mode
    scripts/evaluate.py   -> BLEU/METEOR/ROUGE-L/CIDEr-D + compute profile
    scripts/visualize.py  -> per-run diagnostics + Fig. 7 / Fig. 8 style figures
    utils/metrics.py      -> summary tables + JSON export

Usage (from the project root)::

    python scripts/main.py
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path

# Ensure the root project directory is added to sys.path to resolve internal module imports correctly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import (
    find_sample_image,
    load_raw_annotations,
    load_sample_data_from_cache_with_annotations,
)
from scripts.evaluate import evaluate
from scripts.train import build_run_name, load_config, set_seed, setup_logging, train
from scripts.visualize import (
    generate_attention_comparison_figure,
    generate_qualitative_comparison_figure,
    generate_visualizations_with_captions,
)
from utils.metrics import ensure_nltk_resources, report_results
from utils.visualization import plot_training_curves

logger = logging.getLogger(__name__)


def run_pipeline(config: dict) -> None:
    """Run full pipeline: store model weights in checkpoints, and all visual/text results in outputs/results."""
    quick_test = config["run"]["quick_test"]
    with_baseline = config["run"]["also_train_baseline"]
    raw_images_dir = PROJECT_ROOT / config["paths"]["raw_images_dir"]
    cache_dir = PROJECT_ROOT / config["paths"]["cache_dir"]

    # Dedicated directory for storing all results, plots and visualizations
    results_dir = PROJECT_ROOT / "outputs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    primary_mode = config["model"]["attention_mode"]
    modes = sorted({primary_mode, "grid", "structured"}) if with_baseline else [primary_mode]

    quality_scores, compute_profiles = {}, {}
    training_histories = {}

    annotations = load_raw_annotations(PROJECT_ROOT / config["paths"]["annotations_file"])
    sample_image, sample_filename = find_sample_image(annotations, raw_images_dir)
    sample_data = load_sample_data_from_cache_with_annotations(cache_dir, annotations)

    # Train and Evaluate Loop
    for mode in modes:
        run_config = copy.deepcopy(config)
        run_config["model"]["attention_mode"] = mode
        run_name = build_run_name(run_config)

        logger.info("=" * 70)
        logger.info("Running pipeline for run '%s' (attention_mode=%s)", run_name, mode)

        # 1. Train model
        history = train(run_config, quick_test=quick_test)
        training_histories[run_name] = history

        # 2. Plot curves
        plot_training_curves(
            history["train_loss"],
            history["val_loss"],
            save_path=results_dir / f"{run_name}_curves.png"
        )

        # 3. Evaluate model
        results = evaluate(run_config, split="test", quick_test=quick_test)
        quality_scores[run_name] = results["scores"]
        compute_profiles[run_name] = results["profile"]

        # 4. Save visual diagnostics
        generate_visualizations_with_captions(
            run_config,
            results_dir,
            run_name,
            annotations=annotations,
            sample_data=sample_data,
            image=sample_image,
            image_filename=sample_filename,
        )

    # 5. Generate the two paper-style qualitative figures OUTSIDE the loop (once, using both trained models)
    generate_qualitative_comparison_figure(config, results_dir, annotations=annotations)
    generate_attention_comparison_figure(config, results_dir, annotations=annotations)

    # 6. Print summary evaluation matrices and export them into outputs/results
    report_results(quality_scores, compute_profiles, results_dir)


def main() -> None:
    """Main entry point to setup logging, random seeds, and run the pipeline."""
    ensure_nltk_resources()
    config = load_config()
    setup_logging()
    set_seed(config["training"]["seed"])

    logger.info(
        "Pipeline starting (quick_test=%s, also_train_baseline=%s)",
        config["run"]["quick_test"],
        config["run"]["also_train_baseline"],
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
