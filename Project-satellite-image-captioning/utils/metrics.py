"""Captioning evaluation metrics (BLEU, METEOR, ROUGE-L, CIDEr-D) and
compute profiling (parameter count, FLOPs, speed -- mirrors the paper's
Table VIII).

BLEU, ROUGE-L, and CIDEr-D reuse ``pycocoevalcap`` (the standard
MS-COCO caption-evaluation toolkit), since those three scorers are pure
Python and match the numbers reported across the captioning literature.

METEOR is implemented from scratch in :func:`meteor_sentence_score` /
:func:`compute_meteor` rather than via ``pycocoevalcap``'s bundled Java
scorer, so this module has **no Java dependency at all**. The
implementation follows Banerjee & Lavie (2005): a three-tier
exact -> stem -> synonym unigram alignment, an F-mean weighted 9:1 towards
recall, and a fragmentation penalty based on the number of contiguous
matched chunks. Exact and stem matching (via NLTK's algorithmic
``PorterStemmer``, which needs no downloaded corpus) always work offline;
synonym matching additionally uses WordNet if it happens to be available
locally, and is silently skipped otherwise (this only ever *reduces* the
score relative to full METEOR, it never crashes or inflates it).
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nltk
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z']+")
_STEMMER = PorterStemmer()

try:
    from nltk.corpus import wordnet as _wordnet

    _wordnet.synsets("test")  # forces the corpus lookup now, not on first use
    _WORDNET_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    _WORDNET_AVAILABLE = False
    logger.warning(
        "WordNet corpus not found; METEOR will use exact+stem matching only "
        "(no synonym matching). Run `import nltk; nltk.download('wordnet')` "
        "once, with internet access, to enable the synonym tier."
    )


def ensure_nltk_resources() -> None:
    """Download required NLTK resources only once if not present."""
    resources = {
        'wordnet': 'corpora/wordnet',
        'punkt': 'tokenizers/punkt',
        'omw-1.4': 'corpora/omw-1.4'
    }

    for resource, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def _tokenize(text: str) -> List[str]:
    """Lowercases and splits a caption into word tokens (shared by all metrics in this module)."""
    return _TOKEN_RE.findall(text.lower())


def _is_synonym(word_a: str, word_b: str) -> bool:
    """Checks whether two words share a WordNet synset (returns False if WordNet is unavailable)."""
    if not _WORDNET_AVAILABLE:
        return False
    lemmas_a = {lemma.name().lower() for syn in _wordnet.synsets(word_a) for lemma in syn.lemmas()}
    return word_b in lemmas_a


def _align_unigrams(hyp_tokens: Sequence[str], ref_tokens: Sequence[str]) -> List[Tuple[int, int]]:
    """Three-tier (exact -> stem -> synonym) greedy unigram alignment between hypothesis and reference.

    Within each tier, hypothesis positions are visited left to right; for
    each unmatched hypothesis word, the earliest still-unmatched matching
    reference word *after* the closest preceding already-aligned
    reference position is preferred, so as to minimize alignment
    crossings (and thus the fragmentation penalty) -- matching the spirit
    of METEOR's own "fewest chunks" alignment objective without requiring
    a full combinatorial search.

    Args:
        hyp_tokens: Tokenized hypothesis caption.
        ref_tokens: Tokenized reference caption.

    Returns:
        List of ``(hyp_index, ref_index)`` aligned pairs, sorted by
        ``hyp_index``.
    """
    alignment: List[Tuple[int, int]] = []
    matched_hyp: set = set()
    matched_ref: set = set()

    def _pass(is_match) -> None:
        for i, hyp_word in enumerate(hyp_tokens):
            if i in matched_hyp:
                continue
            candidates = [
                j for j, ref_word in enumerate(ref_tokens) if j not in matched_ref and is_match(hyp_word, ref_word)
            ]
            if not candidates:
                continue
            preceding = [r for (h, r) in alignment if h < i]
            last_ref_idx = max(preceding) if preceding else -1
            forward = [j for j in candidates if j > last_ref_idx]
            chosen = min(forward) if forward else min(candidates)
            matched_hyp.add(i)
            matched_ref.add(chosen)
            alignment.append((i, chosen))

    _pass(lambda a, b: a == b)
    _pass(lambda a, b: _STEMMER.stem(a) == _STEMMER.stem(b))
    if _WORDNET_AVAILABLE:
        _pass(_is_synonym)

    alignment.sort(key=lambda pair: pair[0])
    return alignment


def meteor_sentence_score(
    hyp_tokens: Sequence[str], ref_tokens: Sequence[str], alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5
) -> float:
    """Computes the METEOR score of one hypothesis against one reference.

    ``F_mean = P*R / (alpha*P + (1-alpha)*R)``, penalized by
    ``(1 - gamma * (chunks/matches)^beta)`` for fragmented alignments.
    Default ``alpha``/``beta``/``gamma`` are the standard English
    unigram-only parameters from Banerjee & Lavie (2005).

    Args:
        hyp_tokens: Tokenized hypothesis caption.
        ref_tokens: Tokenized reference caption.
        alpha: Recall/precision weighting in the F-mean (recall-favoring
            when > 0.5, as METEOR intends).
        beta: Fragmentation-penalty exponent.
        gamma: Fragmentation-penalty maximum weight.

    Returns:
        The METEOR score in ``[0, 1]``.
    """
    if not hyp_tokens or not ref_tokens:
        return 0.0

    alignment = _align_unigrams(hyp_tokens, ref_tokens)
    matches = len(alignment)
    if matches == 0:
        return 0.0

    precision = matches / len(hyp_tokens)
    recall = matches / len(ref_tokens)
    denom = alpha * precision + (1 - alpha) * recall
    f_mean = (precision * recall) / denom if denom > 0 else 0.0

    chunks = 1
    for k in range(1, matches):
        prev_h, prev_r = alignment[k - 1]
        curr_h, curr_r = alignment[k]
        if curr_h != prev_h + 1 or curr_r != prev_r + 1:
            chunks += 1

    fragmentation = chunks / matches
    penalty = gamma * (fragmentation ** beta)
    return f_mean * (1.0 - penalty)


def compute_meteor(references: Dict[str, List[str]], hypotheses: Dict[str, List[str]]) -> float:
    """Corpus-level METEOR: for each sample, the max score over its references, then averaged.

    Args:
        references: Mapping from sample id to a list of ground-truth
            reference captions.
        hypotheses: Mapping from the same sample ids to a single
            generated caption each (as a length-1 list).

    Returns:
        The corpus-average METEOR score in ``[0, 1]``.
    """
    scores = []
    for sample_id, hyp_list in hypotheses.items():
        hyp_tokens = _tokenize(hyp_list[0])
        best = max(meteor_sentence_score(hyp_tokens, _tokenize(ref)) for ref in references[sample_id])
        scores.append(best)
    return float(sum(scores) / len(scores)) if scores else 0.0


# --------------------------------------------------------------------------- #
# Captioning quality metrics
# --------------------------------------------------------------------------- #
def evaluate_captions(references: Dict[str, List[str]], hypotheses: Dict[str, List[str]]) -> Dict[str, float]:
    """Computes BLEU-1..4, METEOR, ROUGE-L, and CIDEr-D.

    Args:
        references: Mapping from a sample id to a list of ground-truth
            reference captions (typically 5 per image, as in the paper).
        hypotheses: Mapping from the same sample ids to a single
            model-generated caption each (as a length-1 list, matching
            ``pycocoevalcap``'s expected format).

    Returns:
        Dict with keys ``"BLEU-1"``..``"BLEU-4"``, ``"METEOR"``,
        ``"ROUGE-L"``, and ``"CIDEr-D"``. All scores are in ``[0, 1]``
        except CIDEr-D, which is in ``[0, 10]``, matching the paper's
        reported ranges (Sec. III-A-2).

    Raises:
        ValueError: If ``references`` and ``hypotheses`` do not share the
            exact same set of sample ids.
    """
    if set(references.keys()) != set(hypotheses.keys()):
        raise ValueError("references and hypotheses must have identical sample ids")

    scores: Dict[str, float] = {}

    bleu_scores, _ = Bleu(4).compute_score(references, hypotheses)
    for i, score in enumerate(bleu_scores, start=1):
        scores[f"BLEU-{i}"] = float(score)

    scores["METEOR"] = compute_meteor(references, hypotheses)

    rouge_score, _ = Rouge().compute_score(references, hypotheses)
    scores["ROUGE-L"] = float(rouge_score)

    cider_score, _ = Cider().compute_score(references, hypotheses)
    scores["CIDEr-D"] = float(cider_score)

    return scores


def format_scores_table(model_scores: Dict[str, Dict[str, float]]) -> str:
    """Formats multiple models' scores into a Markdown comparison table (mirrors Tables I/V-VII).

    Args:
        model_scores: Mapping from a model name (e.g. a run name from
            :func:`scripts.train.build_run_name`) to its
            :func:`evaluate_captions` output.

    Returns:
        A Markdown table string, suitable for pasting into a report.
    """
    metric_names = sorted({metric for scores in model_scores.values() for metric in scores})
    header = "| Model | " + " | ".join(metric_names) + " |"
    separator = "|---" * (len(metric_names) + 1) + "|"
    rows = [header, separator]
    for model_name, scores in model_scores.items():
        cells = [f"{scores.get(metric, float('nan')) * 100:.2f}" for metric in metric_names]
        rows.append(f"| {model_name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
# Compute profiling (mirrors the paper's Table VIII: #params, FLOPs, speed)
# --------------------------------------------------------------------------- #
def count_parameters(model: nn.Module) -> int:
    """Counts trainable parameters.

    Args:
        model: Any ``nn.Module``.

    Returns:
        The number of parameters with ``requires_grad=True``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model: nn.Module, example_inputs: Tuple[torch.Tensor, ...]) -> int:
    """Counts multiply-accumulate operations for one forward pass via ``thop``.

    The paper reports FLOPs; by the common convention 1 MAC = 2 FLOPs, so
    :func:`format_profile_table` reports both the raw MAC count from this
    function and ``2 * macs`` as an approximate FLOP count.

    Args:
        model: The module to profile (e.g. a
            :class:`~models.model.CaptionDecoder`, called once per full
            caption sequence so the loop over timesteps is included).
        example_inputs: Tuple of example input tensors matching the
            module's ``forward`` signature.

    Returns:
        The total number of MACs for one forward pass.
    """
    from thop import profile as _thop_profile

    was_training = model.training
    model.eval()
    with torch.no_grad():
        macs, _params = _thop_profile(model, inputs=example_inputs, verbose=False)
    model.train(was_training)
    return int(macs)


def benchmark_speed(forward_fn, num_warmup: int = 3, num_trials: int = 20) -> Tuple[float, float]:
    """Times repeated calls to a zero-argument callable (e.g. one training step or one inference call).

    Args:
        forward_fn: A zero-argument callable performing one unit of work
            (e.g. ``lambda: model(region_features, captions)``).
        num_warmup: Untimed warm-up calls (let caches/allocators settle).
        num_trials: Timed calls to average over.

    Returns:
        Tuple of ``(mean_seconds_per_call, calls_per_second)``.
    """
    for _ in range(num_warmup):
        forward_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_trials):
        forward_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    mean_seconds = elapsed / num_trials
    per_second = 1.0 / mean_seconds if mean_seconds > 0 else float("inf")
    return mean_seconds, per_second


def format_profile_table(model_profiles: Dict[str, Dict[str, float]]) -> str:
    """Formats multiple models' compute profiles into a Markdown table (mirrors Table VIII).

    Args:
        model_profiles: Mapping from a model/run name to a dict with keys
            ``"num_parameters"``, ``"flops"``, ``"train_step_seconds"``,
            and ``"inference_images_per_second"``.

    Returns:
        A Markdown table string.
    """
    columns = ["#parameters", "FLOPs", "train step (s)", "inference (img/s)"]
    header = "| Model | " + " | ".join(columns) + " |"
    separator = "|---" * (len(columns) + 1) + "|"
    rows = [header, separator]
    for name, profile in model_profiles.items():
        rows.append(
            "| {name} | {params:,} | {flops:,} | {train:.4f} | {infer:.2f} |".format(
                name=name,
                params=int(profile["num_parameters"]),
                flops=int(profile["flops"]),
                train=profile["train_step_seconds"],
                infer=profile["inference_images_per_second"],
            )
        )
    return "\n".join(rows)


def report_results(
    quality_scores: Dict[str, Dict[str, float]],
    compute_profiles: Dict[str, Dict[str, float]],
    results_dir: Path,
) -> None:
    """Prints the summary comparison tables and exports them as JSON files.

    Args:
        quality_scores: Mapping from run name to its :func:`evaluate_captions` output.
        compute_profiles: Mapping from run name to its compute-profile dict
            (see :func:`scripts.evaluate.build_compute_profile`).
        results_dir: Directory that receives ``quality_scores.json`` and
            ``compute_profiles.json``.
    """
    print("\n" + "=" * 70)
    print("CAPTIONING QUALITY COMPARISON")
    print("=" * 70)
    print(format_scores_table(quality_scores))

    print("\n" + "=" * 70)
    print("COMPUTE PROFILE COMPARISON (Table VIII style)")
    print("=" * 70)
    print(format_profile_table(compute_profiles))

    # Export summary json files into results_dir
    with open(results_dir / "quality_scores.json", "w", encoding="utf-8") as f:
        json.dump(quality_scores, f, indent=2)

    with open(results_dir / "compute_profiles.json", "w", encoding="utf-8") as f:
        compute_profiles_serializable = {}
        for name, profile in compute_profiles.items():
            compute_profiles_serializable[name] = {
                k: float(v) if isinstance(v, (int, float)) else v
                for k, v in profile.items()
            }
        json.dump(compute_profiles_serializable, f, indent=2)
