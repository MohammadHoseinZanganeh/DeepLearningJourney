"""Plotting functions for qualitative analysis (mirrors the paper's Fig. 3, 7, 8).

Four kinds of figures are produced:
    * Region-proposal masks over the input image (paper's Fig. 3) --
      rendered as a soft, colour-coded segmentation overlay.
    * A qualitative captioning grid: N images, each with its
      (a) ground-truth / (b) baseline / (c) proposed-model captions
      underneath, mismatched words highlighted in red (paper's Fig. 7).
    * A 3-row attention comparison: input image / smoothed soft-attention
      heatmap / structured-attention region overlay, with a colour-coded
      caption + legend underneath each column (paper's Fig. 8).
    * Training/validation loss curves, for standard sanity-checking.

Design notes
------------
Matplotlib cannot easily render a single line of text in multiple colours
with automatic word-wrapping, which both Fig. 7 and Fig. 8 need (red
words mixed with black words, or a caption whose words are individually
colour-matched to a legend). Rather than fighting matplotlib's text
layout, these figures render their caption panels as small PIL images
(with proper word-wrapping and per-word colour) and then place those
images into the figure with ``imshow`` -- the exact same trick used for
the photographic panels, just with text instead of pixels.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------- #
# Shared helpers: fonts, tokenization, word-level mismatch detection
# --------------------------------------------------------------------------- #

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "in", "on",
    "at", "by", "to", "with", "and", "or", "near", "around", "over", "under",
    "some", "many", "several", "two", "three", "four", "five", "six", "one",
    "this", "that", "these", "those", "there", "it", "its", "side",
    "sides", "surrounded", "for", "as", "into", "from",
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Loads a TTF font at the given pixel size, falling back to PIL's default."""
    candidates = _FONT_BOLD_CANDIDATES if bold else _FONT_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def tokenize_words(text: str) -> List[str]:
    """Lower-cases and splits a caption into word tokens (punctuation stripped)."""
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text.lower())


def compute_mismatched_words(candidate: str, references: Sequence[str]) -> Set[str]:
    """Flags words in a generated caption that are not grounded in any reference caption.

    This is an algorithmic stand-in for the paper's Fig. 7 red-highlighting
    (there, presumably marked by a human annotator comparing caption to
    image). A generated word is flagged as a likely mismatch/hallucination
    if it does not appear in the union of the ground-truth references and
    is not a common stopword/connector -- i.e. it names some object,
    attribute, or scene type the references never mention.

    Args:
        candidate: The generated caption string.
        references: The image's ground-truth reference captions.

    Returns:
        The set of (lower-cased) candidate words considered mismatched.
    """
    ref_vocab: Set[str] = set()
    for ref in references:
        ref_vocab.update(tokenize_words(ref))

    mismatched = set()
    for word in tokenize_words(candidate):
        if word in _STOPWORDS or word in ref_vocab:
            continue
        if len(word) <= 2:
            continue
        mismatched.add(word)
    return mismatched


def _is_placeholder_caption(caption: str) -> bool:
    """Detects generation-unavailable placeholder strings so they render distinctly (grey, no red-highlighting) instead of being treated as hallucinated content."""
    markers = ("not trained", "not available", "error", "not found", "unavailable", "no prediction")
    lowered = caption.lower()
    return any(marker in lowered for marker in markers)


# --------------------------------------------------------------------------- #
# Rich-text caption panel rendering (PIL) -- used by both Fig. 7 and Fig. 8
# --------------------------------------------------------------------------- #

def _wrap_tokens(
    draw: ImageDraw.ImageDraw,
    tokens: List[Tuple[str, Tuple[int, int, int]]],
    font: ImageFont.FreeTypeFont,
    max_width: float,
) -> List[List[Tuple[str, Tuple[int, int, int], float]]]:
    """Greedily wraps ``(word, color)`` tokens into lines that fit ``max_width``.

    Returns a list of lines; each line is a list of ``(word, color, width)``.
    """
    space_w = draw.textlength(" ", font=font)
    lines: List[List[Tuple[str, Tuple[int, int, int], float]]] = [[]]
    cur_width = 0.0
    for word, color in tokens:
        w = draw.textlength(word, font=font)
        extra = space_w if lines[-1] else 0
        if cur_width + extra + w > max_width and lines[-1]:
            lines.append([])
            cur_width = 0.0
            extra = 0
        lines[-1].append((word, color, w))
        cur_width += extra + w
    return lines


def _draw_wrapped_line_prefixed(
    draw: ImageDraw.ImageDraw,
    prefix: str,
    tokens: List[Tuple[str, Tuple[int, int, int]]],
    font: ImageFont.FreeTypeFont,
    prefix_font: ImageFont.FreeTypeFont,
    x: int,
    y: int,
    max_width: float,
    line_height: int,
    prefix_color: Tuple[int, int, int] = (60, 60, 60),
) -> int:
    """Draws ``"(a) word word word"`` with per-word colour and wrapping; returns the new y."""
    prefix_w = draw.textlength(prefix, font=prefix_font)
    draw.text((x, y), prefix, font=prefix_font, fill=prefix_color)

    wrap_lines = _wrap_tokens(draw, tokens, font, max_width - prefix_w - 6)
    cur_y = y
    for i, line in enumerate(wrap_lines):
        cur_x = x + prefix_w + 6 if i == 0 else x + prefix_w
        space_w = draw.textlength(" ", font=font)
        for word, color, w in line:
            draw.text((cur_x, cur_y), word, font=font, fill=color)
            cur_x += w + space_w
        cur_y += line_height
    return cur_y


def render_caption_panel(
    width: int,
    gt_captions: Sequence[str],
    baseline_caption: str,
    proposed_caption: str,
    font_size: int = 15,
    pad: int = 10,
    max_words: int = 25,
) -> np.ndarray:
    """Renders the (a)/(b)/(c) caption block used underneath each Fig. 7 image.

    * (a) shows a single ground-truth caption (black).
    * (b)/(c) show the baseline/proposed model's captions, with any word
      not grounded in the ground-truth references highlighted in red
      (see :func:`compute_mismatched_words`).

    Args:
        width: Panel width in pixels (should match the image's display width).
        gt_captions: All ground-truth reference captions for the image
            (used both to display (a) and to detect (b)/(c) mismatches).
        baseline_caption: The baseline model's generated caption.
        proposed_caption: The proposed model's generated caption.
        font_size: Base font size in pixels.
        pad: Padding around the text block.

    Returns:
        An RGB ``np.ndarray`` image of the rendered panel (height is
        computed automatically to fit the wrapped text).
    """
    font = _load_font(font_size)
    prefix_font = _load_font(font_size, bold=True)
    line_h = int(font_size * 1.45)

    gt_caption = gt_captions[0].strip() if gt_captions else "N/A"
    black = (25, 25, 25)
    red = (200, 30, 30)
    grey = (130, 130, 130)

    rows: List[Tuple[str, List[Tuple[str, Tuple[int, int, int]]]]] = []

    rows.append(("(a) ", [(w, black) for w in gt_caption.replace(" .", "").split(" ") if w]))

    for prefix, caption in (("(b) ", baseline_caption), ("(c) ", proposed_caption)):
        if _is_placeholder_caption(caption):
            rows.append((prefix, [(w, grey) for w in caption.split(" ") if w]))
        else:
            mismatched = compute_mismatched_words(caption, gt_captions)
            all_words = tokenize_words(caption)
            truncated = len(all_words) > max_words
            display_words = all_words[:max_words]
            tokens = [(w, red if w in mismatched else black) for w in display_words]
            if truncated:
                tokens.append(("...", grey))
            rows.append((prefix, tokens))

    # First pass: measure total height with a scratch canvas.
    scratch = Image.new("RGB", (width, 10))
    draw = ImageDraw.Draw(scratch)
    max_text_width = width - 2 * pad
    y = pad
    for prefix, tokens in rows:
        prefix_w = draw.textlength(prefix, font=prefix_font)
        wrap_lines = _wrap_tokens(draw, tokens, font, max_text_width - prefix_w - 6)
        y += max(1, len(wrap_lines)) * line_h + 4

    total_height = y + pad
    canvas = Image.new("RGB", (width, total_height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    y = pad
    for prefix, tokens in rows:
        y = _draw_wrapped_line_prefixed(
            draw, prefix, tokens, font, prefix_font, pad, y, max_text_width, line_h
        )
        y += 4

    return np.array(canvas)


# --------------------------------------------------------------------------- #
# Task 1 -- qualitative captioning grid (paper's Fig. 7)
# --------------------------------------------------------------------------- #

def plot_qualitative_grid(
    samples: Sequence[dict],
    ncols: int = 4,
    cell_img_size: int = 260,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Builds an N-image qualitative grid reproducing the paper's Fig. 7.

    Each sample gets one image, with three caption lines underneath:
    (a) a ground-truth caption, (b) the baseline model's caption, and
    (c) the proposed model's caption -- words in (b)/(c) that are not
    grounded in any ground-truth reference are highlighted in red.

    Args:
        samples: A list of dicts, each with keys:
            ``"image"`` (``np.ndarray``, HxWx3),
            ``"gt_captions"`` (list of str, at least one),
            ``"baseline_caption"`` (str),
            ``"proposed_caption"`` (str).
            An optional ``"title"`` (str) is shown above the image.
        ncols: Number of columns (paper's Fig. 7 uses 4, in a 2x4 grid).
        cell_img_size: Display size (pixels) each sample's image is
            resized to (square), for a uniform grid.
        save_path: If given, the figure is also saved to this path.

    Returns:
        The created matplotlib Figure.
    """
    n = len(samples)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.6 * ncols, 4.6 * nrows), squeeze=False
    )

    for idx in range(nrows * ncols):
        row, col = divmod(idx, ncols)
        ax_img = axes[row][col]
        if idx >= n:
            ax_img.axis("off")
            continue

        sample = samples[idx]
        image = sample["image"]
        gt_captions = sample.get("gt_captions") or ["N/A"]
        baseline_caption = sample.get("baseline_caption", "N/A")
        proposed_caption = sample.get("proposed_caption", "N/A")

        resized = cv2.resize(image[..., :3], (cell_img_size, cell_img_size), interpolation=cv2.INTER_AREA)
        caption_panel = render_caption_panel(
            cell_img_size, gt_captions, baseline_caption, proposed_caption
        )

        combined_h = cell_img_size + caption_panel.shape[0]
        combined = np.full((combined_h, cell_img_size, 3), 255, dtype=np.uint8)
        combined[:cell_img_size] = resized
        combined[cell_img_size:] = caption_panel

        ax_img.imshow(combined)
        ax_img.axis("off")
        title = sample.get("title")
        if title:
            ax_img.set_title(title, fontsize=10)

    fig.tight_layout(pad=1.2)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=170, facecolor="white")
    return fig


# --------------------------------------------------------------------------- #
# Region-proposal visualization (paper's Fig. 3) -- soft segmentation overlay
# --------------------------------------------------------------------------- #

_QUALITATIVE_COLORS = [
    (228, 26, 28), (55, 126, 184), (77, 175, 74), (152, 78, 163),
    (255, 127, 0), (255, 215, 0), (166, 86, 40), (247, 129, 191),
    (153, 153, 153), (23, 190, 207),
]


def plot_region_proposals(
    image: np.ndarray, masks: Sequence[np.ndarray], save_path: Optional[Path] = None
) -> plt.Figure:
    """Visualizes class-agnostic region-proposal masks over an image (cf. paper's Fig. 3).

    Each region is tinted with a distinct qualitative colour at moderate
    transparency and outlined, so the irregular Selective-Search-style
    proposal shapes remain legible -- as opposed to opaque rectangular
    blocks, which do not reflect what the proposals actually look like.

    Args:
        image: RGB image array, shape ``[H, W, 3]``.
        masks: Sequence of N boolean masks, each ``[H, W]``.
        save_path: If given, the figure is also saved to this path.

    Returns:
        The created matplotlib Figure.
    """
    n = len(masks)
    fig, axes = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 3.3))
    if n == 0:
        axes = [axes]
    axes[0].imshow(image[..., :3])
    axes[0].set_title("Input", fontsize=11)
    axes[0].axis("off")

    for i, mask in enumerate(masks):
        color = np.array(_QUALITATIVE_COLORS[i % len(_QUALITATIVE_COLORS)], dtype=np.uint8)

        single = np.array(image[..., :3], dtype=np.float32)
        tint = np.zeros_like(single)
        tint[mask] = color
        blended = single.copy()
        blended[mask] = 0.45 * single[mask] + 0.55 * tint[mask]

        mask_u8 = (mask.astype(np.uint8)) * 255
        edges = cv2.Canny(mask_u8, 50, 150) > 0
        blended[edges] = color

        axes[i + 1].imshow(blended.astype(np.uint8))
        axes[i + 1].set_title(f"region {i}", fontsize=11)
        axes[i + 1].axis("off")

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_region_proposals_composite(
    image: np.ndarray, masks: Sequence[np.ndarray], save_path: Optional[Path] = None
) -> plt.Figure:
    """Single-panel version of :func:`plot_region_proposals`: all proposals tinted at once on one image."""
    single = np.array(image[..., :3], dtype=np.float32)
    overlay = single.copy()
    for i, mask in enumerate(masks):
        color = np.array(_QUALITATIVE_COLORS[i % len(_QUALITATIVE_COLORS)], dtype=np.float32)
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * color
        mask_u8 = (mask.astype(np.uint8)) * 255
        edges = cv2.Canny(mask_u8, 50, 150) > 0
        overlay[edges] = color

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(overlay.astype(np.uint8))
    ax.set_title(f"{len(masks)} region proposals", fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


# --------------------------------------------------------------------------- #
# Task 2 -- attention comparison grid (paper's Fig. 8)
# --------------------------------------------------------------------------- #

def _match_words_to_legend(words: Sequence[str], noun_colors: Dict[str, str]) -> Dict[str, str]:
    """Restricts a colour legend to only the nouns actually present among ``words``."""
    word_set = {w.lower() for w in words}
    return {noun: color for noun, color in noun_colors.items() if noun in word_set}


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return (int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16))


_COLOR_NAME_TO_RGB = {
    "red": (220, 40, 40), "green": (40, 160, 70), "blue": (40, 90, 220),
    "purple": (140, 60, 170), "orange": (235, 140, 20), "yellow": (220, 195, 30),
    "cyan": (30, 170, 190), "magenta": (200, 40, 160), "brown": (140, 90, 50),
}


def _color_to_rgb(color: str) -> Tuple[int, int, int]:
    if color.startswith("#"):
        return _hex_to_rgb(color)
    return _COLOR_NAME_TO_RGB.get(color.lower(), (150, 150, 150))


def _aggregate_word_alpha_map(
    words: Sequence[str], alphas, target_word: str
) -> Optional[np.ndarray]:
    """Maxes the per-region attention over every occurrence of ``target_word`` in the caption."""
    steps = [i for i, w in enumerate(words) if w.lower() == target_word.lower()]
    if not steps:
        return None
    arr = alphas.numpy() if isinstance(alphas, torch.Tensor) else np.asarray(alphas)
    return arr[steps].max(axis=0)  # [N] -- strongest attention this word ever received per region


def render_soft_attention_map(
    image_hw: Tuple[int, int],
    words: Sequence[str],
    alphas,
    grid_shape: Tuple[int, int],
    noun_colors: Dict[str, str],
    blur_frac: float = 0.12,
) -> np.ndarray:
    """Builds a smoothed, multi-colour soft-attention heatmap (paper's Fig. 8, row 2).

    For every caption word that matches an entry in ``noun_colors``, its
    per-region (grid-cell) attention is reshaped to the encoder's feature
    grid, upsampled with bilinear interpolation to image resolution, and
    heavily Gaussian-blurred -- reproducing the diffuse, low-resolution
    "soft attention" look of standard (non-structured) attention. Each
    matched word's blob is tinted with its legend colour and the blobs are
    additively blended.

    Args:
        image_hw: ``(H, W)`` of the target image.
        words: Generated caption words, length T.
        alphas: Attention weights, shape ``[T, N]`` with ``N = gh * gw``.
        grid_shape: ``(gh, gw)``, the encoder feature-map grid size.
        noun_colors: Map from lower-cased noun -> colour (name or ``#hex``).
        blur_frac: Gaussian blur sigma as a fraction of the image's shorter side.

    Returns:
        An RGBA ``np.ndarray`` (``float32`` in ``[0, 1]``), image-resolution.
    """
    h, w = image_hw
    gh, gw = grid_shape
    matched = _match_words_to_legend(words, noun_colors)

    accum_rgb = np.zeros((h, w, 3), dtype=np.float32)
    accum_a = np.zeros((h, w), dtype=np.float32)
    sigma = max(3.0, blur_frac * min(h, w))

    for noun, color in matched.items():
        region_alpha = _aggregate_word_alpha_map(words, alphas, noun)
        if region_alpha is None or region_alpha.size != gh * gw:
            continue
        small = region_alpha.reshape(gh, gw).astype(np.float32)
        big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        big = cv2.GaussianBlur(big, (0, 0), sigmaX=sigma)
        rng = big.max() - big.min()
        big = (big - big.min()) / (rng + 1e-8)
        big = cv2.GaussianBlur(big, (0, 0), sigmaX=sigma * 0.6)  # smoothed "multiple times"

        rgb = np.array(_color_to_rgb(color), dtype=np.float32)
        accum_rgb += big[..., None] * rgb[None, None, :]
        accum_a = np.maximum(accum_a, big * 0.75)

    out_rgb = np.clip(accum_rgb, 0, 255) / 255.0
    rgba = np.dstack([out_rgb, np.clip(accum_a, 0, 1)])
    return rgba.astype(np.float32)


def render_structured_attention_map(
    image_hw: Tuple[int, int],
    words: Sequence[str],
    alphas,
    region_masks: Sequence[np.ndarray],
    noun_colors: Dict[str, str],
    threshold: float = 0.15,
) -> np.ndarray:
    """Builds a sharp, per-object structured-attention overlay (paper's Fig. 8, row 3).

    For every caption word that matches an entry in ``noun_colors``, the
    (irregular) region masks whose attention weight for that word exceeds
    ``threshold`` are unioned into a crisp binary mask and tinted with the
    legend colour -- reproducing the paper's clean, object-shaped
    structured-attention regions (as opposed to a blurry heatmap).

    Args:
        image_hw: ``(H, W)`` of the target image.
        words: Generated caption words, length T.
        alphas: Attention weights, shape ``[T, N]``.
        region_masks: N boolean masks, each ``[H, W]`` (image resolution).
        noun_colors: Map from lower-cased noun -> colour (name or ``#hex``).
        threshold: Minimum attention weight for a region to be included.

    Returns:
        An RGBA ``np.ndarray`` (``float32`` in ``[0, 1]``), image-resolution.
    """
    h, w = image_hw
    matched = _match_words_to_legend(words, noun_colors)

    rgba = np.zeros((h, w, 4), dtype=np.float32)
    n_regions = len(region_masks)

    # Resize masks to the target resolution if they don't already match
    # (callers may pass masks generated at the original image resolution).
    resized_masks = region_masks
    if n_regions > 0 and region_masks[0].shape != (h, w):
        resized_masks = [
            cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            for m in region_masks
        ]

    for noun, color in matched.items():
        region_alpha = _aggregate_word_alpha_map(words, alphas, noun)
        if region_alpha is None or region_alpha.size != n_regions:
            continue
        rgb = np.array(_color_to_rgb(color), dtype=np.float32) / 255.0
        for region_idx, weight in enumerate(region_alpha):
            if weight < threshold:
                continue
            mask = resized_masks[region_idx]
            local_alpha = float(min(1.0, 0.35 + 0.65 * weight))
            existing_a = rgba[..., 3]
            new_a = np.where(mask, np.maximum(existing_a, local_alpha), existing_a)
            for c in range(3):
                rgba[..., c] = np.where(mask, rgb[c], rgba[..., c])
            rgba[..., 3] = new_a

    return rgba


def render_caption_with_legend(
    width: int,
    words: Sequence[str],
    noun_colors: Dict[str, str],
    font_size: int = 15,
    pad: int = 10,
    max_words: int = 20,
) -> np.ndarray:
    """Renders the full caption (with legend-matched words coloured) plus colour-swatch legend rows.

    Mirrors the bottom of the paper's Fig. 8: the generated caption with
    key nouns in colour, followed by one small swatch + label per legend
    entry actually used in that caption.

    Args:
        width: Panel width in pixels.
        words: The generated caption's words, in order.
        noun_colors: Map from lower-cased noun -> colour (name or ``#hex``).
        font_size: Base font size in pixels.
        pad: Padding around the text block.

    Returns:
        An RGB ``np.ndarray`` image of the rendered panel.
    """
    font = _load_font(font_size, bold=True)
    small_font = _load_font(max(11, font_size - 3))
    line_h = int(font_size * 1.5)
    black = (25, 25, 25)

    matched = _match_words_to_legend(words, noun_colors)
    display_words = list(words[:max_words])
    if len(words) > max_words:
        display_words.append("...")
    caption_tokens = []
    for w in display_words:
        color = _color_to_rgb(matched[w.lower()]) if w.lower() in matched else black
        caption_tokens.append((w, color))

    scratch = Image.new("RGB", (width, 10))
    draw = ImageDraw.Draw(scratch)
    max_text_width = width - 2 * pad
    caption_wrap = _wrap_tokens(draw, caption_tokens, font, max_text_width)
    caption_h = max(1, len(caption_wrap)) * line_h

    swatch_size = font_size
    legend_h = (len(matched) + 1) * (line_h - 2) if matched else 0
    total_height = pad + line_h + caption_h + 8 + legend_h + pad

    canvas = Image.new("RGB", (width, total_height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, pad), "Caption:", font=small_font, fill=(90, 90, 90))
    y = pad + line_h - 4
    space_w = draw.textlength(" ", font=font)
    for line in caption_wrap:
        x = pad
        for word, color, w_ in line:
            draw.text((x, y), word, font=font, fill=color)
            x += w_ + space_w
        y += line_h

    y += 6
    for noun, color in matched.items():
        rgb = _color_to_rgb(color)
        draw.rectangle([pad, y + 3, pad + swatch_size, y + 3 + swatch_size], fill=rgb)
        draw.text((pad + swatch_size + 8, y), noun, font=small_font, fill=(40, 40, 40))
        y += line_h - 2

    return np.array(canvas)


def plot_attention_comparison_grid(
    samples: Sequence[dict],
    cell_img_size: int = 220,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Builds the 3-row attention comparison reproducing the paper's Fig. 8.

    Row 1: input image. Row 2: smoothed soft-attention heatmap. Row 3:
    structured-attention region overlay. Each column additionally gets a
    caption + colour legend panel underneath (appended to the saved PNG;
    see :func:`_append_legend_row`).

    Args:
        samples: A list of dicts, each with keys:
            ``"image"`` (``np.ndarray``, HxWx3),
            ``"words"`` (list of str, the generated caption),
            ``"soft_alphas"`` (``[T, gh*gw]`` tensor/array),
            ``"grid_shape"`` (``(gh, gw)``),
            ``"structured_alphas"`` (``[T, N]`` tensor/array),
            ``"region_masks"`` (list of N boolean ``[cell_img_size, cell_img_size]`` masks),
            ``"noun_colors"`` (dict noun -> colour name/hex).
        cell_img_size: Display size (pixels) each sample's image is
            resized to (square). ``region_masks`` must already be at this
            resolution.
        save_path: If given, the figure is also saved to this path.

    Returns:
        The created matplotlib Figure.
    """
    n = len(samples)
    fig, axes = plt.subplots(3, n, figsize=(3.1 * n, 9.6), squeeze=False)
    row_titles = ["Input Image", "Soft Attention Map", "Structured Attention Map (ours)"]

    legend_panels: List[np.ndarray] = []

    for col, sample in enumerate(samples):
        image = sample["image"]
        image_resized = cv2.resize(
            image[..., :3], (cell_img_size, cell_img_size), interpolation=cv2.INTER_AREA
        )
        words = sample["words"]
        noun_colors = sample["noun_colors"]

        axes[0][col].imshow(image_resized)
        axes[0][col].axis("off")

        soft_rgba = render_soft_attention_map(
            (cell_img_size, cell_img_size),
            words,
            sample["soft_alphas"],
            sample["grid_shape"],
            noun_colors,
        )
        axes[1][col].imshow(image_resized)
        axes[1][col].imshow(soft_rgba)
        axes[1][col].axis("off")

        structured_rgba = render_structured_attention_map(
            (cell_img_size, cell_img_size),
            words,
            sample["structured_alphas"],
            sample["region_masks"],
            noun_colors,
        )
        axes[2][col].imshow(image_resized)
        axes[2][col].imshow(structured_rgba)
        axes[2][col].axis("off")

        legend_panels.append(render_caption_with_legend(cell_img_size, words, noun_colors))

    for row in range(3):
        axes[row][0].set_ylabel(row_titles[row], fontsize=12, fontweight="bold")
        axes[row][0].axis("on")
        axes[row][0].set_xticks([])
        axes[row][0].set_yticks([])
        for spine in axes[row][0].spines.values():
            spine.set_visible(False)

    fig.tight_layout(rect=(0, 0.02, 1, 1))

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=170, facecolor="white")
        _append_legend_row(save_path, legend_panels)

    return fig


def _append_legend_row(save_path: Path, legend_panels: List[np.ndarray]) -> None:
    """Concatenates per-column caption+legend PIL panels under the saved figure image."""
    fig_img = np.array(Image.open(save_path).convert("RGB"))
    fig_w = fig_img.shape[1]
    n = len(legend_panels)
    if n == 0:
        return
    col_w = fig_w // n
    resized_panels = [
        cv2.resize(p, (col_w, max(1, int(p.shape[0] * col_w / p.shape[1]))))
        for p in legend_panels
    ]
    max_h = max(p.shape[0] for p in resized_panels)
    strip = np.full((max_h, fig_w, 3), 255, dtype=np.uint8)
    for i, resized in enumerate(resized_panels):
        h = min(resized.shape[0], max_h)
        x0 = i * col_w
        strip[:h, x0 : x0 + col_w] = resized[:h]
    combined = np.vstack([fig_img, strip])
    Image.fromarray(combined).save(save_path)


# --------------------------------------------------------------------------- #
# Legacy per-word overlay (kept for backward compatibility / debugging)
# --------------------------------------------------------------------------- #

def plot_attention_overlay(
    image: np.ndarray,
    region_masks: Sequence[np.ndarray],
    words: List[str],
    alphas: torch.Tensor,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Overlays per-word structured-attention weights on the image, one subplot per word.

    Kept for quick debugging of a single caption's attention trace; for
    the paper-style figure use :func:`plot_attention_comparison_grid`
    instead.

    Args:
        image: RGB image array, shape ``[H, W, 3]``.
        region_masks: Sequence of N boolean masks (full image resolution).
        words: The generated caption's words, length T.
        alphas: Attention weights, shape ``[T, N]``.
        save_path: If given, the figure is also saved to this path.

    Returns:
        The created matplotlib Figure.
    """
    t = len(words)
    fig, axes = plt.subplots(1, t, figsize=(2.6 * t, 2.8))
    if t == 1:
        axes = [axes]
    h, w = image.shape[:2]
    sigma = max(3.0, 0.05 * min(h, w))
    for step, (word, ax) in enumerate(zip(words, axes)):
        heat = np.zeros(image.shape[:2], dtype=np.float32)
        for region_idx, mask in enumerate(region_masks):
            heat[mask] = np.maximum(heat[mask], float(alphas[step, region_idx]))
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=sigma)
        rng = heat.max() - heat.min()
        heat = (heat - heat.min()) / (rng + 1e-8)
        ax.imshow(image[..., :3])
        ax.imshow(heat, cmap="jet", alpha=0.45)
        ax.set_title(word, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def extract_object_masks(
    words: List[str],
    alphas: torch.Tensor,
    region_masks: Sequence[np.ndarray],
    noun_vocabulary: Sequence[str],
    threshold: float = 0.5,
) -> dict:
    """Produces binarized per-noun object masks from attention weights (Sec. II-C-3).

    For every generated word that is in ``noun_vocabulary``, the regions
    whose attention weight exceeds ``threshold`` are unioned into a single
    binary object mask for that noun -- reproducing the paper's weakly
    supervised segmentation output (Fig. 9), obtained with no pixel-level
    labels at any point in training.

    Args:
        words: The generated caption's words, length T.
        alphas: Attention weights, shape ``[T, N]``.
        region_masks: Sequence of N boolean masks (full image resolution).
        noun_vocabulary: Predefined set of semantic-content nouns to look
            for (e.g. ``["tree", "river", "bridge", "building", ...]``).
        threshold: Minimum attention weight for a region to be included in
            the object mask.

    Returns:
        Dict mapping each matched noun to its binary object mask
        (``np.ndarray`` of shape ``[H, W]``, unioned over occurrences and
        matched regions).
    """
    masks_by_noun: dict = {}
    for step, word in enumerate(words):
        if word not in noun_vocabulary:
            continue
        region_indices = (alphas[step] > threshold).nonzero(as_tuple=True)[0].tolist()
        if not region_indices:
            continue
        union_mask = np.zeros_like(region_masks[0])
        for region_idx in region_indices:
            union_mask = union_mask | region_masks[region_idx]
        if word in masks_by_noun:
            masks_by_noun[word] = masks_by_noun[word] | union_mask
        else:
            masks_by_noun[word] = union_mask
    return masks_by_noun


def plot_training_curves(
    train_losses: Sequence[float], val_losses: Sequence[float], save_path: Optional[Path] = None
) -> plt.Figure:
    """Plots training/validation loss versus epoch.

    Args:
        train_losses: Per-epoch average training loss.
        val_losses: Per-epoch average validation loss (same length).
        save_path: If given, the figure is also saved to this path.

    Returns:
        The created matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="train")
    ax.plot(epochs, val_losses, label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.set_title("Training curves")
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


# --------------------------------------------------------------------------- #
# Fig. 8 legend colouring and per-noun object masks
# --------------------------------------------------------------------------- #

# Palette cycled to assign a distinct colour to each content word highlighted
# in the Fig. 8-style attention comparison (dataset-agnostic: whichever nouns
# actually appear in a given generated caption get coloured, in this order).
LEGEND_PALETTE = ["green", "purple", "red", "orange", "blue", "brown", "magenta", "cyan"]

# Words never treated as a "highlightable noun" for the Fig. 8 legend, even
# though they aren't in the caption-mismatch stopword list (``_STOPWORDS``).
_LEGEND_STOPWORDS = {
    "many", "some", "several", "two", "green", "large", "small", "tall",
    "white", "yellow", "orderly", "dense", "parallel", "several", "runs", "running",
}

_STOPWORDS_FOR_LEGEND = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "in", "on",
    "at", "by", "to", "with", "and", "or", "near", "around", "over", "under",
    "some", "many", "several", "this", "that", "these", "those", "there", "it",
    "its", "surrounded", "for", "as", "into", "from", "one", "two", "three",
}


def build_legend_for_caption(words: Sequence[str], palette: Sequence[str]) -> Dict[str, str]:
    """Assigns a distinct colour to each content word in a caption, for the Fig. 8-style legend.

    Stopwords/connectors and purely descriptive adjectives (see
    ``_LEGEND_STOPWORDS``) are skipped, since the legend should highlight
    *objects*, not every word in the sentence -- mirroring the paper's
    Fig. 8, which colours nouns like "trees"/"building"/"road" but not
    "many"/"green"/"a".

    Args:
        words: The caption's word list, in order.
        palette: Colour names to cycle through, in first-appearance order.

    Returns:
        Dict mapping lower-cased content word -> colour name.
    """
    legend: Dict[str, str] = {}
    for w in words:
        wl = w.lower()
        if wl in _LEGEND_STOPWORDS or wl in _STOPWORDS_FOR_LEGEND or len(wl) <= 2:
            continue
        if wl not in legend:
            legend[wl] = palette[len(legend) % len(palette)]
    return legend


def plot_object_mask(
    image: np.ndarray, mask: np.ndarray, noun: str, save_path: Optional[Path] = None
) -> plt.Figure:
    """Overlays one noun's binary object mask (see :func:`extract_object_masks`) on the image.

    Args:
        image: RGB image array, shape ``[H, W, 3]``.
        mask: Binary object mask, shape ``[H, W]``.
        noun: The noun the mask belongs to (used as the title).
        save_path: If given, the figure is also saved to this path.

    Returns:
        The created matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image[..., :3])
    ax.imshow(mask, cmap="jet", alpha=0.5)
    ax.set_title(f"Object Mask: {noun}")
    ax.axis("off")
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
