"""Data loading and preprocessing for structured-attention image captioning.

This module covers everything upstream of the model in
``models/model.py``:

    1. :class:`Vocabulary` -- caption tokenization / word<->index mapping.
    2. :func:`generate_region_proposals` -- class-agnostic irregular region
       masks approximating the paper's Selective Search step (Sec. II-A).
    3. :func:`precompute_dataset_features` -- an *offline* pass that runs
       the frozen ResNet-50 encoder and :func:`~models.model.structured_pool`
       once per image and caches the resulting region features to disk.
    4. :class:`CaptioningDataset` -- a ``torch.utils.data.Dataset`` that
       serves the cached features + tokenized captions.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from skimage.segmentation import felzenszwalb
from torch.utils.data import Dataset

from models.model import ResNetEncoder, structured_pool, generate_grid_masks

logger = logging.getLogger(__name__)

PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN = "<pad>", "<start>", "<end>", "<unk>"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_TOKEN_RE = re.compile(r"[a-zA-Z']+")


def tokenize(sentence: str) -> List[str]:
    """Lowercases and splits a caption into word tokens.

    Args:
        sentence: A raw caption string.

    Returns:
        List of lowercase word tokens (punctuation stripped).
    """
    return _TOKEN_RE.findall(sentence.lower())


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
class Vocabulary:
    """Bidirectional word <-> index mapping built from the training captions."""

    def __init__(self, min_word_freq: int = 2) -> None:
        """Initializes an empty vocabulary.

        Args:
            min_word_freq: Words occurring fewer times than this in the
                training captions are mapped to ``<unk>``.
        """
        self.min_word_freq = min_word_freq
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        for token in (PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN):
            self._add_word(token)

    def _add_word(self, word: str) -> int:
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        return self.word2idx[word]

    def build(self, captions: List[str]) -> "Vocabulary":
        """Populates the vocabulary from a list of raw training captions.

        Args:
            captions: Raw (untokenized) training-split captions.

        Returns:
            self, for chaining.
        """
        counts: Counter = Counter()
        for caption in captions:
            counts.update(tokenize(caption))
        for word, freq in counts.items():
            if freq >= self.min_word_freq:
                self._add_word(word)
        logger.info("Vocabulary built: %d words (min_freq=%d)", len(self), self.min_word_freq)
        return self

    def encode(self, sentence: str, max_len: int) -> List[int]:
        """Encodes a caption into ``[<start>, w1, w2, ..., <end>, <pad>, ...]``.

        Args:
            sentence: Raw caption string.
            max_len: Fixed output length (including ``<start>``/``<end>``).
                Longer captions are truncated; shorter ones are padded.

        Returns:
            List of ``max_len`` vocabulary indices.
        """
        tokens = tokenize(sentence)[: max_len - 2]
        ids = [self.word2idx[START_TOKEN]]
        ids += [self.word2idx.get(tok, self.word2idx[UNK_TOKEN]) for tok in tokens]
        ids.append(self.word2idx[END_TOKEN])
        ids += [self.word2idx[PAD_TOKEN]] * (max_len - len(ids))
        return ids

    def decode(self, indices: List[int], stop_at_end: bool = True) -> str:
        """Turns a list of vocabulary indices back into a caption string.

        Args:
            indices: Vocabulary indices (e.g. model output).
            stop_at_end: If True, decoding stops at the first ``<end>``.

        Returns:
            The decoded, space-joined caption (special tokens removed).
        """
        words = []
        for idx in indices:
            word = self.idx2word.get(int(idx), UNK_TOKEN)
            if word == END_TOKEN and stop_at_end:
                break
            if word in (PAD_TOKEN, START_TOKEN):
                continue
            words.append(word)
        return " ".join(words)

    def __len__(self) -> int:
        return len(self.word2idx)

    def save(self, path: Path) -> None:
        """Serializes the vocabulary to a JSON file.

        Args:
            path: Destination path (parent directories are created).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "min_word_freq": self.min_word_freq}, f)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        """Loads a vocabulary previously saved with :meth:`save`.

        Args:
            path: Path to the JSON file produced by :meth:`save`.

        Returns:
            The reconstructed :class:`Vocabulary`.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls(min_word_freq=data["min_word_freq"])
        vocab.word2idx = {k: int(v) for k, v in data["word2idx"].items()}
        vocab.idx2word = {v: k for k, v in vocab.word2idx.items()}
        return vocab


# --------------------------------------------------------------------------- #
# Region proposals (approximating Selective Search)
# --------------------------------------------------------------------------- #
def apply_guided_filter(image: np.ndarray, radius: int = 8, eps: float = 100.0) -> np.ndarray:
    """Smooths an image while preserving edges."""
    return cv2.ximgproc.guidedFilter(guide=image, src=image, radius=radius, eps=eps)


def _oriented_derivative_responses(channel: np.ndarray, num_orientations: int = 8, sigma: float = 1.0) -> List[np.ndarray]:
    """Computes Gaussian-derivative response maps at several orientations for one channel."""
    from scipy.ndimage import gaussian_filter

    channel_f = channel.astype(np.float64)
    dy = gaussian_filter(channel_f, sigma=sigma, order=(1, 0))
    dx = gaussian_filter(channel_f, sigma=sigma, order=(0, 1))
    responses = []
    for k in range(num_orientations):
        theta = np.pi * k / num_orientations
        responses.append(np.abs(dx * np.cos(theta) + dy * np.sin(theta)))
    return responses


def _histogram_intersection(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Histogram-intersection similarity."""
    return float(np.minimum(hist_a, hist_b).sum())


class _Region:
    """Bookkeeping for one active region during Selective Search's hierarchical merge."""

    __slots__ = ("size", "bbox", "color_hist", "texture_hist")

    def __init__(self, size: int, bbox: Tuple[int, int, int, int], color_hist: np.ndarray, texture_hist: np.ndarray) -> None:
        self.size = size
        self.bbox = bbox
        self.color_hist = color_hist
        self.texture_hist = texture_hist


def _bbox_union(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def _bbox_size(bbox: Tuple[int, int, int, int]) -> int:
    y0, y1, x0, x1 = bbox
    return max(0, y1 - y0) * max(0, x1 - x0)


def _region_similarity(ri: _Region, rj: _Region, image_size: int) -> float:
    """Combined multi-cue similarity s(ri, rj) = s_color + s_texture + s_size + s_fill."""
    s_color = _histogram_intersection(ri.color_hist, rj.color_hist)
    s_texture = _histogram_intersection(ri.texture_hist, rj.texture_hist)
    s_size = 1.0 - (ri.size + rj.size) / image_size
    bbox_ij = _bbox_union(ri.bbox, rj.bbox)
    s_fill = 1.0 - (_bbox_size(bbox_ij) - ri.size - rj.size) / image_size
    return s_color + s_texture + s_size + s_fill


def _initial_adjacency(label_img: np.ndarray) -> Dict[int, set]:
    """Builds the region-adjacency graph from a label image."""
    adjacency: Dict[int, set] = {int(lbl): set() for lbl in np.unique(label_img)}

    def _register(a_arr: np.ndarray, b_arr: np.ndarray) -> None:
        diff = a_arr != b_arr
        for a, b in zip(a_arr[diff].tolist(), b_arr[diff].tolist()):
            adjacency[a].add(b)
            adjacency[b].add(a)

    _register(label_img[:, :-1], label_img[:, 1:])
    _register(label_img[:-1, :], label_img[1:, :])
    return adjacency


def selective_search(
    image: np.ndarray,
    num_proposals: int,
    scale: float = 100,
    sigma: float = 0.8,
    min_size: int = 100,
    apply_smoothing: bool = True,
    num_orientations: int = 8,
    color_bins: int = 25,
    texture_bins: int = 10,
) -> List[np.ndarray]:
    """Selective Search region proposals via multi-cue hierarchical merging."""
    segmentation_input = apply_guided_filter(image) if apply_smoothing else image
    label_img = felzenszwalb(segmentation_input, scale=scale, sigma=sigma, min_size=min_size).astype(np.int32)

    channels = [image[..., c] for c in range(image.shape[2])]
    orientation_maps = [_oriented_derivative_responses(ch, num_orientations) for ch in channels]

    initial_labels = np.unique(label_img)
    if len(initial_labels) < num_proposals:
        logger.debug(
            "Only %d initial superpixels found (< requested %d); will pad with empty masks",
            len(initial_labels),
            num_proposals,
        )

    # Build initial per-region histograms
    regions: Dict[int, _Region] = {}
    for lbl in initial_labels.tolist():
        mask = label_img == lbl
        ys, xs = np.nonzero(mask)
        bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)

        color_parts = []
        for ch in channels:
            hist, _ = np.histogram(ch[mask], bins=color_bins, range=(0, 256))
            hist = hist.astype(np.float64)
            total = hist.sum()
            color_parts.append(hist / total if total > 0 else hist)
        color_hist = np.concatenate(color_parts)    

        texture_parts = []
        for channel_maps in orientation_maps:    # For each color
            for resp_map in channel_maps:        # For each direction
                vmax = float(resp_map.max()) + 1e-6
                hist, _ = np.histogram(resp_map[mask], bins=texture_bins, range=(0.0, vmax))
                hist = hist.astype(np.float64)
                total = hist.sum()
                texture_parts.append(hist / total if total > 0 else hist)
        texture_hist = np.concatenate(texture_parts)

        regions[int(lbl)] = _Region(size=int(mask.sum()), bbox=bbox, color_hist=color_hist, texture_hist=texture_hist)

    # Hierarchical greedy merge
    adjacency = _initial_adjacency(label_img)
    image_size = label_img.shape[0] * label_img.shape[1]

    similarities: Dict[Tuple[int, int], float] = {}
    for lbl, neighbors in adjacency.items():
        for other in neighbors:
            key = (min(lbl, other), max(lbl, other))
            if key not in similarities:
                similarities[key] = _region_similarity(regions[key[0]], regions[key[1]], image_size)

    parent: Dict[int, int] = {int(lbl): int(lbl) for lbl in initial_labels}

    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    active_count = len(regions)
    while active_count > num_proposals and similarities:
        (i, j) = max(similarities, key=similarities.get)

        ri, rj = regions[i], regions[j]
        merged_size = ri.size + rj.size
        merged_bbox = _bbox_union(ri.bbox, rj.bbox)
        merged_color = (ri.size * ri.color_hist + rj.size * rj.color_hist) / merged_size
        merged_texture = (ri.size * ri.texture_hist + rj.size * rj.texture_hist) / merged_size
        regions[i] = _Region(merged_size, merged_bbox, merged_color, merged_texture)
        del regions[j]
        parent[j] = i

        adjacency[i] = (adjacency[i] | adjacency[j]) - {i, j}
        for k in adjacency[i]:
            adjacency[k].discard(j)
            adjacency[k].discard(i)
            adjacency[k].add(i)
        del adjacency[j]

        similarities = {
            key: val
            for key, val in similarities.items()
            if i not in key and j not in key
        }
        for k in adjacency[i]:
            key = (min(i, k), max(i, k))
            similarities[key] = _region_similarity(regions[i], regions[k], image_size)

        active_count -= 1

    # Resolve final region masks
    max_label = int(initial_labels.max())
    final_map = np.arange(max_label + 1, dtype=np.int32)
    for lbl in initial_labels.tolist():
        final_map[lbl] = find(lbl)
    resolved = final_map[label_img]

    final_labels = sorted(regions.keys())
    masks = [resolved == lbl for lbl in final_labels]

    if len(masks) < num_proposals:
        pad_needed = num_proposals - len(masks)
        masks += [np.zeros(label_img.shape, dtype=bool) for _ in range(pad_needed)]

    return masks[:num_proposals]


generate_region_proposals = selective_search


def resize_masks_to_feature_map(masks: List[np.ndarray], feature_h: int, feature_w: int) -> torch.Tensor:
    """Resizes a list of full-resolution boolean masks down to the feature-map grid."""
    stacked = torch.from_numpy(np.stack(masks).astype(np.float32))
    resized = F.interpolate(
        stacked.unsqueeze(0), size=(feature_h, feature_w), mode="bilinear", align_corners=False
    )
    return resized.squeeze(0)


# --------------------------------------------------------------------------- #
# Offline feature precomputation
# --------------------------------------------------------------------------- #
def build_image_transform(image_size: int) -> T.Compose:
    """Builds the standard ImageNet preprocessing transform for the encoder."""
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def precompute_dataset_features(
    image_records: List[dict],
    raw_images_dir: Path,
    cache_dir: Path,
    image_size: int,
    num_proposals: int,
    proposal_scale: float,
    proposal_sigma: float,
    proposal_min_size: int,
    encoder_pretrained: bool = True,
    encoder_freeze: bool = True,
    device: Optional[torch.device] = None,
) -> None:
    """Runs the encoder + region-proposal + structured-pooling pipeline once and caches results."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir.mkdir(parents=True, exist_ok=True)
    transform = build_image_transform(image_size)

    encoder = ResNetEncoder(pretrained=encoder_pretrained, freeze=encoder_freeze).to(device).eval()

    for record in image_records:
        filename = record["filename"]
        cache_path = cache_dir / f"{Path(filename).stem}.pt"
        if cache_path.exists():
            continue

        image_path = raw_images_dir / filename
        pil_image = Image.open(image_path).convert("RGB")
        image_tensor = transform(pil_image).unsqueeze(0).to(device)

        with torch.no_grad():
            feature_map = encoder(image_tensor).squeeze(0)
        _, feat_h, feat_w = feature_map.shape

        raw_np = np.array(pil_image.resize((image_size, image_size)))
        proposal_masks = generate_region_proposals(
            raw_np,
            num_proposals=num_proposals,
            scale=proposal_scale,
            sigma=proposal_sigma,
            min_size=proposal_min_size,
        )
        proposal_masks_resized = resize_masks_to_feature_map(proposal_masks, feat_h, feat_w).to(device)
        structured_features = structured_pool(feature_map, proposal_masks_resized).cpu()

        grid_masks = generate_grid_masks(feat_h, feat_w, device=device)
        grid_features = structured_pool(feature_map, grid_masks).cpu()

        torch.save(
            {
                "structured_features": structured_features,
                "grid_features": grid_features,
                "grid_shape": (feat_h, feat_w),
            },
            cache_path,
        )

    logger.info("Feature precomputation complete: %d images cached to %s", len(image_records), cache_dir)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CaptioningDataset(Dataset):
    """Serves cached region features + a tokenized caption for each sample."""

    def __init__(
        self,
        image_records: List[dict],
        cache_dir: Path,
        vocab: Vocabulary,
        max_caption_length: int,
        attention_mode: str = "structured",
    ) -> None:
        if attention_mode not in ("structured", "grid"):
            raise ValueError(f"attention_mode must be 'structured' or 'grid', got {attention_mode!r}")
        self.cache_dir = cache_dir
        self.vocab = vocab
        self.max_caption_length = max_caption_length
        self.attention_mode = attention_mode

        self.samples: List[Tuple[str, str]] = []
        for record in image_records:
            for sentence in record["sentences"]:
                self.samples.append((record["filename"], sentence))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        filename, raw_caption = self.samples[index]
        cached = torch.load(self.cache_dir / f"{Path(filename).stem}.pt", weights_only=True)
        key = "structured_features" if self.attention_mode == "structured" else "grid_features"
        region_features = cached[key]

        caption_ids = torch.tensor(
            self.vocab.encode(raw_caption, self.max_caption_length), dtype=torch.long
        )
        return region_features, caption_ids


def load_annotations(annotations_file: Path) -> Dict[str, List[dict]]:
    """Loads and splits the custom JSON annotations into train/val/test record lists."""
    with open(annotations_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    
    for record in data["images"]:
        # Extract filename based on imgid (1 -> 1.tif) or existing filename
        img_id = record.get("imgid", 0)
        filename = record.get("filename", f"{img_id + 1}.tif")

        # Extract caption strings from the sentences list of dicts
        sentences = []
        for s in record.get("sentences", []):
            if isinstance(s, dict) and "raw" in s:
                sentences.append(s["raw"])
            elif isinstance(s, str):
                sentences.append(s)

        parsed_record = {
            "filename": filename,
            "sentences": sentences,
            "imgid": img_id
        }

        # Auto-split if 'split' field is missing (80% train, 10% val, 10% test)
        if "split" in record:
            split_name = record["split"]
        else:
            if img_id % 10 < 8:
                split_name = "train"
            elif img_id % 10 == 8:
                split_name = "val"
            else:
                split_name = "test"

        splits.setdefault(split_name, []).append(parsed_record)

    return splits


def get_dataloader(
    config: dict,
    split: str = "train",
    batch_size: Optional[int] = None,
    shuffle: Optional[bool] = None,
    num_workers: Optional[int] = None,
) -> torch.utils.data.DataLoader:
    """Creates a DataLoader for the specified split."""
    annotations_file = Path(config["paths"]["annotations_file"])
    split_records = load_annotations(annotations_file)
    records = split_records.get(split, [])
    
    vocab_path = Path(config["paths"]["vocab_file"])
    if vocab_path.exists():
        vocab = Vocabulary.load(vocab_path)
    else:
        train_records = split_records.get("train", [])
        train_captions = []
        for record in train_records:
            train_captions.extend(record.get("sentences", []))
        vocab = Vocabulary(min_word_freq=config["dataset"]["min_word_freq"])
        vocab.build(train_captions)
        vocab.save(vocab_path)
    
    dataset = CaptioningDataset(
        image_records=records,
        cache_dir=Path(config["paths"]["cache_dir"]),
        vocab=vocab,
        max_caption_length=config["dataset"]["max_caption_length"],
        attention_mode=config["model"]["attention_mode"]
    )
    
    if batch_size is None:
        batch_size = config["training"]["batch_size"]
    if shuffle is None:
        shuffle = (split == "train")
    if num_workers is None:
        num_workers = config["training"]["num_workers"]
    
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train")
    )


# --------------------------------------------------------------------------- #
# Sample access helpers (raw images, cached features, region masks) used by the
# qualitative-figure stage in ``scripts/visualize.py``
# --------------------------------------------------------------------------- #
def extract_raw_sentence(sent_obj: Any) -> str:
    """Helper function to extract clean raw caption string from sentence object."""
    if isinstance(sent_obj, dict):
        return sent_obj.get("raw", str(sent_obj))
    return str(sent_obj)


def load_raw_annotations(annotations_file: Path) -> Dict[str, Any]:
    """Load image caption annotations (the unsplit JSON) from the configured JSON file."""
    if not annotations_file.exists():
        logger.error(f"Annotations file not found: {annotations_file}")
        return {}

    try:
        with open(annotations_file, "r", encoding="utf-8") as f:
            annotations = json.load(f)
        logger.info(f"Loaded annotations from: {annotations_file}")
        return annotations
    except Exception as e:
        logger.error(f"Failed to load annotations: {e}")
        return {}


def get_sample_info_from_annotations(
    annotations: Dict[str, Any],
    sample_name: str
) -> Dict[str, Any]:
    """Extract sample details (filename, split, and reference sentences) from annotations by filename stem."""
    images = annotations.get("images", [])

    for img in images:
        filename = img.get("filename", "")
        base_name = Path(filename).stem
        if base_name == sample_name:
            raw_sents = [extract_raw_sentence(s) for s in img.get("sentences", [])]
            return {
                "filename": filename,
                "split": img.get("split", "unknown"),
                "sentences": raw_sents
            }

    return {}


def load_sample_image(raw_images_dir: Path, filename: str) -> Optional[np.ndarray]:
    """Load a sample raw image from disk and convert it to a NumPy array."""
    image_path = raw_images_dir / filename
    if not image_path.exists():
        logger.warning(f"Sample image not found: {image_path}")
        return None

    try:
        image = np.array(Image.open(image_path))
        return image
    except Exception as e:
        logger.error(f"Failed to load image {filename}: {e}")
        return None


def find_sample_image(annotations: Dict[str, Any], raw_images_dir: Path) -> Tuple[Optional[np.ndarray], str]:
    """Picks one real image to use for the per-run diagnostic plots.

    Prefers the first loadable image among the first 10 test-split entries of
    ``annotations``; otherwise falls back to the first image file found in
    ``raw_images_dir``.

    Args:
        annotations: Parsed annotations JSON (``load_raw_annotations`` output).
        raw_images_dir: Directory containing the raw images.

    Returns:
        ``(image, filename)``. ``image`` is ``None`` if no image could be
        loaded, in which case ``filename`` is the default ``"sample_00.jpg"``.
    """
    sample_image = None
    sample_filename = "sample_00.jpg"

    if annotations:
        test_images = [img for img in annotations.get("images", []) if img.get("split") == "test"]
        if not test_images:
            test_images = annotations.get("images", [])

        for img in test_images[:10]:
            filename = img.get("filename")
            if filename:
                loaded_img = load_sample_image(raw_images_dir, filename)
                if loaded_img is not None:
                    sample_image = loaded_img
                    sample_filename = filename
                    logger.info(f"Loaded test sample image for comparison: {filename}")
                    break

    if sample_image is None:
        try:
            image_files = list(raw_images_dir.glob("*.jpg")) + list(raw_images_dir.glob("*.png")) + list(raw_images_dir.glob("*.tif"))
            if image_files:
                sample_image = np.array(Image.open(image_files[0]))
                sample_filename = image_files[0].name
                logger.info(f"Loaded alternative sample image: {sample_filename}")
        except Exception as e:
            logger.warning(f"Could not load any sample image: {e}")

    return sample_image, sample_filename


def select_qualitative_samples(
    annotations: Dict[str, Any], raw_images_dir: Path, n: int
) -> List[Dict[str, Any]]:
    """Picks up to ``n`` test-split images that actually exist on disk, with their reference captions.

    Args:
        annotations: Parsed annotations JSON (``load_raw_annotations`` output).
        raw_images_dir: Directory containing the raw images.
        n: Maximum number of samples to return.

    Returns:
        A list of dicts with keys ``"filename"``, ``"image"`` (np.ndarray),
        and ``"gt_captions"`` (list of str).
    """
    images_meta = annotations.get("images", [])
    test_images = [img for img in images_meta if img.get("split") == "test"] or images_meta

    samples = []
    for img in test_images:
        filename = img.get("filename")
        if not filename:
            continue
        loaded = load_sample_image(raw_images_dir, filename)
        if loaded is None:
            continue
        gt_captions = [extract_raw_sentence(s) for s in img.get("sentences", [])] or ["N/A"]
        samples.append({"filename": filename, "image": loaded, "gt_captions": gt_captions})
        if len(samples) >= n:
            break

    if not samples:
        logger.warning(
            "No raw images found on disk under %s -- qualitative figures need at least one "
            "real image (dummy/placeholder images are not used, to avoid misleading figures).",
            raw_images_dir,
        )
    return samples


def load_sample_data_from_cache(cache_dir: Path) -> Dict[str, Any]:
    """Retrieve precomputed feature tensor files from the local cache directory."""
    sample_data = {}

    pt_files = list(cache_dir.glob("sample_*.pt"))
    if not pt_files:
        pt_files = list(cache_dir.glob("*.pt"))

    if not pt_files:
        logger.warning("No cached sample data found in: %s", cache_dir)
        return {}

    for pt_file in pt_files[:5]:
        try:
            data = torch.load(pt_file, map_location="cpu", weights_only=True)
            sample_data[pt_file.stem] = data
            logger.info(f"Loaded sample data from: {pt_file.name}")
        except Exception as e:
            logger.warning(f"Failed to load {pt_file.name}: {e}")

    return sample_data


def load_sample_data_from_cache_with_annotations(
    cache_dir: Path,
    annotations: Dict[str, Any]
) -> Dict[str, Any]:
    """Retrieve feature cache samples and attach ground truth annotation metadata."""
    sample_data = load_sample_data_from_cache(cache_dir)
    if not sample_data:
        return {}

    for sample_id in sample_data.keys():
        sample_info = get_sample_info_from_annotations(annotations, sample_id)
        if sample_info:
            sample_data[sample_id]["annotations"] = sample_info
            sample_data[sample_id]["sentences"] = sample_info.get("sentences", [])
            sample_data[sample_id]["filename"] = sample_info.get("filename", "")
            sample_data[sample_id]["split"] = sample_info.get("split", "")

    return sample_data


def create_sample_image_from_data(sample_data: Dict[str, Any]) -> Optional[np.ndarray]:
    """Synthesize a displayable visual image from cached tensor features if raw images are missing."""
    try:
        for key, data in sample_data.items():
            if "grid_features" in data:
                features = data["grid_features"]
                if isinstance(features, torch.Tensor):
                    features = features.numpy()

                grid_shape = data.get("grid_shape", [7, 7])
                if isinstance(grid_shape, list) and len(grid_shape) == 2:
                    h, w = grid_shape
                    img = features.reshape(h, w, -1)
                    if img.shape[-1] >= 3:
                        img = img[:, :, :3]
                        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                        img = (img * 255).astype(np.uint8)
                        return img

        for key, data in sample_data.items():
            if "structured_features" in data:
                features = data["structured_features"]
                if isinstance(features, torch.Tensor):
                    features = features.numpy()

                if features.ndim == 2:
                    n_regions = features.shape[0]
                    patch_size = 32
                    cols = int(np.ceil(np.sqrt(n_regions)))
                    rows = int(np.ceil(n_regions / cols))

                    img = np.zeros((rows * patch_size, cols * patch_size, 3), dtype=np.uint8)

                    for i in range(min(n_regions, rows * cols)):
                        row = i // cols
                        col = i % cols
                        feat = features[i][:3]
                        feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
                        feat = (feat * 255).astype(np.uint8)
                        img[row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = feat

                    return img

    except Exception as e:
        logger.warning(f"Could not create image from sample data: {e}")

    return None


def fallback_grid_masks(image: np.ndarray, num_regions: int = 8) -> List[np.ndarray]:
    """Rectangular grid masks, used only if real region-proposal generation fails."""
    h, w = image.shape[:2]
    masks = []

    cols = 4
    rows = (num_regions + cols - 1) // cols

    for i in range(num_regions):
        mask = np.zeros((h, w), dtype=bool)
        col = i % cols
        row = i // cols

        x_start = col * (w // cols)
        x_end = (col + 1) * (w // cols) if col < cols - 1 else w
        y_start = row * (h // rows)
        y_end = (row + 1) * (h // rows) if row < rows - 1 else h

        mask[y_start:y_end, x_start:x_end] = True
        masks.append(mask)

    return masks


def compute_region_masks(image: np.ndarray, proposals_cfg: dict) -> List[np.ndarray]:
    """Runs the real Selective-Search-style region-proposal algorithm on ``image``.

    This is the same function (:func:`generate_region_proposals`) used to
    build the model's structured-attention regions, so the masks shown in
    diagnostic plots are the actual irregular proposals the model attends
    over -- not a placeholder grid.

    Args:
        image: RGB image array, shape ``[H, W, 3]``.
        proposals_cfg: The ``proposals`` section of the parsed configuration
            dict (reads ``num_regions``, ``scale``, ``sigma``, ``min_size``).

    Returns:
        A list of ``proposals_cfg["num_regions"]`` boolean ``[H, W]`` masks.
        Falls back to a rectangular grid if region-proposal generation
        raises (e.g. on a degenerate/synthetic image).
    """
    try:
        return generate_region_proposals(
            np.ascontiguousarray(image[..., :3]),
            num_proposals=proposals_cfg["num_regions"],
            scale=proposals_cfg["scale"],
            sigma=proposals_cfg["sigma"],
            min_size=proposals_cfg["min_size"],
        )
    except Exception as e:
        logger.warning("Real region-proposal generation failed (%s); using fallback grid.", e)
        return fallback_grid_masks(image, proposals_cfg["num_regions"])
