"""Neural network architecture for structured-attention remote sensing captioning.

This module implements the model described in:
    Zhao, R., Shi, Z., & Zou, Z. (2022). "High-Resolution Remote Sensing
    Image Captioning Based on Structured Attention." IEEE Transactions on
    Geoscience and Remote Sensing, 60, 1-14.

The paper's model has three parts (Fig. 2 of the paper):
    1. An encoder (ResNet-50) that maps an image to a Conv5 feature map.
    2. A structured attention module that pools the feature map over a set
       of class-agnostic region proposals ("structured pooling", Eq. 4) and
       attends over the resulting region features at every decoding step
       (Eq. 5-8).
    3. An LSTM decoder that turns the attended context vector into a
       caption, word by word (Eq. 1-3).

Two attention "modes" share the exact same code path in this
implementation (see :func:`structured_pool` and
:class:`StructuredAttentionCaptioningModel`):
    * ``"structured"``  -- the paper's proposed method: N irregular
      Selective-Search-style region masks (see ``data/data_loader.py``).
    * ``"grid"``        -- the paper's baseline: a uniform H x W grid over
      the Conv5 feature map (i.e. "Show, Attend and Tell"-style soft
      attention), reusing the same pooling/attention/decoder code with a
      different set of region masks.

Notation below follows the paper's section numbering (Sec. II).
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #
class ResNetEncoder(nn.Module):
    """ResNet-50 encoder that produces the Conv5 feature map (Sec. II-B).

    The final fully-connected (classification) layer of ResNet-50 is
    removed; the feature maps produced by the last convolutional block
    ("Conv_5") are used as the internal feature representation, exactly as
    described in the paper.

    Attributes:
        freeze: Whether the backbone weights are frozen (no gradient).
    """

    def __init__(self, pretrained: bool = True, freeze: bool = True) -> None:
            """Initializes the encoder.

            Args:
                pretrained: If True, loads ImageNet-pretrained weights.
                freeze: If True, all backbone parameters have
                    ``requires_grad = False`` and the backbone is kept in
                    ``eval()`` mode (so BatchNorm statistics do not drift). If
                    False, blocks 3-5 remain trainable, mirroring the paper's
                    "we only fine-tune the convolutional blocks 3-5" choice (Conv_3 to Conv_5).
            """
            super().__init__()
            weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = tv_models.resnet50(weights=weights)
            # Keep every layer up to (and including) layer4 == "Conv_5"; drop
            # avgpool and fc (the classification head).
            self.stem = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
            )
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4  # "Conv_5"

            self.freeze = freeze
            if freeze:
                for param in self.parameters():
                    param.requires_grad = False
            else:
                # Fine-tune blocks 3-5 (layer2-layer4) only, following the paper;
                # the stem and layer1 (Conv_1 and Conv_2) stay frozen.
                for param in self.stem.parameters():
                    param.requires_grad = False
                for param in self.layer1.parameters():
                    param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extracts the Conv5 feature map for a batch of images.

        Args:
            images: Float tensor of shape ``[B, 3, H, W]``, normalized with
                ImageNet mean/std.

        Returns:
            Feature map tensor of shape ``[B, 2048, H/32, W/32]``.
        """
        if self.freeze:
            self.eval()
        x = self.stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


# --------------------------------------------------------------------------- #
# Structured pooling (Eq. 4) -- shared by "structured" and "grid" modes
# --------------------------------------------------------------------------- #
def structured_pool(feature_map: torch.Tensor, region_masks: torch.Tensor) -> torch.Tensor:
    """Pools a CNN feature map over a set of (possibly irregular) region masks.

    Implements Eq. (4) of the paper::

        s_i = (1 / (h * w)) * sum_{(x, y) in R'_i} F(x, y) (*) R'_i

    where ``R'_i`` is the i-th region mask projected/resized to the feature
    map's spatial resolution, and the elementwise product/sum is taken over
    *all* spatial locations (not just those inside the region), which is
    why the paper divides by the *total* number of feature map pixels
    ``h * w`` rather than the number of valid (in-region) pixels: small
    regions are thereby naturally down-weighted, reducing noise.

    Args:
        feature_map: Tensor of shape ``[C, H, W]`` -- a single image's
            Conv5 feature map.
        region_masks: Tensor of shape ``[N, H, W]`` with values in
            ``[0, 1]`` (binary, or soft due to bilinear-resizing as
            suggested in the paper) giving the N region proposals resized
            to the feature map's resolution.

    Returns:
        Tensor of shape ``[N, C]``, the structured/pooled region features
        ``{s_1, ..., s_N}``.

    Raises:
        ValueError: If the spatial dimensions of ``feature_map`` and
            ``region_masks`` do not match.
    """
    c, h, w = feature_map.shape
    n, mh, mw = region_masks.shape
    if (h, w) != (mh, mw):
        raise ValueError(
            f"feature_map spatial size {(h, w)} must match region_masks "
            f"spatial size {(mh, mw)}"
        )
    pooled = torch.einsum("chw,nhw->nc", feature_map, region_masks)
    return pooled / (h * w)


def generate_grid_masks(height: int, width: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Builds the uniform-grid region masks used by the "standard attention" baseline.

    Each of the ``height * width`` feature-map cells becomes its own
    singleton region, reproducing the "uniformly divide the image feature
    map into spatial units" baseline described in Sec. I of the paper
    (there implemented as a 14x14 grid over a differently-sized feature
    map; here the grid simply matches whatever Conv5 resolution the model
    is run at).

    Args:
        height: Feature map height (h).
        width: Feature map width (w).
        device: Optional device to place the output tensor on.

    Returns:
        Tensor of shape ``[height * width, height, width]``, one one-hot
        mask per feature-map cell.
    """
    n = height * width
    masks = torch.zeros(n, height, width, device=device)
    idx = torch.arange(n, device=device)
    masks[idx, idx // width, idx % width] = 1.0
    return masks


# --------------------------------------------------------------------------- #
# Structured attention module (Eq. 5-8)
# --------------------------------------------------------------------------- #
class StructuredAttention(nn.Module):
    """Attention MLP that scores each structured region against the decoder state.

    Implements Eq. (5)-(8): a 3-layer MLP (``f1``, ``f2``, ``f3`` in the
    paper's notation) produces one unnormalized score per region, softmax
    normalizes these scores into attention weights ``alpha_t``, and the
    context vector ``z_t`` is the attention-weighted sum of the region
    features.
    """

    def __init__(self, feature_dim: int, hidden_dim: int, attention_dim: int) -> None:
        """Initializes the attention module.

        Args:
            feature_dim: Dimensionality of each region feature ``s_i``
                (2048 for a ResNet-50 Conv5 feature map).
            hidden_dim: Dimensionality of the decoder's LSTM hidden state.
            attention_dim: Hidden width of the attention MLP.
        """
        super().__init__()
        self.region_proj = nn.Linear(feature_dim, attention_dim)   # f1
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)    # f2
        self.score_proj = nn.Linear(attention_dim, 1)              # f3

    def forward(
        self, region_features: torch.Tensor, hidden_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes attention weights and the context vector for one decoding step.

        Args:
            region_features: Tensor of shape ``[B, N, feature_dim]``, the
                structured/pooled region features ``{s_i}``.
            hidden_state: Tensor of shape ``[B, hidden_dim]``, the
                decoder's previous hidden state ``h_{t-1}``.

        Returns:
            A tuple ``(alpha, context)`` where ``alpha`` has shape
            ``[B, N]`` (attention weights, sums to 1 over N) and
            ``context`` has shape ``[B, feature_dim]``.
        """
        # f_att(s_i, h_{t-1}) = f3(ReLU(f1(s_i) + f2(h_{t-1})))   -- Eq. 6
        region_term = self.region_proj(region_features)                 # [B, N, A]
        hidden_term = self.hidden_proj(hidden_state).unsqueeze(1)       # [B, 1, A]
        scores = self.score_proj(F.relu(region_term + hidden_term))     # [B, N, 1]
        scores = scores.squeeze(-1)                                     # [B, N]

        alpha = F.softmax(scores, dim=1)                                # Eq. 7
        context = torch.bmm(alpha.unsqueeze(1), region_features)        # Eq. 8
        context = context.squeeze(1)                                    # [B, feature_dim]
        return alpha, context


# --------------------------------------------------------------------------- #
# LSTM decoder (Eq. 1-3)
# --------------------------------------------------------------------------- #
class DecoderOutput(NamedTuple):
    """Container for a single forward pass of :class:`CaptionDecoder`.

    Attributes:
        logits: Word score vectors ``y_t`` for every timestep, shape
            ``[B, T, vocab_size]``.
        alphas: Attention weights for every timestep, shape
            ``[B, T, N]``. Used both for the DSR/AVR regularizers and for
            attention-map / object-mask visualization.
    """

    logits: torch.Tensor
    alphas: torch.Tensor


class CaptionDecoder(nn.Module):
    """LSTM decoder with structured attention (Eq. 1-3, Sec. II-B/C).

    At every timestep t:
        1. ``alpha_t, z_t = attention(region_features, h_{t-1})``  (Eq. 5-8)
        2. ``x_t = [h_{t-1} ; P y_{t-1} ; z_t]`` is fed to a single
           ``LSTMCell``, producing ``h_t, c_t``                    (Eq. 2)
        3. ``y_t = L_o(L_h h_t + L_y y_{t-1} + L_z z_t)``           (Eq. 1)

    Note on Eq. (1)'s indexing: the paper writes ``L_z z_{t-1}`` in the
    output equation while Sec. II-C-2 calls the *same* vector used as the
    step-t LSTM input ``\\hat{z}_t``. We use the single context vector
    computed in step 1 above (i.e. the one that produced ``h_t``) for both
    purposes, which is the standard "deep output layer" pattern this
    equation is based on (cf. Xu et al., "Show, Attend and Tell") and
    avoids introducing an otherwise-unmotivated one-step lag.
    """

    def __init__(
        self,
        vocab_size: int,
        feature_dim: int,
        embedding_dim: int,
        attention_dim: int,
        hidden_dim: int,
    ) -> None:
        """Initializes the decoder.

        Args:
            vocab_size: Number of words in the vocabulary (K).
            feature_dim: Dimensionality of each region feature (2048).
            embedding_dim: Word-embedding / deep-output-layer dimension (m).
            attention_dim: Hidden width of the attention MLP.
            hidden_dim: LSTM hidden size (512 in the paper).
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        self.attention = StructuredAttention(feature_dim, hidden_dim, attention_dim)

        # P: word-embedding matrix used to build the LSTM input x_t.
        self.word_embedding = nn.Embedding(vocab_size, embedding_dim)

        # LSTM cell consuming x_t = [h_{t-1}; P y_{t-1}; z_t].
        lstm_input_dim = hidden_dim + embedding_dim + feature_dim
        self.lstm_cell = nn.LSTMCell(lstm_input_dim, hidden_dim)

        # Deep output layer (Eq. 1). L_y acts on the one-hot y_{t-1}; since
        # a linear layer applied to a one-hot vector is equivalent to an
        # embedding lookup, L_y is implemented as a second (independent)
        # embedding table rather than materializing one-hot vectors.
        self.L_h = nn.Linear(hidden_dim, embedding_dim)
        self.L_y = nn.Embedding(vocab_size, embedding_dim)
        self.L_z = nn.Linear(feature_dim, embedding_dim)
        self.L_o = nn.Linear(embedding_dim, vocab_size)

        # h_0, c_0 are initialized from the averaged region features
        # ("Implementation Details", Sec. II-E-1).
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)

    def init_hidden_state(self, region_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initializes (h_0, c_0) from t.Embedding(vocab_size, embedding_dim)he mean of the region features.

        Args:
            region_features: Tensor of shape ``[B, N, feature_dim]``.

        Returns:
            Tuple of ``(h_0, c_0)``, each of shape ``[B, hidden_dim]``.
        """
        mean_features = region_features.mean(dim=1)
        h0 = torch.tanh(self.init_h(mean_features))
        c0 = torch.tanh(self.init_c(mean_features))
        return h0, c0

    def step(
        self,
        region_features: torch.Tensor,
        prev_word: torch.Tensor,
        h_prev: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs a single decoding timestep.

        Args:
            region_features: Tensor of shape ``[B, N, feature_dim]``.
            prev_word: LongTensor of shape ``[B]`` with the previous word's
                vocabulary index (``y_{t-1}``, represented as an index
                rather than a one-hot vector).
            h_prev: Previous hidden state, shape ``[B, hidden_dim]``.
            c_prev: Previous cell state, shape ``[B, hidden_dim]``.

        Returns:
            Tuple ``(logits_t, alpha_t, h_t, c_t)`` where ``logits_t`` has
            shape ``[B, vocab_size]`` and ``alpha_t`` has shape ``[B, N]``.
        """
        alpha_t, z_t = self.attention(region_features, h_prev)

        embedded_prev_word = self.word_embedding(prev_word)  # P y_{t-1}
        lstm_input = torch.cat([h_prev, embedded_prev_word, z_t], dim=1)
        h_t, c_t = self.lstm_cell(lstm_input, (h_prev, c_prev))

        logits_t = self.L_o(self.L_h(h_t) + self.L_y(prev_word) + self.L_z(z_t))
        return logits_t, alpha_t, h_t, c_t

    def forward(
        self,
        region_features: torch.Tensor,
        captions: torch.Tensor,
    ) -> DecoderOutput:
        """Teacher-forced forward pass over a full batch of ground-truth captions.

        Args:
            region_features: Tensor of shape ``[B, N, feature_dim]``.
            captions: LongTensor of shape ``[B, T]`` of vocabulary indices,
                including the leading ``<start>`` token. The model predicts
                tokens ``captions[:, 1:]`` from ``captions[:, :-1]``.

        Returns:
            A :class:`DecoderOutput` with ``logits`` of shape
            ``[B, T-1, vocab_size]`` and ``alphas`` of shape
            ``[B, T-1, N]``.
        """
        batch_size, seq_len = captions.shape
        h_t, c_t = self.init_hidden_state(region_features)

        all_logits: List[torch.Tensor] = []
        all_alphas: List[torch.Tensor] = []
        for t in range(seq_len - 1):
            prev_word = captions[:, t]
            logits_t, alpha_t, h_t, c_t = self.step(region_features, prev_word, h_t, c_t)
            all_logits.append(logits_t)
            all_alphas.append(alpha_t)

        return DecoderOutput(
            logits=torch.stack(all_logits, dim=1),
            alphas=torch.stack(all_alphas, dim=1),
        )

    @torch.no_grad()
    def generate_greedy(
        self, region_features: torch.Tensor, start_idx: int, end_idx: int, max_len: int = 30
    ) -> Tuple[List[int], torch.Tensor]:
        """Greedy-decodes a single caption (batch size 1). Useful for quick debugging.

        Args:
            region_features: Tensor of shape ``[1, N, feature_dim]``.
            start_idx: Vocabulary index of the ``<start>`` token.
            end_idx: Vocabulary index of the ``<end>`` token.
            max_len: Maximum number of words to generate.

        Returns:
            Tuple of ``(word_indices, alphas)`` where ``word_indices`` is a
            list of predicted vocabulary indices (excluding ``<start>``)
            and ``alphas`` has shape ``[len(word_indices), N]``.
        """
        device = region_features.device
        h_t, c_t = self.init_hidden_state(region_features)
        prev_word = torch.tensor([start_idx], device=device)

        words: List[int] = []
        alphas: List[torch.Tensor] = []
        for _ in range(max_len):
            logits_t, alpha_t, h_t, c_t = self.step(region_features, prev_word, h_t, c_t)
            next_word = logits_t.argmax(dim=1)
            words.append(int(next_word.item()))
            alphas.append(alpha_t.squeeze(0))
            if next_word.item() == end_idx:
                break
            prev_word = next_word
        return words, torch.stack(alphas, dim=0)

    @torch.no_grad()
    def generate_beam_search(
        self,
        region_features: torch.Tensor,
        start_idx: int,
        end_idx: int,
        beam_size: int = 5,
        max_len: int = 30,
    ) -> List[int]:
        """Beam-search decodes a single caption (Sec. II-E-3, beam size k=5 by default).

        Args:
            region_features: Tensor of shape ``[1, N, feature_dim]``.
            start_idx: Vocabulary index of the ``<start>`` token.
            end_idx: Vocabulary index of the ``<end>`` token.
            beam_size: Number of candidate sequences kept at every step (k).
            max_len: Maximum number of words to generate.

        Returns:
            The vocabulary-index sequence (excluding ``<start>``) of the
            highest-scoring completed beam.
        """
        device = region_features.device
        n = region_features.shape[1]
        feature_dim = region_features.shape[2]

        # Expand region features to `beam_size` copies, one per live beam.
        k = beam_size
        region_features_k = region_features.expand(k, n, feature_dim)
        h_t, c_t = self.init_hidden_state(region_features_k)

        sequences = torch.full((k, 1), start_idx, dtype=torch.long, device=device)
        beam_scores = torch.zeros(k, device=device)
        beam_scores[1:] = float("-inf")  # only the first beam is "real" initially

        completed: List[Tuple[float, List[int]]] = []
        prev_word = sequences[:, -1]

        for _ in range(max_len):
            logits_t, _alpha_t, h_t, c_t = self.step(region_features_k, prev_word, h_t, c_t)
            log_probs = F.log_softmax(logits_t, dim=1)  # [k, vocab_size]

            candidate_scores = beam_scores.unsqueeze(1) + log_probs  # [k, vocab_size]
            flat_scores = candidate_scores.view(-1)
            top_scores, top_idx = flat_scores.topk(k)

            vocab_size = log_probs.shape[1]
            beam_idx = top_idx // vocab_size
            word_idx = top_idx % vocab_size

            sequences = torch.cat([sequences[beam_idx], word_idx.unsqueeze(1)], dim=1)
            beam_scores = top_scores
            h_t, c_t = h_t[beam_idx], c_t[beam_idx]

            is_end = word_idx == end_idx
            for i in torch.nonzero(is_end).flatten().tolist():
                completed.append((beam_scores[i].item(), sequences[i].tolist()))
                beam_scores[i] = float("-inf")  # remove from further expansion

            if len(completed) >= k or bool((beam_scores == float("-inf")).all()):
                break
            prev_word = sequences[:, -1]

        if not completed:
            # No beam reached <end> in time; fall back to the best live beam.
            best_i = int(beam_scores.argmax().item())
            completed.append((beam_scores[best_i].item(), sequences[best_i].tolist()))

        completed.sort(key=lambda pair: pair[0], reverse=True)
        best_sequence = completed[0][1]
        return best_sequence[1:]  # drop the leading <start>


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class StructuredAttentionCaptioningModel(nn.Module):
    """Top-level captioning model (encoder is external / precomputed -- see README).

    To keep training fast on limited hardware, this class operates on
    *already pooled* region features (produced offline by
    ``data/data_loader.py`` via :func:`structured_pool`), rather than
    re-running the ResNet-50 encoder and Selective Search on every batch.
    This is mathematically identical to running the full pipeline end to
    end whenever ``encoder.freeze: true`` in the config (the common case
    for this project), since a frozen encoder's outputs do not depend on
    the decoder's parameters.
    """

    def __init__(
        self,
        vocab_size: int,
        feature_dim: int = 2048,
        embedding_dim: int = 512,
        attention_dim: int = 512,
        hidden_dim: int = 512,
    ) -> None:
        """Initializes the model.

        Args:
            vocab_size: Number of words in the vocabulary.
            feature_dim: Region feature dimensionality (2048 for ResNet-50).
            embedding_dim: Word-embedding dimension.
            attention_dim: Attention MLP hidden width.
            hidden_dim: LSTM hidden size.
        """
        super().__init__()
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            feature_dim=feature_dim,
            embedding_dim=embedding_dim,
            attention_dim=attention_dim,
            hidden_dim=hidden_dim,
        )

    def forward(self, region_features: torch.Tensor, captions: torch.Tensor) -> DecoderOutput:
        """Teacher-forced training forward pass. See :meth:`CaptionDecoder.forward`."""
        return self.decoder(region_features, captions)

    @torch.no_grad()
    def caption_image(
        self,
        region_features: torch.Tensor,
        start_idx: int,
        end_idx: int,
        beam_size: int = 5,
        max_len: int = 30,
    ) -> List[int]:
        """Generates a caption for one image via beam search. See :meth:`CaptionDecoder.generate_beam_search`."""
        return self.decoder.generate_beam_search(
            region_features, start_idx, end_idx, beam_size=beam_size, max_len=max_len
        )


# --------------------------------------------------------------------------- #
# Loss function (Eq. 9-11)
# --------------------------------------------------------------------------- #
class CaptioningLoss(nn.Module):
    """Regularized cross-entropy captioning loss (Eq. 9-11, Sec. II-D).

    ``L(x) = CE + beta * DSR(alpha) + gamma * AVR(alpha)``

    * Cross-entropy: standard next-word prediction loss.
    * DSR (doubly stochastic regularization, Eq. 10): encourages every
      region to receive, in total, roughly equal attention across the
      whole generated sentence (so no region is permanently ignored).
    * AVR (attention variance regularization, Eq. 11): encourages, at each
      individual timestep, attention to be concentrated on few regions
      rather than spread uniformly (the negative squared distance from a
      uniform distribution is *maximized*, i.e. added to the loss with a
      sign that *penalizes* uniformity).
    """

    def __init__(self, use_dsr: bool = True, use_avr: bool = True, beta: float = 1.0, gamma: float = 1.0) -> None:
        """Initializes the loss.

        Args:
            use_dsr: Whether to add the doubly stochastic regularization term.
            use_avr: Whether to add the attention variance regularization term.
            beta: Weight of the DSR term.
            gamma: Weight of the AVR term.
        """
        super().__init__()
        self.use_dsr = use_dsr
        self.use_avr = use_avr
        self.beta = beta
        self.gamma = gamma

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, alphas: torch.Tensor, pad_idx: int
    ) -> Tuple[torch.Tensor, dict]:
        """Computes the total loss and its individual components.

        Args:
            logits: Predicted word scores, shape ``[B, T, vocab_size]``.
            targets: Ground-truth next-word indices, shape ``[B, T]``.
            alphas: Attention weights, shape ``[B, T, N]``.
            pad_idx: Vocabulary index of the ``<pad>`` token (ignored in
                the cross-entropy loss).

        Returns:
            Tuple ``(total_loss, components)`` where ``components`` is a
            dict of the individual (unweighted, except beta/gamma) scalar
            terms for logging.
        """
        b, t, vocab_size = logits.shape
        ce_loss = F.cross_entropy(
            logits.reshape(b * t, vocab_size), targets.reshape(b * t), ignore_index=pad_idx
        )

        components = {"ce": ce_loss.detach()}
        total = ce_loss

        if self.use_dsr:
            # Eq. 10: r_d = sum_i (1 - sum_t alpha_{t,i})^2, averaged over batch.
            attention_per_region = alphas.sum(dim=1)  # [B, N] = sum_t alpha_{t,i}
            dsr = ((1.0 - attention_per_region) ** 2).sum(dim=1).mean()
            components["dsr"] = dsr.detach()
            total = total + self.beta * dsr

        if self.use_avr:
            # Eq. 11: r_v(alpha_t) = -||alpha_t - 1/N||_2^2 (note the paper's
            # leading minus sign). Eq. 9 adds "+ gamma * r_v" to the total
            # loss, so we compute the positive quantity
            # avr := -r_v = sum_t ||alpha_t - 1/N||_2^2  and SUBTRACT it
            # (total -= gamma * avr), which is algebraically identical to
            # adding gamma * r_v. Because r_v is negative when attention is
            # peaky, this subtraction *rewards* (lowers the loss for)
            # concentrated attention and *penalizes* uniform attention --
            # i.e. minimizing the total loss maximizes attention variance,
            # exactly matching the paper's stated intent.
            n = alphas.shape[-1]
            uniform = 1.0 / n
            avr = ((alphas - uniform) ** 2).sum(dim=-1).sum(dim=1).mean()  # avr = -r_v, always >= 0
            components["avr"] = avr.detach()
            total = total - self.gamma * avr

        return total, components
