# Results

Structured attention (8 irregular regions) compared with a grid-attention baseline (7×7 = 49 cells) on UCM-Captions.

## Experimental setup

| Item | Value |
|---|---|
| Dataset | UCM-Captions, 2,100 images, 5 captions each |
| Split | 80 / 10 / 10, assigned by `imgid % 10` |
| Encoder | ImageNet-pretrained ResNet-50, frozen (features precomputed) |
| Vocabulary | 306 words |
| Decoding | Beam search, k = 5 |
| Loss | Cross-entropy + DSR + AVR (β = γ = 1) |
| Seed | 42 (single run) |

The run used up to 50 epochs with early stopping (patience 10), so set `training.num_epochs` and the patience accordingly to reproduce it.

## Captioning quality (test set)

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|---|---|---|
| Grid (baseline) | 66.44 | 59.94 | 54.89 | 50.76 | 68.76 | 58.68 | 2.2412 |
| **Structured** | **69.27** | **63.08** | **57.87** | **53.20** | **72.73** | **60.97** | **2.2521** |
| Difference | +2.83 | +3.14 | +2.98 | +2.44 | +3.97 | +2.29 | +0.0109 |

BLEU, METEOR and ROUGE-L are percentages. CIDEr-D is on its native 0–10 scale.

Structured attention scores higher on BLEU, METEOR and ROUGE-L. CIDEr-D is nearly unchanged. These figures come from one seed, so small gaps should be read with care.

## Computational cost (decoder only)

| Model | Trainable params | FLOPs | Train step (s) | Inference (images/s) |
|---|---|---|---|---|
| Grid (N = 49) | 12,536,627 | 3.51 G | 0.0531 | 35.69 |
| Structured (N = 8) | 12,536,627 | 1.02 G | 0.0684 | 55.69 |

Encoder and region-proposal time are not included, since both are precomputed. Timings were measured on Google Colab and may vary between runs.

## Qualitative comparison

(a) reference caption, (b) grid baseline, (c) structured attention. Words in red do not appear in the reference captions; many are still valid descriptions.

![Qualitative comparison of captions](outputs/results/qualitative_grid_both_analyzed.png)

## Region proposals

Input image followed by the 8 regions used as attention units. Region sizes are very uneven: one region often covers most of the image.

![Region proposals](outputs/image.png.jpeg)

## Training curves

| Grid (best epoch 46) | Structured (best epoch 5, stopped at 15) |
|---|---|
| ![Grid training curves](outputs/results/grid_emb512_hid512_dsr1_avr1_curves.png) | ![Structured training curves](outputs/results/structured_N8_emb512_hid512_dsr1_avr1_curves.png) |

Loss values are **not comparable** between the two models because the DSR term grows with the number of regions. The grid loss turns negative because the AVR term is subtracted. The structured model's validation loss rises after epoch 5 while training loss keeps falling, which indicates overfitting.

## Limitations

- **Not directly comparable with the paper.** The data split, training schedule, region-proposal algorithm and METEOR implementation all differ.
- **Selective Search is approximated** by a custom Felzenszwalb segmentation and hierarchical merging.
- **Localization is weak.** Attention maps and object masks on the inspected farmland samples do not reliably match meaningful objects.
- **`encoder_lr` and encoder fine-tuning have no effect** in the current precomputed-feature pipeline.
- **CIDEr-D scaling in the printed summary table:** `format_scores_table` multiplies it by 100. The values above are corrected.
