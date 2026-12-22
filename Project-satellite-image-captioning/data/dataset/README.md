# Raw data folder

**A tiny synthetic sample is already bundled here** (`images/sample_00.jpg`
… `sample_05.jpg` + `annotations.json`, 6 random-noise images with 2 fake
captions each, split 4/1/1 train/val/test): it exists purely so
`python scripts/main.py --quick_test` runs end to end immediately, per the
assignment requirement that the code be runnable on a small portion of
data for fast TA verification. **These 6 images are placeholders, not
real remote-sensing data** — the model will not learn anything meaningful
from them, only demonstrate that the pipeline (proposals → pooling →
attention → decoding → beam search → metrics) runs without errors.

Before producing real results, replace `images/` and `annotations.json`
with the actual dataset:

```
data/dataset/
├── images/                 # all UCM-Captions .tif/.jpg images, flat folder
├── annotations.json        # Karpathy-style split file, see format below
└── cache/                  # auto-created by data_loader.precompute_dataset_features
```

## Where to get UCM-Captions

Download the images + captions from:
https://github.com/201528014227051/RSICD_optimal

That repository also hosts Sydney-Captions and RSICD in the same format,
should you want to extend the project beyond UCM-Captions.

## Expected `annotations.json` format

```json
{
  "images": [
    {
      "filename": "airport_01.tif",
      "split": "train",
      "sentences": [
        "Many planes are parked in an airport near a parking lot.",
        "Several planes are parked near a building.",
        "..."
      ]
    }
  ]
}
```

If the dataset you download ships captions in a different layout (e.g. one
`.txt` file per image, or a different split scheme), write a small
one-off conversion script into this format rather than modifying
`data_loader.py` -- keeps the loader dataset-agnostic.
