# Calibrated and Uncertainty-Aware Histopathology Patch Classification

A small, fully reproducible project on public data. It trains a CNN to classify
colorectal histology patches (9 tissue types, PathMNIST / NCT-CRC-HE-100K), then asks the
questions that matter for clinical use:

1. **Is the model's confidence trustworthy?** Expected calibration error (ECE) and reliability diagram, before and after temperature scaling.
2. **Can it say "I'm not sure"?** MC-dropout predictive entropy, and accuracy when the model abstains on its most uncertain cases (selective prediction).
3. **Is it looking at the right thing?** Grad-CAM heatmaps on test patches.

## Run it

```bash
pip install -r requirements.txt
python train.py --epochs 10            # downloads PathMNIST automatically (about 200 MB at 28x28)
python train.py --size 64 --epochs 15  # higher resolution, better accuracy, needs a GPU or patience
python train.py --synthetic --epochs 2 # offline smoke test (random data, only checks the pipeline)
```

Outputs go to `results/`: `metrics.json`, `reliability.png`, `gradcam.png`, `model.pt`.

## Files

| File | Purpose |
|---|---|
| `data.py` | Loads PathMNIST (or synthetic data for testing) |
| `model.py` | Small CNN with dropout |
| `metrics.py` | Accuracy, macro F1, macro AUC, ECE, reliability curve, selective accuracy |
| `train.py` | Training, temperature scaling, MC-dropout, Grad-CAM, figures |

## My results

> Fill this in from your own run of `results/metrics.json`. Do not submit numbers you did not produce.

| Setting | Accuracy | Macro AUC | ECE |
|---|---|---|---|
| Uncalibrated | | | |
| Temperature scaled | | | |
| MC-dropout | | | |

Selective accuracy (keep the most confident fraction): ...

## Limitations (be honest about these in your application)

- PathMNIST patches are small and pre-cropped. This is not whole-slide image analysis.
- Test images come from a different clinical centre than training images, which is a mild domain shift, but no stain normalisation or external validation is done here.
- One seed, one architecture. No confidence intervals yet.

## Next steps this project points to

- Move from patches to whole-slide images with multiple-instance learning (for example CLAM or attention-MIL) on public TCGA slides.
- Evaluate calibration under stain and scanner shift.
- Compare against a pretrained pathology foundation model backbone.
- Add conformal prediction for coverage guarantees.

## Data and citation

PathMNIST is part of MedMNIST v2 (Yang et al., Scientific Data 2023), derived from
NCT-CRC-HE-100K (Kather et al., PLOS Medicine 2019), licensed CC BY 4.0.
