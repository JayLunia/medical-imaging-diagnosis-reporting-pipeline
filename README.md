# Medical Imaging Diagnosis and Reporting Pipeline

Disease classification workflow for medical imaging with preprocessing, augmentation, model comparison, explainability, structured reporting, and analyst-friendly summaries.

## Comparable GitHub Projects

- Chest X-ray and medical imaging classification projects using Grad-CAM explainability.
- Medical report generation repositories built around CNN, transformer, and retrieval-assisted clinical summaries.

This repository is an original portfolio implementation inspired by that project category.

## Features

- Synthetic image-feature fallback for runnable local demos.
- Preprocessing and augmentation hooks for resize, normalization, and intensity shifts.
- Model comparison between logistic regression and random forest baselines.
- Explainability-ready feature attribution summary.
- Structured JSON report output for clinical workflow simulation.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --config configs/default.yaml
```

Generated reports are saved in `reports/`.

## Compliance Note

This is a research and portfolio prototype. It is not a medical device and must not be used for diagnosis without clinical validation, regulatory review, and privacy controls.

