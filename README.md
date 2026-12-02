<h1 align="center">Financial &amp; X-ray Preprocessing</h1>

<p align="center"><strong>Data preprocessing experiments for financial time series and chest radiographs</strong></p>

<p align="center">
  <strong>English</strong> · <a href="README.vi.md">Tiếng Việt</a>
</p>

<p align="center">
  <img src=".github/badges/python.svg" alt="Python 3.11" height="20">
  <img src=".github/badges/jupyter-book.svg" alt="Jupyter Book 1.x" height="20">
  <img src=".github/badges/scikit-learn.svg" alt="scikit-learn 1.6" height="20">
</p>

<p align="center">Võ Tấn An · 24127318 · University of Science, VNU-HCM</p>

<p align="center">
  <a href="https://torusama.github.io/preprocessing-financial-X-ray/"><strong>Open Jupyter Book</strong></a> ·
  <a href="#overview">Overview</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#quick-start">Quick start</a>
</p>

## Overview

Sixteen reproducible notebooks evaluate preprocessing through next-session
price forecasts and controlled image classification experiments.

- **Financial time series.** The Random Forest trained to predict changes
  scored 1.0632 RMSE, close to the persistence baseline at 1.0620. [Forecasting](https://torusama.github.io/preprocessing-financial-X-ray/time_series/07_forecasting.html).
- **Chest X-rays.** The 32×32 configuration reached 72.87% accuracy in the
  Logistic Regression ablation, while recall for `Infiltration` fell from 5.13%
  at 64×64 to 1.28%. [Image ablation](https://torusama.github.io/preprocessing-financial-X-ray/image/06_ablation_study.html).

## Datasets

| Dataset | Project scope |
| --- | --- |
| [NYSE](https://www.kaggle.com/datasets/dgawlik/nyse) | 1,762 Visa trading sessions (2010–2016), with three other stocks used for Granger analysis |
| [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 7,000 single-label images across six classes. The test set contains 1,423 images held out by patient and near-duplicate group. |

[Prepared inputs on Kaggle](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) · [Trained models on Kaggle](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models)

## Quick start

Use Python 3.11 from the repository root. Sign in to Kaggle once and allow
about 9 GB of free disk space for the data, caches, and book.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m kaggle auth login
python -m src.setup
python -m src.build
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.
The build runs all 16 notebooks and writes `book/_build/html/index.html`.
To run a single chapter, launch `python -m notebook`, open a notebook in
[`book/`](book/), select the virtual environment, and choose **Run All**.
