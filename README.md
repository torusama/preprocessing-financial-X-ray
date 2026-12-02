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
  <a href="#pipeline">Pipeline</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a>
</p>

## Overview

Sixteen reproducible notebooks evaluate preprocessing through next-session
price forecasts and controlled image classification experiments.

The experiments cover missing observations, stationarity, decomposition,
anomalies, resizing, normalization, augmentation, and dimensionality reduction.
Each chapter includes code, measured results, and interpretation.

## Datasets

| Dataset | Project scope |
| --- | --- |
| [NYSE](https://www.kaggle.com/datasets/dgawlik/nyse) | 1,762 Visa trading sessions (2010–2016), with three other stocks used for Granger analysis |
| [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 7,000 single-label images across six classes. The test set contains 1,423 images held out by patient and near-duplicate group. |

[Prepared inputs on Kaggle](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data) · [Trained models on Kaggle](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models)

## Pipeline

```mermaid
flowchart TD
    subgraph Financial["Financial time series"]
        A["NYSE prices"] --> B["EDA · interpolation · stationarity"]
        B --> C["Lags · calendar · rolling · causal STL"]
        C --> D["Chronological split"]
        D --> E["Random Forest vs persistence"]
    end
    subgraph Images["Chest X-rays"]
        F["NIH images"] --> G["Pixel EDA · SHA-256 · pHash"]
        G --> H["Group patients and near-duplicates"]
        H --> I["Resize · normalize · augment train"]
        I --> J["Logistic Regression ablation"]
    end
    E --> K["16 notebooks · Jupyter Book"]
    J --> K
```

Price features use information available through the current trading session.
Image normalization statistics and classification PCA are fitted on train.
The image split contains **5,577 train** and **1,423 test** images.

## Results

![Forecast RMSE and image accuracy versus balanced accuracy](.github/assets/results-overview.png)

### Next-session price forecasting

Evaluated on the same **353 test sessions**. Lower MAE and RMSE indicate
smaller prediction errors.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Persistence | 0.7914 | 1.0620 |
| Random Forest · price change, full features | 0.7902 | 1.0632 |
| Random Forest · price level | 3.9413 | 4.6854 |

Predicting price changes reduces the forest's RMSE substantially. Persistence
still has the lowest test RMSE in this comparison. [Forecasting chapter](https://torusama.github.io/preprocessing-financial-X-ray/time_series/07_forecasting.html).

### Image classification

All rows use the same **1,423 test images**. The DenseNet experiment uses a
separate patient-group validation split inside the original training set.

| Model | Accuracy | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Majority class | 74.14% | 0.1419 | 16.67% |
| Logistic Regression · 32×32 | 72.87% | 0.1785 | 18.41% |
| Fine-tuned DenseNet-121 · additional experiment | 74.77% | 0.2059 | 21.19% |

The largest class has **54.24×** as many images as the smallest. Balanced
accuracy averages recall across classes, revealing the low recognition rate
for rare labels. [Image ablation](https://torusama.github.io/preprocessing-financial-X-ray/image/06_ablation_study.html) · [Results and limitations](https://torusama.github.io/preprocessing-financial-X-ray/report.html).

### Preprocessing measurements

| Experiment | Measured result |
| --- | --- |
| Interpolation · 88 hidden prices | Linear RMSE **0.5026**, forward fill **0.7206** |
| Resize · 180 original images | Mean SSIM **0.8640 → 0.8886 → 0.9135** at 32, 64, and 128 px |
| PCA · all 7,000 images | **46 / 120 / 643** components explain **90% / 95% / 99%** of variance |

Interpolation and full-dataset PCA are descriptive analyses. Forecasting and
classification use preprocessing fitted within their respective training splits.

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
