# SentimentAI-PyTorch

Deep learning movie-review sentiment classifier (TF-IDF + multi-layer PyTorch network) built for **RabTech Academy AI/ML Internship Task 05**.

## Overview
**Problem:** decide whether an IMDb movie review is positive or negative and report how confident the model is.
**Objectives:** tokenize and vectorize text (TF-IDF); build a multi-layer network with Dropout, Batch Normalization and Early Stopping; train and validate it; plot loss/accuracy curves; evaluate on a held-out test set; predict on unseen text with confidence scores.

## Features
Leakage-safe splits (splits created before TF-IDF is fitted, duplicate check across splits), sparse TF-IDF with dense conversion per batch only, CUDA auto-detection with CPU fallback, early stopping with best-checkpoint restore, standalone `predict.py`, unit tests, data and model cards.

## Technology stack
Python 3.11, PyTorch, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Joblib, Jupyter.

## Dataset
IMDb Large Movie Review Dataset (Maas et al., ACL 2011), loaded from Hugging Face `stanfordnlp/imdb` (official split) with an automatic fallback to a CSV copy of the 50,000 reviews. **The executed notebook used the CSV fallback** (Hugging Face was unreachable where it was run), so its test set is a stratified 10% hold-out, not the official test split. If you rerun locally with internet and `datasets` installed, the official split is used and numbers will differ slightly. See `DATA_CARD.md`.

## Model architecture
```
TF-IDF (10,000) -> Linear 256 -> BN -> ReLU -> Dropout 0.3
               -> Linear 128 -> BN -> ReLU -> Dropout 0.3
               -> Linear 64  -> BN -> ReLU -> Dropout 0.2
               -> Linear 2 (logits; Softmax only at inference)
```
2,602,434 trainable parameters. Loss: CrossEntropy; optimizer: AdamW (lr 1e-3, wd 1e-4); ReduceLROnPlateau; early stopping on validation loss (patience 5).

## Workflow
```mermaid
flowchart LR
    A[IMDb reviews] --> B[Clean + de-duplicate]
    B --> C[Stratified train/val/test split]
    C --> D[Fit TF-IDF on train only]
    D --> E[Sparse matrices -> dense batches]
    E --> F[MLP: BN + Dropout]
    F --> G[Train with early stopping]
    G --> H[Best checkpoint]
    H --> I[Test evaluation]
    H --> J[predict.py: label + confidence]
```

## Repository structure
```
SentimentAI-PyTorch/
├── notebooks/Task_05_Sentiment_Analysis.ipynb   (executed, outputs kept)
├── src/ preprocessing.py dataset.py model.py train.py evaluate.py
├── models/  best_model.pt tfidf_vectorizer.joblib model_config.json label_map.json
├── outputs/ metrics.json training_history.json plots/*.png
├── tests/test_pipeline.py
├── predict.py  config.py  requirements.txt
└── README.md  DATA_CARD.md  MODEL_CARD.md  VERIFICATION_REPORT.md
```

## Installation (Windows PowerShell)
```powershell
cd SentimentAI-PyTorch
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip

# PyTorch: pick ONE (confirm the current command at https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU (e.g. RTX 3050)
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only

pip install -r requirements.txt
python -m ipykernel install --user --name sentimentai --display-name "Python 3.11 (SentimentAI)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
The code uses CUDA automatically when available and falls back to CPU otherwise.

## Usage
```powershell
jupyter notebook notebooks\Task_05_Sentiment_Analysis.ipynb      # Kernel > Restart & Run All
python -m src.train                                              # train and save artifacts
python -m src.evaluate                                           # test metrics + plots
python predict.py --text "This movie was amazing!"               # inference
python -m pytest tests -v                                        # tests
```
The notebook runs from the repository root or from `notebooks/`.

## Results (from `outputs/metrics.json`, CSV-fallback hold-out test split, 4,958 reviews)
| Accuracy | Precision | Recall | F1 | ROC-AUC | Test loss |
|---|---|---|---|---|---|
| 0.9012 | 0.9091 | 0.8923 | 0.9006 | 0.9652 | 0.2407 |

Training (CPU, 98 s): early stopping fired at epoch 6; the best epoch was 1 (val loss 0.2488, val acc 0.8979). After that, training accuracy rose to 99.4% while validation loss increased, i.e. the model overfits quickly and early stopping restores the epoch-1 weights. Lowering the learning rate to 1e-4 (validation only) did not improve validation loss.

![Loss](outputs/plots/03_loss_curve.png)
![Accuracy](outputs/plots/04_accuracy_curve.png)
![Confusion matrix](outputs/plots/05_confusion_matrix.png)

## Limitations
Sarcasm, mixed sentiment, ambiguous text, word order beyond bigrams, no neutral class, out-of-domain text. Softmax confidence is not a guarantee of correctness (wrong predictions can be highly confident). Not production-ready.

## Future improvements
Pre-trained Transformer embeddings, probability calibration, stronger regularisation, a neutral class, evaluation on the official test split.

## Internship checklist
- [x] TF-IDF tokenization/vectorization  - [x] Multi-layer network with Dropout and Batch Normalization  - [x] Early stopping
- [x] Train/validate with loss and accuracy curves  - [x] Unseen-input predictions with confidence  - [x] Executed notebook
