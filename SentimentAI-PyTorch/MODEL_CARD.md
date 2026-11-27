# Model Card: SentimentAI (TF-IDF + PyTorch MLP)

## Architecture
TF-IDF (10,000 features, unigrams+bigrams) -> Linear(256)-BatchNorm-ReLU-Dropout(0.3) -> Linear(128)-BatchNorm-ReLU-Dropout(0.3) -> Linear(64)-BatchNorm-ReLU-Dropout(0.2) -> Linear(2) logits. 2,602,434 trainable parameters. Softmax is applied only at inference.

## Intended use
Educational demonstration of binary sentiment classification of English movie reviews, with a confidence score.

## Training configuration
CrossEntropyLoss, AdamW (lr 0.001, weight decay 0.0001), batch size 64, max 30 epochs, ReduceLROnPlateau (factor 0.5, patience 2), early stopping on validation loss (patience 5), seed 42. Trained on CPU in 98 s. Data: 39,661 training reviews (see DATA_CARD.md).

## Evaluation methodology
Best checkpoint (lowest validation loss) evaluated once on the held-out test split (4,958 reviews). Hyperparameters were not tuned on the test set. One extra learning-rate setting (1e-4) was tried on the validation set only; it was not better (val loss 0.2537 vs 0.2488), so the recommended 0.001 was kept.

## Performance (test set, from `outputs/metrics.json`)
| Metric | Value |
|---|---|
| Accuracy | 0.9012 |
| Precision (positive) | 0.9091 |
| Recall (positive) | 0.8923 |
| F1 (positive) | 0.9006 |
| ROC-AUC | 0.9652 |
| Test loss | 0.2407 |

Confusion matrix (rows = true negative/positive): [[2248, 222], [268, 2220]]. These come from a hold-out split of a CSV copy, not the official IMDb test set.

## Known limitations
Training overfits quickly: validation loss is lowest at epoch 1 and then rises while training accuracy approaches 99%, so the restored model is the epoch-1 checkpoint. Bag-of-words features miss sarcasm, mixed sentiment, long-range negation and context. There is no neutral class. Performance on non-movie or non-English text is untested and likely worse. In the notebook's 13 sample reviews the model labelled a double-negation review and one sarcastic review wrongly, and it was confidently negative on a mixed review.

## Ethical considerations
Reviewer demographics are unknown and the data may encode biases. Mistakes are possible at high confidence, so do not use the output to judge people or for automated decisions.

## Out-of-scope use
Production deployment, moderation, hiring, financial or medical decisions, non-English text, domains other than movie reviews. This is not a production-ready model.

## Confidence score interpretation
Confidence is the Softmax probability of the predicted class. It is a model-estimated value and is not calibrated or a guarantee of correctness: on the test set, wrong predictions had mean confidence 0.756, and 99 wrong predictions had confidence of at least 0.90.
