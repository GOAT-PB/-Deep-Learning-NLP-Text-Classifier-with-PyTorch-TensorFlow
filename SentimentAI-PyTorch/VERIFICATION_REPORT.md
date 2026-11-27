# Verification Report

Executed in a Linux sandbox, CPU only (no GPU available there), Python 3.11, PyTorch 2.14.1 (CPU), scikit-learn 1.9.1.

| Requirement | Status | Evidence |
|---|---|---|
| TF-IDF tokenization and vectorization | PASS | 10,000 uni+bigram features; notebook sections 6-8 |
| TF-IDF fitted on training data only; no leakage | PASS | splits before fit; every vocab term in >= 5 train docs; 0 cross-split duplicates |
| Multi-layer PyTorch network | PASS | 4 Linear layers, 2,602,434 params |
| Dropout, Batch Normalization | PASS | 3 + 3 layers; unit test |
| Early stopping + best checkpoint | PASS | triggered at epoch 6, epoch-1 weights restored; unit test |
| Train/validate, per-epoch printout | PASS | notebook section 11 |
| Loss and accuracy curves | PASS | outputs/plots/03, 04 |
| All 7 required plots | PASS | outputs/plots/01-07 |
| Test evaluation (acc, P, R, F1, AUC, report, CM) | PASS | metrics.json; script output equals notebook output |
| Unseen predictions with confidence (13 samples) | PASS | notebook section 14 |
| Save/reload consistency; predict.py CLI | PASS | max diff < 1e-5; CLI agrees with function |
| Unit tests | PASS | 23 passed |
| Notebook runs top to bottom, outputs retained | PASS | nbconvert execution, 0 errors, 7 images |
| Official IMDb test split used | NOT VERIFIED | Hugging Face unreachable; CSV fallback used with stratified hold-out |
| CUDA path on RTX 3050 | NOT VERIFIED | no GPU in sandbox; code auto-selects CUDA, CPU path verified |
| Dataset license terms | NOT VERIFIED | not checked |
| Windows PowerShell commands | NOT VERIFIED | written, not run on Windows |
| Notebook after the last `verbose` edit to `fit()` | NOT VERIFIED | edit does not change behaviour; tests and `src.evaluate` rerun afterwards |
