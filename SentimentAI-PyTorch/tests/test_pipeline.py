"""Lightweight tests. Run with:  python -m pytest tests -v
They build a tiny model + vectorizer in a temp dir, so no trained artifacts or dataset are needed."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from predict import SentimentPredictor, predict_sentiment
from src.dataset import TfidfDataset, build_vectorizer, check_leakage, make_dataloader
from src.model import SentimentMLP, count_parameters
from src.preprocessing import clean_text, tokenize
from src.train import EarlyStopping, set_seed

import pandas as pd

TOY = ["i loved this great movie", "wonderful acting and a brilliant story", "what a fantastic film",
       "truly enjoyable and moving", "an excellent and charming film", "best movie of the year",
       "i hated this awful movie", "terrible acting and a boring story", "what a dreadful film",
       "truly painful and dull", "an awful and tedious film", "worst movie of the year"]
TOY_Y = [1] * 6 + [0] * 6


@pytest.fixture(scope="module")
def tiny_models_dir(tmp_path_factory):
    set_seed(0)
    d = tmp_path_factory.mktemp("models")
    vec = build_vectorizer(max_features=50)
    vec.set_params(min_df=1, max_df=1.0)
    X = vec.fit_transform([clean_text(t) for t in TOY])
    model = SentimentMLP(X.shape[1], hidden_dims=(8, 4), dropouts=(0.3, 0.2))
    torch.save(model.state_dict(), d / config.MODEL_PATH.name)
    joblib.dump(vec, d / config.VECTORIZER_PATH.name)
    (d / config.MODEL_CONFIG_PATH.name).write_text(json.dumps(model.get_config()))
    (d / config.LABEL_MAP_PATH.name).write_text(json.dumps(
        {"label2id": config.LABEL2ID, "id2label": {str(k): v for k, v in config.ID2LABEL.items()}}))
    return d


# ---- preprocessing --------------------------------------------------------
def test_html_and_whitespace_removed():
    assert clean_text("Great<br /><br />movie!!   <b>Loved</b> it") == "great movie!! loved it"


def test_negations_preserved():
    toks = tokenize("It wasn't good. Never again, and no thanks!")
    assert {"not", "never", "no"} <= set(toks)


@pytest.mark.parametrize("bad", [None, float("nan"), 42, "", "   "])
def test_invalid_text_cleans_to_empty(bad):
    assert clean_text(bad) == ""


# ---- model ----------------------------------------------------------------
def test_model_output_shape_and_layers():
    m = SentimentMLP(100)
    out = m(torch.randn(5, 100))
    assert out.shape == (5, 2)
    names = [type(l).__name__ for l in m.network]
    assert names.count("BatchNorm1d") == 3 and names.count("Dropout") == 3
    assert count_parameters(m)[0] > 0


def test_model_returns_logits_not_probabilities():
    m = SentimentMLP(20).eval()
    out = m(torch.randn(4, 20))
    assert not torch.allclose(out.sum(1), torch.ones(4))
    assert torch.allclose(m.predict_proba(torch.randn(4, 20)).sum(1), torch.ones(4), atol=1e-5)


def test_no_singleton_training_batch():
    import scipy.sparse as sp
    X = sp.random(65, 10, density=0.5, format="csr", dtype=np.float32)       # 65 % 64 == 1
    sizes = [len(y) for _, y in make_dataloader(X, np.zeros(65), batch_size=64, shuffle=True)]
    assert min(sizes) >= 2


def test_dataset_batches_are_dense_float32():
    import scipy.sparse as sp
    X = sp.random(10, 7, density=0.5, format="csr", dtype=np.float32)
    x, y = next(iter(make_dataloader(X, np.arange(10) % 2, batch_size=4)))
    assert x.shape == (4, 7) and x.dtype == torch.float32 and y.dtype == torch.long


# ---- early stopping -------------------------------------------------------
def test_early_stopping_and_restore():
    m = SentimentMLP(4)
    es = EarlyStopping(patience=2)
    assert es.step(1.0, m, 1) == (True, False)
    best = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    assert es.step(1.1, m, 2) == (False, False)
    assert es.step(1.2, m, 3) == (False, True)
    es.restore_best(m)
    assert all(torch.equal(best[k], v) for k, v in m.state_dict().items())


# ---- leakage --------------------------------------------------------------
def test_leakage_checker_detects_overlap():
    a = pd.DataFrame({"clean_text": ["x", "y"]}); b = pd.DataFrame({"clean_text": ["y", "z"]})
    assert check_leakage({"a": a, "b": b})["a&b"] == 1


# ---- inference ------------------------------------------------------------
@pytest.mark.parametrize("bad", ["", "   ", None, 123, "!!! ??? @@@", "!!! ???", "zzzz qqqq"])
def test_invalid_inference_input_raises(tiny_models_dir, bad):
    with pytest.raises((ValueError, TypeError)):
        predict_sentiment(bad, SentimentPredictor(tiny_models_dir, device="cpu"))


def test_probabilities_are_consistent(tiny_models_dir):
    p = SentimentPredictor(tiny_models_dir, device="cpu")
    r = predict_sentiment("what a fantastic movie, i loved it", p)
    assert r["positive_probability"] + r["negative_probability"] == pytest.approx(1.0, abs=1e-6)
    assert r["confidence"] == pytest.approx(max(r["positive_probability"], r["negative_probability"]))
    assert 0.5 <= r["confidence"] <= 1.0
    expected = "positive" if r["positive_probability"] >= r["negative_probability"] else "negative"
    assert r["sentiment"] == expected


def test_reloaded_model_is_deterministic(tiny_models_dir):
    a = SentimentPredictor(tiny_models_dir, device="cpu").predict("awful boring film")
    b = SentimentPredictor(tiny_models_dir, device="cpu").predict("awful boring film")
    assert a == b


def test_missing_artifacts_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        SentimentPredictor(tmp_path)
