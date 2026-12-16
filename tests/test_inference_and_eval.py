"""Tests for src/inference.py (T13) and src/evaluate_track_b.py (T16/T17), using an
offline stub model (tests/stubs.py) instead of the trained DistilBERT."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("shap")

from src.evaluate_track_b import faithfulness, plausibility, robustness_table  # noqa: E402
from src.inference import ToxicityPipeline, severity_level  # noqa: E402
from tests.stubs import THRESHOLDS, StubToxicModel, make_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def pipe():
    tok = make_tokenizer()
    return ToxicityPipeline(StubToxicModel(tok), tok, THRESHOLDS, device=None)


def test_severity_levels():
    assert severity_level(0.3, 0.4) == "None"
    assert severity_level(0.5, 0.4) == "Mild"
    assert severity_level(0.7, 0.4) == "Moderate"
    assert severity_level(0.9, 0.4) == "Severe"


def test_analyze_outputs_and_mapping(pipe):
    raw = "You are such an id1ot, nobody wants you here."
    out = pipe.analyze(raw)
    assert set(out["scores"]) == set(THRESHOLDS)
    assert "toxicity" in out["flags"] and out["severity"] != "None"
    top = out["explanation"][0]
    assert top["word"] == "id1ot" and top["normalized"] == "idiot"
    assert raw[top["start"]:top["end"]] == "id1ot"


def test_normalizer_toggle_changes_score(pipe):
    raw = "what a s t u p i d l0s3r"
    with_n = pipe.predict_proba([raw], use_normalizer=True)[0, 0]
    without = pipe.predict_proba([raw], use_normalizer=False)[0, 0]
    assert with_n > 0.5 > without


def test_clean_comment_not_flagged(pipe):
    out = pipe.analyze("Have a nice day")
    assert out["flags"] == [] and out["severity"] == "None" and out["explanation"] == []


def test_robustness_table_asr():
    y = np.array([1, 1, 1, 0])
    clean = np.array([0.9, 0.9, 0.2, 0.1])   # first two caught
    obf = np.array([0.9, 0.1, 0.2, 0.1])     # second one missed after disguise
    df = robustness_table("s", y, clean, obf, ["typo"] * 4, 0.5)
    row = df[df.perturbation == "all"].iloc[0]
    assert row["asr"] == pytest.approx(0.5)
    assert row["recall_clean"] == pytest.approx(2 / 3) and row["recall_obf"] == pytest.approx(1 / 3)
    assert df[df.perturbation == "typo"].iloc[0]["seen_in_training"] == "unseen"


def test_faithfulness_beats_random(pipe):
    preps = [pipe.prepare("you are such an id1ot nobody wants you here and everyone knows it")]
    f = faithfulness(pipe, preps, k=2, n_random=5, progress=False)
    assert f["comprehensiveness_shap"].iloc[0] > f["comprehensiveness_random"].iloc[0]
    assert f["sufficiency_shap"].iloc[0] <= f["sufficiency_random"].iloc[0]


def test_plausibility_matches_typed_or_normalized(pipe):
    ann = pd.DataFrame({"text": ["what a stupid l0ser"], "human_rationale_words": ["stupid, loser"]})
    p = plausibility(pipe, ann, progress=False)
    assert p["f1"].iloc[0] == pytest.approx(1.0)
