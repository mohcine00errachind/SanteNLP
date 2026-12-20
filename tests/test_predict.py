import joblib
import pandas as pd
import pytest
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.predict import (
    displacy_data,
    example_reports,
    extract_entities,
    load_specialty_model,
    probability_chart,
    predict_specialty,
)


@pytest.fixture
def toy_ner():
    """A tiny rule-based pipeline that tags two words (no trained model needed)."""
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "SYMPTOM", "pattern": "fever"},
                        {"label": "TREATMENT", "pattern": "aspirin"},
                        # the trained NER sometimes tags the cue itself as a symptom
                        {"label": "SYMPTOM", "pattern": "denies"}])
    return nlp


def test_entities_that_are_negation_cues_are_dropped(toy_ner):
    ents = extract_entities(toy_ner, "She denies fever.")
    assert [(e["text"], e["negated"], e["cue"]) for e in ents] == [("fever", True, "denies")]


def test_extract_entities_with_negation(toy_ner):
    text = "No fever. Given aspirin."
    ents = extract_entities(toy_ner, text)
    assert [(e["text"], e["label"], e["negated"], e["cue"]) for e in ents] == [
        ("fever", "SYMPTOM", True, "no"),
        ("aspirin", "TREATMENT", False, None),
    ]
    assert text[ents[1]["start_char"]:ents[1]["end_char"]] == "aspirin"


def test_displacy_data_marks_negated_entities(toy_ner):
    text = "No fever. Given aspirin."
    data = displacy_data(text, extract_entities(toy_ner, text))
    assert [e["label"] for e in data["ents"]] == ["SYMPTOM (negated)", "TREATMENT"]
    assert data["text"] == text


def test_fallback_to_baseline_when_bert_is_missing(tmp_path):
    model = make_pipeline(TfidfVectorizer(), LogisticRegression())
    model.fit(["heart murmur chest", "knee fracture bone"] * 3, ["Cardio", "Ortho"] * 3)
    joblib.dump(model, tmp_path / "model.joblib")

    loaded = load_specialty_model(bert_dir=tmp_path / "no_bert_here", baseline_path=tmp_path / "model.joblib")
    assert loaded["kind"] == "baseline"
    probs = predict_specialty(loaded, "knee fracture")
    assert list(probs.index) == ["Ortho", "Cardio"]  # sorted, highest first
    assert probs.sum() == pytest.approx(1.0)


def test_no_model_at_all_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_specialty_model(bert_dir=tmp_path / "a", baseline_path=tmp_path / "b.joblib")


def test_probability_chart_full_names_and_theme_colors():
    probs = pd.Series({"ENT - Otolaryngology": 0.9, "Cardiovascular / Pulmonary": 0.1})
    for dark, color in [(False, "#31333F"), (True, "#FAFAFA")]:
        spec = probability_chart(probs, dark=dark).to_dict()
        bars, labels = spec["layer"]
        assert bars["encoding"]["y"]["axis"]["labelLimit"] == 0  # names never cut
        assert labels["mark"]["color"] == color
        assert spec["config"]["axis"]["labelColor"] == color


def test_example_reports(tmp_path):
    path = tmp_path / "test.csv"
    pd.DataFrame({"text": ["word " * 500, "short a", "short b"],
                  "label": ["Cardio", "Cardio", "Ortho"]}).to_csv(path, index=False)
    ex = example_reports(path, max_words=400)
    # the 500-word report is skipped; first short report per class
    assert ex == {"Cardio (test row 1)": "short a", "Ortho (test row 2)": "short b"}
    assert example_reports(tmp_path / "missing.csv") == {}
