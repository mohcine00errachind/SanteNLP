"""Everything the Streamlit app does, as plain functions (testable without Streamlit).

  - entities: spaCy NER (with vectors) + rule-based negation flag;
  - specialty: BERT "head", or the TF-IDF baseline if the BERT model is missing;
  - example reports from the MTSamples test split (public data).
"""

from pathlib import Path

import pandas as pd

from src.negation import is_negation_cue, negation_cue_for_span
from src.utils import ROOT

NER_DIR = ROOT / "models" / "ner" / "spacy_ner_vectors"
BERT_DIR = ROOT / "models" / "bert_specialty" / "head"
BASELINE_PATH = ROOT / "models" / "baseline" / "model.joblib"
TEST_SPLIT = ROOT / "data" / "processed" / "mtsamples" / "test.csv"

# Colors for displaCy; negated entities get a pale grey so they stand out as "absent"
ENTITY_COLORS = {
    "SYMPTOM": "#f6c177",
    "TREATMENT": "#9ccfd8",
    "SYMPTOM (negated)": "#e5e5e5",
    "TREATMENT (negated)": "#e5e5e5",
}


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

def load_ner(model_dir: str | Path = NER_DIR):
    import spacy

    return spacy.load(str(model_dir))


def extract_entities(nlp, text: str) -> list[dict]:
    """SYMPTOM / TREATMENT entities, each with a negation flag and the cue found.

    Entities that are just a negation word ("denies" tagged as a SYMPTOM) are dropped.
    """
    doc = nlp(text)
    entities = []
    for ent in doc.ents:
        if is_negation_cue(ent.text):
            continue
        cue = negation_cue_for_span(doc, ent.start, ent.end)
        entities.append({
            "text": ent.text,
            "label": ent.label_,
            "start_char": ent.start_char,
            "end_char": ent.end_char,
            "negated": cue is not None,
            "cue": cue,
        })
    return entities


def displacy_data(text: str, entities: list[dict]) -> dict:
    """Input for displacy.render(..., manual=True): negated entities get their own label."""
    return {
        "text": text,
        "ents": [{"start": e["start_char"], "end": e["end_char"],
                  "label": e["label"] + (" (negated)" if e["negated"] else "")}
                 for e in entities],
        "title": None,
    }


# ---------------------------------------------------------------------------
# Specialty
# ---------------------------------------------------------------------------

def load_specialty_model(bert_dir: str | Path = BERT_DIR, baseline_path: str | Path = BASELINE_PATH) -> dict:
    """BERT head if its folder exists, otherwise the TF-IDF baseline.

    Returns {"kind": "bert" or "baseline", "name": ..., plus the model objects}.
    """
    bert_dir = Path(bert_dir)
    if (bert_dir / "config.json").exists():
        from src.classify import load_classifier

        tokenizer, model, settings = load_classifier(bert_dir)
        return {"kind": "bert", "name": "Bio_ClinicalBERT (head)",
                "tokenizer": tokenizer, "model": model, "settings": settings}
    import joblib

    if not Path(baseline_path).exists():
        raise FileNotFoundError(f"Neither {bert_dir} nor {baseline_path} exists: train a model first.")
    return {"kind": "baseline", "name": "TF-IDF + logistic regression", "model": joblib.load(baseline_path)}


def predict_specialty(loaded: dict, text: str) -> pd.Series:
    """Probability of each specialty, highest first."""
    if loaded["kind"] == "bert":
        from src.classify import predict_proba

        probs = predict_proba([text], loaded["tokenizer"], loaded["model"], loaded["settings"]).iloc[0]
    else:
        model = loaded["model"]
        probs = pd.Series(model.predict_proba([text])[0], index=model.classes_)
    return probs.sort_values(ascending=False)


def probability_chart(probs: pd.Series, dark: bool = False):
    """Horizontal bar chart (Altair) of the class probabilities, highest first.

    dark: use light text for a dark background. Streamlit's own text colors
    are used, so the labels read in both themes.
    """
    import altair as alt

    text_color = "#FAFAFA" if dark else "#31333F"
    data = pd.DataFrame({"Specialty": probs.index, "Probability": probs.values})
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=16).encode(
        # the axis goes past 100% to leave room for the label of a full bar
        x=alt.X("Probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1.15]),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1], grid=False)),
        # labelLimit=0: never cut the specialty names ("ENT - Otolaryngology")
        y=alt.Y("Specialty:N", sort="-x", title=None, axis=alt.Axis(labelLimit=0)),
        tooltip=["Specialty", alt.Tooltip("Probability:Q", format=".1%")],
    )
    labels = bars.mark_text(align="left", dx=4, fontSize=12, color=text_color).encode(
        text=alt.Text("Probability:Q", format=".0%"))
    return (bars + labels).properties(height=280).configure_axis(
        labelColor=text_color, titleColor=text_color, labelFontSize=12)


def bert_tokens(loaded: dict, text: str) -> int | None:
    """Number of BERT tokens in the text (None for the baseline, which reads everything)."""
    if loaded["kind"] != "bert":
        return None
    return len(loaded["tokenizer"](text, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------------------
# Example reports
# ---------------------------------------------------------------------------

def example_reports(path: str | Path = TEST_SPLIT, classes: list[str] | None = None, max_words: int = 400) -> dict:
    """A few test reports to try the app: for each class, the first test report
    with at most max_words words. Returns {display name: text}; empty if the
    data has not been prepared (python -m src.data)."""
    path = Path(path)
    if not path.exists():
        return {}
    test = pd.read_csv(path)
    classes = classes or sorted(test["label"].unique())
    examples = {}
    for label in classes:
        short = test[(test["label"] == label) & (test["text"].str.split().str.len() <= max_words)]
        if len(short):
            row = short.index[0]
            examples[f"{label} (test row {row})"] = short.loc[row, "text"]
    return examples
