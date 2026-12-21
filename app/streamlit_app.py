"""SantéNLP demo: paste a medical report, see its entities and predicted specialty.

Run: streamlit run app/streamlit_app.py
All the logic is in src/predict.py and src/negation.py; this file is only the UI.
"""

import sys
from pathlib import Path

# "streamlit run app/streamlit_app.py" puts app/ on the path, not the project
# root: add it so that "import src..." works.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from spacy import displacy  # noqa: E402

from src.predict import (  # noqa: E402
    ENTITY_COLORS,
    bert_tokens,
    displacy_data,
    example_reports,
    extract_entities,
    load_ner,
    load_specialty_model,
    probability_chart,
    predict_specialty,
)

st.set_page_config(page_title="SantéNLP", page_icon="🩺", layout="wide")


# Models are loaded once per server process, not on every click.
@st.cache_resource(show_spinner="Loading the NER model...")
def get_ner():
    return load_ner()


@st.cache_resource(show_spinner="Loading the specialty classifier...")
def get_classifier():
    return load_specialty_model()


@st.cache_data
def get_examples():
    return example_reports()


# --- Header and warning ------------------------------------------------------
st.title("🩺 SantéNLP")
st.caption("Medical entity extraction and specialty classification for English medical reports.")
st.error(
    "**Not for clinical use.** This is an academic project trained on public sample "
    "reports. Its predictions are often wrong and must never be used for diagnosis, "
    "treatment or any decision about a patient. Do not paste real patient data."
)

# --- About (sidebar) ---------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.markdown(
        """
**Specialty** (8 classes, MTSamples test set, 193 reports, macro-F1):
- TF-IDF + logistic regression: 0.940 ± 0.003 (5 seeds)
- Bio_ClinicalBERT `head`: **0.968 ± 0.002** (5 seeds)

BERT is better on every seed (about 6 more reports right), but with only
193 test reports the gain is not statistically significant. Its most common
error: Urology reports predicted as Gastroenterology.

BERT reads only the **first 510 tokens** of a report.

**Entities** (MACCROBAT test set, exact-match macro-F1):
- Dictionary baseline: 0.580
- spaCy NER + word vectors (used here): **0.602 ± 0.005**

About 7 in 10 predicted entities are correct, and about half the true
entities are missed, especially drug and procedure lists. The model was
trained on published case reports, not dictated notes.

**Negation** is a simple rule: a cue such as *no*, *denies*,
*negative for* or *without* up to 6 words before the entity, in the same
clause (words like "and was" or ", did" start a new clause). It misses some cases
and over-flags others: *no fever and severe headache* negates both, and so
does *no fever and developed a rash* (only a few verbs are known).

Data: MTSamples (public sample transcriptions) and MACCROBAT (CC BY 4.0).
Details and full results in the project README.
"""
    )

# --- Input -------------------------------------------------------------------
examples = get_examples()
OWN = "Paste my own report"
choice = st.selectbox(
    "Report",
    [OWN] + list(examples),
    help="Examples come from the MTSamples test split (public sample reports). "
         "The name shows the true specialty.",
)
text = st.text_area(
    "Report text",
    value="" if choice == OWN else examples[choice],
    height=220,
    placeholder="Paste an English medical report here...",
    key=f"text_{choice}",  # new key per choice, so picking an example replaces the text
)
if not examples:
    st.caption("No example reports: run `python -m src.data --config configs/data.yaml` to prepare the data.")

if not st.button("Analyze", type="primary", disabled=not text.strip()):
    st.stop()

# --- Results -------------------------------------------------------------------
left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Entities")
    entities = extract_entities(get_ner(), text)
    html = displacy.render(displacy_data(text, entities), style="ent", manual=True,
                           options={"colors": ENTITY_COLORS})
    st.html(f'<div style="max-height:520px; overflow-y:auto; line-height:2.2">{html}</div>')

    found = [e for e in entities if not e["negated"]]
    negated = [e for e in entities if e["negated"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Symptoms", sum(e["label"] == "SYMPTOM" for e in found))
    c2.metric("Treatments", sum(e["label"] == "TREATMENT" for e in found))
    c3.metric("Negated", len(negated))

    st.markdown("**Negated entities** (shown in grey above)")
    if negated:
        st.dataframe(
            pd.DataFrame([{"Entity": e["text"], "Type": e["label"], "Negation cue": e["cue"]} for e in negated]),
            hide_index=True, width="stretch",
        )
    else:
        st.caption("None found.")

with right:
    st.subheader("Specialty")
    loaded = get_classifier()
    if loaded["kind"] == "baseline":
        st.warning(
            "The BERT model was not found in `models/bert_specialty/head`, "
            "so this prediction comes from the **TF-IDF + logistic regression baseline**."
        )
    probs = predict_specialty(loaded, text)
    st.metric("Predicted specialty", probs.index[0], f"{probs.iloc[0]:.0%} probability", delta_color="off")

    # Labels in the text color of the current theme, so they read in light and dark mode
    st.altair_chart(probability_chart(probs, dark=st.context.theme.type == "dark"), width="stretch")

    st.caption(f"Model: {loaded['name']}.")
    n_tokens = bert_tokens(loaded, text)
    if n_tokens and n_tokens > 510:
        st.caption(f"This report has {n_tokens} tokens: BERT read only the first 510.")
