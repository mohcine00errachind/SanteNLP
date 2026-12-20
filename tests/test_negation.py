import pytest
import spacy

from src.negation import find_negation_cue, is_negation_cue, negation_cue_for_span


def cue(sentence: str, entity: str, window: int = 6):
    """Negation cue for `entity` in `sentence` (simple whitespace/punctuation split)."""
    nlp = spacy.blank("en")
    doc = nlp(sentence)
    ent = nlp(entity)
    for i in range(len(doc) - len(ent) + 1):
        if [t.text for t in doc[i:i + len(ent)]] == [t.text for t in ent]:
            return negation_cue_for_span(doc, i, i + len(ent), window)
    raise ValueError(f"{entity!r} not in {sentence!r}")


@pytest.mark.parametrize("sentence, entity, expected", [
    ("The patient has no fever.", "fever", "no"),
    ("She denies chest pain.", "chest pain", "denies"),
    ("He denied nausea.", "nausea", "denied"),
    ("Culture was negative for bacteremia.", "bacteremia", "negative for"),
    ("Discharged without antibiotics.", "antibiotics", "without"),
    ("There is no evidence of hemorrhage.", "hemorrhage", "no evidence of"),
    ("Not tender.", "tender", "not"),
    ("NO FEVER.", "FEVER", "no"),  # case does not matter
])
def test_negated(sentence, entity, expected):
    assert cue(sentence, entity) == expected


@pytest.mark.parametrize("sentence, entity", [
    ("The patient has fever.", "fever"),
    ("She reports chest pain.", "chest pain"),
    ("Started on antibiotics.", "antibiotics"),
])
def test_not_negated(sentence, entity):
    assert cue(sentence, entity) is None


def test_cue_covers_a_list_separated_by_commas():
    s = "He denies nausea, vomiting, or diarrhea."
    assert cue(s, "nausea") == "denies"
    assert cue(s, "vomiting") == "denies"
    assert cue(s, "diarrhea") == "denies"


def test_list_words_are_not_counted():
    # the MTSamples review-of-systems style: "any" and "or" would use up the window
    s = "The patient denies any nausea, any vomiting, any night sweats, any fevers or any chills."
    assert cue(s, "fevers") == "denies"
    assert cue(s, "chills") == "denies"


def test_word_count_restarts_at_each_comma():
    # the Gastro example: with a single 6-word window, heartbeat and cough were missed
    s = "The patient denies any shortness of breath, any chest pain, any irregular heartbeat or chronic cough."
    for entity in ["shortness of breath", "chest pain", "irregular heartbeat", "chronic cough"]:
        assert cue(s, entity) == "denies", entity
    # a clause break still ends the scope, however many commas came before
    assert cue("Denies fever, chills, nausea. Has cough.", "cough") is None
    # within one list item the window still applies
    assert cue("No history of recent travel or sick contacts and cough.", "cough") is None


def test_comma_followed_by_a_verb_ends_the_scope():
    # the Ob/Gyn example: the patient did have spotting
    s = "On assessment, noted no leak of fluid, did have some spotting."
    assert cue(s, "leak of fluid") == "no"
    assert cue(s, "spotting") is None
    assert cue("No fever, is in severe pain.", "pain") is None
    # a comma followed by a non-verb is still a list
    assert cue("Denies fever, chills, nausea.", "nausea") == "denies"


def test_known_limit_comma_with_other_verb():
    assert cue("No fever, developed a rash.", "rash") == "no"


def test_non_prefix():
    assert cue("The abdomen is soft and non-tender.", "tender") == "non-"
    assert cue("Abdomen soft, non tender.", "tender") == "non-"
    # only directly before the entity
    assert cue("A non-smoker with chest pain.", "chest pain") is None


def test_is_negation_cue():
    for text in ["denies", "Denies", "no", "NOT", "without", "negative for", "non"]:
        assert is_negation_cue(text), text
    for text in ["pain", "nausea", "denies pain", "nothing"]:
        assert not is_negation_cue(text), text


def test_and_followed_by_a_verb_ends_the_scope():
    # the ENT example: the patient is in stable condition, that is not negated
    s = "The patient tolerated the procedure without difficulty and was in stable condition."
    assert cue(s, "difficulty") == "without"
    assert cue(s, "stable condition") is None
    assert cue("No fever and is in severe pain.", "pain") is None
    assert cue("No rash or has had itching.", "itching") is None


def test_and_in_a_list_keeps_the_scope():
    s = "She denies nausea and vomiting."
    assert cue(s, "nausea") == "denies"
    assert cue(s, "vomiting") == "denies"
    assert cue("No fever or chills.", "chills") == "no"


def test_known_limit_and_without_verb_does_not_end_the_scope():
    assert cue("No fever and severe headache.", "headache") == "no"
    # only the listed verbs end the scope ("developed" is not one of them)
    assert cue("No fever and developed a rash.", "rash") == "no"


def test_clause_break_stops_the_cue():
    s = "No fever but severe headache."
    assert cue(s, "fever") == "no"
    assert cue(s, "headache") is None
    assert cue("No fever; headache since Monday.", "headache") is None
    assert cue("No fever. Headache since Monday.", "Headache") is None


def test_window_is_counted_in_words():
    s = "No history of recent travel or sick contacts and cough."
    assert cue(s, "cough", window=6) is None   # "no" is 10 words before
    assert cue(s, "cough", window=10) == "no"
    # punctuation is not counted as a word
    assert find_negation_cue(["no", ",", ",", ",", "big"], window=2) == "no"


def test_cue_after_the_entity_is_ignored():
    assert cue("Fever: no.", "Fever") is None


def test_pseudo_negations_are_not_cues():
    assert cue("No increase in pain.", "pain") is None
    assert cue("Risks include, but are not limited to, infection, bleeding.", "bleeding") is None
    # a real cue in the same scope still counts
    assert cue("Not limited to the knee, no swelling.", "swelling") == "no"


def test_word_containing_a_cue_is_not_a_cue():
    # "nothing" and "know" are not "no"/"not"
    assert cue("Nothing else to report about pain.", "pain") is None
    assert cue("We know she has pain.", "pain") is None
