"""Rule-based negation: is an entity negated ("no fever", "denies nausea")?

The NER models tag "nausea" in "no nausea" because MACCROBAT annotates
negated symptoms too. This module flags such entities with a simple rule
(in the spirit of NegEx):

  An entity is negated if a negation cue ("no", "denies", "negative for", ...)
  appears at most `window` words before it, with no clause break in between.

Clause breaks (".", ";", ":", "but", "however", ...) stop the search, so in
"no fever but severe headache" only "fever" is negated. Commas do NOT stop it,
so the cue covers a whole list: "denies nausea, vomiting, or diarrhea". The
word count restarts at each comma, so every list item gets its own window and
long lists stay covered: "denies any shortness of breath, any chest pain,
any irregular heartbeat or chronic cough" negates all four.

"non" directly before the entity ("non-tender") is also a cue.

"and", "or" or a comma followed by a verb ("was", "is", "has", "did", ...)
start a new clause, so in "tolerated the procedure without difficulty and was
in stable condition" only "difficulty" is negated, and in "noted no leak of
fluid, did have some spotting" "spotting" is not negated, while "denies
nausea and vomiting" still negates both.

A few pseudo-negations ("not limited to", "no increase") are skipped.

Known limits (it is a rule, not a model): no double negation ("not without
pain"), only the pseudo-negations listed below are known, cues after the
entity ("fever: none") are not handled, and "and" without a following verb
does not end the scope ("no fever and severe headache" negates both). Since
the count restarts at commas, a cue reaches as far as a comma-separated list
goes, until a clause break or a comma followed by a listed verb: "no fever,
developed a rash" still negates "rash".
"""

# Cues as lists of lowercase words; multi-word cues are matched in order.
NEGATION_CUES = [
    ["no"], ["not"], ["without"], ["denies"], ["denied"], ["deny"], ["never"],
    ["negative", "for"], ["free", "of"], ["absence", "of"], ["no", "evidence", "of"],
    ["no", "signs", "of"], ["ruled", "out"], ["rules", "out"],
]

# Pseudo-negations: they start with a cue but do not negate what follows
# ("risks include, but are not limited to, bleeding" - bleeding is a risk).
PSEUDO_NEGATIONS = [
    ["not", "limited", "to"], ["not", "only"], ["no", "increase"], ["no", "change"],
]

# Words or punctuation that end the scope of a cue
CLAUSE_BREAKS = {".", ";", ":", "!", "?", "but", "however", "although", "though", "except", "apart", "aside"}

DEFAULT_WINDOW = 6  # words (punctuation and LIST_WORDS are not counted)

# Words that join the items of a list. They are not counted in the window, so
# "denies any nausea, any vomiting, any fevers or any chills" reaches "chills".
LIST_WORDS = {"any", "or", "and", "nor"}

# "and" / "or" / "," followed by one of these verbs starts a new clause, which ends the scope:
# "without difficulty and was in stable condition" -> "stable condition" is not negated;
# "noted no leak of fluid, did have some spotting" -> "spotting" is not negated.
CLAUSE_CONJUNCTIONS = {"and", "or", ","}
CLAUSE_VERBS = {"was", "were", "is", "are", "has", "had", "have", "did", "does",
                "remains", "remained", "became", "becomes"}


def find_negation_cue(words_before: list[str], window: int = DEFAULT_WINDOW) -> str | None:
    """Return the negation cue that covers an entity, or None.

    words_before: the tokens before the entity, in order (any case).
    Only the last `window` words are searched, stopping at a clause break.
    """
    # Keep the tokens of the same clause, going backwards from the entity
    scope = []
    n_words = 0
    next_word = None  # the word that follows `tok` in reading order
    for token in reversed(words_before):
        tok = token.lower()
        if tok in CLAUSE_BREAKS:
            break
        if tok in CLAUSE_CONJUNCTIONS and next_word in CLAUSE_VERBS:  # "... and was ...", "..., did ..."
            break
        if tok == ",":  # a new list item: its words get their own window
            n_words = 0
        is_word = any(ch.isalnum() for ch in tok)
        if is_word and tok not in LIST_WORDS:  # a counted word
            if n_words == window:
                break
            n_words += 1
        if is_word:
            next_word = tok
        scope.append(tok)
    scope.reverse()  # back to reading order

    def starts_pseudo(i: int) -> bool:
        return any(scope[i:i + len(p)] == p for p in PSEUDO_NEGATIONS)

    # Is a cue anywhere in the scope? Longest cues first ("no evidence of" before "no").
    for cue in sorted(NEGATION_CUES, key=len, reverse=True):
        for i in range(len(scope) - len(cue) + 1):
            if scope[i:i + len(cue)] == cue and not starts_pseudo(i):
                return " ".join(cue)
    return None


def negation_cue_for_span(doc, start: int, end: int, window: int = DEFAULT_WINDOW) -> str | None:
    """Negation cue for the span doc[start:end] (spaCy token indices), or None.

    The search stays inside the entity's sentence when the doc has sentence
    boundaries; otherwise clause breaks ("." etc.) do the same job.
    """
    first = doc[start].sent.start if doc.has_annotation("SENT_START") else 0
    before = [t.text.lower() for t in doc[first:start]]
    # "non-tender" is split into "non", "-", "tender": "non" right before the entity negates it
    if before[-1:] == ["non"] or before[-2:] == ["non", "-"]:
        return "non-"
    return find_negation_cue(before, window)


def is_negation_cue(text: str) -> bool:
    """True if the text is itself a negation cue ("denies", "no", "negative for"...).

    The NER model sometimes tags "denies" as a SYMPTOM: such entities are dropped.
    """
    cues = {" ".join(c) for c in NEGATION_CUES} | {"non", "non-"}
    return " ".join(text.lower().split()) in cues
