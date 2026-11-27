"""Recognize a user telling Jarvis a plain fact about themselves ("My dog is
named Biscuit", "I drink black coffee every morning") and acknowledge it
without calling the language model.

Why: on a fresh conversation, qwen2.5:1.5b answered new facts with "You told me
you have a dog named Biscuit." or "You mentioned that..." (4 of 6 test
statements, even though nothing had been said before) and sometimes invented
unrelated questions ("What do you like most about your job?"). It also costs
20-30 s on this laptop to load the model just to say "ok". The turn is still
saved (see main._answer), so the fact can be recalled later; the reply
"I'll remember that" is true whenever this function's answer is returned,
because a failed save fails the whole request.

The detector is deliberately conservative: anything that looks like a question,
a request, a state of the moment ("I'm tired"), or that mentions other people
speaking ("we", "us") returns None and goes to the language model as before.
"""

from __future__ import annotations

import re

MAX_WORDS = 30
LONG_STATEMENT_WORDS = 20

# "Remember that ..." style lead-ins are stripped before checking the fact.
LEAD_IN = re.compile(
    r"^(?:(?:please|hey jarvis|jarvis)[, ]+)*"
    r"(?:(?:please )?remember that|note that|keep in mind that|don't forget that|"
    r"for the record)[, ]+",
    re.IGNORECASE,
)

# A fact about the user: "my X is/are/was ...", or "I <verb> ...".
FACT_OPENERS = re.compile(
    r"^(?:"
    r"my [a-z][a-z' -]{0,40}? (?:is|are|was|were|name is|names are)\b"
    r"|my [a-z][a-z' -]{0,40}?'s [a-z][a-z' -]{0,30}? (?:is|are|was|were)\b"
    r"|i (?:have|had|got|own|live|work|study|go to|like|love|hate|prefer|enjoy|play|"
    r"drink|eat|speak|drive|use|grew up|was born|usually|always|never|often)\b"
    r"|i've (?:got|had|been)\b"
    r")",
    re.IGNORECASE,
)

# "I'm a student", "I am 20", "I'm from Chicago": only these complements count
# as facts. "I'm tired / ready / back / hungry" are moods or chatter, not
# something to store, so they are left to the language model.
BE_FACT = re.compile(
    r"^(?:i am|i'm|im) (?:an? |the |\d|from |allergic to |studying |working |learning |"
    r"majoring |left-?handed|right-?handed|vegan|vegetarian|originally |in (?:college|school|"
    r"high school|my (?:first|second|third|fourth|senior|junior|sophomore|freshman)))",
    re.IGNORECASE,
)

# Anything that makes it a question or a request, or something the user wants
# done now, rather than information to keep.
NOT_A_STATEMENT = re.compile(
    r"\b(?:what|who|whom|whose|where|when|why|how|which|can you|could you|would you|will you|"
    r"do you|did you|are you|is it|tell me|show me|remind me|help me|let me know|please|"
    r"find|search|look up|check|explain|describe|do i|did i|am i|should i|can i|could i|"
    r"want|need|wanna|would like|trying|wondering|hoping|going to|gonna|if)\b"
    r"|\b(?:we|us|our|ours)\b",
    re.IGNORECASE,
)

_SWAPS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bi'm\b|\bim\b", re.IGNORECASE), "you're"),
    (re.compile(r"\bi've\b", re.IGNORECASE), "you've"),
    (re.compile(r"\bi'll\b", re.IGNORECASE), "you'll"),
    (re.compile(r"\bi'd\b", re.IGNORECASE), "you'd"),
    (re.compile(r"\bi am\b", re.IGNORECASE), "you are"),
    (re.compile(r"\bi was\b", re.IGNORECASE), "you were"),
    (re.compile(r"\bmyself\b", re.IGNORECASE), "yourself"),
    (re.compile(r"\bmine\b", re.IGNORECASE), "yours"),
    (re.compile(r"\bmy\b", re.IGNORECASE), "your"),
    (re.compile(r"\bme\b", re.IGNORECASE), "you"),
    (re.compile(r"\bi\b", re.IGNORECASE), "you"),
]


def _clean(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def _fact_text(transcript: str) -> str | None:
    """The fact the user stated (lead-in removed), or None if this is not a
    plain first-person statement."""
    text = _clean(transcript)
    if not text or "?" in text:
        return None
    text = LEAD_IN.sub("", text, count=1)
    if not text or len(text.split()) > MAX_WORDS:
        return None
    if NOT_A_STATEMENT.search(text):
        return None
    if FACT_OPENERS.match(text) or BE_FACT.match(text):
        return text
    return None


def is_statement(transcript: str) -> bool:
    return _fact_text(transcript) is not None


def _to_second_person(fact: str) -> str:
    for pattern, replacement in _SWAPS:
        fact = pattern.sub(replacement, fact)
    fact = fact.rstrip(" .!;,")
    # The fact starts a new clause after "Got it,", so it reads better lowercase.
    return fact[:1].lower() + fact[1:]


def acknowledge(transcript: str) -> str | None:
    """A short spoken acknowledgement of a stated fact, or None when the
    transcript is not a plain statement (then the language model answers)."""
    fact = _fact_text(transcript)
    if fact is None:
        return None
    if len(fact.split()) > LONG_STATEMENT_WORDS:
        return "Got it. I'll remember that."
    return f"Got it, {_to_second_person(fact)}. I'll remember that."
