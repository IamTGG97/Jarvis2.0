"""Decide when a spoken question is a web lookup, turn it into search words, and
turn search results into an honest spoken answer with sources.

No model is involved and nothing here touches the network (see
``web_search.py`` for that): the small local chat model would be slow and would
make things up, so answers are extracted verbatim from the results.

What counts as a lookup is deliberately narrow, so ordinary questions ("What is
the capital of France?") keep going to the local language model:

- price questions: "How much does the Sony WH-1000XM5 cost?", "price of ..."
- explicit requests: "Look up ...", "Search for ...", "Google ..."
- news, "who won ...", and release dates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from web_search import SearchResult

MAX_SOURCES = 4
MAX_PRICE_SITES = 3
SNIPPET_CHARS = 320


@dataclass(frozen=True)
class LookupIntent:
    kind: str  # "price" | "search" | "news"
    subject: str  # what the user is asking about, as spoken
    query: str  # the words to search for
    needs_item: bool = False  # "how much does this cost": no product was named
    reference: bool = False  # "look up X": prefer an encyclopedia result (Wikipedia, Britannica)
    hint: str = ""  # "winner" | "release": which snippet is most likely to hold the answer


# ------------------------------------------------------------- recognising ---

LEAD_IN = re.compile(
    r"^(?:(?:hey |ok |okay )?jarvis[, ]+)?(?:please )?(?:can you |could you |would you )?"
    r"(?:please )?(?:tell me |find out |let me know )?",
    re.IGNORECASE,
)

# The user asking about themselves or their own history is memory, not the web.
PERSONAL = re.compile(
    r"\b(?:did i|do i|have i|am i|i paid|i pay|i spent|i said|i told|i bought|"
    r"my (?:rent|salary|bill|budget|score|balance))\b"
)
MATH = re.compile(r"\d\s*(?:plus|minus|times|divided by|multiplied by|[+*/x×÷-])\s*\d|^how much is \d")

PRICE_QUESTION = re.compile(
    r"^how much (?:does|do|is|are|would|will|did)\s+(?P<rest>.+)$"
    r"|^(?:what(?:'s| is| are)|whats) (?:the )?(?:current |retail |average )?(?:price|prices|cost|costs)"
    r" (?:of|for)\s+(?P<rest2>.+)$"
    r"|^how (?:expensive|pricey) (?:is|are)\s+(?P<rest3>.+)$"
    r"|^how much (?P<rest6>.+?) (?:costs?|sells? for|goes? for)$"
    r"|^what does\s+(?P<rest4>.+?)\s+cost$"
    r"|^(?:price|prices|cost) (?:of|for)\s+(?P<rest5>.+)$"
)

EXPLICIT_SEARCH = re.compile(
    r"^(?:look up|lookup|google|search(?: the)?(?: web| internet| online)?(?: for| up)?"
    r"|find out about|find (?:me )?(?:info|information) (?:on|about))\s+(?P<q>.+)$"
)
NEWS = re.compile(
    r"^(?:what(?:'s| is) the )?(?:latest|current|recent|today's) news (?:about|on|for)\s+(?P<q>.+)$"
    r"|^news (?:about|on|for)\s+(?P<q2>.+)$"
)
WHO_WON = re.compile(r"^who (?:won|wins|is winning)\s+(?P<q>.+)$")
RELEASE = re.compile(
    r"^(?:what(?:'s| is) )?the release date (?:of|for)\s+(?P<q>.+)$"
    r"|^when (?:does|do|is|are|will)\s+(?P<q2>.+?)\s+(?:come out|release|launch|released|launched|coming out)$"
)

DEMONSTRATIVES = {"this", "that", "these", "those", "it", "them", "one", "this one", "that one"}
TRAILING_COST = re.compile(
    r"\s+(?:cost|costs|go for|goes for|sell for|sells for|retail for|run|runs)"
    r"(?:\s+(?:me|right now|today|these days|online|new|used|nowadays))*$"
)
LEADING_ARTICLE = re.compile(r"^(?:the|a|an)\s+")


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9$£€'+\-./ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .")


def _is_demonstrative(subject: str) -> bool:
    words = subject.split()
    if not words:
        return True
    if subject in DEMONSTRATIVES:
        return True
    # "my phone", "this phone": a thing the user is pointing at, with no model named.
    has_model_hint = any(any(ch.isdigit() for ch in w) for w in words)
    return words[0] in {"this", "that", "these", "those", "my", "it"} and not has_model_hint


def detect(question: str) -> LookupIntent | None:
    """The lookup this question asks for, or None if it is an ordinary question."""
    text = _normalize(question[:500])
    text = LEAD_IN.sub("", text, count=1)
    if not text or PERSONAL.search(text) or MATH.search(text):
        return None

    match = PRICE_QUESTION.match(text)
    if match:
        rest = next(g for g in match.groupdict().values() if g)
        subject = _price_subject(rest)
        needs_item = _is_demonstrative(subject)
        return LookupIntent("price", subject, _price_query(subject), needs_item)

    match = EXPLICIT_SEARCH.match(text)
    if match:
        subject = LEADING_ARTICLE.sub("", match.group("q").strip())
        # "look up the price of X" is still a price question.
        inner = PRICE_QUESTION.match(subject) or re.match(r"^(?:the )?(?:price|cost)s? (?:of|for) (?P<rest>.+)$", subject)
        if inner:
            subject = _price_subject(next(g for g in inner.groupdict().values() if g))
            return LookupIntent("price", subject, _price_query(subject), _is_demonstrative(subject))
        return LookupIntent("search", subject, subject, _is_demonstrative(subject), reference=True)

    match = NEWS.match(text)
    if match:
        subject = LEADING_ARTICLE.sub("", (match.group("q") or match.group("q2")).strip())
        return LookupIntent("news", subject, f"{subject} news", _is_demonstrative(subject))

    match = WHO_WON.match(text)
    if match:
        subject = match.group("q").strip()
        return LookupIntent("search", f"who won {subject}", f"who won {subject}", hint="winner")

    match = RELEASE.match(text)
    if match:
        subject = (match.group("q") or match.group("q2")).strip()
        subject = LEADING_ARTICLE.sub("", subject)
        return LookupIntent("search", f"the release date of {subject}", f"{subject} release date",
                            _is_demonstrative(subject), hint="release")
    return None


def _price_query(subject: str) -> str:
    """"iphone 15 pro" -> "iphone 15 pro price"; "the cost to fly to paris" is
    already a cost question."""
    return subject[4:] if subject.startswith("the cost ") else f"{subject} price"


def _price_subject(rest: str) -> str:
    rest = rest.strip()
    # "how much does it cost to fly to Paris" -> a cost question about a task
    task = re.match(r"^it (?:cost|costs) (?P<task>to .+)$", rest)
    if task:
        return f"the cost {task.group('task')}"
    rest = TRAILING_COST.sub("", rest).strip()
    return LEADING_ARTICLE.sub("", rest).strip()


# ----------------------------------------------------------------- prices ---

PRICE_RE = re.compile(r"(?<![\w.])(?:US\s?)?([$£€])\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d{1,2})?(?!\d)")

# Words just before a price that mean it is not "the price": a discount, a past
# or maximum price, a monthly plan, a shipping threshold...
BAD_CONTEXT = re.compile(
    r"\b(?:highest|lowest|average|avg|save|saves|saving|savings|off|discount|was|trade[- ]?in|"
    r"per month|a month|monthly|/mo|deposit|shipping|over|spend|reward|credit|gift card|up to|"
    r"previous|msrp was|reg\.?|regular)\b[^.]{0,12}$",
    re.IGNORECASE,
)
# ...and shortly after it: "$50 Switch 2 Bundle Discount" (real result), "$33 per
# month", "a $25 gift card".
BAD_AFTER = re.compile(
    r"\b(?:discount|rebate|coupon|savings?|save|off|per month|a month|monthly|gift card|reward|"
    r"credit|deposit|shipping|trade[- ]?in)\b|/\s?mo\b|/\s?month",
    re.IGNORECASE,
)
BAD_AFTER_WINDOW = 35
# "from $449.99 to $499.99": the first price is the old one (a price change) or
# one end of a range. Real result: Nintendo's own Switch 2 price notice.
PAIR_AFTER = re.compile(r"^\s*(?:to|->|→)\s*[$£€]\s?\d", re.IGNORECASE)
CHANGE_WORDS = re.compile(
    r"\b(?:revis\w*|increas\w*|rais\w*|hike\w*|drop\w*|cuts?|reduc\w*|lower\w*|chang\w*|"
    r"adjust\w*|rise|rising)\b",
    re.IGNORECASE,
)
STARTING = re.compile(r"(?:starts? at|starting at|starting from|from|as low as)\s*$", re.IGNORECASE)

SITE_NAMES = {
    "bestbuy.com": "Best Buy", "amazon.com": "Amazon", "ebay.com": "eBay", "walmart.com": "Walmart",
    "target.com": "Target", "apple.com": "Apple", "backmarket.com": "Back Market",
    "swappa.com": "Swappa", "howtogeek.com": "How-To Geek", "costco.com": "Costco",
    "macys.com": "Macy's", "newegg.com": "Newegg", "bhphotovideo.com": "B&H", "gsmarena.com": "GSMArena",
    "t-mobile.com": "T-Mobile", "verizon.com": "Verizon", "att.com": "AT&T", "samsung.com": "Samsung",
    "sony.com": "Sony", "wikipedia.org": "Wikipedia", "cnet.com": "CNET", "theverge.com": "The Verge",
    "pangoly.com": "Pangoly", "camelcamelcamel.com": "CamelCamelCamel", "nintendo.com": "Nintendo",
    "ign.com": "IGN", "espn.com": "ESPN", "britannica.com": "Britannica",
    "baseball-reference.com": "Baseball-Reference",
}


def site_name(site: str) -> str:
    """"www.bestbuy.com" -> "Best Buy"; unknown sites get their domain name."""
    host = site.lower()
    host = host[4:] if host.startswith("www.") else host
    parts = host.split(".")
    for size in (3, 2):
        key = ".".join(parts[-size:])
        if key in SITE_NAMES:
            return SITE_NAMES[key]
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


@dataclass(frozen=True)
class PriceMention:
    amount: float
    text: str  # as shown to the user: "$464" or "$169.99"
    site: str
    starting: bool
    url: str


def extract_prices(results: list[SearchResult]) -> list[PriceMention]:
    """Prices stated in result titles and summaries: the first usable one per
    site, in search order. Past, maximum, discount, range and monthly prices are
    skipped; for a price change ("from $449.99 to $499.99") the new price is used."""
    mentions: list[PriceMention] = []
    seen_sites: set[str] = set()
    for result in results:
        if result.site in seen_sites:
            continue
        text = f"{result.title}. {result.snippet}"
        changed = bool(CHANGE_WORDS.search(text))
        skip_next = False
        for match in PRICE_RE.finditer(text):
            if skip_next:
                skip_next = False
                continue
            if PAIR_AFTER.match(text[match.end():]):
                skip_next = not changed  # a range: neither end is "the price"
                continue
            before = text[max(0, match.start() - 40): match.start()]
            amount = float(match.group(2).replace(",", "") + (match.group(3) or ""))
            after = text[match.end(): match.end() + BAD_AFTER_WINDOW]
            if not 1 <= amount <= 100_000 or BAD_CONTEXT.search(before) or BAD_AFTER.search(after):
                continue
            shown = f"{match.group(1)}{match.group(2)}{match.group(3) or ''}"
            if shown.endswith(".00"):
                shown = shown[:-3]
            mentions.append(PriceMention(amount, shown, result.site, bool(STARTING.search(before)), result.url))
            seen_sites.add(result.site)
            break
    return mentions


# ---------------------------------------------------------------- answers ---

@dataclass
class WebAnswer:
    text: str
    sources: list[dict]
    confidence: str | None  # "medium" | "low" | None


def _source(result: SearchResult) -> dict:
    return {"title": result.title[:140], "url": result.url, "site": site_name(result.site)}


def _sources_for(results: list[SearchResult], prefer: list[str] | None = None) -> list[dict]:
    preferred = [r for r in results if prefer and r.url in prefer]
    rest = [r for r in results if r not in preferred]
    return [_source(r) for r in (preferred + rest)[:MAX_SOURCES]]


def compose_price_answer(intent: LookupIntent, results: list[SearchResult]) -> WebAnswer:
    if not results:
        return WebAnswer(
            f"I searched the web for {intent.subject} but didn't find anything.", [], None
        )
    mentions = extract_prices(results)[:MAX_PRICE_SITES]
    if not mentions:
        return WebAnswer(
            f"I searched the web for {intent.subject}, but none of the results showed a clear "
            "price. The links below may help.",
            _sources_for(results), "low",
        )
    parts = [
        f"{site_name(m.site)} lists it {'starting at' if m.starting else 'at'} {m.text}."
        for m in mentions
    ]
    amounts = [m.amount for m in mentions]
    far_apart = len(mentions) >= 2 and max(amounts) > 2 * min(amounts)
    text = f"Here's what I found online for {intent.subject}. " + " ".join(parts)
    if far_apart:
        text += " These prices differ a lot, so they may be for different models, bundles or conditions."
    text += (
        " These come from search result summaries, so they can be out of date and differ "
        "by seller, condition and storage size."
    )
    agree = len(mentions) >= 2 and max(amounts) <= 1.5 * min(amounts)
    return WebAnswer(text, _sources_for(results, [m.url for m in mentions]), "medium" if agree else "low")


def _tidy(text: str) -> str:
    """Make a search snippet read well aloud: drop pronunciation guides and the
    "ⓘ" info mark Wikipedia adds, and fix spacing left by removed markup
    ("Baseball 's" -> "Baseball's")."""
    text = re.sub(r"\((?=[^)]*[ⓘ/\u0250-\u02ff])[^)]*\)", " ", text)  # "(/ ˈaɪfəl / ⓘ EYE-fəl; ...)"
    text = text.replace("ⓘ", " ")
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    text = re.sub(r"\s+('s|’s)\b", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    return " ".join(text.split())


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text) if s]


def _trim(text: str, limit: int = SNIPPET_CHARS) -> str:
    text = " ".join(text.split())
    if text.endswith("..."):
        # DuckDuckGo cuts long summaries mid-sentence; drop the unfinished part.
        body = text[:-3].rstrip()
        end = max(body.rfind(". "), body.rfind("! "), body.rfind("? "))
        text = body[: end + 1] if end > 40 else body
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > 60 else cut.rstrip(" ,;:") + "..."


REFERENCE_SITES = ("wikipedia.org", "britannica.com")
# Words that suggest a snippet holds the answer. Strong ones state an outcome;
# "champion" is weak (a league champion is not the winner), and counts once.
WINNER_STRONG = {"won", "wins", "defeated", "defeats", "beat", "beats", "victory", "winner", "winners"}
WINNER_WEAK = {"champion", "champions"}
# "Los Angeles Dodgers over Toronto Blue Jays (4-3)": a result line.
OVER_PATTERN = re.compile(r"\b[A-Z][\w.'-]*(?: [A-Z][\w.'-]*)* over [A-Z]")
RELEASE_WORDS = {
    "release", "released", "releases", "launch", "launched", "launches", "available", "arrives",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
}
SUBJECT_STOP = {"who", "won", "the", "in", "of", "a", "an", "for", "and", "to", "is", "are", "on", "at",
                "release", "date"}


def _is_reference(site: str) -> bool:
    return any(site == s or site.endswith("." + s) for s in REFERENCE_SITES)


def _cue_score(intent: LookupIntent, text: str) -> int:
    """How strongly this text states a winner / a release date."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    if intent.hint == "winner":
        return (2 * len(WINNER_STRONG & words) + (1 if WINNER_WEAK & words else 0)
                + (2 if OVER_PATTERN.search(text) else 0))
    return len(RELEASE_WORDS & words) + (1 if re.search(r"\b20\d\d\b", text) else 0)


def _answer_score(intent: LookupIntent, result: SearchResult) -> int:
    """How likely this result's snippet answers a "who won" / "release date"
    question: question words in the title or snippet, plus cue words that must be
    in the snippet itself (it is the text that gets quoted; a page titled
    "Winners by Year" says nothing about who won in its summary)."""
    words = set(re.findall(r"[a-z0-9]+", f"{result.title} {result.snippet}".lower()))
    subject = {w for w in re.findall(r"[a-z0-9]+", intent.subject.lower()) if w not in SUBJECT_STOP}
    return len(subject & words) + _cue_score(intent, result.snippet)


def _pick_result(intent: LookupIntent, results: list[SearchResult]) -> SearchResult | None:
    candidates = [r for r in results if r.snippet]
    if not candidates:
        return None
    if intent.hint:
        best = max(range(len(candidates)), key=lambda i: (_answer_score(intent, candidates[i]), -i))
        return candidates[best]
    if intent.reference:
        for candidate in candidates:
            if _is_reference(candidate.site):
                return candidate
    return candidates[0]


def _excerpt(intent: LookupIntent, snippet: str) -> str:
    """The part of the snippet to quote. For "who won" / "release date" it is the
    sentence that states the answer, not just the first sentence."""
    text = _tidy(snippet)
    if intent.hint:
        sentences = _sentences(_trim(text, limit=len(text) + 1))
        if len(sentences) > 1:
            best = max(range(len(sentences)), key=lambda i: (_cue_score(intent, sentences[i]), -i))
            if _cue_score(intent, sentences[best]) > 0:
                return _trim(sentences[best])
    return _trim(text)

def compose_search_answer(intent: LookupIntent, results: list[SearchResult]) -> WebAnswer:
    if not results:
        return WebAnswer(f"I searched the web for {intent.subject} but didn't find anything.", [], None)
    chosen = _pick_result(intent, results)
    if chosen is None:
        return WebAnswer(
            f"I found results for {intent.subject}, but none had a summary. The links below may help.",
            _sources_for(results), "low",
        )
    lead = (
        f"The top news result is from {site_name(chosen.site)}:" if intent.kind == "news"
        else f"According to {site_name(chosen.site)}:"
    )
    confidence = "medium" if _is_reference(chosen.site) else "low"
    return WebAnswer(f"{lead} {_excerpt(intent, chosen.snippet)}", _sources_for(results, [chosen.url]), confidence)


def compose(intent: LookupIntent, results: list[SearchResult]) -> WebAnswer:
    if intent.kind == "price":
        return compose_price_answer(intent, results)
    return compose_search_answer(intent, results)


NEEDS_ITEM_TEXT = (
    "Which one do you mean? I can't tell what \"{word}\" is from here. Say the name or model, "
    "for example: how much does the iPhone 15 Pro cost?"
)


def needs_item_answer(intent: LookupIntent) -> str:
    word = intent.subject if intent.subject else "that"
    return NEEDS_ITEM_TEXT.format(word=word)
