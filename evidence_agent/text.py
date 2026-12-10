"""Text checks used by the Sceptic and the Investigator: quote overlap, numbers, unit-aware dose arithmetic and
second-hand detection. Pure code, no model, nothing specific to any drug."""
import re
import html

STOP = set("the a an and or of in on to for with by at from as is was were be been are this that these those "
           "it its into than then there their which who whom whose not no but also has have had".split())

STUDY_TYPES = ["randomised controlled trial", "controlled clinical trial", "uncontrolled clinical study",
               "pharmacokinetic study", "case report or series", "observational study", "review", "animal study",
               "in vitro study", "other"]
CONTROLLED = ("randomised controlled trial", "controlled clinical trial")


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))).strip()


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", str(text).lower()) if w not in STOP and len(w) > 1]


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?;])\s+", clean(text)) if s]


def overlap(quote, text):
    """Share of the quote's words found in the best window of 1-3 consecutive sentences of the text.
    Robust to small copying differences; a made-up sentence scores low."""
    q = set(words(quote))
    if not q:
        return 0.0
    sents = [set(words(s)) for s in sentences(text)] or [set(words(text))]
    best = 0.0
    for i in range(len(sents)):
        window = set()
        for j in range(i, min(i + 3, len(sents))):
            window |= sents[j]
            best = max(best, len(q & window) / len(q))
    return round(best, 2)


_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
          "seventeen eighteen nineteen").split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def numbers(text):
    """Numbers in a text, including spelled-out ones ('twenty-four' -> 24). Thousands separators are ignored."""
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(text or "").lower())
    found = set(re.findall(r"\d+(?:\.\d+)?", t))
    for m in re.finditer(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](one|two|three|four|five|six|seven|eight|nine))?\b", t):
        found.add(str(_TENS[m.group(1)] + (_UNITS.index(m.group(2)) if m.group(2) else 0)))
    for i, w in enumerate(_UNITS):
        if re.search(rf"\b{w}\b", t):
            found.add(str(i))
    return {f.rstrip("0").rstrip(".") if "." in f else f for f in found}


def to_num(x):
    try:
        return float(str(x).replace(",", "")) if x not in (None, "", "null") else None
    except ValueError:
        return None


# ---------- dose arithmetic (unit-aware) ----------
MASS_TO_MG = {"mg": 1, "milligram": 1, "g": 1000, "gm": 1000, "gram": 1000, "µg": 0.001, "μg": 0.001, "mcg": 0.001,
              "ug": 0.001, "microgram": 0.001, "ng": 1e-6, "nanogram": 1e-6}
_MASS_RE = re.compile(r"(?<![a-zµμ])(mg|milligrams?|g|gm|grams?|µg|μg|mcg|ug|micrograms?|ng|nanograms?)(?![a-z])", re.I)
_OTHER_UNIT_RE = re.compile(r"\b(iu|i\.u\.|units?|ml|millilit(?:re|er)s?|drops?|puffs?|mmol|meq)\b", re.I)
_PER_BODY_RE = re.compile(r"/\s*(kg|m2|m²)\b|\bper\s+(kg|kilogram|m2|square metre|square meter)", re.I)
_FREQ = [(r"\b(once|one time)s?\s+(a|per|each)?\s*day|\bonce daily\b|\bq\.?d\.?\b|\bo\.?d\.?\b|\bdaily\b", 1),
         (r"\b(twice|two times|2 times|2x)\s*(a|per|each|daily)?|\bb\.?i\.?d\.?\b", 2),
         (r"\b(three times|thrice|3 times|3x)\s*(a|per|each|daily)?|\bt\.?i\.?d\.?\b", 3),
         (r"\b(four times|4 times|4x)\s*(a|per|each|daily)?|\bq\.?i\.?d\.?\b", 4)]


def doses_per_day(text):
    """How many doses a day the written regimen states, as a set ({} if it doesn't say). 'every 6 hours' -> {4}."""
    t = str(text or "").lower()
    found = set()
    m = re.search(r"\b(?:every|q)\s*(\d+)\s*(?:h|hr|hrs|hours?)\b", t)
    if m and 0 < int(m.group(1)) <= 24:
        found.add(24 // int(m.group(1)))
    for pattern, k in _FREQ[1:]:
        if re.search(pattern, t):
            found.add(k)
    if not found and re.search(_FREQ[0][0], t):
        found.add(1)
    return found


def dose_arithmetic_ok(f):
    """Each mg/day value must follow from the written dose: a number in it x the factor of a mass unit written in it
    (mg 1, g 1000, µg 0.001) x the doses per day the text states (or 1-4 if it states none; 1 is always allowed,
    for doses written as a daily total). None = nothing to check: no mg/day given, or the dose is only in IU, units
    or mL. A per-kg dose turned into a total fails, because the Reader is told to leave those empty."""
    targets = [v for v in (f.get("dose_mg_per_day"), f.get("dose_mg_per_day_max")) if v is not None]
    if not targets:
        return None
    text = str(f.get("dose") or "")
    factors = set()
    for u in _MASS_RE.findall(text):
        key = u.lower()
        key = key if key in MASS_TO_MG else key.rstrip("s")
        factors.add(MASS_TO_MG.get(key, 1))
    if not factors:
        if _OTHER_UNIT_RE.search(text):
            return None
        factors = {1, 1000, 0.001}                       # no unit written: allow the usual mass units
    if _PER_BODY_RE.search(text):
        return False
    per_day = doses_per_day(text) or {1, 2, 3, 4}
    per_day = per_day | {1}
    nums = [float(x) for x in numbers(text)]
    ok = lambda t: any(abs(t - x * u * k) <= max(0.5 if u >= 1 else 0.0, 0.01 * x * u * k)
                       for x in nums for u in factors for k in per_day)
    return all(ok(t) for t in targets)


# ---------- second-hand results (v4.1) ----------
REVIEW_WORDS = re.compile(r"\b(review|overview|appraisal|meta-analys[ie]s|systematic search|we summari[sz]e|"
                          r"this article (discusses|summari[sz]es)|current evidence|state of the art|perspective)\b", re.I)
CITED_RESULT = re.compile(r"\b(a|an|one|another|previous|earlier|recent|prior)\s+(\w+\s+){0,3}(trial|study|studies|report)s?\s+"
                          r"(\w+\s+){0,4}(reported|showed|found|demonstrated|observed)\b|\b(has|have) been (reported|well tolerated|shown)\b", re.I)
CITATION_MARK = re.compile(r"\[\d+(?:[-–,]\s*\d+)*\]|\(\s*(?:refs?\.?\s*)?\d+(?:[-–,]\s*\d+)*\s*\)|\bet al\.?,? \(?\d{4}")


def is_second_hand(rec, f):
    """A fact is second-hand if the Reader says so, if the paper looks like a review (metadata, title or start of the
    abstract), or if the fact or its quote reports another study's result (wording, or a citation mark like [16])."""
    if f.get("first_hand") is False or f.get("study_type") == "review":
        return True
    if "Review" in str(rec.get("pub_types")):
        return True
    if REVIEW_WORDS.search(f"{rec.get('title') or ''} {(rec.get('abstract') or '')[:600]}"):
        return True
    text = f"{f.get('fact') or ''} {f.get('quote') or ''}"
    return bool(CITED_RESULT.search(text) or CITATION_MARK.search(str(f.get("quote") or "")))


# ---------- time windows stated in a question ----------
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
              "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "a hundred": 100, "a": 1, "a few": 3,
              "several": 5}
_N = r"(\d{1,3}|" + "|".join(sorted(map(re.escape, _NUM_WORDS), key=len, reverse=True)) + r")"
_Y = r"((?:18|19|20)\d\d)(?![\d.,]|\s*(?:mg|g|µg|mcg|ml|iu|units?|%|patients|subjects)\b)"


def _n(s):
    s = s.lower()
    return int(s) if s.isdigit() else _NUM_WORDS.get(s)


def time_window(text, year_now):
    """The publication years a question asks about, from what it says ('the last 50 years', 'since 1990',
    'between 1960 and 1980', 'in the 1970s', 'before 2000'). Returns [from_year, to_year, phrase] or None."""
    t = " " + str(text or "").lower() + " "
    m = re.search(r"\b(?:last|past|previous|recent)\s+" + _N + r"\s+(year|decade|century|centurie)s?\b", t)
    if m and _n(m.group(1)):
        span = _n(m.group(1)) * {"year": 1, "decade": 10, "century": 100, "centurie": 100}[m.group(2)]
        return [year_now - span, year_now, m.group(0).strip()]
    m = re.search(r"\b(?:last|past|previous)\s+(decade|century)\b", t)
    if m:
        span = 10 if m.group(1) == "decade" else 100
        return [year_now - span, year_now, m.group(0).strip()]
    m = re.search(r"\b(?:between|from)\s+" + _Y + r"\s*(?:and|to|until|-|–)\s*" + _Y + r"\b", t) or \
        re.search(r"\b" + _Y + r"\s*(?:-|–|to)\s*" + _Y + r"\b", t)
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return [a, b, m.group(0).strip()]
    m = re.search(r"\b(?:in\s+)?the\s+(?:early\s+|late\s+|mid\s+)?((?:18|19|20)\d0)['’]?s\b", t)
    if m:
        d = int(re.search(r"(?:18|19|20)\d\d", m.group(0)).group(0)) // 10 * 10
        return [d, d + 9, m.group(0).strip()]
    m = re.search(r"\b(?:since|after|from)\s+" + _Y + r"\b", t)
    if m:
        return [int(m.group(1)), year_now, m.group(0).strip()]
    m = re.search(r"\b(?:before|until|up to|prior to|pre-?)\s*" + _Y + r"\b", t)
    if m:
        return [1800, int(m.group(1)), m.group(0).strip()]
    return None


# ---------- rates and frequencies, for the consistency check ----------
_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_SCALE = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9}


def _f(x):
    return float(x.replace(",", ""))


def _kind(tail):
    """What a rate is counted per, from the words after it."""
    t = tail.lower()
    if re.search(r"person[- ]?days?|patient[- ]?days?|days? of (?:use|exposure)|per day", t):
        return "per person-day"
    if re.search(r"(?:person|patient)[- ]?(?:years?|yrs?)|per year|a year|annually|/year|per annum", t):
        return "per person-year"
    if re.search(r"week", t):
        return "per person-week"
    return "per person or exposure"


def rates(text):
    """Frequencies stated in a text, as (value as a proportion, what it is counted per, the words matched):
    '1:1439 prescriptions', '1 in 1,500', '1 case per 1431', '0.56 to 0.96 cases per million inhabitants per year',
    '0.46-1.63 per million person-days', '3 per 100,000', '2.5%'. Pure code; used to spot large disagreements."""
    t = str(text or "")
    out = []
    for m in re.finditer(r"\b1\s*(?::|in|case\s+(?:in|per)|per)\s*" + _NUM + r"\b(.{0,40})", t, re.I):
        n = _f(m.group(1))
        if n >= 10:
            out.append((1 / n, _kind(m.group(2)), m.group(0).strip()))
    rx = (_NUM + r"(?:\s*(?:-|–|to)\s*" + _NUM + r")?\s*(?:cases?|events?|episodes?)?\s*per\s+"
          r"(?:(100|1,?000|10,?000|100,?000|1,?000,?000)|(hundred|thousand|million|billion))\b(.{0,50})")
    for m in re.finditer(rx, t, re.I):
        scale = _f(m.group(3)) if m.group(3) else _SCALE[m.group(4).lower()]
        for g in (m.group(1), m.group(2)):
            if g:
                out.append((_f(g) / scale, _kind(m.group(5)), m.group(0).strip()))
    for m in re.finditer(_NUM + r"\s*%(.{0,40})", t):
        if re.search(r"incidence|risk|rate|frequency|of (?:patients|people|users|subjects|participants)|developed|occurred",
                     t[max(0, m.start() - 60):m.end() + 40], re.I):
            v = _f(m.group(1))
            if 0 < v <= 100:
                out.append((v / 100, "per person or exposure", m.group(0).strip()))
    return out


def spread(items):
    """Largest disagreement among comparable rates from DIFFERENT sources: {"ratio", "low", "high", "low_source",
    "high_source", "kind", "kinds"} or None. items: (source, text) pairs, or plain texts (each its own source).
    Each source gives one value per way of counting (the geometric middle of its rates, so a range stated inside one
    paper never counts as a disagreement), and rates are compared only with rates counted the same way."""
    per = {}
    for k, it in enumerate(items):
        src, t = it if isinstance(it, (tuple, list)) else (k, it)
        for v, kind, words_ in rates(t):
            if v > 0:
                per.setdefault((kind, src), []).append((v, words_))
    if not per:
        return None
    kinds = sorted({k for k, _ in per})
    best = None
    for kind in kinds:
        vals = []
        for (k, src), vs in per.items():
            if k == kind:
                mid = (min(v for v, _ in vs) * max(v for v, _ in vs)) ** 0.5
                vals.append((mid, src, vs[0][1]))
        if len({src for _, src, _ in vals}) >= 2:
            lo, hi = min(vals), max(vals)
            ratio = hi[0] / lo[0]
            if not best or ratio > best["ratio"]:
                best = {"ratio": ratio, "low": lo[2], "high": hi[2], "low_source": lo[1], "high_source": hi[1],
                        "kind": kind}
    return dict(best or {"ratio": None}, kinds=kinds)
