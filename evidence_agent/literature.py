"""What the compound's literature looks like in Europe PMC: which languages it is written in, and when it was
published (so the Scout's eras follow the compound's own history). Counts only, run in parallel, with time limits."""
from . import net
from .sources import epmc_search, epmc_count, names_query, YEAR_NOW

try:
    import pycountry                     # the full ISO 639 table
except ImportError:                      # pragma: no cover
    pycountry = None


def lang_name(code):
    """ISO 639 code -> English name. Europe PMC uses ISO 639-2/B ('fre', 'ger', 'chi'); 639-2/T and 639-1 work too."""
    c = str(code or "eng").strip().lower()
    if c in ("", "en", "eng", "english"):
        return "English"
    if pycountry is not None:
        for field in ("alpha_3", "bibliographic", "alpha_2"):
            try:
                found = pycountry.languages.get(**{field: c})
            except (KeyError, LookupError):
                found = None
            if found is not None:
                return found.name
    return c


def _lang(code):
    c = str(code or "").strip().lower()
    if pycountry is None or not c:
        return None
    for field in ("alpha_3", "bibliographic", "alpha_2"):
        try:
            found = pycountry.languages.get(**{field: c})
        except (KeyError, LookupError):
            found = None
        if found is not None:
            return found
    return None


def lang_key(code):
    """One code per language, whichever form a record uses: 'ger' and 'deu' are both German -> 'deu';
    'fre'/'fra' -> 'fra', 'chi'/'zho' -> 'zho'. English is always 'eng'."""
    c = str(code or "eng").strip().lower()
    if c in ("", "en", "eng", "english"):
        return "eng"
    found = _lang(c)
    return found.alpha_3 if found is not None else c


def lang_codes(code):
    """Every three-letter code Europe PMC may use for this language (bibliographic and terminology forms)."""
    key = lang_key(code)
    found = _lang(key)
    codes = {key, str(code or "").strip().lower()}
    if found is not None:
        codes |= {getattr(found, "alpha_3", key), getattr(found, "bibliographic", key)}
    return sorted(c for c in codes if c and len(c) == 3)


def lang_query(code):
    """Europe PMC filter for one language, all its codes: '(LANG:deu OR LANG:ger)'."""
    cs = lang_codes(code)
    return f"LANG:{cs[0]}" if len(cs) == 1 else "(" + " OR ".join(f"LANG:{c}" for c in cs) + ")"


def detect_languages(names, sample=300, deadline_s=60):
    """Every language the compound's papers are written in, with Europe PMC record counts, in alphabetical order.
    A sample of the non-English records shows which languages occur; each is then counted exactly (in parallel).
    Different codes for the same language (ISO 639-2/B and /T, e.g. 'ger' and 'deu') are merged into one row."""
    q = names_query(names)
    recs, _ = epmc_search(f"({q}) NOT LANG:eng", page_size=sample, timeout=deadline_s)
    seen = {}
    for r in recs:
        c = lang_key(r.get("language") or "")
        if c and c != "eng":
            seen[c] = seen.get(c, 0) + 1                  # 'ger' and 'deu' records count as one language
    codes = ["eng"] + sorted(seen)
    counts = net.parallel(lambda c: epmc_count(f"({q}) AND {lang_query(c)}"), codes, deadline_s=deadline_s)
    out = []
    for c, n in zip(codes, counts):
        n = n if n is not None else seen.get(c)
        if c == "eng" or n:
            out.append({"code": c, "name": lang_name(c), "records": n})
    return sorted(out, key=lambda x: x["name"].lower())


def literature_eras(names, parts=4, deadline_s=60):
    """Eras cut from the compound's own publication record: Europe PMC counts per decade (in parallel), grouped into
    up to `parts` eras with about the same number of papers each. Returns (eras, decade counts); a general fallback
    if Europe PMC doesn't answer. Each era is [from_year, to_year, label]."""
    q = names_query(names)
    spans = [(1800, 1899)] + [(lo, min(lo + 9, YEAR_NOW)) for lo in range(1900, YEAR_NOW + 1, 10)]
    counts = net.parallel(lambda s: epmc_count(f"({q}) AND PUB_YEAR:[{s[0]} TO {s[1]}]"), spans, deadline_s=deadline_s)
    if sum(c is None for c in counts) > 2 or all(not c for c in counts):    # one or two lost counts don't matter
        return [[1800, 1969, "up to 1969"], [1970, 1994, "1970-1994"], [1995, 2019, "1995-2019"],
                [2020, 2100, "2020 onwards"]], None
    decades = [(lo, hi, n or 0) for (lo, hi), n in zip(spans, counts)]
    while decades and decades[0][2] == 0:                 # start at the compound's first decade in print
        decades.pop(0)
    total = sum(n for _, _, n in decades)
    if not total:
        return [[1800, 2100, "all years"]], []
    cuts, cur_lo, acc, k = [], decades[0][0], 0, 1
    for i, (lo, hi, n) in enumerate(decades):
        acc += n
        if k < parts and acc >= total * k / parts and i < len(decades) - 1:
            cuts.append([cur_lo, hi])
            cur_lo = decades[i + 1][0]
            while k < parts and acc >= total * k / parts:   # one busy decade can fill several shares
                k += 1
    cuts.append([cur_lo, decades[-1][1]])
    eras = []
    for j, (lo, hi) in enumerate(cuts):
        label = f"up to {hi}" if j == 0 and len(cuts) > 1 else f"{lo} onwards" if j == len(cuts) - 1 else f"{lo}-{hi}"
        eras.append([1800 if j == 0 else lo, 2100 if j == len(cuts) - 1 else hi, label])
    return eras, [list(d) for d in decades]
