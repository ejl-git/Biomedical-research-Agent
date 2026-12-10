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
    Different codes for the same language (ISO 639-2/B and /T, e.g. 'ger' and 'deu') are merged into one row.
    Slow answers are asked again (smaller sample, fewer at a time). Returns [] if Europe PMC couldn't be reached,
    so the caller can say so and offer a retry; a row never has a missing count ("sample_only" marks a language
    whose exact count failed: its number is the records seen in the sample)."""
    q = names_query(names)
    recs, hits = epmc_search(f"({q}) NOT LANG:eng", page_size=sample, timeout=deadline_s)
    if hits is None:
        recs, hits = epmc_search(f"({q}) NOT LANG:eng", page_size=min(sample, 100), timeout=deadline_s)
    if hits is None:
        return []
    seen = {}
    for r in recs:
        c = lang_key(r.get("language") or "")
        if c and c != "eng":
            seen[c] = seen.get(c, 0) + 1                  # 'ger' and 'deu' records count as one language
    codes = ["eng"] + sorted(seen)
    count = lambda c: epmc_count(f"({q}) AND {lang_query(c)}")
    counts = net.parallel(count, codes, deadline_s=deadline_s, workers=4)
    missing = [k for k, n in enumerate(counts) if n is None]
    if missing:
        for k, n in zip(missing, net.parallel(count, [codes[k] for k in missing], deadline_s=deadline_s, workers=2)):
            counts[k] = n
    if counts[0] is None:                                 # not even English could be counted: report a failure
        return []
    out = []
    for c, n in zip(codes, counts):
        if c == "eng" or n or seen.get(c):
            out.append({"code": c, "name": lang_name(c), "records": n if n is not None else seen[c],
                        "sample_only": n is None})
    return sorted(out, key=lambda x: x["name"].lower())


def literature_eras(names, window=None, max_eras=10, min_papers=10, deadline_s=60):
    """Eras cut from the compound's own publication record, a decade at a time: Europe PMC counts per decade (in
    parallel), limited to the question's years if it names them, else from the compound's earliest literature. Each
    decade with at least min_papers papers is its own era; sparser decades are merged into their neighbour, and at most max_eras eras are kept (the smallest
    neighbours are merged first). Returns (eras, decade counts); a general fallback if Europe PMC doesn't answer.
    Each era is [from_year, to_year, label]."""
    q = names_query(names)
    lo_year, hi_year = (int(window[0]), int(min(window[1], YEAR_NOW))) if window else (1800, YEAR_NOW)
    spans = [(1800, 1899)] + [(lo, min(lo + 9, YEAR_NOW)) for lo in range(1900, YEAR_NOW + 1, 10)]
    spans = [(max(a, lo_year), min(b, hi_year)) for a, b in spans if b >= lo_year and a <= hi_year]
    count = lambda sp: epmc_count(f"({q}) AND PUB_YEAR:[{sp[0]} TO {sp[1]}]")
    counts = net.parallel(count, spans, deadline_s=deadline_s, workers=4)
    missing = [k for k, c in enumerate(counts) if c is None]
    if missing:                                           # Europe PMC is often slow: ask again for the lost ones
        again = net.parallel(count, [spans[k] for k in missing], deadline_s=deadline_s, workers=2)
        for k, c in zip(missing, again):
            counts[k] = c
    if all(c is None for c in counts):
        # no counts at all: decades anyway (from 1950, with everything earlier as one era), never a few wide eras
        cuts = [[1800, 1949]] + [[lo, lo + 9] for lo in range(1950, 2020, 10)] + [[2020, 2100]]
        eras = [[max(a, lo_year), b if b == 2100 else min(b, hi_year)] for a, b in cuts if b >= lo_year and a <= hi_year]
        return [[a, b, era_label(a, b, k == 0 and not window, k == len(eras) - 1)] for k, (a, b) in enumerate(eras)], None
    # a decade whose count is still missing is kept as its own era (it may hold papers)
    decades = [[lo, hi, n] for (lo, hi), n in zip(spans, counts)]
    while decades and not decades[0][2]:                  # start at the compound's first decade in print
        decades.pop(0)
    decades = [[lo, hi, min_papers if n is None else n] for lo, hi, n in decades]
    total = sum(n for _, _, n in decades)
    if not total:
        return [[lo_year if window else 1800, 2100, "all years"]], []
    eras = [list(d) for d in decades]
    floor = min_papers                                    # a decade with fewer papers joins its neighbour
    k = 0
    while k < len(eras) - 1:                              # sparse decades join the next one
        if eras[k][2] < floor:
            eras[k + 1] = [eras[k][0], eras[k + 1][1], eras[k][2] + eras[k + 1][2]]
            eras.pop(k)
        else:
            k += 1
    if len(eras) > 1 and eras[-1][2] < floor:             # a sparse last decade joins the one before
        eras[-2] = [eras[-2][0], eras[-1][1], eras[-2][2] + eras[-1][2]]
        eras.pop()
    while len(eras) > max_eras:                           # too many: merge the smallest neighbouring pair
        k = min(range(len(eras) - 1), key=lambda i: eras[i][2] + eras[i + 1][2])
        eras[k:k + 2] = [[eras[k][0], eras[k + 1][1], eras[k][2] + eras[k + 1][2]]]
    out = []
    for j, (lo, hi, _) in enumerate(eras):
        first, last = j == 0, j == len(eras) - 1
        lo2 = (lo_year if window else 1800) if first else lo
        hi2 = 2100 if last else hi
        out.append([lo2, hi2, era_label(lo, hi, first and not window, last)])
    return out, [list(d) for d in decades]


def era_label(lo, hi, open_start=False, open_end=False):
    """'1970s', '1950-1969', 'up to 1969', '2020 onwards'."""
    if open_start and not open_end:
        return f"up to {hi}"
    if open_end and not open_start:
        return f"{lo} onwards" if hi - lo >= 9 or hi >= YEAR_NOW else f"{lo}-{hi}"
    if lo % 10 == 0 and hi == lo + 9:
        return f"{lo}s"
    return f"{lo}-{hi}"
