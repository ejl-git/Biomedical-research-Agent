"""HTML for the answer cards and the briefing (used by the app and the notebook). Inline styles only."""
import html as _html
import re

TD = 'style="padding:5px 8px;border-top:1px solid #e3e3e3;vertical-align:top;text-align:left"'
TH = 'style="padding:5px 8px;text-align:left;font-size:11px;color:#555;border-bottom:1px solid #ccc"'
CONF_COLOUR = {"high": ("#ffffff", "#2e7d32"), "moderate": ("#7a4b00", "#ffe8b3"), "low": ("#ffffff", "#c62828")}


def e(s):
    return _html.escape(str(s if s is not None else ""))


def citation(rec):
    """Full citation in the form a library request form asks for."""
    vol = f";{rec['volume']}" if rec.get("volume") else ""
    iss = f"({rec['issue']})" if rec.get("issue") else ""
    pages = f":{rec['pages']}" if rec.get("pages") else ""
    ids = "  ".join(x for x in [f"PMID: {rec['pmid']}" if rec.get("pmid") else "", f"DOI: {rec['doi']}" if rec.get("doi") else "",
                                f"ISSN: {rec['issn']}" if rec.get("issn") else ""] if x)
    return (f"{rec.get('authors') or 'Unknown authors'} {rec.get('title', '')} "
            f"{rec.get('journal_abbrev') or rec.get('journal') or ''}. {rec.get('year', '')}{vol}{iss}{pages}. {ids}").strip()


def short_cite(rec):
    """'Doe 1990': the first author's surname and the year, for naming a source in a sentence."""
    first = re.split(r"[,;]", str(rec.get("authors") or ""))[0].strip()
    surname = first.split()[0] if first else (str(rec.get("title") or "untitled")[:30] + "…")
    return f"{surname} {rec.get('year') or ''}".strip()


def reading_level(rec):
    if rec.get("expert_translated"):
        return "expert translation"
    if rec.get("text"):
        return "full text"
    return "abstract only" if rec.get("abstract") else "title only"


def table(headers, rows):
    return ('<table style="border-collapse:collapse;width:100%;font-size:12px;color:#1f2328;margin:6px 0 4px">'
            + "<tr>" + "".join(f"<th {TH}>{h}</th>" for h in headers) + "</tr>"
            + "".join("<tr>" + "".join(f"<td {TD}>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def mgday(f):
    lo, hi = f.get("dose_mg_per_day"), f.get("dose_mg_per_day_max") or f.get("dose_mg_per_day")
    return f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"


MARK = {"met": ("✓", "#2e7d32"), "unmet": ("✗", "#c62828"), "unknown": ("?", "#8a5a00"), "n/a": ("–", "#777")}


def criteria_html(criteria, size_text="", thresholds=None):
    """The confidence criteria as a small met / unmet checklist, so the reader sees why."""
    if not criteria:
        return ""
    items = "".join(f'<span style="display:inline-block;margin:0 12px 2px 0;white-space:nowrap" title="{e(c["detail"])}">'
                    f'<b style="color:{MARK[c["status"]][1]}">{MARK[c["status"]][0]}</b> {e(c["name"])}: '
                    f'<span style="color:#555">{e(c["detail"])}</span></span>' for c in criteria)
    names = {"human": "people", "animal": "animals"}
    th = ", ".join(f"{names.get(k, k)} {v}" for k, v in (thresholds or {}).items())
    return ('<div style="font-size:11px;margin:2px 0 6px;line-height:1.6">'
            + (f'<b>Evidence:</b> {e(size_text)}<br>' if size_text else "") + f'{items}<br><span style="color:#777">Confidence '
            "starts high with a controlled study, moderate with two or more independent studies, otherwise low; each "
            "✗ for size, consistency, directness or full text lowers it one level. ? is unknown and doesn't count against it."
            + (f" Smallest adequate study: {e(th)} (adjustable defaults in the run settings)." if th else "") + "</span></div>")


def briefing_html(state):
    """The briefing: per question a cited answer, confidence, the evidence table, what's missing and what changed."""
    B = state.get("briefing")
    if not B:
        return "<i>No briefing yet.</i>"
    recs, L = state["records"], state["ledger"]
    prev = state["history"][-1] if state.get("history") else None
    cite = {}
    cnum = lambda rid: cite.setdefault(rid, len(cite) + 1)
    sections = []
    for key, a in B["answers"].items():
        fg, bg = CONF_COLOUR.get(a["confidence"], CONF_COLOUR["low"])
        old_ids = set(prev["answers"].get(key, {}).get("fact_ids", [])) if prev else None
        pts = ""
        for p in a["points"]:
            f = L.get(p["fact"])
            if not f:
                continue
            tag = (' <span style="color:#c62828;font-size:11px">(challenged: ' + e("; ".join(f["major_issues"])) + ")</span>"
                   if f["status"] == "challenged" else "")
            new = (' <span style="color:#1565c0;font-size:11px;font-weight:600">NEW</span>'
                   if old_ids is not None and p["fact"] not in old_ids else "")
            pts += f'<li style="margin:3px 0">{e(p["text"])} <b>[{cnum(f["paper"])}]</b>{tag}{new}</li>'
        facts = [(fid, f) for fid, f in L.items() if f["question"] == key and f["status"] in ("verified", "challenged")]
        has_dose = any(f.get("dose") for _, f in facts)
        rows = []
        for fid, f in facts:
            st = ("verified" if f["status"] == "verified" else '<span style="color:#c62828">challenged</span>')
            st += (' <span style="color:#1565c0;font-size:10px;font-weight:600">NEW</span>'
                   if old_ids is not None and fid not in old_ids else "")
            row = [f"[{cnum(f['paper'])}]" + ("*" if f.get("secondary") else ""), e(recs[f["paper"]].get("year")),
                   e(f.get("species")), e(f["study_type"]),
                   e(f"{f.get('population') or ''}" + (f" (n={f['n']})" if f.get("n") else "")), e(f["fact"])]
            if has_dose:
                row += [e(f.get("dose") or "-"),
                        mgday(f) if f.get("mgday_ok") and f["status"] == "verified" and f.get("dose_mg_per_day") else "-"]
            rows.append(row + [st])
        headers = ["Ref", "Year", "Species", "Design", "Population", "Reported"] + (
            ["Dose as written", "mg/day"] if has_dose else []) + ["Status"]
        extra = table(headers, rows) if rows else ""
        if rows:
            extra += "<div style='font-size:11px;color:#777'>* second-hand: reported from another study, check the original.</div>"
        gaps = a.get("gaps") or []
        changed = ""
        if prev and key in prev["answers"]:
            old = set(prev["answers"][key].get("fact_ids", []))
            added, gone = set(a["fact_ids"]) - old, old - set(a["fact_ids"])
            changed = (f"<div style='font-size:11px;color:#1565c0;margin-top:4px'>Since {e(prev['time'])}: {len(added)} new "
                       f"fact(s), {len(gone)} removed{', answer updated' if prev['answers'][key].get('answer') != a['answer'] else ''}.</div>")
        sections.append(
            f'<div style="margin:14px 0 6px;font-size:14px;font-weight:700">{e(a["question"])} '
            f'<span style="display:inline-block;margin-left:6px;padding:1px 8px;border-radius:9px;font-size:11px;color:{fg};'
            f'background:{bg}">{a["confidence"]} confidence</span></div>'
            + (f'<div style="font-size:11.5px;color:#555;margin:2px 0 6px">Scope you confirmed: {e(a["scope"])}</div>' if a.get("scope") else "")
            + criteria_html(a.get("criteria"), a.get("evidence_size"), a.get("thresholds"))
            + f'<div>{e(a["answer"])}</div><ul style="margin:6px 0 4px 18px;padding:0">{pts}</ul>{extra}'
            + (f'<div style="font-size:12px;color:#555"><i>{e(a["caveat"])}</i></div>' if a.get("caveat") else "")
            + (f'<div style="font-size:11px;color:#777">{len(a["removed_for_numbers"])} sentence(s) left out: they used '
               'numbers that are not in the verified facts.</div>' if a.get("removed_for_numbers") else "")
            + (f'<div style="font-size:12px;color:#8a5a00;margin-top:4px"><b>Still missing:</b> {e("; ".join(gaps))}</div>' if gaps else "")
            + changed)
    refs = "".join(f'<div style="font-size:11px;margin:2px 0">[{n}] {e(citation(recs[rid]))} '
                   f'<span style="color:#777">({reading_level(recs[rid])})</span></div>' for rid, n in cite.items())
    counts = {s: sum(f["status"] == s for f in L.values()) for s in ("verified", "challenged", "rejected")}
    return (f'<div style="background:#ffffff;color:#1f2328;padding:16px 18px;border-radius:8px;font-family:Helvetica,Arial,sans-serif;'
            f'font-size:13px;line-height:1.4"><div style="font-size:17px;font-weight:700">Evidence briefing: {e(state["meta"]["drug"])}</div>'
            f'<div style="color:#666;font-size:12px">{e(B["time"])} · answered by {e(B["model"])} from the evidence ledger only · '
            f'{counts["verified"]} verified, {counts["challenged"]} challenged, {counts["rejected"]} rejected facts</div>'
            + scope_line(state["meta"].get("scope")) + "".join(sections) + f'<div style="margin-top:14px;font-weight:700;font-size:12px">References</div>{refs}</div>')


def scope_line(sc):
    """Which compound rule was applied and why the compound passed (or that a person overrode a refusal)."""
    if not isinstance(sc, dict) or not (sc.get("rule") or sc.get("why")):
        return ""
    verdict = (f"refused ({sc.get('why')}), overridden by the client" if sc.get("refusal") and sc.get("overridden")
               else f"passed: {sc.get('why')}")
    return (f'<div style="font-size:11.5px;color:#555;margin-top:4px"><b>Compound check.</b> {e(sc.get("rule") or "")} '
            f'This compound {e(verdict)}.</div>')


def answer_html(state, entry):
    """An Investigator answer card."""
    recs, L = state["records"], state["ledger"]
    refs, seen = [], {}
    for kind, key in entry.get("cites", []):
        rid = L[key]["paper"] if kind == "fact" else key
        if rid not in seen and rid in recs:
            seen[rid] = len(seen) + 1
            quote = (f'<div style="color:#555;font-style:italic;margin-left:14px">“{e(L[key]["quote"])}”</div>'
                     if kind == "fact" else "")
            refs.append(f'<div style="font-size:12px;margin:4px 0">[{seen[rid]}] {e(citation(recs[rid]))} '
                        f'<span style="color:#777">({reading_level(recs[rid])})</span>{quote}</div>')
    if entry.get("refused"):
        body = f'<div style="font-size:14px;color:#c62828"><b>Out of scope.</b> {e(entry["missing"])}</div>'
    elif entry.get("answer"):
        body = f'<div style="font-size:14px">{e(entry["answer"])} <b>{" ".join(f"[{n}]" for n in seen.values())}</b></div>'
    else:
        body = (f'<div style="font-size:14px;color:#8a5a00"><b>Not answered yet.</b> '
                f'{e(entry.get("missing") or "The evidence found so far does not answer this; try a more specific question.")}</div>')
    return (f'<div style="background:#fff;color:#1f2328;padding:14px 16px;border-radius:8px;font-family:Helvetica,Arial,sans-serif;'
            f'font-size:13px;line-height:1.4"><div style="color:#666;font-size:12px">Question</div>'
            f'<div style="font-size:15px;font-weight:700;margin-bottom:8px">{e(entry["question"])}</div>{body}'
            + (f'<div style="margin-top:10px;font-weight:700;font-size:12px">Sources</div>{"".join(refs)}' if refs else "")
            + f'<div style="margin-top:10px;font-size:11px;color:#777">What the Investigator did: {e(" · ".join(entry.get("steps", [])))} '
              f'· answered by {e(entry.get("model"))}; every number in an answer is checked against its sources.</div></div>')
