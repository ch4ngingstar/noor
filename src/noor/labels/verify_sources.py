"""Verify AI-collected reports (Gemini Deep Research) against their own sources, then merge.

Inputs (one pair per year, pasted from Gemini):
    data/labels/gemini_answers/<year>.csv      events: outages / dust / fog
    data/labels/gemini_answers/<year>_mw.csv   megawatt figures

    python -m noor.labels.verify_sources verify   -> opens every URL, checks quote (and number) are really there
    python -m noor.labels.verify_sources merge    -> accepted events  -> event_catalog.csv
                                                     dust/fog nights  -> weather_nights.csv
                                                     MW figures       -> mw_figures.csv

Nothing an AI says enters the dataset unless its source page loads and contains the quote
(exact after Arabic normalisation, or >= 80 % of its words); MW rows must also show the number.
Events additionally need a human decision in review_decisions.csv (accept / accept_manual / reject).
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import requests

from noor.common import DATA, load_config

LAB = DATA / "labels"
ANS = LAB / "gemini_answers"
OUT = LAB / "gemini_verified.csv"
MW_OUT = LAB / "mw_verified.csv"
CATALOG = LAB / "event_catalog.csv"
WEATHER = LAB / "weather_nights.csv"
MW_FIGURES = LAB / "mw_figures.csv"
DECISIONS = LAB / "review_decisions.csv"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
      "Accept-Language": "ar,en;q=0.8"}

NAME_TO_ID = {
    "baghdad": "IQ-BG", "basra": "IQ-BA", "basrah": "IQ-BA", "dhi qar": "IQ-DQ", "thi qar": "IQ-DQ",
    "nasiriyah": "IQ-DQ", "maysan": "IQ-MA", "missan": "IQ-MA", "muthanna": "IQ-MU", "samawah": "IQ-MU",
    "qadisiyah": "IQ-QA", "diwaniyah": "IQ-QA", "najaf": "IQ-NA", "karbala": "IQ-KA", "babil": "IQ-BB",
    "babylon": "IQ-BB", "wasit": "IQ-WA", "kut": "IQ-WA", "diyala": "IQ-DI", "anbar": "IQ-AN",
    "salah al-din": "IQ-SD", "salahuddin": "IQ-SD", "salah al din": "IQ-SD", "kirkuk": "IQ-KI",
    "ninawa": "IQ-NI", "nineveh": "IQ-NI", "mosul": "IQ-NI", "erbil": "IQ-AR", "arbil": "IQ-AR",
    "duhok": "IQ-DA", "dohuk": "IQ-DA", "sulaymaniyah": "IQ-SU", "sulaimani": "IQ-SU", "sulaimaniyah": "IQ-SU",
}
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


# --------------------------------------------------------------------------- text helpers
class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def normalize(s: str) -> str:
    """Arabic-aware normalisation: digits to ASCII, drop thousands separators and diacritics,
    unify alef / yaa / taa marbuta, lowercase, strip punctuation."""
    s = unicodedata.normalize("NFKC", str(s)).translate(ARABIC_DIGITS)
    s = re.sub(r"(?<=\d)[,٬٫.](?=\d{3}\b)", "", s)            # 24,500 / 24٬500 -> 24500
    s = re.sub(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]", "", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def page_text(url: str) -> tuple[str, str]:
    try:
        with requests.get(url, headers=UA, timeout=25, allow_redirects=True, stream=True) as r:
            if r.status_code != 200:
                return f"http {r.status_code}", ""
            ctype = r.headers.get("content-type", "").lower()
            if ctype and "html" not in ctype and "text" not in ctype:
                return f"skipped {ctype.split(';')[0]}", ""   # PDFs / video: check by hand
            body, start = b"", time.time()
            for chunk in r.iter_content(65536):              # cap size and total time
                body += chunk
                if len(body) > 4_000_000 or time.time() - start > 40:
                    break
            enc = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else "utf-8"
        p = _Text()
        p.feed(body.decode(enc, errors="replace"))
        return "ok", normalize(" ".join(p.parts))
    except requests.RequestException as e:
        return f"error {type(e).__name__}", ""


def quote_match(quote: str, text: str) -> tuple[str, float]:
    q = normalize(re.sub(r"\.\.\.|…", " ", str(quote)))
    if not q or not text:
        return "none", 0.0
    if q in text:
        return "exact", 1.0
    words = [w for w in q.split() if len(w) >= 3]
    if not words:
        return "none", 0.0
    cover = sum(w in text for w in words) / len(words)
    return ("fuzzy" if cover >= 0.8 else "none"), round(cover, 2)


def number_in_text(value: str, text: str) -> bool:
    digits = re.sub(r"\D", "", normalize(str(value)).split(" ")[0]) if str(value).strip() else ""
    if not digits:
        return False
    if re.search(rf"(?<!\d){digits}(?!\d)", text):
        return True
    # Arabic writes "12 ألف ميغاواط" (12 thousand); after normalize(): "12 الف", "24 5 الف"
    n, th = int(digits), r"(الف|الاف|الفا|thousand)"
    if n < 1000:
        return False
    if n % 1000 == 0:
        return re.search(rf"(?<!\d){n // 1000} {th}", text) is not None
    pats = [rf"(?<!\d){n // 1000} {th} و ?{n % 1000}(?!\d)"]       # "16 الفا و 300"
    if n % 100 == 0:
        pats.append(rf"(?<!\d){n // 1000} {(n % 1000) // 100} {th}")  # "24.5 الف"
    return any(re.search(p, text) for p in pats)


# --------------------------------------------------------------------------- verify
def load_answers(kind: str) -> pd.DataFrame:
    files = sorted(ANS.glob("*_mw.csv")) if kind == "mw" else \
        [f for f in sorted(ANS.glob("*.csv")) if not f.stem.endswith("_mw")]
    frames = []
    for f in files:
        raw = f.read_text(encoding="utf-8-sig")
        raw = "\n".join(l for l in raw.splitlines() if not l.strip().startswith("```"))
        df = pd.read_csv(io.StringIO(raw), dtype=str).fillna("")
        df["answer_file"] = f.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _key(r) -> tuple:
    return tuple(str(r.get(c, "")) for c in ("answer_file", "id", "date_local", "source_url", "quote", "value"))


def _previous(path: Path) -> dict:
    """Rows that already passed: reused unless their source/quote/value changed."""
    if not path.exists() or "--all" in sys.argv:
        return {}
    old = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    old = old[old["verified"].str.lower() == "true"].copy()
    old["verified"], old["number_found"] = True, old["number_found"].str.lower() == "true"
    old["score"] = pd.to_numeric(old["score"], errors="coerce").fillna(0.0)
    return {_key(r): r.to_dict() for _, r in old.iterrows()}


def verify_rows(rows: pd.DataFrame, check_number: bool, previous: dict | None = None) -> pd.DataFrame:
    out, cache, previous = [], {}, previous or {}
    for i, r in rows.iterrows():
        if _key(r) in previous:                        # passed before, unchanged -> no refetch
            out.append({**previous[_key(r)], **r.to_dict()})
            continue
        best = {"status": "no url", "match": "none", "score": 0.0, "url_checked": "", "number_found": False}
        for url in [u.strip() for u in str(r.get("source_url", "")).split("|") if u.strip().startswith("http")]:
            if url not in cache:
                cache[url] = page_text(url)
                time.sleep(1)
            status, text = cache[url]
            match, score = quote_match(r.get("quote", ""), text)
            num = number_in_text(r.get("value", ""), text) if check_number else True
            if score > best["score"] or best["status"] != "ok":
                best = {"status": status, "match": match, "score": score, "url_checked": url, "number_found": num}
            if match == "exact":
                break
        ok = best["match"] in ("exact", "fuzzy") and (best["number_found"] or not check_number)
        out.append({**r.to_dict(), **best, "verified": ok})
        label = str(r.get("verdict") or r.get("figure_type") or "")
        print(f"[{i + 1}/{len(rows)}] {r.get('date_local', '')} {label:16s} {best['status']:>10s} "
              f"{best['match']:5s} {best['score']:.2f} num={best['number_found']!s:5s} {best['url_checked'][:60]}")
    return pd.DataFrame(out)


def cmd_verify() -> None:
    ev = load_answers("events")
    if len(ev):
        res = verify_rows(ev, check_number=False, previous=_previous(OUT))
        res.to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"\nEVENTS verified {int(res['verified'].sum())}/{len(res)} -> {OUT.name}")
    mw = load_answers("mw")
    if len(mw):
        res = verify_rows(mw, check_number=True, previous=_previous(MW_OUT))
        res.to_csv(MW_OUT, index=False, encoding="utf-8-sig")
        print(f"\nMW FIGURES verified {int(res['verified'].sum())}/{len(res)} -> {MW_OUT.name}")
        print(res.groupby(["figure_type", "verified"]).size().to_string())


# --------------------------------------------------------------------------- merge
def night_and_visibility(r) -> tuple[pd.Timestamp, str]:
    """night_id = evening date whose ~01:30 pass is the first one after the outage started."""
    hh, mm = map(int, load_config()["time"]["overpass_local"].split(":"))
    night = pd.Timestamp(r["date_local"])
    start = pd.to_datetime(r.get("start_local") or None, errors="coerce")
    restore = pd.to_datetime(r.get("restore_local") or None, errors="coerce")
    if pd.notna(start):
        before_pass = (start.hour, start.minute) < (hh, mm)
        night = start.normalize() - pd.Timedelta(days=1) if before_pass else start.normalize()
    vis = str(r.get("still_dark_at_0130", "unknown")).strip().lower() or "unknown"
    if pd.notna(start) and pd.notna(restore):
        overpass = night + pd.Timedelta(days=1, hours=hh, minutes=mm)
        vis = "yes" if start <= overpass < restore else "no"
    return night, vis if vis in ("yes", "no") else "unknown"


def to_ids(govs: str) -> list[str]:
    ids = []
    for g in str(govs).split(";"):
        k = g.strip().lower().replace("governorate", "").strip()
        if k not in NAME_TO_ID:
            k = re.sub(r"^(al-|al |as-|an-|ad-)", "", k).strip()
        if k in NAME_TO_ID:
            ids.append(NAME_TO_ID[k])
    return sorted(set(ids))


def _decisions() -> pd.DataFrame:
    if DECISIONS.exists():
        return pd.read_csv(DECISIONS, dtype=str, encoding="utf-8-sig").fillna("")
    return pd.DataFrame(columns=["answer_file", "id", "decision", "reason"])


def merge_events() -> None:
    """accept = quote verified AND the article really describes a large outage / storm;
    accept_manual = page blocks bots but the event was confirmed from other sources."""
    if not OUT.exists():
        return
    v = pd.read_csv(OUT, dtype=str, encoding="utf-8-sig").fillna("")
    v = v.merge(_decisions()[["answer_file", "id", "decision"]], on=["answer_file", "id"], how="left")
    v["decision"] = v["decision"].fillna("")
    verified = v["verified"].str.lower() == "true"
    pending = v[verified & (v["decision"] == "")]
    if len(pending):
        print(f"{len(pending)} verified event rows still need a review decision (not merged):")
        print(pending[["answer_file", "id", "date_local", "verdict", "governorates"]].to_string(index=False))
    v = v[(verified & (v["decision"] == "accept")) | (v["decision"] == "accept_manual")].copy()
    v.loc[v["url_checked"] == "", "url_checked"] = v["source_url"]

    cat = pd.read_csv(CATALOG, dtype=str).fillna("")
    added, merged, weather = 0, 0, []
    for _, r in v.iterrows():
        ids = to_ids(r["governorates"])
        if not ids:
            continue
        night, vis = night_and_visibility(r)
        if r["verdict"] in ("dust", "fog"):
            weather.append({"night_id": f"{night:%Y-%m-%d}", "type": r["verdict"], "governorates": ";".join(ids),
                            "source": r["url_checked"], "quote": r["quote"]})
            continue
        if r["verdict"] != "outage":
            continue
        cat_n = pd.to_datetime(cat["night_id"])
        near = (cat_n - night).abs() <= pd.Timedelta(days=1)
        overlap = cat["governorates"].apply(lambda s: bool(set(s.split(";")) & set(ids)))
        hit = cat[near & overlap]
        if len(hit):
            j = hit.index[0]
            if r["url_checked"] not in cat.at[j, "sources"]:
                cat.at[j, "sources"] += " | " + r["url_checked"]
            # prolonged crises (ISIS occupation) stay excluded: a news row about one night
            # must not turn months of partial darkness into positives
            if (cat.at[j, "visible_at_overpass"] == "unknown" and vis != "unknown"
                    and not cat.at[j, "scope"].endswith("prolonged")):
                cat.at[j, "visible_at_overpass"] = vis
                cat.at[j, "notes"] += (f" | timing from verified source: start={r['start_local']} "
                                       f"restore={r['restore_local']} ({r['time_note']})")
            merged += 1
            continue
        new = {"event_id": f"G{night:%Y-%m-%d}-{'-'.join(i[-2:] for i in ids)[:20]}",
               "night_id": f"{night:%Y-%m-%d}", "last_night": "", "start_local": r["start_local"],
               "restore_local": r["restore_local"], "scope": "regional", "governorates": ";".join(ids),
               "mw_lost": "", "cause": "", "confidence": r["confidence"] if r["confidence"] in ("A", "B", "C") else "C",
               "visible_at_overpass": vis, "sources": r["url_checked"],
               "notes": f"Gemini Deep Research row, quote verified ({r['match']}, {r['score']}): "
                        f"{r['quote'][:150]} | {r['time_note']}",
               "found_by": "news-first"}
        cat = pd.concat([cat, pd.DataFrame([new])], ignore_index=True)
        added += 1
    cat.drop_duplicates("event_id", keep="first").to_csv(CATALOG, index=False)
    if weather:
        w = pd.DataFrame(weather)
        if WEATHER.exists():
            w = pd.concat([pd.read_csv(WEATHER, dtype=str, encoding="utf-8-sig"), w])
        w.drop_duplicates(["night_id", "type", "governorates"]).to_csv(WEATHER, index=False, encoding="utf-8-sig")
    print(f"events -> new: {added}, merged into existing: {merged}, dust/fog nights: {len(weather)}")


def merge_mw() -> None:
    """Verified MW figures (quote AND number on the page) -> mw_figures.csv; reviewer can veto rows."""
    if not MW_OUT.exists():
        return
    v = pd.read_csv(MW_OUT, dtype=str, encoding="utf-8-sig").fillna("")
    v = v.merge(_decisions()[["answer_file", "id", "decision"]], on=["answer_file", "id"], how="left")
    v["decision"] = v["decision"].fillna("")
    v = v[((v["verified"].str.lower() == "true") & (v["decision"] != "reject")) | (v["decision"] == "accept_manual")]

    def scope_id(x: str) -> str:
        x = x.strip().lower()
        if x == "national":
            return "national"
        if x.startswith("kurd"):
            return "Kurdistan"
        ids = to_ids(x)
        return ids[0] if ids else x

    out = pd.DataFrame({"date": v["date_local"], "scope": v["scope"].map(scope_id),
                        "figure_type": v["figure_type"].str.strip(),
                        "value": pd.to_numeric(v["value"].str.replace(r"[^\d.]", "", regex=True), errors="coerce"),
                        "unit": v["unit"], "time_note": v["time_note"], "cause": v["cause"],
                        "confidence": v["confidence"], "source": v["url_checked"], "quote": v["quote"]})
    out = out.dropna(subset=["value"]).drop_duplicates(["date", "scope", "figure_type", "value"])
    out.sort_values("date").to_csv(MW_FIGURES, index=False, encoding="utf-8-sig")
    print(f"MW figures stored: {len(out)} -> {MW_FIGURES.name}")
    if len(out):
        print(out.groupby("figure_type").size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["verify", "merge"])
    ap.add_argument("--all", action="store_true", help="re-fetch rows that already passed")
    a = ap.parse_args()
    if a.command == "verify":
        cmd_verify()
    else:
        merge_events()
        merge_mw()
