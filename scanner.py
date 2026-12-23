"""Weekly scan: hypermasculine social media content x image and performance enhancing drug (IPED) use."""
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

import requests

# ---------- EDIT THESE TO TUNE THE SCANNER ----------
INTERESTS = """I study the relationship between hypermasculine social media content and
image and performance enhancing drug (IPED) use.
Most relevant: studies linking online masculinity, muscularity or 'manosphere' content
(including looksmaxxing and fitness influencers) to use of, or intentions or attitudes
towards, anabolic steroids, SARMs, growth hormone, peptides and similar drugs.
Also useful: content analyses of how these drugs are promoted online, and work on
social media, masculinity and muscle dysmorphia that bears on drug use.
Not relevant: elite sport doping with no social media angle, or purely clinical pharmacology."""

SOCIAL = ('("social media" OR TikTok OR Instagram OR YouTube OR Reddit OR influencer '
          'OR online OR manosphere)')
DRUGS = ('("anabolic steroids" OR "anabolic androgenic steroids" OR "performance enhancing drugs" '
         'OR "image and performance enhancing drugs" OR SARMs OR "growth hormone" OR peptides)')
BODY = ('(masculinity OR muscularity OR "muscle dysmorphia" OR "drive for muscularity" '
        'OR looksmaxxing)')
QUERIES = [f"{SOCIAL} AND {DRUGS}", f"{SOCIAL} AND {BODY}"]

FIRST_RUN_DAYS = 365   # how far back the first run looks
LOOKBACK_DAYS = 90     # later runs; wide because databases index papers late
MIN_SCORE = 6          # 0-10, only used when Claude scoring is on
MAX_PER_RUN = 150      # anything over this waits for the next run
MODEL = "claude-haiku-5-5"
# ----------------------------------------------------

SEEN_FILE = Path("seen.json")
DIGEST = Path("digest.md")


def clean(text):
    return re.sub(r"<[^>]+>", "", text or "").strip()


def get_json(url, params):
    r = requests.get(url, params=params, timeout=60)
    if not r.ok:  # don't print the URL: it can contain your key
        raise RuntimeError(f"HTTP {r.status_code}")
    return r.json()


def openalex(query, since):
    params = {"filter": f"title_and_abstract.search:{query},from_publication_date:{since}",
              "sort": "publication_date:desc", "per_page": 100}
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    for w in get_json("https://api.openalex.org/works", params)["results"]:
        index = w.get("abstract_inverted_index") or {}
        words = sorted((pos, word) for word, positions in index.items() for pos in positions)
        yield {"title": clean(w.get("title")), "abstract": " ".join(x for _, x in words),
               "date": w.get("publication_date") or "",
               "doi": w.get("doi") or "", "url": w.get("doi") or w.get("id")}


def europepmc(query, since):
    q = f"{query} AND (FIRST_PDATE:[{since} TO {dt.date.today()}])"
    data = get_json("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    {"query": q, "format": "json", "resultType": "core", "pageSize": 100})
    for p in data["resultList"]["result"]:
        doi = p.get("doi") or ""
        yield {"title": clean(p.get("title")), "abstract": clean(p.get("abstractText")),
               "date": p.get("firstPublicationDate") or "", "doi": doi,
               "url": f"https://doi.org/{doi}" if doi else
                      f"https://europepmc.org/article/{p['source']}/{p['id']}"}


def keys(paper):
    """Match on DOI and on title, so the same paper from two sources counts once."""
    out = []
    if paper["doi"]:
        out.append(paper["doi"].lower().replace("https://doi.org/", ""))
    out.append(re.sub(r"[^a-z0-9]", "", paper["title"].lower()))
    return out


def score(paper):
    prompt = (f"Researcher's interests:\n{INTERESTS}\n\nTitle: {paper['title']}\n"
              f"Abstract: {paper['abstract'][:4000] or '(none available)'}\n\n"
              "Rate relevance from 0 to 10. Use only the text above. Reply with JSON only: "
              '{"score": <int>, "summary": "<two sentences on the study>", "why": "<one sentence>"}')
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=90,
                      headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                               "anthropic-version": "2023-06-01"},
                      json={"model": MODEL, "max_tokens": 2000,
                            "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    text = "".join(b.get("text", "") for b in r.json()["content"] if b["type"] == "text")
    result = json.loads(re.search(r"\{.*\}", text, re.S).group())
    result["score"] = int(result["score"])
    return result


def main():
    seen = set(json.loads(SEEN_FILE.read_text())) if SEEN_FILE.exists() else set()
    days = LOOKBACK_DAYS if seen else FIRST_RUN_DAYS
    since = dt.date.today() - dt.timedelta(days=days)

    found, errors, successes = [], [], 0
    for source in (openalex, europepmc):
        for query in QUERIES:
            try:
                found += list(source(query, since))
                successes += 1
            except Exception as e:
                errors.append(f"{source.__name__} search failed ({type(e).__name__}: "
                              f"{e if isinstance(e, RuntimeError) else 'see connection'})")
    if not successes:
        sys.exit("All searches failed:\n" + "\n".join(errors))

    new, batch = [], set()
    for p in sorted(found, key=lambda p: (bool(p["abstract"]), p["date"]), reverse=True):
        k = keys(p)
        if p["title"] and not (set(k) & (seen | batch)):
            new.append(p)
            batch.update(k)

    use_ai = bool(os.getenv("ANTHROPIC_API_KEY"))
    picked, failed = [], 0
    for p in new[:MAX_PER_RUN]:
        if use_ai:
            try:
                p.update(score(p))
            except Exception as e:
                failed += 1  # not marked as seen, so it is retried next run
                print(f"Scoring failed: {e}")
                continue
        seen.update(keys(p))
        if not use_ai or p["score"] >= MIN_SCORE:
            picked.append(p)

    picked.sort(key=lambda p: (p.get("score", 0), p["date"]), reverse=True)
    lines = [f"# IPED and social media research, {dt.date.today()}", "",
             f"{len(new)} new records, {len(picked)} listed."]
    if len(new) > MAX_PER_RUN:
        lines.append(f"{len(new) - MAX_PER_RUN} more are waiting for the next run.")
    if failed:
        lines.append(f"WARNING: scoring failed for {failed} papers; they will be retried.")
    lines += [f"WARNING: {e}" for e in errors]
    for p in picked:
        lines += ["", f"## {p['title']}", f"{p['date']} · {p['url']}"]
        if use_ai:
            lines += ["", f"**{p['score']}/10.** {p.get('summary', '')}", "", f"Why: {p.get('why', '')}"]
        else:
            lines += ["", p["abstract"][:300] or "No abstract available."]

    if picked or errors or failed:
        DIGEST.write_text("\n".join(lines)[:60000], encoding="utf-8")
    SEEN_FILE.write_text(json.dumps(sorted(seen), indent=0))
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
