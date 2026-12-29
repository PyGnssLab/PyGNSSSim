"""Compare the references with the records of Crossref, and data sets with those of Zenodo.

    python docs/check_references.py            # needs internet

For every entry of docs/references.md that has a DOI, the title, the first author and the year must agree with the record of the DOI.
"""

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

#: Crossref has the year of the electronic edition of an old book here
ELECTRONIC_EDITION = {"10.1029/GM015p0247": 2013}


def plain(text: str) -> str:
    text = re.sub("[\u2010-\u2015]", "-", text)                                      # hyphens and dashes
    text = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def record(doi: str) -> dict:
    zenodo = "zenodo." in doi
    address = f"https://zenodo.org/api/records/{doi.split('zenodo.')[1]}" if zenodo else f"https://api.crossref.org/works/{doi}"
    request = urllib.request.Request(address, headers={"User-Agent": "reference-check/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                data = json.load(answer)
            if not zenodo:
                return data["message"]
            m = data["metadata"]
            family, _, given = m["creators"][0]["name"].partition(", ")
            return {"title": [m["title"]], "author": [{"family": family, "given": given}], "issued": {"date-parts": [[int(m["publication_date"][:4])]]}}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("no answer")


def main() -> int:
    lines = (Path(__file__).parent / "references.md").read_text(encoding="utf-8").splitlines()
    entries = [line[2:] for line in lines if line.startswith("* ") and "doi:" in line]
    bad = 0
    for entry in entries:
        doi = re.search(r"doi:(\S+)", entry)[1].rstrip(".")
        year = int(re.search(r"\((\d{4})[a-z]?\)", entry)[1])
        try:
            m = record(doi)
        except (urllib.error.HTTPError, RuntimeError) as e:
            print(f"FAILED  {doi}: {e}")
            bad += 1
            continue
        problems = []
        if plain(m["title"][0]) not in plain(entry):
            problems.append(f"title is {m['title'][0]!r}")
        people = m.get("author") or m.get("editor") or []
        name = people[0].get("family", people[0].get("name", "")) if people else ""
        if people and not people[0].get("given"):
            name = name.split()[-1]                                                    # some records have the whole name as family name
        if people and plain(name) not in plain(entry.split("(")[0]):
            problems.append(f"first author is {people[0].get('family')!r}")
        dates = [m.get(k, {}).get("date-parts", [[None]])[0][0] for k in ("issued", "published-print", "published-online")]
        years = {y for y in dates if y}
        if m.get("page") and plain(m["page"]) not in plain(entry):
            problems.append(f"pages are {m['page']}")
        if year not in years and year - 1 not in years and ELECTRONIC_EDITION.get(doi) not in years:
            problems.append(f"year is {sorted(years)}")
        print(f"{'WRONG ' if problems else 'ok    '}  {entry[:90]}")
        for p in problems:
            print(f"        {p}")
        bad += bool(problems)
        time.sleep(0.2)
    print(f"{len(entries)} entries with a DOI, {bad} with a problem")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
