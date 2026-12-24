"""Downloads the study passages from Spanish Wikipedia. Whole articles go either to training or to evaluation."""

import re
import time

import requests

from .common import ARTIFACTS, ROOT, append_row, read_json, read_rows, write_json

API = "https://es.wikipedia.org/w/api.php"
PATH = ARTIFACTS / "passages.jsonl"
SKIP = {"véase también", "referencias", "bibliografía", "enlaces externos", "notas", "notas y referencias"}


def ask(session: requests.Session, **params) -> dict:
    for attempt in range(5):
        response = session.get(API, params={"format": "json", "formatversion": 2, "maxlag": 5} | params, timeout=60)
        answer = response.json() if response.ok else {}
        if response.ok and "error" not in answer:
            return answer
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Wikipedia did not answer: {params}")


def passages(text: str, low: int = 120, high: int = 260) -> list[str]:
    """Runs of whole paragraphs with enough content to study."""
    out, current = [], []

    def close() -> None:
        if len(" ".join(current).split()) >= low:
            out.append("\n\n".join(current))
        current.clear()

    skipping = False
    for line in text.splitlines():
        line = line.strip()
        if heading := re.fullmatch(r"=+\s*(.+?)\s*=+", line):
            close()
            skipping = heading[1].lower() in SKIP
        elif line and not skipping and len(line.split()) >= 12 and line[-1] in ".:»)":
            if len(" ".join([*current, line]).split()) > high:
                close()
            if len(line.split()) <= high:
                current.append(line)
    close()
    return out


def main() -> None:
    topics = read_json(ROOT / "data" / "topics.json")
    done = {row["asked"] for row in read_rows(PATH)}
    session = requests.Session()
    session.headers["User-Agent"] = "aula-lm/0.1 (https://github.com/cxnieto; study dataset)"
    rights = ask(session, action="query", meta="siteinfo", siprop="rightsinfo")["query"]["rightsinfo"]
    if "Attribution-ShareAlike" not in rights["text"] and "by-sa" not in rights["url"]:
        raise SystemExit(f"Wikipedia's license is not the expected one: {rights}")
    write_json(ARTIFACTS / "wikipedia_license.json", rights)
    for split, titles in topics.items():
        for title in titles:
            if title in done:
                continue
            page = ask(
                session,
                action="query",
                prop="extracts|revisions",
                explaintext=1,
                redirects=1,
                rvprop="ids",
                titles=title,
            )["query"]["pages"][0]
            found = passages(page.get("extract", ""))[: 2 if split == "eval" else 5]
            append_row(
                PATH,
                {
                    "asked": title,
                    "split": split,
                    "title": page["title"],
                    "url": f"https://es.wikipedia.org/w/index.php?oldid={page['revisions'][0]['revid']}"
                    if found
                    else None,
                    "license": rights["url"],
                    "passages": found,
                },
            )
            print(f"{split:<6}{len(found)} passages  {title}")
            time.sleep(0.2)


if __name__ == "__main__":
    main()
