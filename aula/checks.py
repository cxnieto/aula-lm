"""Checks that need no model: they grade answers and also filter the synthetic training rows."""

import re
import unicodedata


def plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def has(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(plain(word))}\b", plain(text)) is not None


def numbers(text: str) -> set[str]:
    """Figures in the text, without the numbering of its lists."""
    text = re.sub(r"(?m)^\s*\W*\d+[.)]\s", " ", text)
    return {re.sub(r"[.,\s]", "", n) for n in re.findall(r"\d+(?:[.,\s]\d{3})*(?:[.,]\d+)?", text)}


def foreign(text: str) -> bool:
    """Qwen models sometimes slip into Chinese."""
    return re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0400-\u04ff]", text) is not None


def check(case: dict, answer: str, finished: bool = True) -> dict[str, bool]:
    found = {"finished": finished and bool(answer.strip()), "spanish": not foreign(answer)}
    if "max_words" in case:
        found["length"] = len(answer.split()) <= case["max_words"]
    if "passage" in case:
        found["numbers_in_source"] = numbers(answer) <= numbers(case["passage"])
    if "must" in case:
        found["covers_everything"] = all(has(answer, w) for w in case["must"])
        found["only_free_days"] = not any(has(answer, w) for w in case["must_not"])
    return found
