"""What counts as an answer, and how a model that has used up its length is brought to one. Shared by the two readers (serve.py, plain.py) and by the evaluation."""
from __future__ import annotations
import re

CLOSE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\nAnswer:"      # the sentence of the Qwen3 report (arXiv 2505.09388, Section 4.3)
ASK = "\n\nAnswer:"
MARK = re.compile(r"answer\s*(?:\*\*|__|`)?\s*:\s*(?:\*\*|__|`)?", re.I)


def last_part(text: str) -> str | None:
    """What stands after the reasoning; None while the reasoning is still open."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return None if "<think>" in text else text


def first_name(text: str, names: list[str]) -> str:
    """The name that comes first; of two that begin at the same place, the longer one. '' if there is none."""
    low, found = text.lower(), []
    for n in names:
        m = re.search(r"(?<![\w.-])" + re.escape(n.lower()) + r"(?![\w-])(?!\.\w)", low)
        if m:
            found.append((m.start(), -len(n), n))
    return min(found)[2] if found else ""


def answer(text: str, names: list[str]) -> str:
    """The name behind the last 'Answer:' after the reasoning: on the same line or, if that is empty, on the next one that is not. '' if there is no such line or no name of a part in it."""
    t = last_part(text)
    marks = list(MARK.finditer(t)) if t is not None else []
    if not marks:
        return ""
    rest = [x for x in t[marks[-1].end():].split("\n") if re.search(r"\w", x)]
    return first_name(rest[0], names) if rest else ""


def closing(text: str) -> str:
    """What is written behind an output that holds no answer, before the model goes on."""
    return CLOSE if last_part(text) is None else ASK
