"""Assertions: deterministic checks plus an LLM-as-judge. Each returns True on pass."""
import json
import re
from typing import Callable

Judge = Callable[[str, str], bool]  # (rubric, output) -> passed


def check(a: dict, output: str, judge: Judge | None = None) -> bool:
    t = a["type"]
    if t == "contains":
        return a["value"].lower() in output.lower()
    if t == "not_contains":
        return a["value"].lower() not in output.lower()
    if t == "regex":
        return re.search(a["value"], output) is not None
    if t == "max_chars":
        return len(output) <= a["value"]
    if t == "json":
        try:
            json.loads(output)
            return True
        except ValueError:
            return False
    if t == "llm_judge":
        if judge is None:
            raise ValueError("llm_judge assertion needs a judge model (--judge)")
        return judge(a["rubric"], output)
    raise ValueError(f"unknown assertion type: {t}")
