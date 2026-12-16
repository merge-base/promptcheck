import hashlib
from pathlib import Path

import yaml

from .asserts import Judge, check
from .providers import Provider


def load_suite(path: str | Path) -> dict:
    suite = yaml.safe_load(Path(path).read_text())
    if not isinstance(suite, dict) or "prompt" not in suite or not suite.get("cases"):
        raise ValueError(f"{path}: suite needs a 'prompt' and a non-empty 'cases' list")
    return suite


def render(template: str, vars: dict) -> str:
    for k, v in (vars or {}).items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def make_judge(provider: Provider) -> Judge:
    def judge(rubric: str, output: str) -> bool:
        reply = provider(
            f"Rubric: {rubric}\n\nOutput to grade:\n{output}\n\nAnswer with exactly PASS or FAIL.", 0
        )
        return reply.strip().upper().startswith("PASS")

    return judge


def run(suite: dict, model: str, provider: Provider, judge: Judge | None = None) -> dict:
    """Run every case `samples` times. A sample passes only if ALL its assertions pass."""
    n = int(suite.get("samples", 5))
    cases = []
    for idx, case in enumerate(suite["cases"]):
        prompt = render(suite["prompt"], case.get("vars"))
        passed = sum(
            all(check(a, out, judge) for a in case.get("assert", []))
            for out in (provider(prompt, i) for i in range(n))
        )
        cases.append({"name": case.get("name", f"case-{idx}"), "passed": passed, "n": n})
    return {
        "model": model,
        "prompt_hash": hashlib.sha256(suite["prompt"].encode()).hexdigest()[:12],
        "cases": cases,
        "passed": sum(c["passed"] for c in cases),
        "total": sum(c["n"] for c in cases),
    }
