"""Providers are plain callables: (prompt, sample_index) -> text. Spec format: 'name:model'."""
import hashlib
import sqlite3
from pathlib import Path
from typing import Callable

Provider = Callable[[str, int], str]


def get(spec: str) -> Provider:
    name, _, model = spec.partition(":")
    if name == "mock":  # deterministic, offline: for tests, demos and CI smoke runs
        return lambda prompt, i: "PASS" if "exactly PASS or FAIL" in prompt else f"mock: {prompt}"
    if name == "anthropic":
        import anthropic  # lazy: optional dependency

        client = anthropic.Anthropic()

        def call(prompt: str, i: int) -> str:
            r = client.messages.create(
                model=model, max_tokens=1024, messages=[{"role": "user", "content": prompt}]
            )
            return r.content[0].text

        return call
    raise ValueError(f"unknown provider '{name}' (use mock or anthropic:<model>)")


def cached(spec: str, fn: Provider, path: str | Path = ".promptcheck/cache.db") -> Provider:
    """Wrap a provider in a SQLite cache keyed on (spec, prompt, sample index)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def call(prompt: str, i: int) -> str:
        k = hashlib.sha256(f"{spec}\0{prompt}\0{i}".encode()).hexdigest()
        row = db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        if row:
            return row[0]
        v = fn(prompt, i)
        db.execute("INSERT INTO c VALUES (?,?)", (k, v))
        db.commit()
        return v

    return call
