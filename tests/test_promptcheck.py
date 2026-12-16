import json

import pytest
from typer.testing import CliRunner

from promptcheck import providers, runner
from promptcheck.asserts import check
from promptcheck.cli import app
from promptcheck.stats import regression_pvalue, wilson


def test_wilson_bounds():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0 < hi < 0.4
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and 0.6 < lo < 1
    assert wilson(0, 0) == (0.0, 1.0)


def test_regression_pvalue_detects_drop_not_noise():
    assert regression_pvalue(95, 100, 70, 100) < 0.01  # big drop
    assert regression_pvalue(95, 100, 93, 100) > 0.2  # noise
    assert regression_pvalue(70, 100, 95, 100) > 0.99  # improvement is never a regression
    assert regression_pvalue(10, 10, 10, 10) == 1.0


def test_asserts():
    assert check({"type": "contains", "value": "Foo"}, "a foo b")
    assert check({"type": "not_contains", "value": "x"}, "abc")
    assert check({"type": "regex", "value": r"\d{3}"}, "id 123")
    assert not check({"type": "max_chars", "value": 3}, "abcd")
    assert check({"type": "json"}, '{"a": 1}') and not check({"type": "json"}, "nope")
    assert check({"type": "llm_judge", "rubric": "r"}, "o", judge=lambda r, o: True)
    with pytest.raises(ValueError):
        check({"type": "llm_judge", "rubric": "r"}, "o")
    with pytest.raises(ValueError):
        check({"type": "bogus"}, "o")


def test_runner_counts_samples_and_all_assertions_must_pass():
    suite = {
        "prompt": "say {{w}}",
        "samples": 4,
        "cases": [
            {"name": "ok", "vars": {"w": "hi"}, "assert": [{"type": "contains", "value": "hi"}]},
            {"name": "bad", "vars": {"w": "hi"}, "assert": [{"type": "contains", "value": "hi"}, {"type": "contains", "value": "zzz"}]},
        ],
    }
    res = runner.run(suite, "mock", providers.get("mock"))
    assert [c["passed"] for c in res["cases"]] == [4, 0]
    assert res["passed"] == 4 and res["total"] == 8


def test_cache_avoids_second_call(tmp_path):
    calls = []
    fn = providers.cached("m", lambda p, i: calls.append(1) or "out", tmp_path / "c.db")
    assert fn("p", 0) == fn("p", 0) == "out"
    assert len(calls) == 1


def test_cli_run_then_compare_flags_regression(tmp_path):
    good = {"model": "a", "passed": 95, "total": 100, "cases": [{"name": "c", "passed": 95, "n": 100}]}
    bad = {"model": "b", "passed": 60, "total": 100, "cases": [{"name": "c", "passed": 60, "n": 100}]}
    (tmp_path / "g.json").write_text(json.dumps(good))
    (tmp_path / "b.json").write_text(json.dumps(bad))
    r = CliRunner()
    assert r.invoke(app, ["compare", str(tmp_path / "g.json"), str(tmp_path / "g.json")]).exit_code == 0
    assert r.invoke(app, ["compare", str(tmp_path / "g.json"), str(tmp_path / "b.json")]).exit_code == 1
