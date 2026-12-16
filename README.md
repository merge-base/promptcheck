# promptcheck

**pytest for prompts.** Prompts and models change; nobody knows what broke. `promptcheck` runs a prompt suite N times, reports pass rates with confidence intervals, and fails CI only when a drop is *statistically significant* — not when the LLM merely rolled differently.

```
$ promptcheck run examples/suite.yaml --model anthropic:claude-haiku-5-5 --out base.json
refund-policy                5/5 = 100.0%  95% CI [56.6%, 100.0%]
shipping                     4/5 =  80.0%  95% CI [37.6%, 96.4%]
OVERALL                      9/10 =  90.0%  95% CI [59.6%, 98.2%]

$ promptcheck compare base.json head.json
p(head worse than base) = 0.0021
REGRESSION: statistically significant drop in pass rate   # exit 1
```

## Install

```bash
pip install -e ".[dev]"          # core + tests
pip install -e ".[anthropic]"    # real model provider (needs ANTHROPIC_API_KEY)
```

## Suite format

```yaml
model: anthropic:claude-haiku-5-5
samples: 5                 # runs per case; a sample passes only if ALL assertions pass
prompt: "Summarize: {{text}}"
cases:
  - name: refund-policy
    vars: { text: "..." }
    assert:
      - { type: contains, value: "30 days" }     # also: not_contains, regex, max_chars, json
      - { type: llm_judge, rubric: "One sentence, no new facts." }   # needs --judge
```

## Use in CI (regression gate)

```bash
promptcheck run suite.yaml --model anthropic:OLD --out base.json
promptcheck run suite.yaml --model anthropic:NEW --out head.json
promptcheck compare base.json head.json      # exit 1 on significant regression
```

## How the stats work

- Per-run interval: Wilson score (well-behaved at 0% / 100%, unlike the normal approximation).
- **Default regression test: paired, case-clustered bootstrap** (`compare --method bootstrap`). Cases are matched by name and resampled with replacement, then each case's samples are redrawn, so the unit of independence is the *case*, not the sample. Reports the change with a 95% CI; improvements never fail. Seeded (`--seed`) so CI results are reproducible.
- Optional `--method ztest`: pooled one-sided two-proportion z-test. Faster, but it treats every sample as independent and over-flags. Example: 1 of 10 cases flips from 20/20 to 0/20. The z-test calls that significant (p~0.02); the clustered bootstrap does not (p>0.3), because it is one case.
- Cost: pure-Python resampling, O(iters x cases x samples). Fine for hundreds of cases; lower `--iters` or add numpy beyond that.

## Providers

`mock` (offline, deterministic) and `anthropic:<model>`. A provider is just `(prompt, sample_index) -> str` in [providers.py](src/promptcheck/providers.py); responses are cached in `.promptcheck/cache.db`.

## Roadmap

- [x] Clustered bootstrap comparison
- [ ] OpenAI / Ollama providers
- [ ] JSON-schema assertion, cost + latency tracking
- [ ] Reusable GitHub Action
