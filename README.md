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
- Regression test: one-sided pooled two-proportion z-test, H1 = head < base. Improvements never fail.
- Known limit: samples are treated as independent. Samples of one case are correlated, so the test is optimistic; a clustered bootstrap is the planned upgrade.

## Providers

`mock` (offline, deterministic) and `anthropic:<model>`. A provider is just `(prompt, sample_index) -> str` in [providers.py](src/promptcheck/providers.py); responses are cached in `.promptcheck/cache.db`.

## Roadmap

- [ ] Clustered bootstrap comparison
- [ ] OpenAI / Ollama providers
- [ ] JSON-schema assertion, cost + latency tracking
- [ ] Reusable GitHub Action
