# Contributing

Glad you're here — contributions are welcome, whether it's a bug fix, a new
model, or just better docs.

## Getting set up

1. Fork the repo and clone your fork
2. You'll need Python 3.11+, pip, and Docker
3. `pip install -r requirements.txt` (or `make install` for dev tooling too)
4. Grab the CIC-DDoS2019 dataset and drop it under `data/raw/` — the README
   has the details
5. `pytest` to make sure everything's green before you start

## Branching

Branch off `main` with a name that says what you're doing:
`feat/new-model`, `fix/cnn-lstm-overfitting`, `chore/upgrade-sklearn`.

## Making changes

- One feature or fix per PR — small PRs get reviewed fast, big ones sit
- New model logic or API changes need tests to go with them
- Touching a model? Put the updated numbers in the PR description
  (accuracy, F1, inference latency) so we can compare against the README
- Run `pre-commit run --all-files` before opening the PR — the hooks catch
  the boring stuff so review can focus on the interesting stuff

## Opening the PR

- Title and description should explain the **why**, not just the what
- Link issues with `Closes #<issue>`
- Model changes: include a quick comparison against the baseline metrics

## Code style

- PEP 8, type hints on function signatures
- Training scripts must stay reproducible — seed everything explicitly

## Found a bug?

Open an issue with a clear title, steps to reproduce, your environment
(Python version, OS, `pip freeze`), and what you expected vs what happened.
There's a template that walks you through it.

## Questions

[Email me](mailto:vineshreddyy.k@gmail.com) or open a GitHub Discussion.
