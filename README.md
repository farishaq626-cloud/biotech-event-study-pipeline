# Biotech Event-Study Pipeline

[![CI](https://github.com/farishaq626-cloud/biotech-event-study-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/farishaq626-cloud/biotech-event-study-pipeline/actions/workflows/ci.yml)

A reproducible Python prototype for testing how event-session assignment,
event-window width, expected-return models, and other defensible analytical
choices affect short-horizon event-study estimates.

The repository is synthetic-first. It demonstrates the computational and
statistical pipeline without publishing observed issuer-level event returns,
licensed market rows, clinical findings, or investment recommendations.

## What is included

- timezone-aware conversion of disclosures into exchange trading sessions;
- explicit event and market-data contracts;
- Fama--French three-factor ingestion with unit and provenance checks;
- deterministic known-truth return simulation;
- market-adjusted and fitted three-factor abnormal-return estimators;
- a prespecified 24-specification timing and window multiverse;
- paired simulations across seven effect sizes and three volatility levels;
- bias, RMSE, sign recovery, interval coverage, and false-positive diagnostics;
- machine-readable integrity audits and SHA-256 manifests; and
- automated unit, contract, and deterministic-reproduction tests.

## Demonstration design

The included benchmark combines public daily Fama--French factor history with
synthetic security returns. The archived demonstration contains:

- 24 analytical specifications;
- 21 effect-size/volatility scenarios;
- 100 paired replicates per scenario;
- 50,400 replicate estimates; and
- 504 aggregate specification summaries.

The deliberate negative control assigns an after-close disclosure to the same
calendar date. The exchange-aware rule assigns it to the next trading session.
This makes timing attenuation and apparent recovery from wider windows directly
testable against a known injected effect.

![Timing attenuation demonstration](outputs/demo/figure2_timing_attenuation.png)

These are software-validation results, not empirical findings about a company,
trial, security, or trading strategy.

## Repository layout

```text
configs/                    Machine-readable data and simulation contracts
data/provenance/            Non-reconstructive source metadata and hashes
outputs/multiverse/         Audited aggregate benchmark results
outputs/demo/               Generated figures, tables, captions, and manifest
scripts/                    Reproducible command-line workflows
src/biotech_event_study/    Importable Python package
tests/                      Unit tests and synthetic fixtures
```

Raw downloads, normalised market rows, credentials, private notes, and
redistribution-restricted data are excluded by design.

## Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev,figures]"
```

Activate the virtual environment using the command appropriate for your shell
before running the workflows.

## Verify the package

```bash
python -m pytest
python -m ruff check .
```

## Reproduce the demonstration

Download and normalise the public factor archive:

```bash
python scripts/fetch_fama_french_factors.py
```

Run the known-truth smoke validation and controlled multiverse:

```bash
python scripts/run_semi_synthetic_validation.py
python scripts/run_multiverse.py
```

Generate figures, tables, captions, and the output manifest:

```bash
python scripts/generate_demo_outputs.py
```

Every stage fails closed when required schemas, row counts, identifiers,
finite-value checks, or upstream audit status do not match expectations.

## Data boundary

The repository contains synthetic fixtures, source metadata, and aggregate
known-truth benchmark outputs. It does not contain:

- observed issuer-level event returns;
- participant-level or clinical research data;
- raw commercial market data;
- API keys or account credentials; or
- claims of diagnostic, clinical, causal, or investment utility.

Provider-specific extracts can be normalised locally into the public contract
in `configs/market_data_contract.json`. Their redistribution remains governed
by the relevant provider licence.

## Limitations

This initial prototype uses daily observations, independent synthetic security
residuals, and a bounded set of timing, window, and estimator choices. It is a
reproducibility and robustness test bed, not a production trading system or a
substitute for a fully adjudicated empirical event study.

## Licence

Released under the [MIT License](LICENSE).
