# Data Boundary

Real public factors may be downloaded locally, but row-level files remain
ignored. Only non-reconstructive provenance manifests are committed.

- `raw/`: immutable source downloads, ignored by Git.
- `interim/`: issuer mappings and adjudication work, ignored by Git.
- `processed/`: analysis-ready data, ignored until redistribution rights are
  explicitly confirmed.
- `provenance/`: source URLs, retrieval timestamps, checksums, row counts, and
  units; contains no row-level market observations.

Synthetic fixtures belong under `tests/fixtures/`, not in these directories.
