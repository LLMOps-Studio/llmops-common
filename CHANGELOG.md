# Changelog

## 1.0.0 (2026-12-22)

### Changed
- Renamed to Evenbeam: the repository is `evenbeam-sdk` (was `llmops-common`), the package is `evenbeam_sdk` (was `llmops_common`). The default MLflow experiment is `evenbeam_labs`.
- README: the current modules, in plain technical English.

## 0.1.0 (Stage 1: one person, one agent)

### Added
- `stats/paired.py`: the Newcombe interval of a paired difference of rates.
- `LLMEvaluator.usage`: calls, time and tokens of the judge.

### Changed
- `non_inferiority` takes a margin. FAIL when the observed difference is the margin or worse; NOT_ENOUGH_DATA with `n_needed` when the interval is too wide.
