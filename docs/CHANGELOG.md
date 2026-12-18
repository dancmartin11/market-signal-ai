# Changelog

Notable changes to MarketSignal AI are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `streamlit_app.py`: a local Streamlit dashboard with the model comparison, failure analysis and a live demo of every trained model (`streamlit run streamlit_app.py`), backed by `market_signal.live`, with `.streamlit/config.toml`, `docs/dashboard.md`, an `app` extra and decision D007.
- Results of the BiLSTM, DistilBERT and FinBERT runs and the transfer and error analysis in `docs/evaluation.md` sections 2 and 3, with interpretations in notebooks 03 and 04.
- `market_signal.bilstm`: a BiLSTM trained from scratch with packed sequences and a validation grid (`python -m market_signal.bilstm`).
- `market_signal.transformer`: DistilBERT and FinBERT fine-tuning with the Hugging Face Trainer, and a zero-shot FinBERT reference (`python -m market_signal.transformer`).
- `market_signal.preprocess`: emoji written as words for transformer vocabularies.
- `market_signal.evaluation`: bootstrap intervals, paired differences against the baseline, ticker and message-type slices, and the news transfer gap (`python -m market_signal.evaluation`).
- `market_signal.plotting`: one chart style and colour set for notebooks and the dashboard.
- Notebooks `03_deep_learning.ipynb` and `04_transfer_and_errors.ipynb`.
- `scripts/reproduce.ps1`, which rebuilds every result from the raw corpora.
- Decisions D005 (emoji as words for transformers) and D006 (deep learning comparison), methodology for the deep models and comparison, and `docs/concepts.md`.
- `market_signal.metrics`: macro F1, per-class scores, confusion matrix and paired bootstrap intervals shared by every model.
- `market_signal.baselines`: majority class and TF-IDF with logistic regression tuned on validation, with an emoji-aware tokenizer (`python -m market_signal.baselines`).
- `notebooks/02_baselines.ipynb` and `docs/evaluation.md` section 1.
- `market_signal.corpora`: pinned, checksum-verified download of StockEmotions and SEntFiN, loaders, near-duplicate detection and the news transfer set, with tests (`python -m market_signal.corpora --download`).
- `notebooks/01_data_audit.ipynb`: audit of both corpora and the evaluation sets shared by later notebooks.
- Data cards for StockEmotions and SEntFiN, decision D004 (corpora and label policy), and executed methodology for the audit and splits.
- Package metadata in `pyproject.toml`, the `market_signal` package skeleton and a packaging test.
- Candidate data sources with what was checked on 2026-12-17.
- Decisions D001 (classifier before market experiments), D002 (repository layout and tooling) and D003 (keyword argument spacing).
- Methodology outline for the source audit, label policy and classification experiments.
- The MIT licence.

### Fixed

- Transformers are loaded with `use_kernels = False`. Transformers 5 otherwise looks up compiled layers on the Hugging Face Hub during training, which hit the Hub's rate limit and stopped the FinBERT run (D006).
- In-text citations in `docs/decisions.md` are links.
