# MarketSignal AI: The Wisdom of the Crowd vs. Financial Media

An analyst deciding whether to hold, add to or cut a position reads two kinds of text. Financial news is written by journalists, edited and published on a schedule. Investor communities are written by the people placing the trades, in real time, in slang, with tickers instead of company names. Both are said to move markets. Much less is known about which one carries information that market prices do not already reflect, when that information shows up, and whether the two sources say the same thing.

MarketSignal AI is a research framework for answering that with controlled experiments. It reads timestamped community and media text, extracts the sentiment each one expresses toward a specific asset, and tests whether those signals improve forecasts and simulated asset selection beyond what market history alone provides.

## The question behind the first release

Can a deep learning model read investor sentiment reliably enough, in both community posts and news headlines, to be worth turning into a market signal?

Every later comparison between sources depends on that. If the classifier only works on one kind of text, any difference between community and media signals could come from the model and not from the information. The first release therefore trains and evaluates financial sentiment classifiers against a strong classical baseline, on held-out data from each domain, before any market data is involved.

## Status

The first release is complete: four classifiers compared against classical baselines on 997 held-out Stocktwits messages and 5,200 news headlines no model trained on.

| Model | Investor posts (macro F1) | News headlines (macro F1) |
| --- | --- | --- |
| Always bullish | 0.357 | 0.352 |
| TF-IDF + logistic regression | 0.762 | 0.630 |
| BiLSTM | 0.750 | 0.588 |
| FinBERT, no training | 0.585 | 0.876 |
| DistilBERT, fine-tuned | 0.780 | 0.812 |
| FinBERT, fine-tuned | **0.782** | **0.883** |

On investor posts the fine-tuned transformers lead the baseline by about two points, but the 95% bootstrap interval of the difference includes zero, so the test set cannot separate them. On news they separate clearly: models that learned only from Stocktwits lose 13 to 16 points, while the pretrained transformers gain, and fine-tuned FinBERT reads both kinds of text best. FinBERT used as shipped calls 86% of investor posts neutral, a measure of how far community language is from the news it was trained on. Keeping emoji was worth almost four points for the baseline, and writing them as words removed every unknown token for the transformers.

Results are in [docs/evaluation.md](docs/evaluation.md), the data in [data/README.md](data/README.md), the reasoning behind each choice in [docs/decisions.md](docs/decisions.md) and the procedure in [docs/methodology.md](docs/methodology.md). The next phase aggregates these predictions into daily sentiment signals per asset and tests them against market data.

This is a research and decision-support prototype. Nothing in it is investment advice.

## Reproduce

Windows PowerShell, from the repository root, with Python 3.12 and an NVIDIA GPU for the transformers:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev,notebook,deep]"
python -m pytest
.\scripts\reproduce.ps1
```

The corpora are downloaded from their authors' repositories at a pinned commit and verified by checksum. Message text is not redistributed in this repository.

## Dashboard

A local Streamlit dashboard presents the results and lets you try the trained classifiers on any message. Its four pages sit in a left sidebar: a summary of the findings, every model's scores with confidence intervals, the hard cases (news headlines, TSLA, mockery, negation and other difficult messages), and a live classifier in which every trained model scores an investor post and a news headline side by side and shows what drove its call.

```powershell
python -m pip install -e ".[app]"
streamlit run streamlit_app.py
```

It reads only what the pipeline has written, so run the steps above first; the live demo picks up each model as it is trained. It runs on `localhost`, never displays corpus messages, and stores nothing you type. Details are in [docs/dashboard.md](docs/dashboard.md).
