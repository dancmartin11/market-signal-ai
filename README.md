# MarketSignal AI: The Wisdom of the Crowd vs. Financial Media

An analyst deciding whether to hold, add to or cut a position reads two kinds of text. Financial news is written by journalists, edited and published on a schedule. Investor communities are written by the people placing the trades, in real time, in slang, with tickers instead of company names. Both are said to move markets. Much less is known about which one carries information that market prices do not already reflect, when that information shows up, and whether the two sources say the same thing.

MarketSignal AI is a research framework for answering that with controlled experiments. It reads timestamped community and media text, extracts the sentiment each one expresses toward a specific asset, and tests whether those signals improve forecasts and simulated asset selection beyond what market history alone provides.

## The question behind the first release

Can a deep learning model read investor sentiment reliably enough, in both community posts and news headlines, to be worth turning into a market signal?

Every later comparison between sources depends on that. If the classifier only works on one kind of text, any difference between community and media signals could come from the model and not from the information. The first release therefore trains and evaluates financial sentiment classifiers against a strong classical baseline, on held-out data from each domain, before any market data is involved.

## Status

The two corpora are audited and the classical baselines are measured. On 997 held-out Stocktwits messages, TF-IDF with logistic regression reaches 0.762 macro F1 against 0.357 for always answering bullish, and falls to 0.630 on news headlines it never saw. Keeping emoji as tokens was worth almost four points: in this corpus a rocket or a falling chart often says more than the words around it. The BiLSTM, DistilBERT and FinBERT comparison is written and tested and is the next run. Results are in [docs/evaluation.md](docs/evaluation.md), the data in [data/README.md](data/README.md), the reasoning behind each choice in [docs/decisions.md](docs/decisions.md) and the procedure in [docs/methodology.md](docs/methodology.md).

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
