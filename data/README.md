# Data Sources

Labeled text trains and evaluates the sentiment models. Timestamped text and market data feed the research experiments later. The two roles are kept apart: a dataset's publication date says nothing about when its messages were written, and a benchmark built for classification is not automatically a fair sample of what investors were reading on a given day.

StockEmotions and SEntFiN were adopted for the first release on 2026-12-17 (D004); their data cards follow the tables. The other rows record what was checked that day and what still has to be confirmed.

## Labeled corpora for the NLP milestone

| Candidate | Domain | What it contains | Licence or terms | Open questions |
| --- | --- | --- | --- | --- |
| [StockEmotions](https://github.com/adlnlp/stockemotions) ([Lee et al. 2023](https://arxiv.org/abs/2301.09279)) | Community (Stocktwits) | 10,000 messages from 2020 with author-declared bullish or bearish sentiment and 12 emotion labels, split 8,000 / 1,000 / 1,000 by the authors. 37 tickers in train. | No licence file in the repository. The README says collection followed Stocktwits and Yahoo Finance terms and that data will be removed on request. | Permitted uses beyond research, whether the published split groups near duplicates, how emoji and cashtags were processed. |
| [SEntFiN 1.0](https://github.com/pyRis/SEntFiN) ([Sinha et al. 2022](https://arxiv.org/abs/2305.12257)) | News headlines | 10,753 headlines with a positive, negative or neutral label per mentioned entity. About 26% of headlines name more than one entity. | MIT licence on the repository. | The headlines come from Indian financial media, so the entities and phrasing differ from US markets. The `Decisions` column is a Python-style dict that breaks on apostrophes in entity names and needs a tolerant parser. |
| [FiQA 2018](https://sites.google.com/view/fiqa/home) | Headlines and microblogs | Aspect-based sentiment with continuous scores. | To be checked. | Small and older. Scores would need a documented threshold to become classes. |
| Financial PhraseBank ([Malo et al. 2014](https://arxiv.org/abs/1307.5336)) | News sentences | Sentences labeled positive, negative or neutral by annotator agreement. | To be checked. | FinBERT was trained on it, so it cannot serve as a fair test set for FinBERT. |

## Research corpora for later phases

| Candidate | Planned use | What was observed | Open questions |
| --- | --- | --- | --- |
| [Stocktwits 2008 to 2022 archive](https://github.com/Jaxingjili/StockTwits-from-2008-to-2022) | Community signal over time | The S3 bucket `stocktwits-nyu` answers anonymous listing requests. Message files are split into numbered CSV parts of roughly 120 MB each. | No licence is stated in the repository. Coverage per ticker and per day, and the terms for training and publication, must be settled before any bulk download. |
| [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) ([Dong et al. 2024](https://arxiv.org/abs/2402.06698)) | Media signal over time | Over 10 million rows, 29.6 GB, CC BY-NC 4.0. Columns include date, title, ticker, publisher and article text. | Noncommercial only. Publisher mix and per-ticker coverage over the overlap window with Stocktwits. |
| [Alpaca market data](https://docs.alpaca.markets/us/docs/about-market-data-api) | Prices and volume | Not checked yet. | Account entitlement, history depth and adjustment rules. |
| Reddit | Second community source | Not in scope for the first release. | Requires authorized access for research use. The midterm collector is a reference, not a permission. |

Keep raw files under `data/raw/` and working files under `data/local/`. Both are ignored by Git.

## StockEmotions data card

| Item | Value |
| --- | --- |
| Files | `train_stockemo.csv`, `val_stockemo.csv`, `test_stockemo.csv` from commit `eb8390f` of [adlnlp/stockemotions](https://github.com/adlnlp/stockemotions) |
| SHA-256 | Pinned in `market_signal.corpora.SOURCE_FILES` and checked on every load |
| Local path | `data/raw/stockemotions/` (ignored by Git) |
| Observations | Stocktwits messages dated 2020-01-01 to 2020-12-31 |
| Label | `senti_label`: bullish or bearish, declared by the message's author. The 12 emotion labels are kept but not used. |
| Text used | `original`, the message as posted. The authors' `processed` column replaces emoji with words and is not used. |
| Terms | No licence file. The README states that collection followed Stocktwits and Yahoo Finance terms and that data will be removed on request. Message text is not redistributed here. |

### Audit (2026-12-17)

Produced by `notebooks/01_data_audit.ipynb`.

| Split | Messages | Bullish share | Notes |
| --- | --- | --- | --- |
| Train | 8,000 | 0.548 | 6 repeated lines, one with conflicting labels |
| Validation | 1,000 | 0.537 | |
| Test | 997 | 0.556 | 3 messages removed as near duplicates of training messages |

- 37 tickers. TSLA is 43.4% of messages, AAPL 17.2%.
- Median length 13 words, maximum 56. Every message has exactly one cashtag, and 99.6% contain an emoji.
- Some emoji are almost labels on their own in training: rocket 94% bullish (746 messages), chart up 97% bullish (135), chart down 98% bearish (104).

## SEntFiN data card

| Item | Value |
| --- | --- |
| File | `SEntFiN.csv` from commit `eba4361` of [pyRis/SEntFiN](https://github.com/pyRis/SEntFiN) |
| Local path | `data/raw/sentfin/` (ignored by Git) |
| Content | 10,753 headlines and 14,404 headline-entity pairs. 26.5% of headlines name more than one entity. |
| Label | Positive, negative or neutral sentiment toward each named entity |
| Licence | MIT |
| Parsing | The `Decisions` column looks like a Python dict but does not escape apostrophes in entity names, so `market_signal.corpora.parse_entity_labels` matches each pair by pattern instead of `ast.literal_eval`. |
| Use | Transfer test only: 5,200 single-entity headlines labeled positive (2,829, read as bullish) or negative (2,371, read as bearish), each kept once. |
