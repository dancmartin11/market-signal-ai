# MarketSignal AI Evaluation Report

Every number here was observed and is produced by the code at the commit noted under each table. Settings are chosen on the community validation set only; the community test set and the news transfer test are scored once with frozen settings (D004).

## 1. Classical baselines

Run on 2026-12-17 with `python -m market_signal.baselines` (scikit-learn 1.10, CPU, about 10 seconds). Logistic regression is deterministic for a fixed input, so the numbers should match exactly on any machine with the same library versions.

### 1.1 Tuning on validation

Sixteen settings: scikit-learn's default tokenizer or an emoji-aware one that keeps emoji and cashtags, unigrams or unigrams plus bigrams, and regularization alpha of 4, 1, 0.25 or 0.0625.

| Tokenizer | Best n-grams | Best alpha | Validation macro F1 |
| --- | --- | --- | --- |
| Emoji-aware | Unigrams | 1.0 | **0.755** |
| Default | Unigrams + bigrams | 0.25 | 0.717 |

Keeping emoji added 3.8 points of macro F1, more than any other setting. The frozen model uses emoji-aware unigrams with alpha 1.0.

### 1.2 Held-out results

| Model | Set | Messages | Macro F1 | Accuracy | F1 bearish | F1 bullish |
| --- | --- | --- | --- | --- | --- | --- |
| Majority class | Community test | 997 | 0.357 | 0.556 | 0.000 | 0.714 |
| TF-IDF + logistic regression | Community validation | 1,000 | 0.755 | 0.759 | 0.725 | 0.785 |
| TF-IDF + logistic regression | Community test | 997 | **0.762** | 0.765 | 0.732 | 0.791 |
| TF-IDF + logistic regression | News transfer test | 5,200 | 0.630 | 0.650 | 0.545 | 0.716 |

The test score sits within a point of validation, so tuning did not overfit the validation messages. On news headlines, which the model never saw and which carry no emoji, macro F1 falls by 13 points, and bearish headlines suffer most.

The model's largest weights show what it relies on. Emoji rank among the strongest tokens on both sides. "Bears" is the strongest bullish token and "bulls" one of the strongest bearish ones, because investors mostly name the other camp to mock it. Several cashtags carry weight of their own ($DIS and $CCL bearish, $WMT and $V bullish), so part of the score comes from knowing which stocks people were pessimistic about in 2020 rather than from reading sentiment.
