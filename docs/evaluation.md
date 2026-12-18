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

## 2. Deep learning classifiers

Run on 2026-12-17 on an RTX 3060 Laptop GPU (PyTorch 2.11 with CUDA 12.8, Transformers 5.27.1), seed 0, with `python -m market_signal.bilstm --device cuda` and `python -m market_signal.transformer` (methodology section 5). GPU training is not bit-for-bit deterministic, so a rerun can differ in the third decimal. Comparison tables come from `python -m market_signal.evaluation`; notebook `03_deep_learning.ipynb` shows the training curves.

### 2.1 Settings chosen on validation

| Model | Parameters | Chosen setting | Best epoch | Validation macro F1 | Grid training time |
| --- | --- | --- | --- | --- | --- |
| BiLSTM | 0.6 M | hidden 64, dropout 0.5 | 5 of 15 | 0.739 | 2.5 min |
| DistilBERT, fine-tuned | 67.0 M | learning rate 5e-5 | 3 of 3 | 0.775 | 3.4 min |
| FinBERT, fine-tuned | 109.5 M | learning rate 5e-5 | 3 of 3 | 0.780 | 5.6 min |

Every BiLSTM setting peaked at epoch 5 or 6 and declined afterwards while training loss kept falling. Both transformers chose the highest learning rate in the grid, so a wider search might help them slightly.

### 2.2 Community test

Macro F1 with a 95% paired bootstrap interval (1,000 resamples, seed 0), and the difference from TF-IDF on the same resamples.

| Model | Macro F1 | 95% interval | Accuracy | Difference from TF-IDF | 95% interval | Resamples better |
| --- | --- | --- | --- | --- | --- | --- |
| Majority class | 0.357 | 0.344 to 0.369 | 0.556 | -0.404 | -0.431 to -0.373 | 0% |
| FinBERT, no training | 0.585 | 0.555 to 0.617 | 0.593 | -0.177 | -0.216 to -0.140 | 0% |
| BiLSTM | 0.750 | 0.725 to 0.777 | 0.751 | -0.012 | -0.032 to 0.012 | 19% |
| TF-IDF + logistic regression | 0.762 | 0.734 to 0.786 | 0.765 | | | |
| DistilBERT, fine-tuned | 0.780 | 0.754 to 0.805 | 0.782 | +0.019 | -0.008 to 0.046 | 90% |
| FinBERT, fine-tuned | **0.782** | 0.757 to 0.807 | 0.784 | +0.020 | -0.007 to 0.049 | 92% |

On investor posts no model separates from the TF-IDF baseline: the paired intervals of all three trained deep models include zero. The two fine-tuned transformers lead on 90% or more of the resamples, so a larger test set would likely confirm a small gain, but 997 messages cannot. Financial pretraining adds nothing here (FinBERT and DistilBERT differ by 0.002). FinBERT used as shipped calls 86% of these posts neutral and falls 17.7 points below the baseline, which shows how far investor language is from the news it was trained on.

### 2.3 Cost

| Model | Parameters | Milliseconds per message (GPU) | Community test macro F1 |
| --- | --- | --- | --- |
| BiLSTM | 0.6 M | 0.02 | 0.750 |
| DistilBERT, fine-tuned | 67.0 M | 0.52 | 0.780 |
| FinBERT, fine-tuned | 109.5 M | 1.08 | 0.782 |

Inference time covers the batched forward pass over the community test set, after tokenization. On investor posts alone the transformers' cost buys a gain within the uncertainty; their advantage on news headlines is reported in section 3.

## 3. Transfer to news and error analysis

From `python -m market_signal.evaluation` and notebook `04_transfer_and_errors.ipynb`, on the same predictions as section 2.

### 3.1 From investor posts to news

| Model | Community test | News transfer test | 95% interval (news) | Change | News difference from TF-IDF |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.357 | 0.352 | 0.346 to 0.358 | -0.005 | -0.278 |
| TF-IDF + logistic regression | 0.762 | 0.630 | 0.617 to 0.643 | -0.131 | |
| BiLSTM | 0.750 | 0.588 | 0.574 to 0.602 | -0.162 | -0.043 (-0.058 to -0.027) |
| FinBERT, no training | 0.585 | 0.876 | 0.866 to 0.884 | +0.291 | +0.245 (0.230 to 0.260) |
| DistilBERT, fine-tuned | 0.780 | 0.812 | 0.802 to 0.822 | +0.031 | +0.181 (0.166 to 0.197) |
| FinBERT, fine-tuned | 0.782 | **0.883** | 0.874 to 0.891 | +0.101 | +0.252 (0.238 to 0.267) |

This is where the models separate. The two that learned language only from Stocktwits lose 13 and 16 points on headlines, while both pretrained transformers score higher on news than on posts, and every paired interval against TF-IDF excludes zero. FinBERT as shipped calls 86% of community test posts neutral but only 22% of headlines; fine-tuning on Stocktwits adds 20 points on posts and keeps its news score (the two news intervals overlap). Headlines state their tone more plainly than posts and the positive/negative to bullish/bearish mapping is approximate, so the news scores measure transfer to formal language, not a harder task passed.

### 3.2 TSLA and the other tickers

| Model | Other tickers | TSLA |
| --- | --- | --- |
| TF-IDF + logistic regression | 0.780 | 0.736 |
| BiLSTM | 0.760 | 0.735 |
| DistilBERT, fine-tuned | 0.793 | 0.762 |
| FinBERT, fine-tuned | 0.781 | **0.783** |

No model's lead comes from TSLA. TSLA is harder for every model except fine-tuned FinBERT, and FinBERT's overall lead over TF-IDF comes almost entirely from TSLA: level on the other tickers, 4.7 points ahead on TSLA. TF-IDF's cashtag weights (section 1) help on tickers with a one-sided mood but not on TSLA, whose posts are split close to evenly.

### 3.3 Hard kinds of message

| Slice | Messages | TF-IDF | BiLSTM | DistilBERT | FinBERT | FinBERT, no training |
| --- | --- | --- | --- | --- | --- | --- |
| All messages | 997 | 0.762 | 0.750 | 0.780 | 0.782 | 0.585 |
| Names the other camp | 193 | 0.788 | 0.788 | 0.829 | **0.860** | 0.534 |
| Negation | 113 | 0.788 | 0.796 | 0.743 | 0.796 | 0.602 |
| Question | 109 | **0.798** | 0.771 | 0.725 | 0.759 | 0.400 |
| Short (8 words or fewer) | 194 | 0.755 | 0.703 | 0.775 | **0.791** | 0.569 |

Slices are small and carry no intervals, so they suggest rather than show. The transformers read mockery of the other camp best, which a bag of words cannot separate from a plain mention. Negation and questions show no consistent gain from reading word order.

### 3.4 Errors

A sample of eight errors per set from fine-tuned FinBERT (notebook 04, section 5; the text is not committed). On posts, most errors carry a stance that the words do not state: holders complaining while staying bullish, laughter emoji used to mock either side, chart patterns named without a direction. Several labels look doubtful in isolation, which caps any text-only model. On news, six of eight are positive headlines read as bearish, often about whole markets rather than one company, mixed in tone, or using words such as "lower" and "pare losses" that are good news in a headline and bad news on Stocktwits.

