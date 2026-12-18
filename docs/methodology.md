# MarketSignal AI Methodology

This file describes what was actually done and how. Work that is designed but not yet run sits under a "Planned" heading, so a reader can always tell the two apart.

## 1. Source audit

`python -m market_signal.corpora --download` fetches the StockEmotions splits and SEntFiN from the authors' repositories at a pinned commit and checks each file against a SHA-256 digest (data card in [data/README.md](../data/README.md)). Notebook `01_data_audit.ipynb` then profiles both corpora: split sizes and label balance, tickers, dates, length, emoji, and duplicates.

Duplicates are found with a normalized key: lowercase, with links, cashtags, emoji and punctuation removed. The key is used only for matching; models always read the original message. Validation and test messages whose key appears in an earlier split are removed. Three test messages were removed this way on 2026-12-17.

## 2. Label policy and splits

The target is the author-declared stance of a community message, bullish or bearish (D004). Labels are kept as published. StockEmotions has no neutral class, and an unlabeled message would not be treated as neutral.

The authors' split is kept: 8,000 training, 1,000 validation and 997 test messages after deduplication. It is random across 2020, not chronological, so results describe how well a model reads sentiment, not how it would perform on later messages. Every vectorizer, vocabulary and model is fitted on training messages only, settings are chosen on validation, and the test set is scored once after settings are frozen.

The news transfer test keeps SEntFiN headlines that name one company and are labeled positive or negative, kept once each: 5,200 headlines, mapped positive to bullish and negative to bearish. No model is trained or tuned on them.

The evaluation sets are written to `data/processed/community.csv` and `data/processed/news_transfer.csv`, which every later notebook reads.

## 3. Metrics

Every model is scored by `market_signal.metrics` on the same sets. Macro F1 is the primary metric because it weighs both classes equally, so a model gains nothing by leaning toward the majority label. Per-class precision, recall and F1, accuracy and the confusion matrix are reported next to it. Differences between models are judged with a paired bootstrap: 1,000 resamples of the test messages with seed 0, shared by every model, give an interval for each score and for each difference.

## 4. Classical baselines

`python -m market_signal.baselines` fits a majority-class model and a TF-IDF plus logistic regression model on the training messages. The TF-IDF model is tuned over 16 settings on validation (tokenizer, n-gram range and regularization strength), with `min_df = 2` and sublinear term frequency throughout. The emoji-aware tokenizer lowercases the text and keeps words, cashtags and individual emoji as tokens. The best setting is refitted on training messages and scored once on the community test set and the news transfer test. Predictions for every set are saved under `results/baselines/` for later comparison. Results are in [evaluation.md](evaluation.md), section 1.

## 5. Deep learning classifiers

Run on 2026-12-17 on an RTX 3060 Laptop GPU. Results are in [evaluation.md](evaluation.md), section 2.

### 5.1 BiLSTM

`python -m market_signal.bilstm` tokenizes messages with the same emoji-aware pattern as the baseline and keeps tokens seen at least twice in training (about 5,000). Each message is cut or padded to 64 tokens. The model is a 100-dimensional embedding, a bidirectional LSTM, max pooling over the real tokens and a two-way linear output, trained with Adam at a learning rate of 0.001 in batches of 64 for up to 15 epochs. Sequences are packed so that the backward direction starts at each message's last real token rather than at the padding; a unit test checks that extra padding leaves the output unchanged. Four settings (hidden size 64 or 128, dropout 0.3 or 0.5) are compared on validation, keeping each run's best epoch.

### 5.2 Transformers

`python -m market_signal.transformer` fine-tunes a Hugging Face checkpoint with the Trainer. Emoji are written as words first (D005). Messages are cut at 128 tokens and padded per batch. The checkpoint's output layer is replaced by a new two-class layer, and the whole network trains for three epochs in batches of 32 with weight decay 0.01, a linear warm-up over the first tenth of the steps and mixed precision on the GPU. Three learning rates are compared on validation and the best epoch of the best rate is kept (D006). The chosen model is saved under `models/` for the error analysis. Models are loaded with `use_kernels = False`, so the standard PyTorch layers are used and nothing is fetched from the Hugging Face Hub during training (D006).

The zero-shot reference passes the converted messages through FinBERT's own three-way head and predicts bullish when its positive score exceeds its negative score. The share of messages whose top output was neutral is reported with it.

## 6. Comparison and error analysis

Run on 2026-12-17. Results are in [evaluation.md](evaluation.md), section 3.

`python -m market_signal.evaluation` reads every model's saved predictions and writes, under `results/summary/`, the score of each model on each set with a 95% bootstrap interval, its difference from the TF-IDF baseline on the same 1,000 resamples, community test scores for TSLA and for the other tickers, and the drop from the community test to the news test. Notebook 04 adds scores for four kinds of message found by simple patterns (negation, naming the other camp, questions, eight words or fewer) and a sample of errors from the best model.
