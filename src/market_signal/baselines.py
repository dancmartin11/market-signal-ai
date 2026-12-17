"""
Classical baselines for bullish or bearish classification.

Two models set the bar for the deep learning models:
    Majority class: always predicts the most common training label. Anything useful must beat it.
    TF-IDF with logistic regression: the strongest of the midterm's model family on short text.

The default scikit-learn tokenizer keeps only runs of two or more letters or digits, so it silently drops
emoji and the $ of a cashtag. The audit showed that emoji carry much of the sentiment in this corpus
(D004), so the tokenizer is a setting here, chosen on validation like every other one.

Run from the repository root after notebook 01 has written data/processed/:
    python -m market_signal.baselines
"""

# Import standard libraries
import argparse
import itertools
import json
import re
from pathlib import Path

# Import libraries for data manipulation and machine learning
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Import custom market_signal modules
from market_signal.metrics import save_predictions, score

# Directories and random seed for reproducibility
SEED = 0
DEFAULT_PROCESSED_DIR = Path('data') / 'processed'
DEFAULT_RESULTS_DIR = Path('results') / 'baselines'

# Words (letters, digits, apostrophes), cashtags, and single emoji or pictographic symbols
EMOJI_AWARE_PATTERN = re.compile(r"\$?[a-z0-9][a-z0-9'.]*|[\U0001F300-\U0001FAFF\u2600-\u27BF]")
TOKENIZERS = ('default', 'emoji_aware')
NGRAM_RANGES = ((1, 1), (1, 2))

# Regularization strength; scikit-learn 1.10 replaced C with alpha = 1 / C. Larger alpha means a simpler model.
ALPHA_VALUES = (4.0, 1.0, 0.25, 0.0625)


def emoji_aware_tokens(text: str) -> list[str]:
    """
    Split lowercased text into words, cashtags and individual emoji.
    """
    return EMOJI_AWARE_PATTERN.findall(text.lower())


def build_tfidf_logreg(*, tokenizer: str, ngram_range: tuple[int, int], alpha: float) -> Pipeline:
    """
    Build a TF-IDF and logistic regression pipeline.

    Args:
        tokenizer: 'default' for scikit-learn's word pattern, 'emoji_aware' to keep emoji and cashtags.
        ngram_range: Smallest and largest n-gram length.
        alpha: Regularization strength of the logistic regression.
    Returns:
        An unfitted scikit-learn pipeline.
    """
    if tokenizer not in TOKENIZERS:
        raise ValueError(f'Unknown tokenizer {tokenizer!r}; expected one of {TOKENIZERS}')
    vectorizer_args = {'ngram_range': ngram_range, 'min_df': 2, 'sublinear_tf': True}
    if tokenizer == 'emoji_aware':
        vectorizer_args.update({'tokenizer': emoji_aware_tokens, 'token_pattern': None, 'lowercase': False})

    # Build the pipeline with TF-IDF vectorizer and logistic regression classifier
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(**vectorizer_args)),
        ('logreg', LogisticRegression(alpha = alpha, max_iter = 2000, random_state = SEED))
        ])

    return pipeline


def load_splits(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """
    Read the evaluation sets written by notebook 01.

    Returns:
        Dictionary with train, val, test (community) and news (transfer) DataFrames.
    """
    community = pd.read_csv(Path(processed_dir) / 'community.csv')
    splits = {split: community[community['split'] == split].reset_index(drop = True) for split in ('train', 'val', 'test')}
    splits['news'] = pd.read_csv(Path(processed_dir) / 'news_transfer.csv')

    return splits


def tune_on_validation(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """
    Fit every grid setting on training messages and score it on validation.

    Returns:
        One row per setting with its validation metrics, best macro F1 first.
    """
    rows = []
    for tokenizer, ngram_range, alpha in itertools.product(TOKENIZERS, NGRAM_RANGES, ALPHA_VALUES):
        model = build_tfidf_logreg(tokenizer = tokenizer, ngram_range = ngram_range, alpha = alpha)
        model.fit(train['text'], train['label'])
        metrics = score(val['label'], model.predict(val['text']))
        rows.append({'tokenizer': tokenizer, 'ngram_range': f'{ngram_range[0]}-{ngram_range[1]}', 'alpha': alpha, **metrics})

    df_grid = pd.DataFrame(rows).sort_values('macro_f1', ascending = False).reset_index(drop = True)

    return df_grid


def run(processed_dir: Path = DEFAULT_PROCESSED_DIR, results_dir: Path = DEFAULT_RESULTS_DIR) -> pd.DataFrame:
    """
    Tune the TF-IDF model on validation, then score both baselines on every set once.

    Returns:
        DataFrame of metrics, one row per model and evaluation set.
    """
    results_dir = Path(results_dir)
    splits = load_splits(processed_dir)
    grid = tune_on_validation(splits['train'], splits['val'])
    results_dir.mkdir(parents = True, exist_ok = True)
    grid.to_csv(results_dir / 'validation_grid.csv', index = False)

    best = grid.iloc[0]
    ngram_range = tuple(int(part) for part in best['ngram_range'].split('-'))
    models = {
        'majority': DummyClassifier(strategy = 'most_frequent'),
        'tfidf_logreg': build_tfidf_logreg(tokenizer = best['tokenizer'], ngram_range = ngram_range, alpha = float(best['alpha'])),
        }

    rows = []
    for name, model in models.items():
        model.fit(splits['train']['text'], splits['train']['label'])
        for set_name in ('val', 'test', 'news'):
            predictions = model.predict(splits[set_name]['text'])
            save_predictions(splits[set_name], predictions, results_dir / name / f'{set_name}.csv')
            rows.append({'model': name, 'set': set_name, **score(splits[set_name]['label'], predictions)})

    settings = {'tokenizer': best['tokenizer'], 'ngram_range': list(ngram_range), 'alpha': float(best['alpha']), 'seed': SEED}
    (results_dir / 'tfidf_logreg' / 'settings.json').write_text(json.dumps(settings, indent = 2))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / 'metrics.csv', index = False)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description = 'Tune and score the classical baselines.')
    parser.add_argument('--processed-dir', type = Path, default = DEFAULT_PROCESSED_DIR)
    parser.add_argument('--results-dir', type = Path, default = DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    metrics = run(args.processed_dir, args.results_dir)
    print(metrics[['model', 'set', 'n', 'macro_f1', 'accuracy']].round(3).to_string(index = False))


if __name__ == '__main__':
    main()
