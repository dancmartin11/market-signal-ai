"""
Compare every model's saved predictions on the same messages.

Each training command writes results/<model>/<set>.csv with one row per message. This module reads
them back and builds the comparison tables used by notebooks 03 and 04, the evaluation report and the
dashboard:
    a summary per model and set, with a 95% bootstrap interval for macro F1,
    paired differences against the TF-IDF baseline on the same resamples,
    scores for TSLA and for all other tickers separately,
    the drop from the community test to the news transfer test.

Models that have not been run yet are skipped with a note, so the tables can be built at any stage.

Run from the repository root after the models have been trained:
    python -m market_signal.evaluation
"""

# Import standard libraries
import argparse
import re
from pathlib import Path

# Import libraries for numerical work and data manipulation
import numpy as np
import pandas as pd

# Import custom market_signal modules
from market_signal.metrics import bootstrap_indices, bootstrap_macro_f1, interval, score

# Folder under results/ and the name used in tables and charts, in reporting order
DEFAULT_RESULTS_ROOT = Path('results')

MODELS = {
    'baselines/majority': 'Majority class',
    'baselines/tfidf_logreg': 'TF-IDF + logistic regression',
    'finbert_zero_shot': 'FinBERT, no training',
    'bilstm': 'BiLSTM',
    'distilbert': 'DistilBERT, fine-tuned',
    'finbert': 'FinBERT, fine-tuned'
    }

REFERENCE_MODEL = 'baselines/tfidf_logreg'
SETS = {'test': 'Community test', 'news': 'News transfer test'}
N_RESAMPLES = 1000
SEED = 0

# Kinds of message that bag-of-words models are expected to find hard. A message can be in several.
TEXT_SLICES = {
    'Negation': re.compile(r"\b(?:not|no|never|don't|dont|isn't|won't|can't|cant|nothing)\b", re.IGNORECASE),
    'Names the other camp': re.compile(r'\b(?:bears?|bulls?|shorts?|shorters)\b', re.IGNORECASE),
    'Question': re.compile(r'\?'),
    'Short (8 words or fewer)': None
    }


def available_models(results_root: Path = DEFAULT_RESULTS_ROOT) -> list[str]:
    """
    Return the models in MODELS whose test predictions exist, in reporting order.
    """
    found = [model for model in MODELS if (Path(results_root) / model / 'test.csv').is_file()]
    missing = [model for model in MODELS if model not in found]
    if missing:
        print(f'Not run yet, skipped: {", ".join(missing)}')

    return found


def load_predictions(model: str, set_name: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> pd.DataFrame:
    """
    Read one model's predictions on one set, ordered by row.
    """
    return pd.read_csv(Path(results_root) / model / f'{set_name}.csv').sort_values('row').reset_index(drop = True)


def summary_table(models: list[str], results_root: Path = DEFAULT_RESULTS_ROOT) -> pd.DataFrame:
    """
    Return macro F1 with a bootstrap interval, accuracy and per-class F1 for every model and set.
    """
    rows = []
    for set_name, set_label in SETS.items():
        reference = load_predictions(models[0], set_name, results_root)
        indices = bootstrap_indices(len(reference), n_resamples = N_RESAMPLES, seed = SEED)
        for model in models:
            frame = load_predictions(model, set_name, results_root)
            metrics = score(frame['label'], frame['prediction'])
            low, high = interval(bootstrap_macro_f1(frame['label'], frame['prediction'], indices = indices))
            rows.append({
                'model': MODELS[model],
                'set': set_label,
                'n': metrics['n'],
                'macro_f1': metrics['macro_f1'],
                'ci_low': low,
                'ci_high': high,
                'accuracy': metrics['accuracy'],
                'f1_bearish': metrics['f1_bearish'],
                'f1_bullish': metrics['f1_bullish']
                })

    return pd.DataFrame(rows)


def paired_differences(models: list[str], results_root: Path = DEFAULT_RESULTS_ROOT, *, reference: str = REFERENCE_MODEL) -> pd.DataFrame:
    """
    Return each model's macro F1 minus the reference model's, on the same bootstrap resamples.

    Because both models are scored on identical resamples, message difficulty cancels out and the
    interval reflects only how much the gap between them depends on which messages were drawn.
    share_better is the fraction of resamples in which the model beat the reference.
    """
    rows = []
    for set_name, set_label in SETS.items():
        base = load_predictions(reference, set_name, results_root)
        indices = bootstrap_indices(len(base), n_resamples = N_RESAMPLES, seed = SEED)
        base_scores = bootstrap_macro_f1(base['label'], base['prediction'], indices = indices)
        for model in models:
            if model == reference:
                continue
            frame = load_predictions(model, set_name, results_root)
            differences = bootstrap_macro_f1(frame['label'], frame['prediction'], indices = indices) - base_scores
            low, high = interval(differences)
            observed = score(frame['label'], frame['prediction'])['macro_f1'] - score(base['label'], base['prediction'])['macro_f1']
            rows.append({
                'model': MODELS[model],
                'set': set_label,
                'difference': observed,
                'ci_low': low,
                'ci_high': high,
                'share_better': float(np.mean(differences > 0)),
                })

    return pd.DataFrame(rows)


def ticker_slices(models: list[str], results_root: Path = DEFAULT_RESULTS_ROOT) -> pd.DataFrame:
    """
    Return community test macro F1 for TSLA messages and for all other tickers.

    TSLA is 43% of the corpus, and the baseline gives some tickers weight of their own (D004), so a
    model could look strong by knowing TSLA's mood rather than by reading sentiment.
    """
    rows = []
    for model in models:
        frame = load_predictions(model, 'test', results_root)
        for group, mask in (('TSLA', frame['ticker'] == 'TSLA'), ('Other tickers', frame['ticker'] != 'TSLA')):
            metrics = score(frame.loc[mask, 'label'], frame.loc[mask, 'prediction'])
            rows.append({'model': MODELS[model], 'tickers': group, 'n': metrics['n'], 'macro_f1': metrics['macro_f1']})
    df_ticker_slices = pd.DataFrame(rows).pivot(index = 'model', columns = 'tickers', values = 'macro_f1').reindex([MODELS[model] for model in models])
    return df_ticker_slices


def slice_masks(texts: pd.Series) -> dict[str, pd.Series]:
    """
    Return a boolean mask over texts for every slice in TEXT_SLICES.
    """
    masks = {}
    for name, pattern in TEXT_SLICES.items():
        if pattern is None:
            masks[name] = texts.str.split().str.len() <= 8
        else:
            masks[name] = texts.str.contains(pattern)

    return masks


def text_slice_table(models: list[str], texts: pd.Series, results_root: Path = DEFAULT_RESULTS_ROOT) -> pd.DataFrame:
    """
    Return community test macro F1 for each slice of messages and each model.

    Args:
        models: Model folders to include.
        texts: Community test messages in row order, as written by notebook 01.
        results_root: Folder holding each model's predictions.
    Returns:
        DataFrame with one row per slice (plus all messages), a column with its size and one column per model.
    """
    masks = {'All messages': pd.Series(True, index = texts.index), **slice_masks(texts.reset_index(drop = True))}
    rows = []
    for name, mask in masks.items():
        row = {'slice': name, 'n': int(mask.sum())}
        for model in models:
            frame = load_predictions(model, 'test', results_root)
            row[MODELS[model]] = score(frame.loc[mask.to_numpy(), 'label'], frame.loc[mask.to_numpy(), 'prediction'])['macro_f1']
        rows.append(row)

    df_slices = pd.DataFrame(rows).set_index('slice')
    return df_slices


def transfer_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Return each model's macro F1 on the community test, on news, and the drop between them.
    """
    wide = summary.pivot(index = 'model', columns = 'set', values = 'macro_f1')
    wide['drop'] = wide[SETS['test']] - wide[SETS['news']]

    return wide.reindex(summary['model'].unique())


def run(results_root: Path = DEFAULT_RESULTS_ROOT) -> dict[str, pd.DataFrame]:
    """
    Build every comparison table and write them to results/summary/.
    """
    models = available_models(results_root)
    summary = summary_table(models, results_root)
    tables = {
        'summary': summary,
        'paired_differences': paired_differences(models, results_root),
        'ticker_slices': ticker_slices(models, results_root),
        'transfer_gap': transfer_gap(summary),
        }
    output_dir = Path(results_root) / 'summary'
    output_dir.mkdir(parents = True, exist_ok = True)
    for name, table in tables.items():
        table.to_csv(output_dir / f'{name}.csv', index = name in ('ticker_slices', 'transfer_gap'))

    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description = 'Compare saved predictions across models.')
    parser.add_argument('--results-root', type = Path, default = DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    tables = run(args.results_root)
    for name, table in tables.items():
        print(f'\n{name}')
        print(table.round(3).to_string())


if __name__ == '__main__':
    main()
