"""
Check the baseline tokenizer and the shared metrics on small hand-made inputs.
"""

# Import libraries for data manipulation and testing
import numpy as np
import pandas as pd
import pytest

# Import the modules under test
from market_signal.baselines import build_tfidf_logreg, emoji_aware_tokens
from market_signal.metrics import bootstrap_indices, bootstrap_macro_f1, confusion_frame, interval, score


def test_emoji_aware_tokens_keep_emoji_and_cashtags():
    # The default scikit-learn pattern would return only ['to', 'the', 'moon']
    assert emoji_aware_tokens('$TSLA to the moon 🚀🚀') == ['$tsla', 'to', 'the', 'moon', '🚀', '🚀']


def test_unknown_tokenizer_is_rejected():
    with pytest.raises(ValueError):
        build_tfidf_logreg(tokenizer = 'whitespace', ngram_range = (1, 1), alpha = 1.0)


def test_perfect_and_majority_predictions():
    y_true = pd.Series(['bullish', 'bullish', 'bearish', 'bearish'])
    assert score(y_true, y_true)['macro_f1'] == 1.0
    # Always answering bullish gets half the rows right but only half of macro F1's two classes
    majority = score(y_true, pd.Series(['bullish'] * 4))
    assert majority['accuracy'] == 0.5
    assert majority['macro_f1'] == pytest.approx(1 / 3)


def test_confusion_rows_are_true_labels():
    frame = confusion_frame(pd.Series(['bullish', 'bearish']), pd.Series(['bearish', 'bearish']))
    assert frame.loc['true bullish', 'pred bearish'] == 1
    assert frame.loc['true bearish', 'pred bullish'] == 0


def test_bootstrap_is_reproducible_and_paired():
    y_true = pd.Series(['bullish', 'bearish'] * 50)
    first = bootstrap_indices(len(y_true), n_resamples = 20, seed = 0)
    second = bootstrap_indices(len(y_true), n_resamples = 20, seed = 0)
    assert np.array_equal(first, second)
    values = bootstrap_macro_f1(y_true, y_true, indices = first)
    assert interval(values) == (1.0, 1.0)
