"""
Check the live demo's predictors on small hand-made data, without trained models.
"""

# Import standard libraries
import json
from pathlib import Path

# Import libraries for data manipulation and testing
import pandas as pd

# Import the module under test
from market_signal.live import Prediction, TfidfPredictor, agreement, available_live_models


def write_tiny_project(root: Path) -> None:
    """
    Write a processed corpus and baseline settings just large enough to fit the TF-IDF model.
    """
    bullish = ['$abc calls 🚀', 'buying more $abc 🚀', 'calls are printing', 'long $abc 🚀 calls']
    bearish = ['$abc puts 📉', 'selling all $abc 📉', 'puts are printing', 'short $abc 📉 puts']
    community = pd.DataFrame({
        'id': range(8),
        'date': '2020-01-01',
        'ticker': 'ABC',
        'text': bullish + bearish,
        'label': ['bullish'] * 4 + ['bearish'] * 4,
        'split': 'train',
        })
    (root / 'processed').mkdir()
    community.to_csv(root / 'processed' / 'community.csv', index = False)
    community.drop(columns = ['split', 'ticker']).to_csv(root / 'processed' / 'news_transfer.csv', index = False)
    settings_dir = root / 'results' / 'baselines' / 'tfidf_logreg'
    settings_dir.mkdir(parents = True)
    settings_dir.joinpath('settings.json').write_text(json.dumps({'tokenizer': 'emoji_aware', 'ngram_range': [1, 1], 'alpha': 1.0}))


def test_tfidf_predictor_reads_emoji_and_explains_itself(tmp_path: Path):
    write_tiny_project(tmp_path)
    predictor = TfidfPredictor(tmp_path / 'processed', tmp_path / 'results')
    prediction = predictor.predict('$abc 🚀')
    assert prediction.label == 'bullish'
    assert abs(sum(prediction.probabilities.values()) - 1) < 1e-9
    tokens = predictor.top_tokens('puts 📉')
    assert set(tokens['token']) == {'puts', '📉'}
    assert (tokens['weight'] < 0).all()


def test_missing_models_are_reported_not_raised(tmp_path: Path):
    write_tiny_project(tmp_path)
    status = available_live_models(tmp_path / 'models', tmp_path / 'results')
    assert status['TF-IDF + logistic regression'] is True
    assert status['DistilBERT, fine-tuned'] is False


def test_agreement_sentence():
    bullish = Prediction('a', 'bullish', {})
    bearish = Prediction('b', 'bearish', {})
    assert agreement([bullish, bullish]) == 'All 2 models read it as bullish.'
    assert agreement([bullish, bearish, bearish]) == '2 bearish, 1 bullish.'
    assert agreement([bearish]) == 'The model reads it as bearish.'
    assert agreement([]) == 'No model is loaded.'
