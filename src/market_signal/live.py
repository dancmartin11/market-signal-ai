"""
Score new messages with the trained models, for the dashboard's live demo.

The training commands save what each model needs to predict again:
    TF-IDF + logistic regression: its chosen settings in results/baselines/tfidf_logreg/settings.json.
        The pipeline takes a few seconds to fit, so it is refitted on the training messages rather than
        stored as a pickle, which would tie the file to one scikit-learn version.
    DistilBERT and FinBERT, fine-tuned: weights and tokenizer in models/<name>.
    FinBERT, no training: the public ProsusAI/finbert checkpoint, read with its own three labels.

Every predictor returns one probability per label, so the dashboard can show how sure each model is.
"""

# Import standard libraries
import json
from dataclasses import dataclass
from pathlib import Path

# Import libraries for numerical work and data manipulation
import numpy as np
import pandas as pd

# Import custom market_signal modules
from market_signal.baselines import build_tfidf_logreg, load_splits
from market_signal.metrics import LABELS

# Constants for default paths and model names
DEFAULT_PROCESSED_DIR = Path('data') / 'processed'
DEFAULT_RESULTS_ROOT = Path('results')
DEFAULT_MODELS_ROOT = Path('models')
FINBERT_CHECKPOINT = 'ProsusAI/finbert'

# Folder under models/ and the name shown in the dashboard, matching evaluation.MODELS
FINE_TUNED = {'distilbert': 'DistilBERT, fine-tuned', 'finbert': 'FinBERT, fine-tuned'}


@dataclass
class Prediction:
    """
    One model's reading of one message.
    """
    model: str
    label: str
    probabilities: dict[str, float]


class TfidfPredictor:
    """
    The tuned TF-IDF baseline, refitted on the training messages with its saved settings.
    """
    name = 'TF-IDF + logistic regression'

    def __init__(self, processed_dir: Path = DEFAULT_PROCESSED_DIR, results_root: Path = DEFAULT_RESULTS_ROOT):
        settings = json.loads((Path(results_root) / 'baselines' / 'tfidf_logreg' / 'settings.json').read_text())
        train = load_splits(processed_dir)['train']
        self.pipeline = build_tfidf_logreg(
            tokenizer = settings['tokenizer'],
            ngram_range = tuple(settings['ngram_range']),
            alpha = settings['alpha'],
            )
        self.pipeline.fit(train['text'], train['label'])

    def predict(self, text: str) -> Prediction:
        probabilities = self.pipeline.predict_proba([text])[0]
        by_label = {label: float(p) for label, p in zip(self.pipeline.classes_, probabilities)}

        return Prediction(self.name, max(by_label, key = by_label.get), by_label)

    def top_tokens(self, text: str, k: int = 5) -> pd.DataFrame:
        """
        Return the tokens of the message that pushed the prediction most, with their signed weight.

        A positive weight pushes towards bullish (the second class), a negative one towards bearish.
        """
        vectorizer = self.pipeline.named_steps['tfidf']
        weights = self.pipeline.named_steps['logreg'].coef_[0]
        row = vectorizer.transform([text]).tocoo()
        names = vectorizer.get_feature_names_out()
        contributions = pd.DataFrame({'token': names[row.col], 'weight': row.data * weights[row.col]})

        return contributions.reindex(contributions['weight'].abs().sort_values(ascending = False).index).head(k)


class TransformerPredictor:
    """
    A fine-tuned two-class model saved by market_signal.transformer, or zero-shot FinBERT.
    """

    def __init__(self, model_dir: str | Path, name: str, *, zero_shot: bool = False):
        # Imported here so the dashboard's results pages work without the deep learning extra
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.name = name
        self.zero_shot = zero_shot
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), use_kernels = False).to(self.device).eval()
        # Read the label order from the saved configuration rather than assuming it
        self.labels = [self.model.config.id2label[index].lower() for index in range(self.model.config.num_labels)]

    def predict(self, text: str) -> Prediction:
        # The models were trained on messages with emoji written as words (D005)
        from market_signal.preprocess import emoji_to_words
        from market_signal.transformer import MAX_LENGTH

        batch = self.tokenizer([emoji_to_words(text)], truncation = True, max_length = MAX_LENGTH, return_tensors = 'pt').to(self.device)
        with self.torch.no_grad():
            logits = self.model(**batch).logits[0].cpu().numpy()
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        by_label = dict(zip(self.labels, probabilities.astype(float).tolist()))
        if self.zero_shot:
            # Same reading as the evaluation: whichever of positive and negative scores higher
            label = 'bullish' if by_label['positive'] > by_label['negative'] else 'bearish'
        else:
            label = max(by_label, key = by_label.get)

        return Prediction(self.name, label, by_label)


def available_live_models(models_root: Path = DEFAULT_MODELS_ROOT, results_root: Path = DEFAULT_RESULTS_ROOT) -> dict[str, bool]:
    """
    Report which models the live demo can load, so the dashboard can say what is missing.
    """
    status = {TfidfPredictor.name: (Path(results_root) / 'baselines' / 'tfidf_logreg' / 'settings.json').is_file()}
    for folder, name in FINE_TUNED.items():
        status[name] = (Path(models_root) / folder / 'config.json').is_file()
    status['FinBERT, no training'] = (Path(results_root) / 'finbert_zero_shot' / 'metrics.csv').is_file()

    return status


def agreement(predictions: list[Prediction]) -> str:
    """
    Summarise whether the models agree, in one short sentence.
    """
    labels = [prediction.label for prediction in predictions]
    if not labels:
        return 'No model is loaded.'
    counts = {label: labels.count(label) for label in LABELS}
    if len(labels) == 1:
        return f'The model reads it as {labels[0]}.'
    if max(counts.values()) == len(labels):
        return f'All {len(labels)} models read it as {labels[0]}.'

    return ', '.join(f'{count} {label}' for label, count in counts.items() if count) + '.'
