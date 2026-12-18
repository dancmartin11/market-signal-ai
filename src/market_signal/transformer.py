"""
Fine-tune pretrained transformers on the community messages, and score FinBERT as it ships.

Two checkpoints are compared on the same messages:
    distilbert-base-uncased: a general English model, the one used in the course notebooks. 66M parameters.
    ProsusAI/finbert: BERT further pretrained on Reuters financial news and fine-tuned on Financial PhraseBank. 110M parameters.

If FinBERT beats DistilBERT, financial pretraining helps even on informal investor posts. If it does not,
its news-style knowledge does not transfer to Stocktwits language, which is a finding in itself.

Fine-tuning replaces each model's output layer with a new two-class layer (bearish, bullish) and trains
the whole network for a few epochs at a small learning rate. The learning rate is chosen on validation,
and within each run the epoch with the best validation macro F1 is kept.

FinBERT is also scored with no training at all, as a reference: its positive and negative outputs are
read as bullish and bearish (D004). That measures what an off-the-shelf financial sentiment model gets
right about investor stance.

Messages are passed through emoji_to_words first, because neither vocabulary has emoji (D005).

Run from the repository root after notebook 01 has written data/processed/ (a GPU is strongly advised):
    python -m market_signal.transformer --checkpoint distilbert-base-uncased --name distilbert
    python -m market_signal.transformer --checkpoint ProsusAI/finbert --name finbert
    python -m market_signal.transformer --checkpoint ProsusAI/finbert --name finbert_zero_shot --zero-shot
"""

# Import standard libraries
import argparse
import json
import shutil
import time
from pathlib import Path

# Import libraries for numerical work, data manipulation and deep learning
import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

# Import custom market_signal modules
from market_signal.baselines import load_splits
from market_signal.metrics import LABELS, save_predictions, score
from market_signal.preprocess import emoji_to_words

# Constants and hyperparameters
SEED = 0
DEFAULT_PROCESSED_DIR = Path('data') / 'processed'
DEFAULT_RESULTS_ROOT = Path('results')
DEFAULT_RUNS_ROOT = Path('runs')
MAX_LENGTH = 128  # Covers the longest message once emoji are written out as words
EPOCHS = 3
BATCH_SIZE = 32
WEIGHT_DECAY = 0.01

# Grid searched on validation. 2e-5 to 5e-5 is the range the BERT authors recommend for fine-tuning.
LEARNING_RATES = (2e-5, 3e-5, 5e-5)
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


class EncodedTexts(torch.utils.data.Dataset):
    """
    Tokenized texts and optional label ids, in the form the Trainer expects.
    """

    def __init__(self, encodings: dict, labels: list[int] | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings['input_ids'])

    def __getitem__(self, index: int) -> dict:
        item = {key: values[index] for key, values in self.encodings.items()}
        if self.labels is not None:
            item['labels'] = self.labels[index]
        return item


def encode_frame(frame: pd.DataFrame, tokenizer, *, with_labels: bool = True) -> EncodedTexts:
    """
    Convert emoji to words, tokenize, and attach label ids.

    Padding is left to the data collator, which pads each batch only to its longest message.
    """
    texts = [emoji_to_words(text) for text in frame['text']]
    encodings = tokenizer(texts, truncation = True, max_length = MAX_LENGTH)
    labels = frame['label'].map(LABEL_TO_ID).tolist() if with_labels else None

    return EncodedTexts(encodings, labels)


def unknown_token_share(texts: pd.Series, tokenizer, *, convert_emoji: bool) -> float:
    """
    Return the share of messages that contain at least one [UNK] token after tokenization.

    Used to check D005: without conversion, emoji fall outside the vocabulary.
    """
    unknown_id = tokenizer.unk_token_id
    prepared = [emoji_to_words(text) if convert_emoji else text for text in texts]
    encoded = tokenizer(prepared, truncation = True, max_length = MAX_LENGTH)['input_ids']

    return float(np.mean([unknown_id in ids for ids in encoded]))


def macro_f1_from_logits(evaluation) -> dict:
    """
    Compute validation macro F1 for the Trainer from logits and label ids.
    """
    logits, label_ids = evaluation
    predictions = np.array(LABELS)[np.argmax(logits, axis = 1)]

    macro_f1 = {'macro_f1': score(pd.Series(np.array(LABELS)[label_ids]), pd.Series(predictions))['macro_f1']}

    return macro_f1


def fine_tune(checkpoint: str, splits: dict[str, pd.DataFrame], *, learning_rate: float, output_dir: Path, seed: int = SEED) -> tuple[Trainer, pd.DataFrame, float]:
    """
    Fine-tune one checkpoint at one learning rate and keep its best epoch.

    Args:
        checkpoint: Hugging Face model id.
        splits: Output of load_splits.
        learning_rate: Peak learning rate of the linear decay schedule.
        output_dir: Folder for the Trainer's checkpoints (ignored by Git).
        seed: Seed for weight initialization of the new output layer and for batch order.
    Returns:
        The trainer with the best epoch's weights loaded, the per-epoch validation history, and training seconds.
    """
    # Set the seed for reproducibility of the new output layer and batch order
    transformers.set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels = len(LABELS),
        id2label = dict(enumerate(LABELS)),
        label2id = LABEL_TO_ID,
        ignore_mismatched_sizes = True, # FinBERT ships a three-class head (positive, negative, neutral); it is replaced by a new two-class one
        use_kernels = False # Hub kernels are fetched from the Hugging Face Hub at run time and are not pinned (see D006)
        )
    
    # The Trainer's TrainingArguments control the learning rate schedule, checkpointing, and evaluation
    arguments = TrainingArguments(
        output_dir = str(output_dir),
        learning_rate = learning_rate,
        num_train_epochs = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size = 2 * BATCH_SIZE,
        weight_decay = WEIGHT_DECAY,
        warmup_steps = int(0.1 * EPOCHS * np.ceil(len(splits['train']) / BATCH_SIZE)), # Raise the learning rate over the first tenth of training so the new output layer does not disturb the pretrained weights
        eval_strategy = 'epoch',
        save_strategy = 'epoch',
        save_total_limit = 1,
        load_best_model_at_end = True,
        metric_for_best_model = 'macro_f1',
        logging_strategy = 'epoch',
        fp16 = torch.cuda.is_available(),
        report_to = 'none',
        seed = seed
        )
    trainer = Trainer(
        model = model,
        args = arguments,
        train_dataset = encode_frame(splits['train'], tokenizer),
        eval_dataset = encode_frame(splits['val'], tokenizer),
        processing_class = tokenizer,
        data_collator = DataCollatorWithPadding(tokenizer),
        compute_metrics = macro_f1_from_logits
        )
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    history = pd.DataFrame([row for row in trainer.state.log_history if 'eval_macro_f1' in row])

    return trainer, history[['epoch', 'eval_loss', 'eval_macro_f1']], elapsed


def predict_labels(trainer: Trainer, frame: pd.DataFrame) -> tuple[pd.Series, float]:
    """
    Predict bullish or bearish for every row and time it.

    Returns:
        Predicted labels and milliseconds per message.
    """
    dataset = encode_frame(frame, trainer.processing_class, with_labels = False)
    start = time.perf_counter()
    logits = trainer.predict(dataset).predictions
    elapsed = time.perf_counter() - start

    return pd.Series(np.array(LABELS)[np.argmax(logits, axis = 1)]), 1000 * elapsed / len(frame)


def zero_shot_finbert(checkpoint: str, frame: pd.DataFrame, *, device: torch.device) -> tuple[pd.Series, float]:
    """
    Label messages with FinBERT's own head, reading positive as bullish and negative as bearish.

    FinBERT also has a neutral output. Since every message here is bullish or bearish, the prediction is
    whichever of positive and negative scores higher, and the share of messages FinBERT would have called
    neutral is returned alongside.

    Returns:
        Predicted labels and the share of messages whose top output was neutral.
    """
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, use_kernels = False).to(device).eval()
    
    # Read the label order from the model's configuration rather than assuming it
    index = {label.lower(): position for position, label in model.config.id2label.items()}
    texts = [emoji_to_words(text) for text in frame['text']]
    logits = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = tokenizer(texts[start:start + 64], truncation = True, max_length = MAX_LENGTH, padding = True, return_tensors = 'pt').to(device)
            logits.append(model(**batch).logits.cpu().numpy())
    logits = np.concatenate(logits)
    neutral_share = float(np.mean(np.argmax(logits, axis = 1) == index['neutral']))
    bullish = logits[:, index['positive']] > logits[:, index['negative']]

    predicted_labels = pd.Series(np.where(bullish, 'bullish', 'bearish'))

    return predicted_labels, neutral_share


def run(checkpoint: str, name: str, *, zero_shot: bool = False, processed_dir: Path = DEFAULT_PROCESSED_DIR,
        results_root: Path = DEFAULT_RESULTS_ROOT,runs_root: Path = DEFAULT_RUNS_ROOT) -> pd.DataFrame:
    """
    Fine-tune over the learning rate grid (or score zero-shot), then score every set once.

    Returns:
        DataFrame of metrics, one row per evaluation set.
    """
    results_dir = Path(results_root) / name
    results_dir.mkdir(parents = True, exist_ok = True)
    splits = load_splits(processed_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    environment = {
        'checkpoint': checkpoint,
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'seed': SEED
        }

    # Score FinBERT zero-shot if requested, otherwise fine-tune over the learning rate grid
    rows = []
    if zero_shot:
        for set_name in ('val', 'test', 'news'):
            predictions, neutral_share = zero_shot_finbert(checkpoint, splits[set_name], device = device)
            save_predictions(splits[set_name], predictions, results_dir / f'{set_name}.csv')
            rows.append({'model': name, 'set': set_name, **score(splits[set_name]['label'], predictions), 'neutral_share': neutral_share})
        (results_dir / 'settings.json').write_text(json.dumps({**environment, 'zero_shot': True}, indent = 2))
        metrics = pd.DataFrame(rows)
        metrics.to_csv(results_dir / 'metrics.csv', index = False)
        return metrics

    grid_rows, histories, best = [], [], None
    for learning_rate in LEARNING_RATES:
        output_dir = Path(runs_root) / name / f'lr_{learning_rate:g}'
        trainer, history, elapsed = fine_tune(checkpoint, splits, learning_rate = learning_rate, output_dir = output_dir)
        best_row = history.loc[history['eval_macro_f1'].idxmax()]
        grid_rows.append({
            'learning_rate': learning_rate,
            'best_epoch': int(best_row['epoch']),
            'val_macro_f1': best_row['eval_macro_f1'],
            'train_seconds': elapsed
            })
        histories.append(history.assign(learning_rate = learning_rate))
        if best is None or best_row['eval_macro_f1'] > best[0]:
            best = (best_row['eval_macro_f1'], trainer, learning_rate, int(best_row['epoch']))
        else:
            # Free the GPU memory of a setting that lost before training the next one
            del trainer
            torch.cuda.empty_cache()

    pd.DataFrame(grid_rows).sort_values('val_macro_f1', ascending = False).to_csv(results_dir / 'validation_grid.csv', index = False)
    pd.concat(histories).to_csv(results_dir / 'history.csv', index = False)

    # Score the chosen model once on every set
    _, trainer, learning_rate, best_epoch = best
    for set_name in ('val', 'test', 'news'):
        predictions, ms_per_message = predict_labels(trainer, splits[set_name])
        save_predictions(splits[set_name], predictions, results_dir / f'{set_name}.csv')
        rows.append({'model': name, 'set': set_name, **score(splits[set_name]['label'], predictions), 'ms_per_message': ms_per_message})

    # Keep the chosen model for the error analysis and any demo; the per-run checkpoints can go
    model_dir = Path('models') / name
    trainer.save_model(str(model_dir))
    shutil.rmtree(Path(runs_root) / name, ignore_errors = True)

    settings = {
        **environment,
        'learning_rate': learning_rate,
        'best_epoch': best_epoch,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'weight_decay': WEIGHT_DECAY,
        'max_length': MAX_LENGTH,
        'emoji_to_words': True,
        'parameters': sum(parameter.numel() for parameter in trainer.model.parameters()),
        'model_dir': str(model_dir)
        }
    (results_dir / 'settings.json').write_text(json.dumps(settings, indent = 2))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / 'metrics.csv', index = False)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description = 'Fine-tune or zero-shot score a transformer classifier.')
    parser.add_argument('--checkpoint', required = True, help = 'Hugging Face model id, e.g. distilbert-base-uncased')
    parser.add_argument('--name', required = True, help = 'Folder name under results/, e.g. distilbert')
    parser.add_argument('--zero-shot', action = 'store_true', help = "Score FinBERT's own head without training")
    parser.add_argument('--processed-dir', type = Path, default = DEFAULT_PROCESSED_DIR)
    args = parser.parse_args()
    metrics = run(args.checkpoint, args.name, zero_shot = args.zero_shot, processed_dir = args.processed_dir)
    print(metrics[['model', 'set', 'n', 'macro_f1', 'accuracy']].round(3).to_string(index = False))


if __name__ == '__main__':
    main()