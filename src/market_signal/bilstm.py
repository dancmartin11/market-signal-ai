"""
A bidirectional LSTM classifier trained from scratch on the community messages.

The model reads a message as a sequence of tokens (words, cashtags and emoji, as in the baseline), so unlike
TF-IDF it sees word order: it can in principle tell "bears are winning" from "bears are getting crushed".
Each token is mapped to a learned embedding, an LSTM reads the sequence in both directions, and the
largest value of each hidden feature over the sequence (max pooling) feeds a linear layer with two outputs.

Nothing is pretrained. Comparing it with the transformers in market_signal.transformer shows how much
of their result comes from what they learned before seeing a single Stocktwits message.

Run from the repository root after notebook 01 has written data/processed/:
    python -m market_signal.bilstm
"""

# Import standard libraries
import argparse
import itertools
import json
import time
from collections import Counter
from pathlib import Path

# Import libraries for numerical work, data manipulation and deep learning
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Import custom market_signal modules
from market_signal.baselines import emoji_aware_tokens, load_splits
from market_signal.metrics import LABELS, save_predictions, score

# Constants and hyperparameters
SEED = 0
DEFAULT_PROCESSED_DIR = Path('data') / 'processed'
DEFAULT_RESULTS_DIR = Path('results') / 'bilstm'
PAD, UNK = '<pad>', '<unk>'
MAX_TOKENS = 64  # The longest training message has 56 words; emoji and cashtags add a few tokens
EMBEDDING_DIM = 100
EPOCHS = 15  # The best epoch is kept, so extra epochs cost time but cannot hurt the chosen model
BATCH_SIZE = 64
LEARNING_RATE = 1e-3

# Grid searched on validation
HIDDEN_SIZES = (64, 128)
DROPOUTS = (0.3, 0.5)


def set_seed(seed: int) -> None:
    """
    Seed Python's, NumPy's and PyTorch's generators so a run can be repeated.

    cuDNN is asked for deterministic kernels; on a GPU a few operations can still differ in the last
    decimal places between runs, which is why results are reported to three decimals.
    """
    
    # Seed Python's built-in random number generator
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_vocabulary(texts: pd.Series, *, min_count: int = 2) -> dict[str, int]:
    """
    Map every token seen at least min_count times in the training texts to an integer id.

    Ids 0 and 1 are reserved for padding and for tokens outside the vocabulary.
    """
    counts = Counter(token for text in texts for token in emoji_aware_tokens(text))
    kept = sorted(token for token, count in counts.items() if count >= min_count)

    vocabulary = {PAD: 0, UNK: 1, **{token: index + 2 for index, token in enumerate(kept)}}

    return vocabulary


def encode(texts: pd.Series, vocabulary: dict[str, int], *, max_tokens: int = MAX_TOKENS) -> torch.Tensor:
    """
    Turn texts into a padded (n_texts, max_tokens) tensor of token ids.
    """
    ids = np.zeros((len(texts), max_tokens), dtype = np.int64)
    for row, text in enumerate(texts):
        tokens = [vocabulary.get(token, 1) for token in emoji_aware_tokens(text)][:max_tokens]
        ids[row, :len(tokens)] = tokens

    return torch.from_numpy(ids)


class BiLSTMClassifier(nn.Module):
    """
    Embedding, bidirectional LSTM, max pooling over time and a linear output layer.
    """

    def __init__(self, vocab_size: int, *, embedding_dim: int, hidden_size: int, dropout: float, n_classes: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = 0)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first = True, bidirectional = True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden_size, n_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Return class logits for a batch of padded token ids.
        """
        lengths = (token_ids != 0).sum(dim = 1).clamp(min = 1).cpu()
        
        # Packing tells the LSTM where each message ends (without it the backward direction would start reading from the padding, and the same message would get different features depending on how much padding its batch needed)
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(token_ids), lengths, batch_first = True, enforce_sorted = False)
        hidden, _ = self.lstm(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(hidden, batch_first = True, total_length = token_ids.shape[1])
        # Padding positions must never win the max, so they are pushed to minus infinity first
        mask = (token_ids != 0).unsqueeze(-1)
        pooled = hidden.masked_fill(~mask, float('-inf')).max(dim = 1).values
        # An empty message would leave -inf everywhere; it becomes zeros instead
        pooled = torch.nan_to_num(pooled, neginf = 0.0)

        return self.output(self.dropout(pooled))


def predict(model: nn.Module, token_ids: torch.Tensor, *, device: torch.device) -> np.ndarray:
    """
    Return the predicted class index for every row.
    """
    model.eval()
    predictions = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(token_ids), batch_size = 256):
            predictions.append(model(batch.to(device)).argmax(dim = 1).cpu().numpy())

    return np.concatenate(predictions)


def train_one(train_ids: torch.Tensor, train_labels: torch.Tensor, val_ids: torch.Tensor, val_labels: pd.Series, *, vocab_size: int,
              hidden_size: int, dropout: float, device: torch.device, seed: int = SEED, ) -> tuple[BiLSTMClassifier, pd.DataFrame]:
    """
    Train one setting and keep the weights from the epoch with the best validation macro F1.

    Returns:
        The model with its best weights loaded, and one row of history per epoch.
    """
    set_seed(seed)
    model = BiLSTMClassifier(vocab_size, embedding_dim = EMBEDDING_DIM, hidden_size = hidden_size, dropout = dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(train_ids, train_labels), batch_size = BATCH_SIZE, shuffle = True, generator = generator)

    # The model is trained for EPOCHS epochs, but the best epoch on validation is kept. This is a form of early stopping that avoids overfitting
    history = []
    best_f1, best_state = -1.0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_ids, batch_labels in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_ids.to(device)), batch_labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_ids)
        val_pred = pd.Series(np.array(LABELS)[predict(model, val_ids, device = device)])
        val_f1 = score(val_labels, val_pred)['macro_f1']
        history.append({'epoch': epoch, 'train_loss': total_loss / len(train_ids), 'val_macro_f1': val_f1})
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)

    return model, pd.DataFrame(history)


def run(processed_dir: Path = DEFAULT_PROCESSED_DIR, results_dir: Path = DEFAULT_RESULTS_DIR, *, device: str = 'auto') -> pd.DataFrame:
    """
    Search the grid on validation, then score the chosen model once on every set.

    Returns:
        DataFrame of metrics, one row per evaluation set.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents = True, exist_ok = True)
    torch_device = torch.device('cuda' if device == 'auto' and torch.cuda.is_available() else ('cpu' if device == 'auto' else device))
    splits = load_splits(processed_dir)
    vocabulary = build_vocabulary(splits['train']['text'])
    label_index = {label: index for index, label in enumerate(LABELS)}
    encoded = {name: encode(frame['text'], vocabulary) for name, frame in splits.items()}
    train_labels = torch.tensor(splits['train']['label'].map(label_index).to_numpy())

    # Grid search on validation
    grid_rows, histories, best = [], [], None
    for hidden_size, dropout in itertools.product(HIDDEN_SIZES, DROPOUTS):
        start = time.perf_counter()
        model, history = train_one(
            encoded['train'],
            train_labels,
            encoded['val'],
            splits['val']['label'],
            vocab_size = len(vocabulary),
            hidden_size = hidden_size,
            dropout = dropout,
            device = torch_device
            )
        elapsed = time.perf_counter() - start
        best_epoch = history.loc[history['val_macro_f1'].idxmax()]
        grid_rows.append({
            'hidden_size': hidden_size,
            'dropout': dropout,
            'best_epoch': int(best_epoch['epoch']),
            'val_macro_f1': best_epoch['val_macro_f1'],
            'train_seconds': elapsed
            })
        histories.append(history.assign(hidden_size = hidden_size, dropout = dropout))
        if best is None or best_epoch['val_macro_f1'] > best[0]:
            best = (best_epoch['val_macro_f1'], model, hidden_size, dropout)

    pd.DataFrame(grid_rows).sort_values('val_macro_f1', ascending = False).to_csv(results_dir / 'validation_grid.csv', index = False)
    pd.concat(histories).to_csv(results_dir / 'history.csv', index = False)

    # Score the chosen model once on every set
    _, model, hidden_size, dropout = best
    rows = []
    for set_name in ('val', 'test', 'news'):
        start = time.perf_counter()
        predictions = pd.Series(np.array(LABELS)[predict(model, encoded[set_name], device = torch_device)])
        elapsed = time.perf_counter() - start
        save_predictions(splits[set_name], predictions, results_dir / f'{set_name}.csv')
        rows.append({
            'model': 'bilstm',
            'set': set_name,
            **score(splits[set_name]['label'], predictions),
            'ms_per_message': 1000 * elapsed / len(predictions),
            })

    # Save settings and metrics
    settings = {
        'hidden_size': hidden_size,
        'dropout': dropout,
        'embedding_dim': EMBEDDING_DIM,
        'vocabulary_size': len(vocabulary),
        'max_tokens': MAX_TOKENS,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'device': str(torch_device),
        'torch': torch.__version__,
        'seed': SEED
        }
    (results_dir / 'settings.json').write_text(json.dumps(settings, indent = 2))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / 'metrics.csv', index = False)

    return metrics


def main() -> None:
    # Parse command line arguments and run the BiLSTM classifier
    parser = argparse.ArgumentParser(description = 'Train and score the BiLSTM classifier.')
    parser.add_argument('--processed-dir', type = Path, default = DEFAULT_PROCESSED_DIR)
    parser.add_argument('--results-dir', type = Path, default = DEFAULT_RESULTS_DIR)
    parser.add_argument('--device', default = 'auto', help = "'auto', 'cuda' or 'cpu'")
    args = parser.parse_args()
    metrics = run(args.processed_dir, args.results_dir, device = args.device)
    print(metrics[['model', 'set', 'n', 'macro_f1', 'accuracy']].round(3).to_string(index = False))


if __name__ == '__main__':
    main()