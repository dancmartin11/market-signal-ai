"""
Check the pieces of the deep learning pipeline that could change a result without raising an error.
"""

# Import libraries for data manipulation and deep learning
import pandas as pd
import torch

# Import the modules under test
from market_signal.bilstm import BiLSTMClassifier, build_vocabulary, encode
from market_signal.evaluation import slice_masks
from market_signal.preprocess import emoji_to_words


def test_emoji_become_separate_words():
    assert emoji_to_words('$TSLA to the moon🚀📉') == '$TSLA to the moon rocket chart decreasing'


def test_rare_tokens_map_to_unknown_and_padding_is_zero():
    vocabulary = build_vocabulary(pd.Series(['buy buy 🚀', 'buy 🚀 now']), min_count = 2)
    assert set(vocabulary) == {'<pad>', '<unk>', 'buy', '🚀'}
    ids = encode(pd.Series(['buy now 🚀']), vocabulary, max_tokens = 5)
    # 'now' appeared once, so it becomes <unk> (1); the rest of the row is padding (0)
    assert ids.tolist() == [[vocabulary['buy'], 1, vocabulary['🚀'], 0, 0]]


def test_padding_does_not_change_the_prediction():
    torch.manual_seed(0)
    model = BiLSTMClassifier(10, embedding_dim = 4, hidden_size = 3, dropout = 0.0).eval()
    short = torch.tensor([[2, 3, 4, 0, 0, 0]])
    longer = torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0, 0, 0]])
    # Max pooling ignores padded positions, so extra padding must give identical logits
    assert torch.allclose(model(short), model(longer))


def test_slices_find_negation_and_mockery():
    masks = slice_masks(pd.Series(['bears getting crushed', 'not selling', 'why is it down?']))
    assert masks['Names the other camp'].tolist() == [True, False, False]
    assert masks['Negation'].tolist() == [False, True, False]
    assert masks['Question'].tolist() == [False, False, True]
