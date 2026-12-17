"""
Check corpus parsing, duplicate handling and the news label mapping on tiny synthetic tables.
"""

# Import standard libraries
from pathlib import Path

# Import libraries for data manipulation and testing
import pandas as pd
import pytest

# Import the module under test
from market_signal.corpora import (
    SourceFile,
    build_news_transfer_set,
    drop_cross_split_duplicates,
    find_cross_split_duplicates,
    normalize_for_duplicates,
    parse_entity_labels,
    verify_file,
    )


def test_entity_names_with_apostrophes_are_parsed():
    # This exact shape breaks ast.literal_eval in the real file
    labels = parse_entity_labels("{'Sebi': 'neutral', 'Osian's Art Fund': 'positive'}")
    assert labels == {'Sebi': 'neutral', "Osian's Art Fund": 'positive'}


def test_cell_without_labels_raises():
    with pytest.raises(ValueError):
        parse_entity_labels('{}')


def test_copies_under_different_tickers_share_a_key():
    first = normalize_for_duplicates('$AAPL wall street crooks taking this lower👎🏼')
    second = normalize_for_duplicates('$AMZN  wall street crooks taking this lower👎🏼💩')
    assert first == second == 'wall street crooks taking this lower'


def test_only_later_splits_lose_duplicates():
    df = pd.DataFrame({
        'split': ['train', 'train', 'val', 'test', 'test'],
        'duplicate_key': ['a', 'a', 'b', 'a', 'b'],
        })
    flagged = find_cross_split_duplicates(df)
    # The repeated training row stays; the test copies of train and validation are flagged
    assert sorted(flagged.index) == [3, 4]
    assert list(drop_cross_split_duplicates(df).index) == [0, 1, 2]


def test_news_transfer_set_keeps_single_entity_polar_headlines():
    sentfin = pd.DataFrame({
        'headline_id': [1, 2, 3, 3, 4, 5],
        'text': ['up', 'flat', 'mixed', 'mixed', 'down', 'up'],
        'entity': ['A', 'B', 'C', 'D', 'E', 'F'],
        'label': ['positive', 'neutral', 'positive', 'negative', 'negative', 'positive'],
        'entities_in_headline': [1, 1, 2, 2, 1, 1],
        })
    transfer = build_news_transfer_set(sentfin)
    # Neutral, multi-entity and repeated headlines are dropped
    assert list(transfer['text']) == ['up', 'down']
    assert list(transfer['label']) == ['bullish', 'bearish']


def test_changed_file_fails_verification(tmp_path: Path):
    source = SourceFile(corpus = 'demo', name = 'demo.csv', url = 'unused', sha256 = '0' * 64)
    source.local_path(tmp_path).parent.mkdir()
    source.local_path(tmp_path).write_text('id,text\n1,hello\n')
    with pytest.raises(ValueError):
        verify_file(source, tmp_path)
