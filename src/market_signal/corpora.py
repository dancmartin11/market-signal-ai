"""
Download, verify and load the labeled financial sentiment corpora.

Two corpora are used in the first release:
    StockEmotions: Stocktwits messages from 2020 whose authors tagged them bullish or bearish.
    SEntFiN: financial news headlines with a positive, negative or neutral label for each entity they mention.

Files are fetched from the authors' GitHub repositories at a pinned commit and checked against a SHA-256
digest, so every run reads exactly the bytes the audit was done on. Raw files stay under data/raw/, which Git ignores.

Download and verify both corpora from the repository root:
    python -m market_signal.corpora --download
"""

# Import standard libraries
import argparse
import hashlib
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Import libraries for data manipulation
import pandas as pd

# Constants for the corpora
DEFAULT_RAW_DIR = Path('data') / 'raw'
STOCKEMOTIONS_SPLITS = ('train', 'val', 'test')
COMMUNITY_LABELS = ('bearish', 'bullish')
NEWS_LABELS = ('negative', 'neutral', 'positive')
# Tone toward a company is not the same thing as an investment stance. This mapping is an approximation used only to score community-trained models on news, and every result that uses it says so (D004).
NEWS_TO_COMMUNITY = {'negative': 'bearish', 'positive': 'bullish'}


@dataclass(frozen = True)
class SourceFile:
    """
    One file of a corpus, pinned to a commit and a digest.

    Attributes:
        corpus: Folder name under data/raw/.
        name: File name inside that folder.
        url: Raw download URL at a fixed commit.
        sha256: Expected SHA-256 digest of the file, in lowercase hex.
    """
    corpus: str
    name: str
    url: str
    sha256: str

    def local_path(self, raw_dir: Path) -> Path:
        """
        Return where the file is stored under the raw data folder.
        """
        return Path(raw_dir) / self.corpus / self.name


STOCKEMOTIONS_COMMIT = 'eb8390f4a0e7f3c51913d22173c30905b15e8bca'
SENTFIN_COMMIT = 'eba43610fe3cb57a3e5773cd6c037da1f8992ad5'
SOURCE_FILES = (
    SourceFile(
        corpus = 'stockemotions',
        name = 'train_stockemo.csv',
        url = f'https://raw.githubusercontent.com/adlnlp/stockemotions/{STOCKEMOTIONS_COMMIT}/tweet/train_stockemo.csv',
        sha256 = '5693fe2c6c9709aa6be6997c8d4ca4ecc6666a448f3310950e8ab484686a5846'
        ),
    SourceFile(
        corpus = 'stockemotions',
        name = 'val_stockemo.csv',
        url = f'https://raw.githubusercontent.com/adlnlp/stockemotions/{STOCKEMOTIONS_COMMIT}/tweet/val_stockemo.csv',
        sha256 = '64ee7c3d4bf8e7b9f33b61a935019ccb84c801bbcccf3784e1088ac8751a9280'
        ),
    SourceFile(
        corpus = 'stockemotions',
        name = 'test_stockemo.csv',
        url = f'https://raw.githubusercontent.com/adlnlp/stockemotions/{STOCKEMOTIONS_COMMIT}/tweet/test_stockemo.csv',
        sha256 = '5912b88db80b4d668ab938d8b08996b0a4cf1c4bf01bd8935770243ff2de5a9f'
        ),
    SourceFile(
        corpus = 'sentfin',
        name = 'SEntFiN.csv',
        url = f'https://raw.githubusercontent.com/pyRis/SEntFiN/{SENTFIN_COMMIT}/SEntFiN.csv',
        sha256 = '570af7ba58f724f3fcc414dd5ba80da5b1a3b342134d76c6ebdf53a32c54a92f'
        )
    )


def file_sha256(path: Path) -> str:
    """
    Return the SHA-256 digest of a file in lowercase hex.
    """
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)

    return digest.hexdigest()


def verify_file(source: SourceFile, raw_dir: Path) -> Path:
    """
    Check that a downloaded file exists and matches its pinned digest.

    Args:
        source: The pinned file description.
        raw_dir: Root folder for raw data.
    Returns:
        Path to the verified file.
    Raises:
        FileNotFoundError: If the file has not been downloaded.
        ValueError: If the digest differs, which means the file is not the one the audit used.
    """
    path = source.local_path(raw_dir)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run: python -m market_signal.corpora --download')
    actual = file_sha256(path)
    if actual != source.sha256:
        raise ValueError(f'{path} has SHA-256 {actual}, expected {source.sha256}. Delete it and download again.')

    return path


def download_sources(raw_dir: Path = DEFAULT_RAW_DIR, *, overwrite: bool = False) -> list[Path]:
    """
    Download every pinned source file and verify its digest.

    Args:
        raw_dir: Root folder for raw data.
        overwrite: Download again even if a verified copy already exists.
    Returns:
        Paths of the verified files.
    """
    paths = []
    for source in SOURCE_FILES:
        path = source.local_path(raw_dir)
        if path.is_file() and not overwrite and file_sha256(path) == source.sha256:
            paths.append(path)
            continue
        path.parent.mkdir(parents = True, exist_ok = True)
        urllib.request.urlretrieve(source.url, path)
        paths.append(verify_file(source, raw_dir))

    return paths


def normalize_for_duplicates(text: str) -> str:
    """
    Reduce a message to a key that matches copies with different tickers, emoji, links or spacing.

    The key is used only to find near duplicates. Models always see the original text.
    """
    text = text.lower()
    text = re.sub(r'https?://\S+', ' ', text)
    # Every StockEmotions message carries exactly one cashtag, so a copied message posted under
    # two tickers should collapse to the same key
    text = re.sub(r'\$[a-z][a-z.]*', ' ', text)
    text = re.sub(r'[^a-z0-9 ]', ' ', text)

    return ' '.join(text.split())


def load_stockemotions(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """
    Load the three StockEmotions splits into one table.

    Args:
        raw_dir: Root folder for raw data.
    Returns:
        DataFrame with columns id, date, ticker, text, label, emotion, split and duplicate_key.
        text is the message as posted (the authors' 'original' column), label is bullish or bearish.
    """
    # Load each split and add a split column, then concatenate them into one DataFrame
    frames = []
    for split in STOCKEMOTIONS_SPLITS:
        source = next(s for s in SOURCE_FILES if s.name == f'{split}_stockemo.csv')
        frame = pd.read_csv(verify_file(source, raw_dir))
        frame['split'] = split
        frames.append(frame)

    df = pd.concat(frames, ignore_index = True)
    df = df.rename(columns = {'original': 'text', 'senti_label': 'label', 'emo_label': 'emotion'})
    df['date'] = pd.to_datetime(df['date'])
    df['duplicate_key'] = df['text'].map(normalize_for_duplicates)

    return df[['id', 'date', 'ticker', 'text', 'label', 'emotion', 'split', 'duplicate_key']]


def find_cross_split_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return validation and test rows whose duplicate key also appears in an earlier split.

    Train comes first, then validation, then test. A test message that matches a training message
    would let a model score well by memory, so these rows are reported and removed from evaluation.
    """
    seen = set(df.loc[df['split'] == 'train', 'duplicate_key'])
    flagged = []
    for split in ('val', 'test'):
        rows = df[df['split'] == split]
        flagged.append(rows[rows['duplicate_key'].isin(seen)])
        seen |= set(rows['duplicate_key'])

    return pd.concat(flagged)


def drop_cross_split_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove validation and test rows that near-duplicate an earlier split.
    """
    return df.drop(index = find_cross_split_duplicates(df).index)


def parse_entity_labels(decisions: str) -> dict[str, str]:
    """
    Parse a SEntFiN Decisions cell into an entity to label mapping.

    The cells look like Python dicts, but entity names with apostrophes (Osian's Art Fund) are not
    escaped, so ast.literal_eval fails on some rows. Each pair is matched instead by its closing
    ': '<label>'' pattern, which never occurs inside an entity name.

    Args:
        decisions: Text such as "{'SpiceJet': 'neutral', 'Osian's Art Fund': 'positive'}".
    Returns:
        Dictionary mapping entity name to positive, negative or neutral.
    Raises:
        ValueError: If the cell contains no recognizable pair.
    """
    pairs = re.findall(r"'(.+?)': '(positive|negative|neutral)'", decisions)
    if not pairs:
        raise ValueError(f'No entity labels found in {decisions!r}')

    return dict(pairs)


def load_sentfin(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """
    Load SEntFiN with one row per headline and entity.

    Args:
        raw_dir: Root folder for raw data.
    Returns:
        DataFrame with columns headline_id, text, entity, label and entities_in_headline.
    """
    source = next(s for s in SOURCE_FILES if s.corpus == 'sentfin')
    raw = pd.read_csv(verify_file(source, raw_dir))
    rows = []
    for headline_id, text, decisions in zip(raw['S No.'], raw['Title'], raw['Decisions']):
        labels = parse_entity_labels(decisions)
        for entity, label in labels.items():
            rows.append({
                'headline_id': int(headline_id),
                'text': text,
                'entity': entity,
                'label': label,
                'entities_in_headline': len(labels),
                })

    return pd.DataFrame(rows)


def build_news_transfer_set(sentfin: pd.DataFrame) -> pd.DataFrame:
    """
    Select the SEntFiN headlines that a bullish or bearish classifier can be scored on.

    Only headlines about a single entity are kept, so the headline's label is unambiguous without
    telling the model which company to read it for. Neutral headlines are dropped because the
    community corpus has no neutral class. Repeated headlines are kept once.

    Args:
        sentfin: Output of load_sentfin.
    Returns:
        DataFrame with columns headline_id, text, entity, news_label and label (bullish or bearish).
    """
    # Keep only single-entity headlines with a label that maps to bullish or bearish
    single = sentfin[(sentfin['entities_in_headline'] == 1) & sentfin['label'].isin(NEWS_TO_COMMUNITY)]
    single = single.drop_duplicates(subset = 'text').rename(columns = {'label': 'news_label'})
    single['label'] = single['news_label'].map(NEWS_TO_COMMUNITY)

    return single[['headline_id', 'text', 'entity', 'news_label', 'label']].reset_index(drop = True)


def main() -> None:
    parser = argparse.ArgumentParser(description = 'Download and verify the labeled corpora.')
    parser.add_argument('--download', action = 'store_true', help = 'Download any missing or changed files.')
    parser.add_argument('--raw-dir', type = Path, default = DEFAULT_RAW_DIR)
    args = parser.parse_args()

    if args.download:
        download_sources(args.raw_dir)
    for source in SOURCE_FILES:
        print(f'OK  {verify_file(source, args.raw_dir)}')


if __name__ == '__main__':
    main()
