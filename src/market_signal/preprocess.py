"""
Turn emoji into words for models whose vocabulary has no emoji.

Pretrained transformers such as DistilBERT and FinBERT were trained on books, Wikipedia and news, and
their WordPiece vocabularies hold almost no emoji. A rocket would reach them as the unknown token [UNK],
the same token as a falling chart, which erases the strongest cues in this corpus (D004). Writing each
emoji as its name ('rocket', 'chart decreasing') turns it into words those models already understand.
The StockEmotions authors made the same choice in their own processed column.
"""

# Import libraries for emoji handling
import emoji


def emoji_to_words(text: str) -> str:
    """
    Replace every emoji with its English name, separated by spaces.

    Args:
        text: A message as posted.
    Returns:
        The message with each emoji written as words, for example '🚀' becomes 'rocket'.
    """
    converted = emoji.demojize(text, delimiters = (' ', ' '))
    # Names use underscores ('chart_decreasing'); the tokenizer should see separate words
    converted = converted.replace('_', ' ')

    return ' '.join(converted.split())
