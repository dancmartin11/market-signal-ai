"""
One chart style and one colour per label and model, shared by the notebooks and the presentation.
"""

# Import libraries for plotting
import matplotlib.pyplot as plt

TEXT_PRIMARY = '#191919'
TEXT_SECONDARY = '#666666'
LABEL_COLORS = {
    'bearish': '#e05a47',
    'bullish': '#2e9e6a',
    'negative': '#e05a47',
    'positive': '#2e9e6a',
    'neutral': '#9a9a9a',
    }
# Grey for the reference models, colour for the models being tested
MODEL_COLORS = {
    'Majority class': '#c8c8c8',
    'TF-IDF + logistic regression': '#8a8a8a',
    'FinBERT, no training': '#f2a600',
    'BiLSTM': '#257de0',
    'DistilBERT, fine-tuned': '#7b4fd6',
    'FinBERT, fine-tuned': '#00a383',
    }
SET_COLORS = {'Community test': '#257de0', 'News transfer test': '#f47230'}


def apply_style() -> None:
    """
    Set the matplotlib defaults used by every chart in the project.
    """
    plt.rcParams.update({
        'figure.dpi': 110,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': TEXT_SECONDARY,
        'axes.labelcolor': TEXT_PRIMARY,
        'xtick.color': TEXT_SECONDARY,
        'ytick.color': TEXT_SECONDARY,
        'axes.grid': True,
        'grid.color': '#e6e6e6',
        'grid.linewidth': 0.8,
        'axes.axisbelow': True,
        'font.size': 10,
        })
