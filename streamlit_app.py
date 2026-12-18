"""
MarketSignal AI dashboard: the first release's results, and a live demo of the trained classifiers.

The dashboard only reads what the pipeline has already written. It never trains or evaluates:
    results/summary/*.csv           comparison tables from python -m market_signal.evaluation
    data/processed/community.csv    community test messages, used only for slice sizes and scores
    models/<name>                   fine-tuned transformers, for the live demo
Messages from the corpus are never displayed; the live demo shows only text the user types.

Colours and the dark sidebar come from .streamlit/config.toml. PALETTE repeats the same values for
the charts, which the theme does not reach. The reasoning behind the palette is in docs/dashboard.md.

Run from the repository root:
    streamlit run streamlit_app.py
"""

# Import standard libraries
from pathlib import Path

# Import libraries for data manipulation and the dashboard
import altair as alt
import pandas as pd
import streamlit as st

# Import custom market_signal modules
from market_signal.evaluation import MODELS, available_models, text_slice_table
from market_signal.live import (
    FINBERT_CHECKPOINT,
    FINE_TUNED,
    TfidfPredictor,
    TransformerPredictor,
    agreement,
    available_live_models,
    )

REPO_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = REPO_ROOT / 'data' / 'processed'
RESULTS_DIR = REPO_ROOT / 'results'
SUMMARY_DIR = RESULTS_DIR / 'summary'
MODELS_DIR = REPO_ROOT / 'models'
ASSETS_DIR = REPO_ROOT / 'assets'

# Fintech palette: navy and blue for trust, emerald and rose for the two market directions,
# amber to draw the eye to the best result, slate greys for reference values and secondary text
PALETTE = {
    'navy': '#0B1E3F',
    'blue': '#2563EB',
    'amber': '#F59E0B',
    'bullish': '#10B981',
    'bearish': '#E5484D',
    'text': '#0F172A',
    'muted': '#64748B',
    'grid': '#E2E8F0',
    'reference': '#94A3B8',
    }
SET_COLORS = {'Community test': PALETTE['blue'], 'News transfer test': PALETTE['amber']}
# Written for the demo, not taken from either corpus; the headlines name no real company
POST_EXAMPLES = [
    '$TSLA loading up on calls before earnings 🚀🚀',
    '$AAPL puts printing, this is going way lower 📉',
    'Not selling a single share of $AMD, bears are going to be crushed',
    'Is $NFLX done dropping or is there more pain ahead?',
    ]
NEWS_EXAMPLES = [
    'Company X reports record quarterly profit, beats analyst estimates',
    'Company Y shares slump after regulator opens fraud probe',
    'Chipmaker cuts full-year outlook as demand weakens',
    'Retailer shares jump on upbeat holiday sales',
    ]
# One side of the live comparison: what each panel shows and which test set its scores come from
SIDES = {
    'post': {
        'eyebrow': 'Investor post', 'title': 'Traders, in their own words', 'subtitle': 'Short, informal, emoji and slang; the label is the author\'s own stance.',
        'set': 'Community test', 'examples': POST_EXAMPLES, 'placeholder': '$TICKER your take...', 'accent': PALETTE['blue'],
        },
    'news': {
        'eyebrow': 'News headline', 'title': 'Journalists, edited and on the record', 'subtitle': 'Edited and factual; the sentiment sits in the event itself.',
        'set': 'News transfer test', 'examples': NEWS_EXAMPLES, 'placeholder': 'A headline from the financial press...',
        'accent': PALETTE['amber'],
        },
    }
# Touches the theme cannot express: white cards with a soft shadow on the grey page, and small type styles
CSS = f"""
<style>
[class*="st-key-card-"], [data-testid="stMetric"] {{
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 18px rgba(15, 23, 42, 0.05);
}}
[data-testid="stMetricLabel"] p {{ color: {PALETTE['muted']}; font-size: 0.78rem; letter-spacing: 0.05em; text-transform: uppercase; }}
.ms-header {{ margin: 0 0 0.5rem 0; }}
.ms-eyebrow {{ color: {PALETTE['blue']}; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }}
.ms-title {{ color: {PALETTE['text']}; font-size: 2.3rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; margin: 0.2rem 0 0.35rem 0; }}
.ms-subtitle {{ color: {PALETTE['muted']}; font-size: 1.02rem; }}
.ms-side-label {{ color: #8FA3C4; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.4rem; }}
.ms-side-item {{ color: #E6ECF5; font-size: 0.86rem; line-height: 1.9; }}
.ms-side-item .on {{ color: #34D399; }}
.ms-side-item .off {{ color: #5B6E8F; }}
.ms-side-note {{ color: #8FA3C4; font-size: 0.78rem; line-height: 1.5; }}
.st-key-panel-post, .st-key-panel-news {{ border-radius: 18px; padding: 1.25rem 1.25rem 1.4rem 1.25rem; }}
.st-key-panel-post {{ background: linear-gradient(180deg, #E8F0FF 0%, #F4F7FE 55%); border: 1px solid #D3E0FA; border-top: 4px solid {PALETTE['blue']}; }}
.st-key-panel-news {{ background: linear-gradient(180deg, #FFF1D6 0%, #FFF9EE 55%); border: 1px solid #F5DFB0; border-top: 4px solid {PALETTE['amber']}; }}
.ms-panel-title {{ color: {PALETTE['text']}; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; margin: 0.1rem 0 0.1rem 0; }}
.ms-panel-subtitle {{ color: {PALETTE['muted']}; font-size: 0.9rem; }}
[class*="st-key-card-model-"][class*="-bullish"] [data-testid="stProgressBarTrack"] > div {{ background: {PALETTE['bullish']}; }}
[class*="st-key-card-model-"][class*="-bearish"] [data-testid="stProgressBarTrack"] > div {{ background: {PALETTE['bearish']}; }}
</style>
"""

st.set_page_config(page_title = 'MarketSignal AI', page_icon = str(ASSETS_DIR / 'icon.svg'), layout = 'wide')


# ---------- Data loading (cached so each file is read once per session) ----------

@st.cache_data
def load_summary() -> dict[str, pd.DataFrame]:
    """
    Read the comparison tables written by market_signal.evaluation.
    """
    return {
        'summary': pd.read_csv(SUMMARY_DIR / 'summary.csv'),
        'paired': pd.read_csv(SUMMARY_DIR / 'paired_differences.csv'),
        'tickers': pd.read_csv(SUMMARY_DIR / 'ticker_slices.csv', index_col = 'model'),
        'gap': pd.read_csv(SUMMARY_DIR / 'transfer_gap.csv', index_col = 'model'),
        }


@st.cache_data
def load_corpus_sizes() -> dict[str, int]:
    """
    Count messages per split and news headlines, without keeping any text.
    """
    community = pd.read_csv(PROCESSED_DIR / 'community.csv', usecols = ['split', 'ticker'])
    news = pd.read_csv(PROCESSED_DIR / 'news_transfer.csv', usecols = ['label'])

    return {**community['split'].value_counts().to_dict(), 'news': len(news), 'tickers': community['ticker'].nunique()}


@st.cache_data
def load_text_slices() -> pd.DataFrame:
    """
    Score every model on kinds of message that word-counting models find hard.
    """
    community = pd.read_csv(PROCESSED_DIR / 'community.csv')
    texts = community.loc[community['split'] == 'test', 'text'].reset_index(drop = True)
    models = [model for model in available_models(RESULTS_DIR) if model != 'baselines/majority']

    return text_slice_table(models, texts, RESULTS_DIR)


@st.cache_resource(show_spinner = 'Loading models...')
def load_predictors() -> list:
    """
    Load every model the live demo can find. Missing models are left out, not errors.
    """
    status = available_live_models(MODELS_DIR, RESULTS_DIR)
    predictors = []
    if status[TfidfPredictor.name]:
        predictors.append(TfidfPredictor(PROCESSED_DIR, RESULTS_DIR))
    for folder, name in FINE_TUNED.items():
        if status[name]:
            predictors.append(TransformerPredictor(MODELS_DIR / folder, name))
    if status['FinBERT, no training']:
        predictors.append(TransformerPredictor(FINBERT_CHECKPOINT, 'FinBERT, no training', zero_shot = True))

    return predictors


# ---------- Shared pieces ----------

def color_scale(mapping: dict[str, str], domain: list[str]) -> alt.Scale:
    """
    Build an Altair colour scale that keeps the palette's colour for each name.
    """
    return alt.Scale(domain = domain, range = [mapping.get(name, PALETTE['reference']) for name in domain])


def style_chart(chart: alt.Chart, height: int) -> alt.Chart:
    """
    Apply the dashboard's chart look: no frame, light grid, muted axis text, legend on top.
    """
    return (
        chart.properties(height = height, background = 'transparent')
        .configure_view(strokeWidth = 0)
        .configure_axis(
            labelColor = PALETTE['muted'],
            titleColor = PALETTE['muted'],
            gridColor = PALETTE['grid'],
            tickColor = PALETTE['grid'],
            domain = False,
            labelFontSize = 12,
            titleFontSize = 12,
            titleFontWeight = 'normal',
            )
        .configure_legend(labelColor = PALETTE['text'], labelFontSize = 12, orient = 'top', title = None, symbolType = 'circle')
        )


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """
    Write a page's eyebrow label, title and one-line subtitle.
    """
    st.html(f'<div class="ms-header"><div class="ms-eyebrow">{eyebrow}</div><div class="ms-title">{title}</div><div class="ms-subtitle">{subtitle}</div></div>')


def best_row(summary: pd.DataFrame, set_label: str) -> pd.Series:
    """
    Return the trained model with the highest macro F1 on one set.
    """
    trained = summary[(summary['set'] == set_label) & (summary['model'] != MODELS['baselines/majority'])]

    return trained.sort_values('macro_f1', ascending = False).iloc[0]


def score_of(summary: pd.DataFrame, model: str, set_label: str) -> float:
    """
    Return one model's macro F1 on one set.
    """
    return float(summary[(summary['model'] == model) & (summary['set'] == set_label)]['macro_f1'].iloc[0])


# ---------- Pages ----------

def overview_page() -> None:
    tables, sizes = load_summary(), load_corpus_sizes()
    summary = tables['summary']
    tfidf = MODELS['baselines/tfidf_logreg']
    best_posts, best_news = best_row(summary, 'Community test'), best_row(summary, 'News transfer test')
    news_lead = best_news['macro_f1'] - score_of(summary, tfidf, 'News transfer test')
    page_header(
        f"Version 0.1 · {summary['model'].nunique()} models · {sizes.get('test', 0):,} posts · {sizes['news']:,} headlines",
        'Pretraining decides who can read the news',
        'On Stocktwits posts the trained models finish within about three points of each other. '
        f'On headlines none of them had seen, {best_news["model"]} pulls {news_lead * 100:.0f} points ahead of TF-IDF.'
        )

    columns = st.columns(4)
    columns[0].metric(
        'Best on investor posts',
        f"{best_posts['macro_f1']:.3f}",
        delta = f"{best_posts['macro_f1'] - score_of(summary, tfidf, 'Community test'):+.3f} vs TF-IDF",
        help = f"{best_posts['model']}, macro F1 on {best_posts['n']} held-out Stocktwits messages",
        border = True,
        )
    columns[1].metric(
        'Best on news headlines',
        f"{best_news['macro_f1']:.3f}",
        delta = f"{best_news['macro_f1'] - score_of(summary, tfidf, 'News transfer test'):+.3f} vs TF-IDF",
        help = f"{best_news['model']}, macro F1 on {best_news['n']} headlines no model trained on",
        border = True,
        )
    columns[2].metric(
        'Always guessing bullish',
        f"{score_of(summary, MODELS['baselines/majority'], 'Community test'):.3f}",
        help = 'Macro F1 of the majority-class floor on investor posts',
        border = True,
        )
    columns[3].metric('Models compared', f"{summary['model'].nunique()}", help = 'Including the two reference baselines', border = True)

    left, right = st.columns([3, 2], gap = 'medium')
    with left.container(border = True, key = 'card-findings', height = 'stretch'):
        st.subheader('Close on posts, far apart on news')
        st.markdown(
            f"- **On investor posts, the models are close.** {best_posts['model']} leads TF-IDF by about two points, "
            'but the interval of the difference includes zero.\n'
            '- **On news, they separate.** Models that learned only from Stocktwits lose 13 to 16 points; '
            f"{best_news['model']} reaches {best_news['macro_f1']:.3f}.\n"
            '- **Investor language is its own dialect.** FinBERT used as shipped calls most posts neutral, '
            'and reads headlines far better than posts.\n'
            '- **Emoji matter.** Keeping them was worth almost four points for the baseline.'
            )
    with right.container(border = True, key = 'card-data', height = 'stretch'):
        st.subheader('StockEmotions to train, SEntFiN to test on news')
        st.markdown(
            f"**StockEmotions** · Stocktwits, 2020  \n{sizes.get('train', 0):,} training · {sizes.get('val', 0):,} validation · "
            f"{sizes.get('test', 0):,} test messages, {sizes['tickers']} tickers, labelled by their authors.\n\n"
            f"**SEntFiN** · financial news headlines  \n{sizes['news']:,} single-company headlines, positive read as bullish "
            'and negative as bearish. Used only for testing.'
            )
        st.caption('Macro F1 averages the F1 of both classes, so a model cannot score well by favouring the larger one.')


def comparison_page() -> None:
    tables = load_summary()
    summary = tables['summary']
    models = list(summary['model'].unique())
    page_header('Macro F1 · 95% bootstrap intervals', 'On posts the intervals overlap; on news they split apart', 'Every model is scored on the same messages. Hover a point for its interval.')

    with st.container(border = True, key = 'card-comparison'):
        chosen = st.segmented_control('Test set', list(SET_COLORS), default = list(SET_COLORS), selection_mode = 'multi', label_visibility = 'collapsed')
        shown = summary[summary['set'].isin(chosen or list(SET_COLORS))]
        base = alt.Chart(shown).encode(
            y = alt.Y('model:N', sort = models, title = None, axis = alt.Axis(labelLimit = 240, grid = False)),
            yOffset = alt.YOffset('set:N'),
            color = alt.Color('set:N', scale = color_scale(SET_COLORS, list(SET_COLORS))),
            )
        f1_scale = alt.Scale(domain = [0.3, 1.0])
        whiskers = base.mark_rule(strokeWidth = 4, opacity = 0.3, strokeCap = 'round').encode(x = alt.X('ci_low:Q', scale = f1_scale), x2 = 'ci_high:Q')
        points = base.mark_circle(size = 150, opacity = 1).encode(
            x = alt.X('macro_f1:Q', title = 'Macro F1', scale = f1_scale),
            tooltip = [
                'model',
                'set',
                alt.Tooltip('macro_f1:Q', format = '.3f', title = 'macro F1'),
                alt.Tooltip('ci_low:Q', format = '.3f', title = '95% low'),
                alt.Tooltip('ci_high:Q', format = '.3f', title = '95% high'),
                ],
            )
        labels = base.mark_text(align = 'left', dx = 10, fontSize = 11, color = PALETTE['muted']).encode(x = alt.X('ci_high:Q', scale = f1_scale), text = alt.Text('macro_f1:Q', format = '.3f'))
        st.altair_chart(style_chart(whiskers + points + labels, 64 * len(models)), width = 'stretch')

    st.subheader('How far each model sits from TF-IDF')
    st.caption('Each model minus TF-IDF on the same resampled messages. An interval that excludes zero means the gap does not depend on which messages happened to be drawn.')
    paired = tables['paired'][tables['paired']['model'] != MODELS['baselines/majority']].copy()
    paired['separates'] = (paired['ci_low'] > 0) | (paired['ci_high'] < 0)
    st.dataframe(
        paired[['model', 'set', 'difference', 'ci_low', 'ci_high', 'share_better', 'separates']],
        hide_index = True,
        width = 'stretch',
        column_config = {
            'model': st.column_config.TextColumn('Model', width = 'large'),
            'set': 'Test set',
            'difference': st.column_config.NumberColumn('Difference', format = '%+.3f'),
            'ci_low': st.column_config.NumberColumn('95% low', format = '%+.3f'),
            'ci_high': st.column_config.NumberColumn('95% high', format = '%+.3f'),
            'share_better': st.column_config.ProgressColumn('Resamples better', format = 'percent', min_value = 0, max_value = 1),
            'separates': st.column_config.CheckboxColumn('Clear difference'),
            },
        )


def failure_page() -> None:
    tables = load_summary()
    gap_table = tables['gap']
    tfidf_change = gap_table.loc[MODELS['baselines/tfidf_logreg'], 'News transfer test'] - gap_table.loc[MODELS['baselines/tfidf_logreg'], 'Community test']
    page_header(
        'Headlines · TSLA · mockery, negation and questions',
        'Slang-trained models stumble on formal news',
        f'TF-IDF loses {abs(tfidf_change) * 100:.0f} points when it moves from posts to headlines. Below, the same models on TSLA and on posts that are hard to read.'
        )

    with st.container(border = True, key = 'card-transfer'):
        st.subheader('TF-IDF and the BiLSTM drop on headlines; the transformers climb')
        st.caption('No model trained on news. Headlines have no emoji, no cashtags and formal wording.')
        gap = tables['gap'].drop(index = MODELS['baselines/majority'], errors = 'ignore')
        long = gap.reset_index().melt(id_vars = 'model', value_vars = list(SET_COLORS), var_name = 'set', value_name = 'macro_f1')
        bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft = 4, cornerRadiusTopRight = 4).encode(
            x = alt.X('model:N', sort = list(gap.index), title = None, axis = alt.Axis(labelAngle = 0, labelLimit = 170, grid = False)),
            xOffset = 'set:N',
            y = alt.Y('macro_f1:Q', title = 'Macro F1', scale = alt.Scale(domain = [0, 1])),
            color = alt.Color('set:N', scale = color_scale(SET_COLORS, list(SET_COLORS))),
            tooltip = ['model', 'set', alt.Tooltip('macro_f1:Q', format = '.3f')],
            )
        values = bars.mark_text(dy = -8, fontSize = 11, color = PALETTE['muted']).encode(text = alt.Text('macro_f1:Q', format = '.2f'))
        st.altair_chart(style_chart(bars + values, 330), width = 'stretch')

    left, right = st.columns(2, gap = 'medium')
    with left.container(border = True, key = 'card-tickers', height = 'stretch'):
        st.subheader("FinBERT's edge comes from TSLA")
        st.caption('TSLA is 43% of the corpus. A model that only learned its mood would score well there and nowhere else.')
        tickers = tables['tickers'].drop(index = MODELS['baselines/majority'], errors = 'ignore').reset_index()
        st.dataframe(
            tickers,
            hide_index = True,
            width = 'stretch',
            column_config = {
                'model': st.column_config.TextColumn('Model', width = 'medium'),
                'Other tickers': st.column_config.ProgressColumn('Other tickers', format = '%.3f', min_value = 0, max_value = 1),
                'TSLA': st.column_config.ProgressColumn('TSLA', format = '%.3f', min_value = 0, max_value = 1),
                },
            )
    with right.container(border = True, key = 'card-slices', height = 'stretch'):
        st.subheader('Mockery, negation, questions and very short posts')
        st.caption('Macro F1 on the community test. A message can fall in several rows; small rows are noisy.')
        slices = load_text_slices()
        score_columns = [column for column in slices.columns if column != 'n']
        st.dataframe(
            slices.style.format({column: '{:.3f}' for column in score_columns}).background_gradient(cmap = 'Blues', subset = score_columns, vmin = 0.4, vmax = 0.95),
            width = 'stretch',
            )


def prediction_card(prediction, key: str, tested_f1: float | None) -> None:
    """
    Show one model's call on the message: a coloured badge, how sure it is and how well it scored on this kind of text.
    """
    bullish = prediction.probabilities.get('bullish', prediction.probabilities.get('positive', 0.0))
    bearish = prediction.probabilities.get('bearish', prediction.probabilities.get('negative', 0.0))
    # Zero-shot FinBERT also has a neutral output; like the evaluation, its call compares only positive and negative
    confidence = max(bullish, bearish) / (bullish + bearish) if bullish + bearish else 0.0
    # The label in the key lets the CSS colour the confidence bar green or red, as st.progress takes no colour
    with st.container(border = True, key = f'card-model-{key}-{prediction.label}', height = 'stretch'):
        st.markdown(f'**{prediction.model}**')
        if prediction.label == 'bullish':
            st.badge('Bullish', icon = ':material/trending_up:', color = 'green')
        else:
            st.badge('Bearish', icon = ':material/trending_down:', color = 'red')
        st.progress(confidence, text = f'{confidence:.0%} confident')
        notes = []
        if tested_f1 is not None:
            notes.append(f'Test macro F1 on this kind of text: {tested_f1:.3f}')
        neutral = prediction.probabilities.get('neutral')
        if neutral is not None:
            notes.append(f'Its own neutral output: {neutral:.0%}')
        if notes:
            st.caption('  \n'.join(notes))


def use_example(side: str) -> None:
    """
    Copy the chosen example into that side's message box and read it at once.
    """
    example = st.session_state.get(f'example-{side}')
    if example:
        st.session_state[f'message-{side}'] = example
        st.session_state[f'submitted-{side}'] = example


def analyze(side: str) -> None:
    """
    Read what is in that side's message box; the readings change only on this click or an example.
    """
    st.session_state[f'submitted-{side}'] = st.session_state[f'message-{side}']


def show_readings(side: str, text: str, predictors: list, summary: pd.DataFrame) -> None:
    """
    Show every model's reading of one message, then what drove the TF-IDF call and what the transformers read.
    """
    predictions = [predictor.predict(text) for predictor in predictors]
    bullish_votes = sum(prediction.label == 'bullish' for prediction in predictions)
    verdict = agreement(predictions)
    if bullish_votes == len(predictions):
        st.success(verdict, icon = ':material/trending_up:')
    elif bullish_votes == 0:
        st.error(verdict, icon = ':material/trending_down:')
    else:
        st.warning(f'The models disagree: {verdict}', icon = ':material/balance:')

    tested = summary[summary['set'] == SIDES[side]['set']].set_index('model')['macro_f1']
    # Two cards per row, so both panels fit next to each other
    for row in range(0, len(predictions), 2):
        for offset, column in enumerate(st.columns(2)):
            index = row + offset
            if index < len(predictions):
                prediction = predictions[index]
                with column:
                    prediction_card(prediction, f'{side}-{index}', tested.get(prediction.model))

    tfidf = next((predictor for predictor in predictors if isinstance(predictor, TfidfPredictor)), None)
    if tfidf is not None:
        with st.container(border = True, key = f'card-tokens-{side}'):
            st.markdown('**Words that moved the TF-IDF model**')
            tokens = tfidf.top_tokens(text)
            if tokens.empty:
                st.caption('None of these words appeared at least twice in training, so the model falls back on its prior.')
            else:
                chart = alt.Chart(tokens).mark_bar(cornerRadius = 3).encode(
                    x = alt.X('weight:Q', title = 'Push towards bearish (left) or bullish (right)'),
                    y = alt.Y('token:N', sort = '-x', title = None, axis = alt.Axis(grid = False)),
                    color = alt.condition('datum.weight > 0', alt.value(PALETTE['bullish']), alt.value(PALETTE['bearish'])),
                    tooltip = ['token', alt.Tooltip('weight:Q', format = '+.3f')],
                    )
                st.altair_chart(style_chart(chart, 34 * len(tokens) + 30), width = 'stretch')
    if any(isinstance(predictor, TransformerPredictor) for predictor in predictors):
        from market_signal.preprocess import emoji_to_words

        with st.container(border = True, key = f'card-reads-{side}'):
            st.markdown('**The text as the transformers see it**')
            st.code(emoji_to_words(text), language = None, wrap_lines = True)
            st.caption("Emoji are written out as words, since they are unknown to the models' vocabularies (D005).")


def live_panel(side: str, predictors: list, summary: pd.DataFrame) -> None:
    """
    One tinted panel: its heading, the message box with examples and an Analyze button, then the readings.
    """
    config = SIDES[side]
    for state in (f'message-{side}', f'submitted-{side}'):
        if state not in st.session_state:
            st.session_state[state] = config['examples'][0]
    with st.container(key = f'panel-{side}', height = 'stretch'):
        st.html(
            f'<div class="ms-eyebrow" style="color: {config["accent"]};">{config["eyebrow"]}</div>'
            f'<div class="ms-panel-title">{config["title"]}</div><div class="ms-panel-subtitle">{config["subtitle"]}</div>'
            )
        with st.container(border = True, key = f'card-message-{side}'):
            st.pills('Examples', config['examples'], key = f'example-{side}', on_change = use_example, args = (side,))
            st.text_area(config['eyebrow'], key = f'message-{side}', height = 90, placeholder = config['placeholder'])
            left, right = st.columns([2, 1], vertical_alignment = 'center')
            if st.session_state[f'message-{side}'] != st.session_state[f'submitted-{side}']:
                left.caption('Edited. Press Analyze to read the new text.')
            right.button(
                'Analyze', key = f'analyze-{side}', type = 'primary', icon = ':material/auto_awesome:',
                width = 'stretch', on_click = analyze, args = (side,)
                )
        text = st.session_state[f'submitted-{side}']
        if text.strip():
            show_readings(side, text, predictors, summary)
        else:
            st.caption('Type a message and press Analyze.')


def live_page() -> None:
    page_header(
        'Runs on this machine · nothing you type is stored', 'Put a post and a headline side by side',
        'Every trained model reads both. Each card shows how well that model scored on this kind of text in testing.'
        )
    status = available_live_models(MODELS_DIR, RESULTS_DIR)
    missing = [name for name, found in status.items() if not found]
    if missing:
        st.info(f"Not trained yet, so not shown: {', '.join(missing)}.", icon = ':material/info:')
    predictors = load_predictors()
    if not predictors:
        st.warning('No model is available. Run the baselines first: python -m market_signal.baselines')
        return

    summary = load_summary()['summary']
    for side, column in zip(SIDES, st.columns(2, gap = 'large')):
        with column:
            live_panel(side, predictors, summary)


# ---------- Layout ----------

st.html(CSS)
st.logo(str(ASSETS_DIR / 'logo.svg'), size = 'large', icon_image = str(ASSETS_DIR / 'icon.svg'))

if not (SUMMARY_DIR / 'summary.csv').is_file():
    st.error('No results yet. Run the pipeline first (scripts/reproduce.ps1), then python -m market_signal.evaluation.')
    st.stop()

navigation = st.navigation(
    {
        'Evaluation': [
            st.Page(overview_page, title = 'Summary', icon = ':material/space_dashboard:', url_path = 'overview', default = True),
            st.Page(comparison_page, title = 'Scores and intervals', icon = ':material/leaderboard:', url_path = 'comparison'),
            st.Page(failure_page, title = 'Hard cases', icon = ':material/troubleshoot:', url_path = 'failures'),
            ],
        'Live models': [st.Page(live_page, title = 'Classify a message', icon = ':material/bolt:', url_path = 'live')],
        },
    position = 'sidebar',
    )
with st.sidebar:
    model_rows = ''.join(
        f'<div class="ms-side-item"><span class="{"on" if found else "off"}">●</span>&nbsp; {name}</div>'
        for name, found in available_live_models(MODELS_DIR, RESULTS_DIR).items()
        )
    st.html(
        '<div class="ms-side-label">Loaded for live scoring</div>' + model_rows
        + '<br><div class="ms-side-note">The wisdom of the crowd vs. financial media. Research prototype, not investment advice.</div>'
        )

navigation.run()
