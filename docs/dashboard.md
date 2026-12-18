# Dashboard

The dashboard presents the first release's results and lets anyone try the trained classifiers on a message of their own. It is a reader of the pipeline's outputs, not a second pipeline: it never trains or evaluates, so every number it shows is the number in [evaluation.md](evaluation.md). Why it is built this way, and with Streamlit, is decision D007 in [decisions.md](decisions.md).

## Running it

From the repository root, after the pipeline has run (see the README):

```powershell
python -m pip install -e ".[app]"
streamlit run streamlit_app.py
```

Streamlit opens `http://localhost:8501` in the browser. The pages are listed in the left sidebar, under Evaluation and Live models. The evaluation pages work as soon as `python -m market_signal.evaluation` has written `results/summary/`. The live demo adds each model as it becomes available, and lists the ones that are missing.

## Pages and the files they read

| Page | Content | Reads |
| --- | --- | --- |
| Summary | The question, the two corpora with their sizes, and headline macro F1: best model on investor posts, best on news, and the majority-class floor | `results/summary/summary.csv`, `data/processed/*.csv` (counts only) |
| Scores and intervals | Macro F1 with 95% bootstrap intervals on the community test and the news transfer test, and each model's paired difference from TF-IDF | `summary.csv`, `paired_differences.csv` |
| Hard cases | The drop from investor posts to news, TSLA against all other tickers, and scores on hard kinds of message (negation, naming the other camp, questions, short messages) | `transfer_gap.csv`, `ticker_slices.csv`, community test text (scored, never shown) |
| Classify a message | Two tinted panels side by side, traders (an investor post, blue) and journalists (a news headline, amber), each with four written examples and an Analyze button. Clicking an example reads it at once; typed text is read when Analyze is pressed, so the cards do not jump while typing. Each panel says whether the models agree, and each model card gives its test macro F1 on that kind of text, so a confident call can be read against how well the model did there. Below, which words moved the TF-IDF model and what the transformers actually read once emoji are written as words | Models below |

## Design

The layout follows the conventions of financial dashboards: a dark navigation sidebar, headline numbers first as cards, then one card per question, each with a one-line caption that says how to read it.

| Colour | Hex | Used for | Why |
| --- | --- | --- | --- |
| Navy | `#0B1E3F` | Sidebar | Dark blue reads as stable and serious, the tone finance products aim for |
| Blue | `#2563EB` | Primary accent, community test | Blue is the colour most associated with trust and reliability in financial interfaces |
| Amber | `#F59E0B` | News test, logo accent | A warm contrast to blue that draws the eye without signalling good or bad |
| Emerald | `#10B981` | Bullish | Green reads as growth and gain |
| Rose | `#E5484D` | Bearish | Red reads as loss and alert |
| Slate | `#64748B`, `#94A3B8` | Secondary text, reference values | Keeps baselines and captions quiet next to the results |

The associations come from [Smashing Magazine, The Psychology Of Color In UX](https://smashingmagazine.com/2025/08/psychology-color-ux-design-digital-products/), which also warns that colour meaning varies by culture and that colour must never carry information alone. Every bullish or bearish call therefore also has an arrow icon and the word, and every chart value has a text label, as [WCAG 1.4.1, Use of Color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html) requires.

The theme lives in `.streamlit/config.toml`; `PALETTE` in `streamlit_app.py` repeats it for the Altair charts, and a few lines of CSS give the cards a white background and a soft shadow. The logo and tab icon are SVG files in `assets/`.

## Which models load, and from where

| Model | Loaded from | Available after |
| --- | --- | --- |
| TF-IDF + logistic regression | Refitted at start-up from `results/baselines/tfidf_logreg/settings.json` and the training split | `python -m market_signal.baselines` |
| DistilBERT, fine-tuned | `models/distilbert` | `python -m market_signal.transformer --checkpoint distilbert-base-uncased --name distilbert` |
| FinBERT, fine-tuned | `models/finbert` | `python -m market_signal.transformer --checkpoint ProsusAI/finbert --name finbert` |
| FinBERT, no training | `ProsusAI/finbert` from the Hugging Face cache | the zero-shot run, which downloads it |

The BiLSTM is on the evaluation pages but not in the live demo, because its training run does not save the weights. Models run on the GPU when one is available and on the CPU otherwise.

## Data handling

- Corpus messages are never displayed. StockEmotions has no licence file (D004), so the dashboard shows only aggregate scores and text the user types. The eight examples were written for the demo, and the headlines name no real company.
- Nothing typed into the demo is stored or sent anywhere. `.streamlit/config.toml` keeps the server on `localhost` and turns off Streamlit's usage statistics.
- The fine-tuned models are not in the repository, so the live demo works only on a machine that has run the pipeline.

## Code layout

| File | Role |
| --- | --- |
| `streamlit_app.py` | The page: layout, charts and tables. Streamlit's default entrypoint name, at the repository root |
| `src/market_signal/live.py` | Loading each model and scoring one message; tested in `tests/test_live.py` without trained models |
| `.streamlit/config.toml` | Local-only server, no usage statistics, colour theme |
| `assets/` | Logo and browser-tab icon |
| `tests/test_dashboard.py` | Runs the whole page headlessly with Streamlit's `AppTest` once results exist |

New views for the research phase, such as daily sentiment per ticker, belong in `app_pages/` as separate pages wired up with `st.navigation`, with their data logic in the `market_signal` package so it stays testable ([Streamlit, project setup](https://docs.streamlit.io/develop/concepts/design/project-setup)).
