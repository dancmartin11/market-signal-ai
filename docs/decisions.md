# MarketSignal AI Decisions

Each entry records a choice that shapes the results: the situation that forced it, the options on the table, what we picked and the evidence behind it. Entries are never deleted. When a later decision replaces an earlier one, the old entry says so.

## D001. Prove the sentiment classifier before measuring the market

Status: Accepted, 2026-12-17. The course deadline is Friday 18 December, morning.

The long-term question is whether community sentiment carries information about asset returns that financial news does not. Answering it needs three things that are not in hand: a licensed community archive with enough coverage per asset, a news corpus that overlaps it in time and tickers, and a walk-forward evaluation on market data. Any one of them could take longer than the course allows.

The course asks for a deep learning model that completes an NLP task, presented with results rather than theory (Projects.pdf, slides 4 and 5). Every later signal depends on a classifier that reads financial sentiment correctly in both kinds of text, so that classifier is both the academic deliverable and the first component of the research system.

The first release will compare a classical baseline (TF-IDF with logistic regression) against at least one trained deep learning classifier on held-out community text, and on held-out news text if a compatible corpus is adopted. It will not claim anything about returns, forecasts or portfolios. Those stay listed as untested until the research corpora are audited.

We will know this was the right call if the classifier comparison is complete, reproducible and presentable before the deadline, with the research phase still open.

## D002. Lay out the repository like AssetIQ, with an src package and setuptools

Status: Accepted, 2026-12-17.

The project follows the structure of the AssetIQ repository: an importable package under `src/`, metadata in `pyproject.toml`, numbered notebooks that call the package, and running records in `docs/` (decisions, methodology, evaluation, concepts and a changelog). The src layout means tests run against the installed package rather than whatever happens to sit in the working directory, which catches a missing dependency or a module left out of the build ([PyPA, src layout vs flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)).

Python 3.12 matches the environment AssetIQ was verified in (Python 3.12.10, PyTorch 2.11 with CUDA 12.8 on the same laptop). Runtime dependencies start empty and are added in the batch that first needs them, each with a lower bound.

Deep learning uses PyTorch and Hugging Face Transformers. The course labs for LSTMs used TensorFlow, but the transformer fine-tuning notebooks used Hugging Face, and AssetIQ is already built on PyTorch. One framework for both the BiLSTM and the transformer keeps the training loop, device handling and seeding in one place.

References:

- Projects.pdf: AIGC 5501 Midterm and Final Project instructions, Humber Polytechnic.
- [PyPA, src layout vs flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)
- [PEP 621, Storing project metadata in pyproject.toml](https://peps.python.org/pep-0621/)

## D003. Write keyword arguments with spaces around the equals sign

Status: Accepted, 2026-12-17.

AssetIQ writes keyword arguments as `parents = True`. PEP 8 recommends `parents=True` and its checkers flag the spaced form as E251 ([PEP 8, Other recommendations](https://peps.python.org/pep-0008/#other-recommendations)). We keep the AssetIQ style so both portfolio projects read the same way.

The choice changes nothing at run time; Python parses both forms identically. Its only cost is tooling: an auto-formatter such as Black or `ruff format` would rewrite every call back to PEP 8. We therefore do not run an auto-formatter, and the lint configuration in `pyproject.toml` turns off E251 and E252 so the remaining checks stay useful. Annotated defaults (`timeout: int = 30`) are spaced in both styles.

References:

- [PEP 8, Other recommendations](https://peps.python.org/pep-0008/#other-recommendations)
- [Ruff rule E251](https://docs.astral.sh/ruff/rules/unexpected-spaces-around-argument-or-parameter-equals/)

## D004. Train on StockEmotions and test transfer on single-entity SEntFiN headlines

Status: Accepted, 2026-12-17.

The first release needs genuine investor text with sentiment labels that did not come from a model, small enough to audit and train on in a day. StockEmotions fits: 10,000 Stocktwits messages from 2020, each tagged bullish or bearish by its own author when it was posted. That label is an investment stance declared by the person who holds the opinion, which is exactly the signal the research phase wants to aggregate. The alternatives were weaker for this purpose. FiQA's microblog subset is smaller and scores sentiment on a continuous scale chosen by annotators. The large Stocktwits archive has the same kind of labels but no stated licence and would need a sampling design first. Labeling our own messages was out of reach before the deadline.

We keep the authors' 8,000 / 1,000 / 1,000 split so the numbers stay comparable with their paper, with one change. The audit in notebook 01 found three test messages that repeat a training message once the ticker and emoji are set aside. They are removed, leaving 997 test messages, so no score can come from memory.

News enters the first release only as a test of transfer. SEntFiN labels tone toward each company in a headline (positive, negative or neutral), which is not the same target as a bullish or bearish stance. We therefore do not train on it or pool it with the community data. Instead, 5,200 headlines that name a single company and are not neutral are mapped to bullish (positive) and bearish (negative), and every community-trained model is scored on them without retraining. The mapping is an approximation and is reported as one. The headlines come from Indian financial media, so the test measures transfer to formal news language, not to the US news a later phase will use.

Two audit findings shape the models that follow. Emoji appear in 99.6% of the messages, and some are close to labels on their own (the rocket appears in 746 training messages, 94% of them bullish), so emoji stay in the text the models read. TSLA accounts for 43% of the messages, so results will also be reported for TSLA and for the other tickers separately.

References:

- [Lee et al., StockEmotions](https://arxiv.org/abs/2301.09279)
- [Sinha et al., SEntFiN 1.0](https://arxiv.org/abs/2305.12257)
- [Kaufman et al., Leakage in Data Mining](https://doi.org/10.1145/2382577.2382579)

## D005. Write emoji as words for the transformers, keep them as symbols elsewhere

Status: Accepted, 2026-12-17.

The audit found emoji in 99.6% of the messages, and the baseline showed that keeping them is worth almost four points of macro F1 (D004, evaluation section 1). Pretrained transformers cannot use them as they are. DistilBERT and FinBERT read text through the WordPiece vocabulary of BERT, built from English books and Wikipedia ([Devlin et al.](https://arxiv.org/abs/1810.04805)), which holds almost no emoji. An emoji outside the vocabulary becomes `[UNK]`, so a rocket and a falling chart look identical to the model.

We considered three options. Adding each emoji to the vocabulary as a new token would start it from a random embedding that 8,000 messages may not be enough to train. Dropping emoji would throw away the strongest cues in the corpus. Writing each emoji as its English name, so that 🚀 becomes "rocket" and 📉 becomes "chart decreasing", hands the model words it already understands. We chose the third, using the `emoji` package's names. The StockEmotions authors made the same choice in their own processed text ([Lee et al.](https://arxiv.org/abs/2301.09279)).

The BiLSTM and TF-IDF models learn their own vocabularies from the training messages, so for them an emoji is just another token and stays as a symbol. Notebook 03 checks the decision by counting the messages that contain `[UNK]` with and without the conversion.

References:

- [Devlin et al., BERT](https://arxiv.org/abs/1810.04805)
- [Lee et al., StockEmotions](https://arxiv.org/abs/2301.09279)
- [emoji package](https://pypi.org/project/emoji/)

## D006. Compare a BiLSTM, DistilBERT and FinBERT, each tuned only on validation

Status: Accepted, 2026-12-17.

The course asks for deep learning models; the research question asks what each kind of model brings. Three models answer that with one change at a time. A BiLSTM trained from scratch reads word order but knows nothing beforehand. DistilBERT adds pretraining on general English ([Sanh et al.](https://arxiv.org/abs/1910.01108)) and is the checkpoint used in the course's fine-tuning notebooks. FinBERT adds pretraining on financial news and fine-tuning on Financial PhraseBank ([Araci](https://arxiv.org/abs/1908.10063)). FinBERT is also scored as shipped, with no training, to measure what an off-the-shelf financial sentiment model gets right about investor stance.

Each model gets a small grid chosen on validation: hidden size and dropout for the BiLSTM, learning rate (2e-5, 3e-5, 5e-5, the range recommended for BERT fine-tuning by [Devlin et al.](https://arxiv.org/abs/1810.04805)) for the transformers. Within each run the epoch with the best validation macro F1 is kept. The grids are deliberately small. With a day for the whole project and one GPU, a wide search would have cost more time than it was likely to gain, and it would have tuned the models more heavily than the baseline.

All models train with seed 0 on the same 8,000 messages. Results are compared with a paired bootstrap on the test messages (methodology section 3), which covers uncertainty from the choice of test messages but not from training randomness; repeating each run with several seeds is left for the research phase.

Transformers 5 replaces some layers with compiled "hub kernels" that it looks up on the Hugging Face Hub each time a model switches between training and evaluation. On the first FinBERT run this exhausted the Hub's anonymous rate limit (HTTP 429) and stopped training. The kernels are also fetched at run time without a pinned version, which works against reproducibility, so every model is loaded with `use_kernels = False` and the standard PyTorch layers are used ([Transformers, kernels](https://huggingface.co/docs/transformers/en/kernel_doc/overview)). The DistilBERT run finished before this change; its numbers are kept, since kernels are faster implementations of the same layers rather than different models.

Two licences constrain later use. FinBERT's weights are CC BY-NC-SA 4.0 and Financial PhraseBank is CC BY-NC-SA 3.0, so a commercial product would need a different checkpoint. DistilBERT is Apache 2.0.

References:

- [Sanh et al., DistilBERT](https://arxiv.org/abs/1910.01108)
- [Araci, FinBERT](https://arxiv.org/abs/1908.10063)
- [Devlin et al., BERT](https://arxiv.org/abs/1810.04805)
- [Hochreiter and Schmidhuber, Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735)
- [ProsusAI/finbert model card](https://huggingface.co/ProsusAI/finbert)

## D007. Show the results in a local Streamlit dashboard that reads saved outputs

Status: Accepted, 2026-12-17.

The presentation needs a demo, and the next phase needs a place where new signals can be inspected. A dashboard serves both if it stays a reader of the pipeline's outputs rather than a second pipeline. It reads `results/summary/*.csv` from `python -m market_signal.evaluation` and the models saved under `models/`, and it never trains or evaluates. Every number on screen is therefore the same number as in `docs/evaluation.md` and the deck.

[Streamlit](https://docs.streamlit.io/) was chosen because the whole app is one Python script built on the same pandas tables the notebooks use, it reruns the script on each interaction so there is no front-end state to manage, and its charts are Vega-Lite through [Altair](https://altair-viz.github.io/), which supports the interval whiskers the comparison needs. Dash or a React front end would give more control at the cost of a second code base, which a one-person project with a day's deadline cannot carry.

The page is `streamlit_app.py` at the repository root, with `.streamlit/config.toml` beside it. That is the layout Streamlit documents: the entrypoint named `streamlit_app.py` at the root, reusable logic in an importable package, and extra pages in `app_pages/` ([Streamlit, project setup](https://docs.streamlit.io/develop/concepts/design/project-setup)). Streamlit also reads `.streamlit/config.toml` from the folder it is started in, and Community Cloud always starts in the repository root ([Streamlit, Community Cloud file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)), so a root entrypoint keeps one run command and one config location wherever it is launched. The logic the page needs, loading models and scoring a message, lives in `market_signal.live` so it is tested like the rest of the package.

Three limits follow from the data and licences. The dashboard runs locally only, because the fine-tuned models are not committed. It never displays corpus messages, since StockEmotions has no licence file (D004); the live demo shows only text the user types, and its examples were written for the demo. The TF-IDF model is refitted from its saved settings at start-up instead of loaded from a pickle, because a pickle ties the file to one scikit-learn version and loading one runs arbitrary code ([scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)).

References:

- [Streamlit documentation](https://docs.streamlit.io/)
- [Streamlit, project setup](https://docs.streamlit.io/develop/concepts/design/project-setup)
- [Streamlit, Community Cloud file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)
- [Altair documentation](https://altair-viz.github.io/)
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
