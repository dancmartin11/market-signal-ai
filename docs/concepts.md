# Concepts behind MarketSignal AI

A study companion. The first part explains the ideas the code depends on, in the order the project meets them. The second part is a glossary of the technical terms used across the repository, each with a short definition, where it appears and the source it comes from.

## 1. Stance is not tone

"Apple beats earnings" has a positive tone toward Apple. "$AAPL loading up before earnings 🚀" is a bullish stance: its author says they expect the price to rise and are acting on it. A financial sentiment model trained on news learns tone; StockEmotions labels stance, declared by the author. The two usually agree, but not always ("great quarter, already priced in, selling"), which is why the news test maps tone to stance only as an approximation (D004).

## 2. Reproducibility starts with a checksum

A score is evidence only if someone else can produce it again. That needs the code (a Git commit), the environment (`pyproject.toml`) and the data pinned down. The corpora are downloaded from a fixed commit and checked against a SHA-256 digest, a fingerprint that changes if a single byte of the file changes. If the authors ever edit their files, the loader stops instead of silently producing different numbers.

## 3. Leakage through near duplicates

If a test message also appears in training, a model can score on it by memory. Exact copies are easy to find. The copies in this corpus differed only in the ticker or the emoji, so the audit compares a normalized key (lowercase, no links, cashtags, emoji or punctuation). Three test messages matched training messages this way and were removed.

## 4. Validation decides, the test set judges

Every setting (tokenizer, learning rate, epoch) is chosen by its validation score. Each choice made after looking at a score fits the model a little more to those messages, so the score becomes optimistic. The test set is kept out of every decision and scored once at the end, which keeps it an honest estimate.

## 5. Macro F1

Precision asks how many of the messages predicted bearish were bearish; recall asks how many of the bearish messages were found. F1 is their harmonic mean. Macro F1 averages the F1 of the two classes, so a model that always answers bullish scores about 0.36 even though it is right 55% of the time. That is why it is the primary metric here.

## 6. Tokens decide what a model can see

Every model reads text as a sequence of tokens. scikit-learn's default pattern keeps runs of two or more letters or digits, so "🚀" and the "$" of "$TSLA" vanish before the model starts. A transformer's vocabulary was fixed during pretraining, so a symbol it never saw becomes `[UNK]`. Choosing the tokenizer (D004) and writing emoji as words (D005) are therefore modelling decisions, not cleaning.

## 7. From word counts to word order

TF-IDF with logistic regression gives each token one weight and adds them up, so it cannot tell "bears are winning" from "bears are getting crushed". A BiLSTM reads the tokens in order, in both directions, and can in principle learn that "crushed" after "bears" is good news. A transformer reads all tokens at once and lets each one attend to every other, and arrives having already learned English (DistilBERT) or financial English (FinBERT) from far more text than this corpus holds. Fine-tuning adapts that knowledge to the task with a few epochs at a small learning rate.

## 8. Bootstrap intervals and paired comparisons

The test set is one sample of messages; a different sample would give a slightly different score. The bootstrap estimates how much by drawing 1,000 new test sets of the same size from the original, with replacement, and scoring each. The middle 95% of those scores is the interval. To compare two models, both are scored on the same 1,000 draws and the difference is taken draw by draw. If one model wins on almost every draw, the gap is unlikely to be luck in the choice of messages.

## 9. Transfer is a separate question

A model that reads Stocktwits well may read news badly. Headlines have no emoji or cashtags, use formal language, and in SEntFiN come from Indian media. Scoring every model on news without retraining shows how much of its skill belongs to the community's way of writing, which matters once community and media signals are compared side by side.

## Glossary

| Term | Definition | Where it appears | Source |
| --- | --- | --- | --- |
| Attention | A mechanism that lets each token's representation draw on every other token, weighted by learned relevance. The core of a transformer. | DistilBERT, FinBERT | [Vaswani et al. 2017] |
| BiLSTM | Two LSTMs, one reading the sequence forward and one backward, whose states are combined so every position sees context on both sides. | `bilstm.py` | [Hochreiter and Schmidhuber 1997], [Schuster and Paliwal 1997] |
| Bootstrap | Estimating the variability of a statistic by recomputing it on many samples drawn with replacement from the data. | `metrics.py`, evaluation | [Efron and Tibshirani 1993] |
| Cashtag | A ticker written with a dollar sign ($TSLA), used on Stocktwits to tag the stock a message is about. Every StockEmotions message has exactly one. | Audit, tokenizer | Stocktwits convention |
| Data leakage | Information from the evaluation data influencing training or tuning, so results look better than they will be on new data. | Audit, splits | [Kaufman et al. 2012] |
| DistilBERT | A smaller BERT trained to imitate the full model (knowledge distillation): 40% fewer parameters, about 97% of its language understanding. | `transformer.py` | [Sanh et al. 2019] |
| Embedding | A learned vector for each token, placed so that tokens used in similar ways end up close together. | BiLSTM, transformers | [Mikolov et al. 2013] |
| Fine-tuning | Continuing to train a pretrained model on a specific task, usually with a new output layer and a small learning rate. | `transformer.py` | [Howard and Ruder 2018], [Devlin et al. 2019] |
| FinBERT | BERT further pretrained on financial news (Reuters TRC2) and fine-tuned for positive, negative and neutral sentiment on Financial PhraseBank. | `transformer.py` | [Araci 2019] |
| Logistic regression | A linear model that turns a weighted sum of features into a probability with the logistic function. | `baselines.py` | [Hastie et al. 2009] |
| LSTM | A recurrent network whose gates decide what to keep, forget and output at each step, so information can survive across long sequences. | `bilstm.py` | [Hochreiter and Schmidhuber 1997] |
| Macro F1 | The unweighted mean of the per-class F1 scores. | Primary metric | [Sokolova and Lapalme 2009] |
| Max pooling | Taking the largest value of each feature across all positions, turning a sequence of vectors into one vector. | `bilstm.py` | [Collobert et al. 2011] |
| Mixed precision | Training with 16-bit floats where safe and 32-bit where needed, which roughly halves memory use on a GPU. | `transformer.py` (`fp16`) | [Micikevicius et al. 2018] |
| Near duplicate | Two messages that are the same apart from details such as a ticker, an emoji or spacing. | `corpora.py` | Project definition |
| Packed sequence | PyTorch's way of telling an RNN where each sequence in a padded batch ends, so padding is never read. | `bilstm.py` | [PyTorch docs] |
| TF-IDF | Term frequency times inverse document frequency: a token's weight rises with how often it appears in a message and falls with how many messages contain it. | `baselines.py` | [Spärck Jones 1972] |
| Transfer test | Scoring a model on data from a different source than it was trained on, without retraining. | News test, notebook 04 | Project definition |
| WordPiece | The subword tokenizer of BERT models: frequent words are single tokens, rare words split into pieces, and anything outside the vocabulary becomes `[UNK]`. | D005 | [Wu et al. 2016] |
| Zero-shot | Using a model on a task or label set it was not trained for, without any further training. | FinBERT reference | Project definition |

## References

- [Araci 2019] D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," 2019. [arXiv:1908.10063](https://arxiv.org/abs/1908.10063)
- [Collobert et al. 2011] R. Collobert et al., "Natural Language Processing (Almost) from Scratch," Journal of Machine Learning Research, 12, 2011. [jmlr.org](https://www.jmlr.org/papers/v12/collobert11a.html)
- [Devlin et al. 2019] J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL 2019. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- [Efron and Tibshirani 1993] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap, Chapman and Hall, 1993. [doi:10.1201/9780429246593](https://doi.org/10.1201/9780429246593)
- [Hastie et al. 2009] T. Hastie, R. Tibshirani and J. Friedman, The Elements of Statistical Learning, 2nd ed., Springer, 2009. [doi:10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7)
- [Hochreiter and Schmidhuber 1997] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," Neural Computation, 9(8), 1997. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)
- [Howard and Ruder 2018] J. Howard and S. Ruder, "Universal Language Model Fine-tuning for Text Classification," ACL 2018. [arXiv:1801.06146](https://arxiv.org/abs/1801.06146)
- [Kaufman et al. 2012] S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance," ACM TKDD, 6(4), 2012. [doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)
- [Micikevicius et al. 2018] P. Micikevicius et al., "Mixed Precision Training," ICLR 2018. [arXiv:1710.03740](https://arxiv.org/abs/1710.03740)
- [Mikolov et al. 2013] T. Mikolov, K. Chen, G. Corrado and J. Dean, "Efficient Estimation of Word Representations in Vector Space," 2013. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781)
- [PyTorch docs] `torch.nn.utils.rnn.pack_padded_sequence`. [pytorch.org](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html)
- [Sanh et al. 2019] V. Sanh, L. Debut, J. Chaumond and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," 2019. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- [Schuster and Paliwal 1997] M. Schuster and K. K. Paliwal, "Bidirectional Recurrent Neural Networks," IEEE Transactions on Signal Processing, 45(11), 1997. [doi:10.1109/78.650093](https://doi.org/10.1109/78.650093)
- [Sokolova and Lapalme 2009] M. Sokolova and G. Lapalme, "A Systematic Analysis of Performance Measures for Classification Tasks," Information Processing and Management, 45(4), 2009. [doi:10.1016/j.ipm.2009.03.002](https://doi.org/10.1016/j.ipm.2009.03.002)
- [Spärck Jones 1972] K. Spärck Jones, "A Statistical Interpretation of Term Specificity and Its Application in Retrieval," Journal of Documentation, 28(1), 1972. [doi:10.1108/eb026526](https://doi.org/10.1108/eb026526)
- [Vaswani et al. 2017] A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- [Wu et al. 2016] Y. Wu et al., "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation," 2016. [arXiv:1609.08144](https://arxiv.org/abs/1609.08144)
