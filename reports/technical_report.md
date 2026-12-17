# Linear SVM spam classification on the SpamAssassin corpus: technical report

Every number in this report is read from `reports/metrics.json`, the single source of truth,
through tags that `tests/test_reports.py` checks. Standard deviations are sample standard
deviations across CV folds. Confidence intervals are 95% Wilson score intervals
(Wilson, 1927).

## 1. Problem and objective

The task is to classify e-mail as spam or ham from its **text alone**: Subject plus visible
body. A linear soft-margin SVM is the primary model. It is selected by cross-validation on the
training split and scored **once** on a frozen test split. The work had to establish four
things:
1. whether a pipeline with standardisation, stemming and TF-IDF features earns its place on
   cross-validation;
2. whether the target of 98.5% test accuracy is met, measured honestly;
3. where the remaining errors come from, especially the deliberately hard `hard_ham` subset;
4. how much of the decision signal comes from corpus artifacts rather than message content.

## 2. Mathematical foundations

**Soft-margin linear SVM (primal).** For training pairs $(x_i, y_i)$ with
$x_i \in \mathbb{R}^d$ (a sparse TF-IDF vector) and $y_i \in \{-1, +1\}$, the classifier
is $f(x) = w^\top x + b$, and an email is called spam when $f(x) > 0$. The soft-margin
SVM (Cortes & Vapnik, 1995) solves

$$\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i
\quad\text{s.t.}\quad y_i(w^\top x_i + b) \ge 1 - \xi_i,\ \ \xi_i \ge 0 .$$

This is the same as minimising $\tfrac12\lVert w\rVert^2 + C\sum_i \max(0,\,1 - y_i f(x_i))$:
an L2 penalty plus the **hinge loss**. The geometric margin is $1/\lVert w\rVert$. A small
$C$ buys a wider margin at the price of more margin violations.

**Dual.** With multipliers $\alpha_i$:

$$\max_{\alpha}\ \sum_i \alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j\, x_i^\top x_j
\quad\text{s.t.}\quad 0 \le \alpha_i \le C,\ \ \sum_i \alpha_i y_i = 0,$$

with $w = \sum_i \alpha_i y_i x_i$. Only the support vectors, where $\alpha_i > 0$,
contribute. The data enter only through inner products. Replacing them with a kernel
$k(x_i, x_j)$, such as the RBF kernel $\exp(-\gamma\lVert x_i-x_j\rVert^2)$, gives a
non-linear SVM.

**Hinge vs squared hinge.** scikit-learn's `LinearSVC` (built on LIBLINEAR; Fan et al., 2008)
defaults to the squared hinge $\max(0, 1 - y f(x))^2$. It is differentiable and penalises
large violations more heavily. With `loss="hinge"` it solves the standard SVM above and needs
the dual solver. §5.4 compares both.

**Why a linear kernel for text.** TF-IDF vectors have more than 10⁵ dimensions but only a few
hundred non-zeros per e-mail. In that regime the classes are usually close to linearly
separable already, so an RBF kernel adds little and costs a great deal:
- A kernel SVM (libsvm) works with an $n\times n$ Gram matrix, and its fit time grows between
  $O(n^2)$ and $O(n^3)$.
- LIBLINEAR works directly on the sparse matrix, at a cost roughly linear in its non-zeros
  (Fan et al., 2008).

Joachims (1998) reported that linear SVMs suit text categorisation for this reason: many
relevant, sparse features. §5.5 tests it on this corpus.

**No `predict_proba`.** Neither hinge loss models a probability, so `LinearSVC` exposes only
`decision_function`, a signed score proportional to the distance from the hyperplane. ROC-AUC
and PR-AUC need only a ranking, so they use that score directly. For probability-quality
measures (Brier score, reliability), a separate copy is wrapped in
`CalibratedClassifierCV(method="sigmoid")`. That copy is calibrated on the training CV folds
and used only for reporting.

**Standardisation and sparsity.** Centring a feature subtracts its mean, which turns almost
every zero into a non-zero. scikit-learn therefore refuses `StandardScaler(with_mean=True)` on
sparse input, and its documentation recommends `with_mean=False` for sparse data.
`with_mean=False` divides each column by its standard deviation, which inflates rare tokens
with tiny variance. `MaxAbsScaler` rescales each column to $[-1, 1]$ without centring and keeps
sparsity. §5.1 measures all three options.

## 3. Dataset and leakage controls

**Corpus.** These are the newest snapshots of the five public SpamAssassin subsets (easy_ham,
easy_ham_2, hard_ham, spam, spam_2): 6,046 messages after excluding the five `cmds` build
scripts. Raw spam is 1,896, not the readme's 1,897. The readme's own revision history records
the 2005 removal of one misclassified message from spam_2 (details in `PROJECT_STATUS.md`).

**Controls**, in the order they act:

1. **Pre-split deduplication.** An exact raw-byte SHA-256 pass found no duplicates. A
   normalized-body pass removed 355 near-duplicates (resends and spam templates):
   - the body hash ignores headers and timestamps, strips HTML and masks digits;
   - the Subject is included when the body is mostly links;
   - image-only HTML is keyed on its markup.

   No group had conflicting labels. Deduplicating before the split stops a template from
   appearing on both sides.
2. **Frozen stratified split.** An 80/20 split, stratified on the 3-way source label
   (easy_ham / hard_ham / spam), with seed 42. It gives 4,552 train and
   <!--m:test.n_test:int-->1,139<!--/m--> test emails: test has
   <!--m:test.test_by_source3.easy_ham:int-->771<!--/m--> easy_ham,
   <!--m:test.test_by_source3.hard_ham:int-->48<!--/m--> hard_ham and
   <!--m:test.test_by_source3.spam:int-->320<!--/m--> spam. The sorted test-ID SHA-256
   `ce14c1c8…0c298` is stored in the manifest and in the committed `data/splits.json`.
   `evaluate.py` recomputes it from both before scoring.
3. **Header policy.** The primary benchmark uses Subject and body only. Routing, list,
   `X-Spam-*` and folder headers are never stored. A leakage ablation adds only From /
   Reply-To / Content-Type (§5.2).
4. **Every learned step stays inside the fold.** This covers the vectorizer vocabulary and IDF,
   the scaler and the classifier. The text cleaner is stateless: a test proves it has no fitted
   attributes. That allows cleaning once per preprocessing setting, and a further test proves
   the cached CV engine matches cloning the full `Pipeline` per fold to 1e-12.
5. **Test set scored once.** `evaluate.py` refuses a second run unless forced, and counts runs
   (`evaluation_runs` = <!--m:test.evaluation_runs:int-->1<!--/m-->). Two later *descriptive*
   refreshes (error buckets, figure layout) first verified that all test predictions and scores
   were bit-identical, and are logged in `metrics.json`.

**Training-split EDA** (n = 4,552; no test email read):
- **HTML.** <!--m:eda_train.properties_share.html_only.spam:pct1-->42.0%<!--/m--> of spam and
  <!--m:eda_train.properties_share.html_only.hard_ham:pct1-->50.0%<!--/m--> of hard_ham are
  HTML-only, against <!--m:eda_train.properties_share.html_only.easy_ham:pct1-->0.1%<!--/m--> of
  easy_ham. HTML alone therefore separates easy_ham from spam, but not hard_ham from spam.
- **Length.** hard_ham messages are long, with a median of
  <!--m:eda_train.lengths.cleaned_tokens.hard_ham.median:int-->782<!--/m--> cleaned tokens vs
  <!--m:eda_train.lengths.cleaned_tokens.spam.median:int-->180<!--/m--> for spam.
- **Vocabulary.** <!--m:eda_train.vocabulary.all.types:int-->60,549<!--/m--> types. Rank-frequency
  slopes are close to −1, as Zipf's law predicts.
- **Provenance tokens.** The top n-gram lists contain obvious provenance tokens, flagged a priori
  (`configs/config.yaml`, `artifact_lexicon`). Part of the spam reached the corpus through the
  `spamassassin-sightings` mailing list, so "mailing list" is a top bigram in spam
  (<!--m:eda_train.top_ngrams_by_doc_share.bigrams.spam.0.doc_share:pct1-->23.6%<!--/m--> of spam
  documents) as well as in easy_ham.
- **Redaction.** Tokens the training text uses almost only as capitalised proper nouns are shown
  as `[name]`, which keeps personal names out of every report.

## 4. Preprocessing

The parser is `email.parser.BytesParser(policy=email.policy.default)`, with fallbacks for
malformed headers, unknown charsets, multipart parts without a boundary and undecodable
payloads. The body is the `text/plain` part, unless the HTML part's *visible* text is more
than twice as long. That case catches "your mail client does not support HTML" stubs.

HTML is rendered to visible text, keeping link text and dropping script, style and head.
Writing the tests exposed a Python 3.13 `html.parser` edge case: an unclosed
`<title>`/`<style>` swallowed the whole body. It is now closed before `<body>`. Re-parsing all
6,046 messages changed no stored body, so the split was unaffected.

`TextCleaner` then applies, in order:
1. strip residual tags;
2. lowercase;
3. replace URLs, addresses and numbers with `<URL>` / `<EMAIL>` / `<NUM>`;
4. tokenise (keeping `$` and `!`);
5. optionally remove stop words, using scikit-learn's built-in list, so no NLTK download is
   needed;
6. optionally stem with Porter (1980) or Snowball, using NLTK's pure-Python stemmers.

A second bug was found while writing tests: `Name <user@host>` was being stripped as a tag
instead of becoming `<EMAIL>`. URLs and addresses are now swapped for marker characters before
tag stripping. The whole CV study was re-run after this fix.

## 5. Experiments (training CV only)

**Setup.**
- **Folds.** 5-fold `StratifiedKFold` on the 3-way label, the same folds for every run.
- **Recorded per run.** Accuracy, macro F1, spam precision / recall / F1, ROC-AUC, PR-AUC, FPR,
  hard_ham false positives (pooled k/194), fit time and convergence warnings.
- **Selection rule.** Committed to git before the first experiment ran. The score is macro F1
  mean − std. A later option replaces an earlier, simpler one only if it gains ≥ 0.001 *and*
  adds at most one pooled hard_ham false positive *and* loses ≤ 0.001 PR-AUC.
- **C.** Every variant gets its own C from `logspace(-3, 2, 11)`. Within 0.001 of the best,
  the smallest C wins.
- **Optimism.** Choosing hyper-parameters on the folds that report them is mildly optimistic.
  Repeated CV and the single test run are the unbiased checks.

### 5.1 Standardisation vs sparsity

`StandardScaler(with_mean=True)` on the training TF-IDF matrix raises:
<!--m:cv.standardisation.sparse_proof.with_mean_true_error:str-->ValueError: Cannot center sparse matrices: pass `with_mean=False` instead. See docstring for motivation and alternatives.<!--/m-->.
The matrix is <!--m:cv.standardisation.sparse_proof.matrix_shape.0:int-->4,552<!--/m--> ×
<!--m:cv.standardisation.sparse_proof.matrix_shape.1:int-->163,205<!--/m--> at density
<!--m:cv.standardisation.sparse_proof.density:pct2-->0.20%<!--/m-->. A dense float64 copy would
need <!--m:cv.standardisation.sparse_proof.dense_float64_gib:f2-->5.54<!--/m--> GiB, against
<!--m:cv.standardisation.sparse_proof.csr_bytes:int-->18,289,880<!--/m--> bytes in CSR: a ratio of
<!--m:cv.standardisation.sparse_proof.dense_to_sparse_ratio:int-->324<!--/m-->×.

| Scaler, min_df | best C | CV macro F1 | hard_ham FP /194 | margin 1/‖w‖ |
|---|---|---|---|---|
| none, 2 | <!--m:cv.standardisation.runs.0.clf.C:f3-->3.162<!--/m--> | <!--m:cv.standardisation.runs.0.summary.macro_f1.mean:f4-->0.9844<!--/m--> ± <!--m:cv.standardisation.runs.0.summary.macro_f1.std:f4-->0.0042<!--/m--> | <!--m:cv.standardisation.runs.0.summary.hard_ham_fp_pooled.k:int-->18<!--/m--> | <!--m:cv.standardisation.runs.0.summary.geometric_margin.mean:f3-->0.049<!--/m--> |
| **maxabs, 2** | <!--m:cv.standardisation.runs.1.clf.C:f3-->0.032<!--/m--> | <!--m:cv.standardisation.runs.1.summary.macro_f1.mean:f4-->0.9833<!--/m--> ± <!--m:cv.standardisation.runs.1.summary.macro_f1.std:f4-->0.0018<!--/m--> | <!--m:cv.standardisation.runs.1.summary.hard_ham_fp_pooled.k:int-->18<!--/m--> | <!--m:cv.standardisation.runs.1.summary.geometric_margin.mean:f3-->0.399<!--/m--> |
| standard (with_mean=False), 2 | <!--m:cv.standardisation.runs.2.clf.C:f3-->0.001<!--/m--> | <!--m:cv.standardisation.runs.2.summary.macro_f1.mean:f4-->0.9810<!--/m--> ± <!--m:cv.standardisation.runs.2.summary.macro_f1.std:f4-->0.0046<!--/m--> | <!--m:cv.standardisation.runs.2.summary.hard_ham_fp_pooled.k:int-->13<!--/m--> | <!--m:cv.standardisation.runs.2.summary.geometric_margin.mean:f3-->7.319<!--/m--> |
| standard (with_mean=False), 1 | <!--m:cv.standardisation.runs.5.clf.C:f3-->0.001<!--/m--> | <!--m:cv.standardisation.runs.5.summary.macro_f1.mean:f4-->0.9714<!--/m--> ± <!--m:cv.standardisation.runs.5.summary.macro_f1.std:f4-->0.0050<!--/m--> | <!--m:cv.standardisation.runs.5.summary.hard_ham_fp_pooled.k:int-->12<!--/m--> | <!--m:cv.standardisation.runs.5.summary.geometric_margin.mean:f3-->9.555<!--/m--> |
| standard (with_mean=False), 5 | <!--m:cv.standardisation.runs.8.clf.C:f3-->0.010<!--/m--> | <!--m:cv.standardisation.runs.8.summary.macro_f1.mean:f4-->0.9841<!--/m--> ± <!--m:cv.standardisation.runs.8.summary.macro_f1.std:f4-->0.0025<!--/m--> | <!--m:cv.standardisation.runs.8.summary.hard_ham_fp_pooled.k:int-->16<!--/m--> | <!--m:cv.standardisation.runs.8.summary.geometric_margin.mean:f3-->5.468<!--/m--> |

All nine combinations are in `metrics.json` and `figures/cv_standardisation_sparsity.png`.

- **MaxAbsScaler was adopted.** Its fold variance is less than half that of no scaling, which
  raises the mean − std score by 0.0013.
- **StandardScaler(with_mean=False) is worst.** It is worst on macro F1, and worst of all with
  `min_df=1`, where every hapax token is blown up by its tiny variance. Its best C sat at the
  grid's lower edge (1e-3), so its optimum may lie below the grid. Its lower hard_ham FP count
  comes from a heavily regularised, wide-margin model that misses more spam. At min_df = 2 its CV
  spam recall is <!--m:cv.standardisation.runs.2.summary.spam_recall.mean:pct1-->95.8%<!--/m-->,
  against <!--m:cv.standardisation.runs.1.summary.spam_recall.mean:pct1-->96.9%<!--/m--> for MaxAbs.
- Margins are only comparable within one scaling. They are not a quality measure across
  scalings.

### 5.2 Header ablation (leakage check)

Adding From / Reply-To / Content-Type raises CV accuracy from
<!--m:cv.header_ablation.runs.0.summary.accuracy.mean:pct2-->98.66%<!--/m--> to
<!--m:cv.header_ablation.runs.1.summary.accuracy.mean:pct2-->99.01%<!--/m--> (+<!--m:cv.header_ablation.inflation.accuracy:pct2-->0.35%<!--/m-->).
Sender and content-type tokens identify the collection sources. That gain is exactly what the
`body_subject_only` benchmark is designed to exclude, so the header mode was never selected.

### 5.3 Preprocessing ablations

| Option | CV macro F1 (mean ± std) | selection score | kept? |
|---|---|---|---|
| no stemming | <!--m:cv.preprocessing.stemming.0.summary.macro_f1.mean:f4-->0.9833<!--/m--> ± <!--m:cv.preprocessing.stemming.0.summary.macro_f1.std:f4-->0.0018<!--/m--> | <!--m:cv.preprocessing.stemming.0.summary.selection_score:f4-->0.9815<!--/m--> | |
| **Porter** | <!--m:cv.preprocessing.stemming.1.summary.macro_f1.mean:f4-->0.9853<!--/m--> ± <!--m:cv.preprocessing.stemming.1.summary.macro_f1.std:f4-->0.0012<!--/m--> | <!--m:cv.preprocessing.stemming.1.summary.selection_score:f4-->0.9841<!--/m--> | yes |
| Snowball | <!--m:cv.preprocessing.stemming.2.summary.macro_f1.mean:f4-->0.9853<!--/m--> ± <!--m:cv.preprocessing.stemming.2.summary.macro_f1.std:f4-->0.0012<!--/m--> | <!--m:cv.preprocessing.stemming.2.summary.selection_score:f4-->0.9841<!--/m--> | tie → simpler (Porter, listed first) |
| stop words removed | <!--m:cv.preprocessing.stopwords.1.summary.macro_f1.mean:f4-->0.9839<!--/m--> ± <!--m:cv.preprocessing.stopwords.1.summary.macro_f1.std:f4-->0.0026<!--/m--> | <!--m:cv.preprocessing.stopwords.1.summary.selection_score:f4-->0.9813<!--/m--> | no |
| placeholders off | <!--m:cv.preprocessing.placeholders.1.summary.macro_f1.mean:f4-->0.9853<!--/m--> ± <!--m:cv.preprocessing.placeholders.1.summary.macro_f1.std:f4-->0.0015<!--/m--> | <!--m:cv.preprocessing.placeholders.1.summary.selection_score:f4-->0.9837<!--/m--> | no (gain < 0.001) |

**Why removing stop words hurts.** scikit-learn's English list contains strong spam cues:
"you" (weight <!--m:cv.preprocessing.stopword_cue_analysis.cue_words.you.weight:f3-->0.168<!--/m-->),
"your" (<!--m:cv.preprocessing.stopword_cue_analysis.cue_words.your.weight:f3-->0.235<!--/m-->),
"here" (<!--m:cv.preprocessing.stopword_cue_analysis.cue_words.here.weight:f3-->0.214<!--/m-->) and
"our" (<!--m:cv.preprocessing.stopword_cue_analysis.cue_words.our.weight:f3-->0.199<!--/m-->), all
from a full-training fit with stop words kept. "free" is *not* on the list
(weight <!--m:cv.preprocessing.stopword_cue_analysis.cue_words.free.weight:f3-->0.142<!--/m-->).
Features made only of stop words carry
<!--m:cv.preprocessing.stopword_cue_analysis.share_of_abs_weight_on_stopword_only_features:pct1-->8.3%<!--/m-->
of the absolute weight.

### 5.4 Features and the LinearSVC itself

- **Word n-grams.** (1,1) scores <!--m:cv.features.word_ngram.0.summary.selection_score:f4-->0.9794<!--/m-->,
  (1,2) <!--m:cv.features.word_ngram.1.summary.selection_score:f4-->0.9841<!--/m--> and (1,3)
  <!--m:cv.features.word_ngram.2.summary.selection_score:f4-->0.9799<!--/m-->, so (1,2) was kept. A
  12-point `min_df` × `max_df` × `sublinear_tf` grid kept min_df = 2, max_df = 1.0, sublinear on.
- **Character n-grams.** `char_wb` 3–5 alone has the highest *mean* macro F1,
  <!--m:cv.features.char_wb.0.summary.macro_f1.mean:f4-->0.9869<!--/m-->. But its fold std is
  <!--m:cv.features.char_wb.0.summary.macro_f1.std:f4-->0.0058<!--/m-->, which gives a lower
  score of <!--m:cv.features.char_wb.0.summary.selection_score:f4-->0.9811<!--/m-->. The best
  word + char union (one of 12 tuned settings) scores
  <!--m:cv.features.union.9.summary.selection_score:f4-->0.9828<!--/m-->. Neither beat words alone
  under the committed rule. With different weighting of mean against variance, character
  n-grams would deserve a second look.
- **Subject weighting.** An extra Subject vectorizer at weight 2 raises mean macro F1 to
  <!--m:cv.features.subject_weighting.3.summary.macro_f1.mean:f4-->0.9861<!--/m--> but also its
  std, giving a score of <!--m:cv.features.subject_weighting.3.summary.selection_score:f4-->0.9835<!--/m-->.
  It was not kept. A first run of this stage was invalid: a scaler placed after the union
  cancelled the block weights. Scalers now sit inside each block. That placement is proven
  identical for unweighted features, and this stage was re-run.
- **Loss and class weight.** squared hinge / unweighted scores
  <!--m:cv.linear_svc.loss_class_weight.0.summary.selection_score:f4-->0.9841<!--/m-->. That beats
  hinge (<!--m:cv.linear_svc.loss_class_weight.2.summary.selection_score:f4-->0.9821<!--/m-->) and
  `class_weight="balanced"` (<!--m:cv.linear_svc.loss_class_weight.1.summary.selection_score:f4-->0.9831<!--/m-->).
  A 9-point refined C grid over ±0.5 decade found no better C than 0.1.
- **Convergence.** The selected configuration produced
  <!--m:cv.selected.convergence_warnings_cv:int-->0<!--/m--> `ConvergenceWarning`s in CV and
  <!--m:cv.selected.convergence_warnings_repeated_cv:int-->0<!--/m--> in repeated CV
  (`max_iter` = 20,000).

### 5.5 Kernel test

On a fixed stratified training subsample of 2,000 emails (5-fold CV, same features):

| Model | CV accuracy | mean fit time |
|---|---|---|
| `LinearSVC` (liblinear) | <!--m:cv.kernel_test.models.LinearSVC (liblinear).accuracy.mean:pct2-->97.70%<!--/m--> | <!--m:cv.kernel_test.models.LinearSVC (liblinear).clf_fit_seconds_mean:f2-->0.19<!--/m--> s |
| `SVC(kernel="linear", C=0.1)` (libsvm) | <!--m:cv.kernel_test.models.SVC linear C=0.1.accuracy.mean:pct2-->97.60%<!--/m--> | <!--m:cv.kernel_test.models.SVC linear C=0.1.clf_fit_seconds_mean:f2-->3.92<!--/m--> s |
| `SVC(kernel="rbf", C=10)` | <!--m:cv.kernel_test.models.SVC rbf C=10.accuracy.mean:pct2-->90.70%<!--/m--> | <!--m:cv.kernel_test.models.SVC rbf C=10.clf_fit_seconds_mean:f2-->5.56<!--/m--> s |

- The linear libsvm model matches liblinear within 0.1 point, as theory says it should,
  though it is about 20× slower.
- The RBF kernel with `gamma="scale"` is markedly worse at every C tried (0.1–100).
- On all 4,552 training emails a full Gram matrix would need 158 MiB, and libsvm's cost grows
  super-linearly in n.

### 5.6 Baselines and stability

All baselines use the locked features and the same folds, and are tuned on CV.
`LogisticRegression` follows scikit-learn 1.10, where `C` is deprecated. I checked that
passing `C` raises a `FutureWarning`. So `alpha` (= 1/C) is tuned instead, with C left at its
default.

| Model | tuned | CV accuracy | CV macro F1 |
|---|---|---|---|
| **LinearSVC** | C = 0.1 | <!--m:cv.selected.summary.accuracy.mean:pct2-->98.81%<!--/m--> ± <!--m:cv.selected.summary.accuracy.std:pct2-->0.09%<!--/m--> | <!--m:cv.selected.summary.macro_f1.mean:f4-->0.9853<!--/m--> |
| SGDClassifier (hinge) | α = 0.001 | <!--m:cv.baselines.models.SGDClassifier(hinge).summary.accuracy.mean:pct2-->98.81%<!--/m--> ± <!--m:cv.baselines.models.SGDClassifier(hinge).summary.accuracy.std:pct2-->0.14%<!--/m--> | <!--m:cv.baselines.models.SGDClassifier(hinge).summary.macro_f1.mean:f4-->0.9853<!--/m--> |
| RidgeClassifier | α = 0.316 | <!--m:cv.baselines.models.RidgeClassifier.summary.accuracy.mean:pct2-->98.75%<!--/m--> | <!--m:cv.baselines.models.RidgeClassifier.summary.macro_f1.mean:f4-->0.9845<!--/m--> |
| LogisticRegression (lbfgs) | α = 0.1 | <!--m:cv.baselines.models.LogisticRegression.summary.accuracy.mean:pct2-->98.70%<!--/m--> | <!--m:cv.baselines.models.LogisticRegression.summary.macro_f1.mean:f4-->0.9839<!--/m--> |
| SGDClassifier (log_loss) | α = 3.2e-4 | <!--m:cv.baselines.models.SGDClassifier(log_loss).summary.accuracy.mean:pct2-->98.48%<!--/m--> | <!--m:cv.baselines.models.SGDClassifier(log_loss).summary.macro_f1.mean:f4-->0.9811<!--/m--> |
| MultinomialNB | α = 1 | <!--m:cv.baselines.models.MultinomialNB.summary.accuracy.mean:pct2-->97.98%<!--/m--> | <!--m:cv.baselines.models.MultinomialNB.summary.macro_f1.mean:f4-->0.9749<!--/m--> |
| ComplementNB | α = 1 | <!--m:cv.baselines.models.ComplementNB.summary.accuracy.mean:pct2-->97.91%<!--/m--> | <!--m:cv.baselines.models.ComplementNB.summary.macro_f1.mean:f4-->0.9742<!--/m--> |
| Dummy (most frequent) | | <!--m:cv.baselines.models.Dummy(most_frequent).summary.accuracy.mean:pct2-->71.92%<!--/m--> | <!--m:cv.baselines.models.Dummy(most_frequent).summary.macro_f1.mean:f4-->0.4183<!--/m--> |

- The NB models ran on the same scaled TF-IDF features; raw counts might suit them better.
- The strongest baseline by selection score is `SGDClassifier(hinge)`. It is also a linear
  hinge-loss model.
- **Repeated 5×3 CV** with new fold seeds: LinearSVC
  <!--m:cv.stability.models.LinearSVC (selected).summary.accuracy.mean:pct2-->98.70%<!--/m--> ±
  <!--m:cv.stability.models.LinearSVC (selected).summary.accuracy.std:pct2-->0.26%<!--/m-->, against
  <!--m:cv.stability.models.SGDClassifier(hinge) (strongest baseline).summary.accuracy.mean:pct2-->98.72%<!--/m--> ±
  <!--m:cv.stability.models.SGDClassifier(hinge) (strongest baseline).summary.accuracy.std:pct2-->0.29%<!--/m-->
  for the baseline. The two cannot be separated on CV.

## 6. Frozen test results (one evaluation)

| | LinearSVC | SGD (hinge) baseline |
|---|---|---|
| Accuracy | **<!--m:test.overall.accuracy:pct2-->98.24%<!--/m-->** [<!--m:test.overall.accuracy_detail.wilson95.0:pct2-->97.30%<!--/m-->, <!--m:test.overall.accuracy_detail.wilson95.1:pct2-->98.86%<!--/m-->] | <!--m:test.baseline.metrics.accuracy:pct2-->98.33%<!--/m--> |
| Macro F1 | <!--m:test.overall.macro_f1:f4-->0.9782<!--/m--> | <!--m:test.baseline.metrics.macro_f1:f4-->0.9793<!--/m--> |
| Macro precision / recall | <!--m:test.overall.macro_precision:f4-->0.9791<!--/m--> / <!--m:test.overall.macro_recall:f4-->0.9773<!--/m--> | |
| Spam precision / recall / F1 | <!--m:test.overall.spam_precision:f4-->0.9717<!--/m--> / <!--m:test.overall.spam_recall:f4-->0.9656<!--/m--> / <!--m:test.overall.spam_f1:f4-->0.9687<!--/m--> | |
| ROC-AUC / PR-AUC | <!--m:test.overall.roc_auc:f4-->0.9985<!--/m--> / <!--m:test.overall.pr_auc:f4-->0.9956<!--/m--> | <!--m:test.baseline.metrics.roc_auc:f4-->0.9983<!--/m--> / <!--m:test.baseline.metrics.pr_auc:f4-->0.9951<!--/m--> |
| Ham FPR (all ham) | <!--m:test.overall.fpr:pct2-->1.10%<!--/m--> | |
| Confusion (TN, FP, FN, TP) | <!--m:test.overall.confusion.tn:int-->810<!--/m-->, <!--m:test.overall.confusion.fp:int-->9<!--/m-->, <!--m:test.overall.confusion.fn:int-->11<!--/m-->, <!--m:test.overall.confusion.tp:int-->309<!--/m--> | |

**By subset** (same predictions, no retraining):

| Subset | Result |
|---|---|
| easy_ham + spam (n = <!--m:test.subsets.easy_ham_plus_spam.n:int-->1,091<!--/m-->) | accuracy <!--m:test.subsets.easy_ham_plus_spam.accuracy:pct2-->98.90%<!--/m--> [<!--m:test.subsets.easy_ham_plus_spam.accuracy_wilson95.0:pct2-->98.09%<!--/m-->, <!--m:test.subsets.easy_ham_plus_spam.accuracy_wilson95.1:pct2-->99.37%<!--/m-->] |
| hard_ham FPR | <!--m:test.subsets.hard_ham_fpr.k:int-->8<!--/m-->/<!--m:test.subsets.hard_ham_fpr.n:int-->48<!--/m--> = <!--m:test.subsets.hard_ham_fpr.rate:pct1-->16.7%<!--/m--> [<!--m:test.subsets.hard_ham_fpr.wilson95.0:pct1-->8.7%<!--/m-->, <!--m:test.subsets.hard_ham_fpr.wilson95.1:pct1-->29.6%<!--/m-->] |
| easy_ham FPR | <!--m:test.subsets.easy_ham_fpr.k:int-->1<!--/m-->/<!--m:test.subsets.easy_ham_fpr.n:int-->771<!--/m--> = <!--m:test.subsets.easy_ham_fpr.rate:pct2-->0.13%<!--/m--> [<!--m:test.subsets.easy_ham_fpr.wilson95.0:pct2-->0.02%<!--/m-->, <!--m:test.subsets.easy_ham_fpr.wilson95.1:pct2-->0.73%<!--/m-->] |
| spam recall | <!--m:test.subsets.spam_recall.k:int-->309<!--/m-->/<!--m:test.subsets.spam_recall.n:int-->320<!--/m--> = <!--m:test.subsets.spam_recall.rate:pct2-->96.56%<!--/m--> [<!--m:test.subsets.spam_recall.wilson95.0:pct2-->93.95%<!--/m-->, <!--m:test.subsets.spam_recall.wilson95.1:pct2-->98.07%<!--/m-->] |

**McNemar (exact).** The models disagree on 5 test emails: LinearSVC alone is right on
<!--m:test.mcnemar.b_a_correct_b_wrong:int-->2<!--/m-->, the baseline alone on
<!--m:test.mcnemar.c_a_wrong_b_correct:int-->3<!--/m-->, p = <!--m:test.mcnemar.p_value_exact:pval-->1<!--/m-->
(McNemar, 1947). There is no evidence of a difference.

**Calibration (reporting copy only).** The sigmoid-calibrated pipeline reaches Brier
<!--m:test.calibration.brier_score:f4-->0.0117<!--/m-->, against
<!--m:test.calibration.brier_score_uninformed_prior:f4-->0.2020<!--/m--> for a constant prior. Most
emails fall in the extreme bins:
- <!--m:test.calibration.reliability_curve.bin_counts_all_bins.0:int-->797<!--/m--> have predicted
  P(spam) < 0.1;
- <!--m:test.calibration.reliability_curve.bin_counts_all_bins.9:int-->291<!--/m--> have predicted
  P(spam) > 0.9.

The middle bins hold 1–12 emails each, so the jagged middle of
`figures/test_calibration_curve.png` is sampling noise, not systematic miscalibration.

**Thresholds** were chosen on training out-of-fold scores and applied once to test:

| Threshold rule | t | test spam recall | easy_ham FP | hard_ham FP | accuracy |
|---|---|---|---|---|---|
| default | 0 | <!--m:test.thresholds.default.test_spam_recall.rate:pct1-->96.6%<!--/m--> | <!--m:test.thresholds.default.test_easy_ham_fpr.k:int-->1<!--/m--> | <!--m:test.thresholds.default.test_hard_ham_fpr.k:int-->8<!--/m--> | <!--m:test.thresholds.default.test_accuracy:pct2-->98.24%<!--/m--> |
| OOF ham FPR ≤ 1% | <!--m:test.thresholds.ham_fpr_le_0.01.threshold:f3-->-0.129<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.01.test_spam_recall.rate:pct1-->98.1%<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.01.test_easy_ham_fpr.k:int-->1<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.01.test_hard_ham_fpr.k:int-->9<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.01.test_accuracy:pct2-->98.60%<!--/m--> |
| OOF ham FPR ≤ 0.5% | <!--m:test.thresholds.ham_fpr_le_0.005.threshold:f3-->0.103<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.005.test_spam_recall.rate:pct1-->94.4%<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.005.test_easy_ham_fpr.k:int-->0<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.005.test_hard_ham_fpr.k:int-->6<!--/m--> | <!--m:test.thresholds.ham_fpr_le_0.005.test_accuracy:pct2-->97.89%<!--/m--> |

The ≤ 1% threshold would exceed 98.5% on this test set. It was not adopted, because the
locked decision rule is the classifier's own (t = 0), fixed before testing. Reporting a
threshold-shifted figure as the headline would be selection after the fact.

## 7. CV-claim audit

| Claim | Verdict | Evidence |
|---|---|---|
| Linear SVM classifier | <!--m:test.cv_claim_audit.linear_svm_classifier.verdict:str-->PASS<!--/m--> | `LinearSVC(squared_hinge, C=0.1)` |
| Test set ≥ 1,000 | <!--m:test.cv_claim_audit.test_size.verdict:str-->PASS<!--/m--> | <!--m:test.n_test:int-->1,139<!--/m--> frozen, hash-verified emails |
| Standardisation | <!--m:test.cv_claim_audit.standardisation.verdict:str-->PASS<!--/m--> | MaxAbsScaler, kept by the CV rule (§5.1); with_mean=True is impossible on sparse TF-IDF |
| Stemming | <!--m:test.cv_claim_audit.stemming.verdict:str-->PASS<!--/m--> | Porter, +0.0026 selection score over no stemming (§5.3) |
| Feature extraction | <!--m:test.cv_claim_audit.feature_extraction.verdict:str-->PASS<!--/m--> | TF-IDF word 1–2-grams, sublinear TF |
| 98.5% accuracy | **<!--m:test.cv_claim_audit.accuracy_98_5.verdict:str-->NOT MET on the frozen test set (claim inside the 95% CI)<!--/m-->** | see below |

**The 98.5% claim.**
- **On test:** <!--m:test.overall.accuracy:pct2-->98.24%<!--/m-->, a delta of
  <!--m:test.cv_claim_audit.accuracy_98_5.delta_vs_claim:pct2-->-0.26%<!--/m--> from the claim. The
  claim lies inside the 95% CI [<!--m:test.overall.accuracy_detail.wilson95.0:pct2-->97.30%<!--/m-->,
  <!--m:test.overall.accuracy_detail.wilson95.1:pct2-->98.86%<!--/m-->]. So the test set cannot reject
  98.5% as the true accuracy, but it does not demonstrate it either.
- **On CV:** <!--m:test.cv_claim_audit.accuracy_98_5.cv_5fold_mean_std.mean:pct2-->98.81%<!--/m--> ±
  <!--m:test.cv_claim_audit.accuracy_98_5.cv_5fold_mean_std.std:pct2-->0.09%<!--/m-->, and repeated CV
  <!--m:test.cv_claim_audit.accuracy_98_5.repeated_cv_mean_std.mean:pct2-->98.70%<!--/m--> ±
  <!--m:test.cv_claim_audit.accuracy_98_5.repeated_cv_mean_std.std:pct2-->0.26%<!--/m-->. Both are
  above 98.5%, but they are optimistic estimates (§5).

**Root causes of the shortfall:**
1. **hard_ham overlap.** <!--m:test.cv_claim_audit.accuracy_98_5.diagnosis_inputs.errors_by_source.hard_ham:int-->8<!--/m-->
   of the 20 test errors come from 48 hard_ham emails. Without hard_ham, accuracy is
   <!--m:test.subsets.easy_ham_plus_spam.accuracy:pct2-->98.90%<!--/m-->. hard_ham is legitimate
   bulk mail (newsletters, vendor offers) that shares spam's vocabulary and HTML.
2. **Stripped headers.** The benchmark deliberately ignores the sender and routing headers that
   real filters rely on. Three of them alone are worth
   +<!--m:cv.header_ablation.inflation.accuracy:pct2-->0.35%<!--/m--> CV accuracy.
3. **Deduplication.** Removing 355 near-duplicates before splitting stops spam templates from
   being "memorised" across the split. That makes the test harder than a naive random split.
4. **Empty-body spam.** This did *not* contribute: subject-only test emails caused
   <!--m:test.cv_claim_audit.accuracy_98_5.diagnosis_inputs.errors_on_subject_only_emails:int-->0<!--/m-->
   errors.

## 8. Coefficient audit and redacted error forensics

**Top weights** (Porter-stemmed; full lists of 30 in `metrics.json`; figure
`test_svm_top_weights.png`). † = a-priori provenance lexicon; ‡ = post-hoc (below).

| Spam term | weight | Ham term | weight |
|---|---|---|---|
| <!--m:test.coefficient_audit.top_spam_terms.0.feature:str-->word:!<!--/m--> | <!--m:test.coefficient_audit.top_spam_terms.0.weight:f3-->0.349<!--/m--> | <!--m:test.coefficient_audit.top_ham_terms.0.feature:str-->word:re<!--/m--> † | <!--m:test.coefficient_audit.top_ham_terms.0.weight:f3-->-0.347<!--/m--> |
| <!--m:test.coefficient_audit.top_spam_terms.1.feature:str-->word:click<!--/m--> | <!--m:test.coefficient_audit.top_spam_terms.1.weight:f3-->0.304<!--/m--> | <!--m:test.coefficient_audit.top_ham_terms.1.feature:str-->word:the<!--/m--> | <!--m:test.coefficient_audit.top_ham_terms.1.weight:f3-->-0.341<!--/m--> |
| <!--m:test.coefficient_audit.top_spam_terms.2.feature:str-->word:! !<!--/m--> | <!--m:test.coefficient_audit.top_spam_terms.2.weight:f3-->0.269<!--/m--> | <!--m:test.coefficient_audit.top_ham_terms.2.feature:str-->word:url <URL><!--/m--> ‡ | <!--m:test.coefficient_audit.top_ham_terms.2.weight:f3-->-0.335<!--/m--> |
| <!--m:test.coefficient_audit.top_spam_terms.3.feature:str-->word:your<!--/m--> | <!--m:test.coefficient_audit.top_spam_terms.3.weight:f3-->0.235<!--/m--> | <!--m:test.coefficient_audit.top_ham_terms.3.feature:str-->word:url<!--/m--> ‡ | <!--m:test.coefficient_audit.top_ham_terms.3.weight:f3-->-0.335<!--/m--> |
| <!--m:test.coefficient_audit.top_spam_terms.4.feature:str-->word:click here<!--/m--> | <!--m:test.coefficient_audit.top_spam_terms.4.weight:f3-->0.230<!--/m--> | <!--m:test.coefficient_audit.top_ham_terms.4.feature:str-->word:date<!--/m--> ‡ | <!--m:test.coefficient_audit.top_ham_terms.4.weight:f3-->-0.319<!--/m--> |

**Residual corpus artifacts.** The a-priori lexicon was fixed before training. It covers
mailing-list names, list footers, MIME/HTML residue, mail-client names, URL fragments and reply
markers. Inspecting the training-fit weights (before testing) exposed two more artifact
families, listed separately as `artifact_lexicon_posthoc`:
- **A news-feed item template**, "URL: … Date: …". The strongest ham features (`url`,
  `url <URL>`, `date`) come from it.
- **ISO-timestamp letters** (`t`, `z`).

Other notable features:
- `re` is the reply prefix that mailing-list discussion ham carries.
- A few non-Latin tokens are spam cues. Some are genuine Chinese spam vocabulary (`元`, `按我`).
  One is a charset-decoding remnant seen in only 2 spam_2 emails.
- `jif` gets weight 0.16 from 3 documents. That shows how MaxAbs scaling lets a rare feature
  carry full scale.

**How much signal the artifacts carry:**

| Lexicon | flagged features | share of abs weight | mean share of decision signal per test email | accuracy if flagged weights zeroed |
|---|---|---|---|---|
| a priori | <!--m:test.coefficient_audit.a_priori.n_flagged_features:int-->4,998<!--/m--> | <!--m:test.coefficient_audit.a_priori.abs_weight_share:pct1-->4.0%<!--/m--> | <!--m:test.coefficient_audit.a_priori.decision_signal_share_mean_per_email:pct1-->7.5%<!--/m--> | <!--m:test.coefficient_audit.a_priori.diagnostic_zero_flagged_weights.accuracy:pct2-->98.33%<!--/m--> |
| a priori + post hoc | <!--m:test.coefficient_audit.a_priori_plus_post_hoc.n_flagged_features:int-->5,389<!--/m--> | <!--m:test.coefficient_audit.a_priori_plus_post_hoc.abs_weight_share:pct1-->4.8%<!--/m--> | <!--m:test.coefficient_audit.a_priori_plus_post_hoc.decision_signal_share_mean_per_email:pct1-->10.6%<!--/m--> | <!--m:test.coefficient_audit.a_priori_plus_post_hoc.diagnostic_zero_flagged_weights.accuracy:pct2-->97.89%<!--/m--> |

- **The signal is ham-sided.** Flagged features carry
  <!--m:test.coefficient_audit.a_priori_plus_post_hoc.decision_signal_share_by_class.easy_ham:pct1-->13.6%<!--/m-->
  of the signal on easy_ham but only
  <!--m:test.coefficient_audit.a_priori_plus_post_hoc.decision_signal_share_by_class.spam:pct1-->4.3%<!--/m-->
  on spam.
- **Zeroing them is a diagnostic only.** The model is not changed. Zeroing the a-priori
  features changes <!--m:test.coefficient_audit.a_priori.diagnostic_zero_flagged_weights.predictions_changed:int-->3<!--/m-->
  test predictions, leaving accuracy almost the same. Also zeroing the post-hoc features raises
  easy_ham false positives from 1 to
  <!--m:test.coefficient_audit.a_priori_plus_post_hoc.diagnostic_zero_flagged_weights.easy_ham_fp:int-->7<!--/m-->.
  The news-feed template therefore genuinely props up some easy_ham decisions.
- **Conclusion.** The model is mostly content-driven, but on this corpus some of its ham
  confidence comes from how the ham was collected.

**Error forensics.** These use corpus file IDs and abstract buckets only: no text, addresses or
URLs. They are in `metrics.json` and the notebook.
- <!--m:test.forensics.bucket_counts.hard_ham_false_positives.HTML newsletter / commercial mailing:int-->5<!--/m-->
  of the 8 hard_ham false positives are HTML newsletters or commercial mailings. The rest are
  link-heavy, other HTML, or HTML marketing.
- The single easy_ham false positive is a short message.
- The 11 false negatives are mixed:
  - <!--m:test.forensics.bucket_counts.false_negatives.marketing wording (plain text):int-->3<!--/m-->
    plain-text marketing;
  - <!--m:test.forensics.bucket_counts.false_negatives.other HTML:int-->3<!--/m--> other HTML;
  - <!--m:test.forensics.bucket_counts.false_negatives.HTML newsletter / commercial mailing:int-->2<!--/m-->
    newsletter-style spam;
  - <!--m:test.forensics.bucket_counts.false_negatives.conversational plain text:int-->2<!--/m-->
    conversational plain-text spam;
  - 1 link-heavy.

## 9. Efficiency

| Measure | Value |
|---|---|
| Fit on 4,552 emails (clean + TF-IDF + scale + SVM) | <!--m:test.efficiency.fit_seconds_full_training:f2-->8.57<!--/m--> s |
| Features / training non-zeros / density | <!--m:test.efficiency.n_features:int-->150,709<!--/m--> / <!--m:test.efficiency.train_matrix_nnz:int-->1,513,113<!--/m--> / <!--m:test.efficiency.train_matrix_density:pct2-->0.22%<!--/m--> |
| Serialized pipeline | <!--m:test.efficiency.model_bytes:int-->7,356,968<!--/m--> bytes |
| Single-email latency (median / p95, raw text → label) | <!--m:test.efficiency.single_email_latency_ms.median:f2-->2.38<!--/m--> / <!--m:test.efficiency.single_email_latency_ms.p95:f2-->4.56<!--/m--> ms |
| Batch throughput | <!--m:test.efficiency.batch.ms_per_email:f2-->0.74<!--/m--> ms per email, <!--m:test.efficiency.batch.emails_per_second:int-->1,360<!--/m--> emails/s |

These are wall-clock timings on one Windows 11 laptop (16 logical cores). Timings vary between
runs.

## 10. Limitations

- **Small hard_ham test set.** 48 emails give a hard_ham FPR CI of roughly 9–30%.
- **Greedy search.** The protocol tunes one stage at a time, so interactions are only partly
  explored. For example, `min_df = 5` without scaling scored well in §5.1 but was outside the
  later tuning grid. StandardScaler's best C also sat at the grid edge.
- **Optimistic CV.** Hyper-parameters were chosen on the folds that report them.
- **Mean − std rule.** The rule favours low-variance models. Under a pure-mean rule, character
  n-grams and subject weighting would have been preferred. The test set was not used to revisit
  that choice.
- **Era and provenance.** The 2002–2005 corpus, plus the provenance artifacts above, limit
  transfer to modern mail.
- **Redaction.** The proper-noun mask is conservative: it also masks some place and product
  names.

## 11. Reproducibility

```bash
pip install -r requirements.txt && pip install -e . --no-deps
spam-svm-download && spam-svm-prepare && spam-svm-eda
spam-svm-experiments && spam-svm-train && spam-svm-evaluate
pytest -v
python -m nbconvert --execute --to notebook --inplace notebooks/01_eda_and_error_analysis.ipynb
```

- **Seeds.** Seed 42 throughout: split, folds and `LinearSVC(random_state=42)`.
- **Determinism.** Repeated training gives identical decision values (tested). Saved models
  reload with identical predictions and scores (checked in `train.py` and tested).
- **Integrity checks.** `train.py` refuses a config that differs from the CV selection, and
  `evaluate.py` refuses a second test run.
- **Environment.** Python 3.13.7, scikit-learn 1.10.0, numpy 2.5.5, scipy 1.18.1, NLTK 3.10.4,
  all pinned in `requirements.txt`.

## References

Only sources whose bibliographic details were checked (Crossref, JMLR, or the live documentation page) are listed.

- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297. doi:10.1007/BF00994018
- Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008). LIBLINEAR: A library for large linear classification. *Journal of Machine Learning Research*, 9(61), 1871–1874. https://www.jmlr.org/papers/v9/fan08a.html
- Joachims, T. (1998). Text categorization with Support Vector Machines: Learning with many relevant features. In *Machine Learning: ECML-98*, Lecture Notes in Computer Science (pp. 137–142). doi:10.1007/BFb0026683
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157. doi:10.1007/BF02295996
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12(85), 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html
- Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), 130–137. doi:10.1108/eb046814
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212. doi:10.1080/01621459.1927.10502953
- scikit-learn 1.10.0 documentation: `LinearSVC`, `StandardScaler` (sparse input and `with_mean=False`), `LogisticRegression` (`C` deprecated in favour of `alpha`), probability calibration. https://scikit-learn.org/stable/
- NLTK documentation: `nltk.stem.porter`, `nltk.stem.snowball`. https://www.nltk.org/
- Apache SpamAssassin public corpus readme (usage terms and revision history). https://spamassassin.apache.org/old/publiccorpus/readme.html
