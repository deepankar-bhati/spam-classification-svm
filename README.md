# spam-svm

A linear SVM e-mail spam classifier trained on the
[Apache SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/).
The model is chosen by cross-validation on the training split only, then scored once on a
frozen, hash-verified test split.

The results in this file are read from [`reports/metrics.json`](reports/metrics.json)
(the single source of truth) and checked by `tests/test_reports.py`. The method, ablations
and error analysis are in the [technical report](reports/technical_report.md).

## Results

**Frozen test set**: <!--m:test.n_test:int-->1,139<!--/m--> emails, scored once
(`evaluation_runs` = <!--m:test.evaluation_runs:int-->1<!--/m-->).

| Metric | Value |
|---|---|
| Accuracy | **<!--m:test.overall.accuracy:pct2-->98.24%<!--/m-->** (<!--m:test.overall.accuracy_detail.k:int-->1,119<!--/m-->/<!--m:test.overall.accuracy_detail.n:int-->1,139<!--/m-->), 95% Wilson CI [<!--m:test.overall.accuracy_detail.wilson95.0:pct2-->97.30%<!--/m-->, <!--m:test.overall.accuracy_detail.wilson95.1:pct2-->98.86%<!--/m-->] |
| Macro F1 | <!--m:test.overall.macro_f1:f4-->0.9782<!--/m--> |
| Spam precision / recall / F1 | <!--m:test.overall.spam_precision:f4-->0.9717<!--/m--> / <!--m:test.overall.spam_recall:f4-->0.9656<!--/m--> / <!--m:test.overall.spam_f1:f4-->0.9687<!--/m--> |
| ROC-AUC / PR-AUC | <!--m:test.overall.roc_auc:f4-->0.9985<!--/m--> / <!--m:test.overall.pr_auc:f4-->0.9956<!--/m--> |
| easy_ham + spam only | <!--m:test.subsets.easy_ham_plus_spam.accuracy:pct2-->98.90%<!--/m--> accuracy (n = <!--m:test.subsets.easy_ham_plus_spam.n:int-->1,091<!--/m-->) |
| easy_ham false-positive rate | <!--m:test.subsets.easy_ham_fpr.k:int-->1<!--/m-->/<!--m:test.subsets.easy_ham_fpr.n:int-->771<!--/m--> (95% CI [<!--m:test.subsets.easy_ham_fpr.wilson95.0:pct2-->0.02%<!--/m-->, <!--m:test.subsets.easy_ham_fpr.wilson95.1:pct2-->0.73%<!--/m-->]) |
| **hard_ham false-positive rate** | **<!--m:test.subsets.hard_ham_fpr.k:int-->8<!--/m-->/<!--m:test.subsets.hard_ham_fpr.n:int-->48<!--/m-->** = <!--m:test.subsets.hard_ham_fpr.rate:pct1-->16.7%<!--/m--> (95% CI [<!--m:test.subsets.hard_ham_fpr.wilson95.0:pct1-->8.7%<!--/m-->, <!--m:test.subsets.hard_ham_fpr.wilson95.1:pct1-->29.6%<!--/m-->]) |
| Spam recall | <!--m:test.subsets.spam_recall.k:int-->309<!--/m-->/<!--m:test.subsets.spam_recall.n:int-->320<!--/m--> (95% CI [<!--m:test.subsets.spam_recall.wilson95.0:pct1-->94.0%<!--/m-->, <!--m:test.subsets.spam_recall.wilson95.1:pct1-->98.1%<!--/m-->]) |

**Training cross-validation** (5-fold, stratified on easy_ham / hard_ham / spam, n = 4,552):
accuracy <!--m:cv.selected.summary.accuracy.mean:pct2-->98.81%<!--/m--> ± <!--m:cv.selected.summary.accuracy.std:pct2-->0.09%<!--/m-->.
Repeated 5×3 CV with new fold seeds gives <!--m:cv.stability.models.LinearSVC (selected).summary.accuracy.mean:pct2-->98.70%<!--/m--> ± <!--m:cv.stability.models.LinearSVC (selected).summary.accuracy.std:pct2-->0.26%<!--/m-->.

**Against the strongest baseline**, `SGDClassifier(hinge)` (test
accuracy <!--m:test.baseline.metrics.accuracy:pct2-->98.33%<!--/m-->): an exact McNemar test finds no
evidence of a difference. The two models disagree on only 5 emails: the SVM alone is right
on <!--m:test.mcnemar.b_a_correct_b_wrong:int-->2<!--/m-->, the baseline alone
on <!--m:test.mcnemar.c_a_wrong_b_correct:int-->3<!--/m-->, p = <!--m:test.mcnemar.p_value_exact:pval-->1<!--/m-->.
Both are linear max-margin classifiers on the same features (squared hinge and hinge loss), so
this is expected.

### Where the errors come from

Most false positives come from the **hard_ham** subset: <!--m:test.subsets.hard_ham_fpr.k:int-->8<!--/m--> of
the <!--m:test.overall.confusion.fp:int-->9<!--/m--> false positives are hard_ham. These are
legitimate messages, mostly newsletters and commercial mailings, that read like spam. With 48
test emails, the hard_ham rate is also very uncertain (CI above). Two design choices affect the
score:
- **No headers except the Subject.** The benchmark leaves the rest out on purpose. Adding just
  From / Reply-To / Content-Type raises CV accuracy by <!--m:cv.header_ablation.inflation.accuracy:pts2-->0.35<!--/m--> points.
- **Deduplication.** 355 near-duplicates were removed before the split. Lightly reworded copies
  can still remain: <!--m:near_duplicates.n_test_near_copies:int-->65<!--/m--> test emails closely match a training email
  (TF-IDF cosine ≥ 0.95). Accuracy without them is <!--m:near_duplicates.accuracy_without_near_copies:pct2-->98.14%<!--/m-->.

## Model

| Step | Setting |
|---|---|
| Parsing | `email.parser` (`policy.default`), visible text of text/plain or rendered HTML, Subject + body only |
| Cleaning | Residual-HTML strip, lowercase, `<URL>` / `<EMAIL>` / `<NUM>` placeholders, Porter stemming, stop words kept |
| Features | `TfidfVectorizer` word 1–2-grams, `min_df=2`, `sublinear_tf`, L2 norm: <!--m:test.efficiency.n_features:int-->150,709<!--/m--> features |
| Scaling | `MaxAbsScaler` (sparsity-preserving) |
| Classifier | `LinearSVC(loss="squared_hinge", C=0.1)`, 0 convergence warnings |
| Speed | Fit <!--m:test.efficiency.fit_seconds_full_training:f2-->8.57<!--/m--> s on 4,552 emails; <!--m:test.efficiency.single_email_latency_ms.median:f2-->2.38<!--/m--> ms per single email; <!--m:test.efficiency.batch.emails_per_second:int-->1,360<!--/m--> emails/s in batch |

Stemming, stop words, placeholders, the n-gram range, `min_df`, `sublinear_tf`, the scaler, the
loss and C were chosen by the selection rule in [`configs/config.yaml`](configs/config.yaml). The
parser, HTML stripping, lowercasing and L2 norm were fixed in advance. The rule was committed
before any experiment ran: maximise CV macro-F1 mean − std, an option must gain at least 0.001 to
replace a simpler one, and there are guardrails on hard_ham false positives and PR-AUC.

## Setup

Python 3.12 or newer is needed. Exact package versions (scikit-learn 1.10.0) are pinned in
[`requirements.txt`](requirements.txt). The results were produced with Python 3.13.7 on Windows.
Python 3.12.3, 3.13.7, 3.13.18 and 3.14.6 on Linux give the same parsed text and the same test
scores.

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`pip install -e ".[dev]"` installs the latest compatible versions instead of the pinned ones.

## Reproduce

Run from the project root with the virtual environment active. The commands are the same in
PowerShell and POSIX shells.

```bash
spam-svm-download          # fetch + verify the 5 corpus archives      -> data/raw/
spam-svm-prepare           # parse, dedup, frozen split                -> data/processed/, data/splits.json
spam-svm-eda               # training-split EDA                        -> reports/metrics.json, figures
spam-svm-experiments       # CV study + model selection (~75 min)      -> reports/metrics.json["cv"]
spam-svm-train             # fit locked pipelines                      -> models/*.joblib
spam-svm-evaluate --verify # score the test set again, compare with the published run, write nothing
python -m spam_svm.near_duplicates   # near-copies between train and test
python -m spam_svm.rbf_gamma         # RBF kernel with gamma tuned (training data only, ~2 min)
pytest -v                  # unit, leakage, CLI and report-consistency tests
python -m nbconvert --execute --to notebook --inplace notebooks/01_eda_and_error_analysis.ipynb
```

- **Quick check.** Download, prepare, train and `--verify` reproduce the test result in a few
  minutes. The CV study is not needed for that.
- `spam-svm-evaluate` without `--verify` is the one-shot evaluation. Its run is already in
  `metrics.json`, so it refuses to run a second time. `--force` overrides that, and the
  re-evaluation counter is recorded.
- The CV study also stores timings. After re-running it, refresh the numbers in the documents
  with `python -m spam_svm.report_tags README.md reports/technical_report.md`.
- `spam-svm-train` refuses to train if `config.yaml` differs from the CV selection.
- The test-ID SHA-256 (`ce14c1c8…0c298`) is re-verified before any test email is scored.

## Classify an e-mail

```powershell
spam-svm-predict message.eml                      # raw RFC 822 file(s); '-' reads stdin
spam-svm-predict --subject "Lunch?" --text "Are we still on for noon tomorrow?"
spam-svm-predict --subject "Make money fast" --text "Click here to claim your FREE prize now! Limited offer, act today."
spam-svm-predict --text " "
```

Actual output of the last three commands:

```text
{"input": "--text", "label": "ham", "score": -0.08521867049652654, "threshold": 0.0}
{"input": "--text", "label": "spam", "score": 1.8508201603543564, "threshold": 0.0}
error: --text: no subject or body text to classify        (exit code 2)
```

A one-line message carries little evidence, so the ham example sits only just below 0.

`score` is the SVM `decision_function`, and `label` is `spam` when score > threshold (default
0). Empty input exits with code 2; a missing model exits with code 3. Thresholds chosen on
training out-of-fold scores are listed in `metrics.json["cv"]["thresholds_from_oof"]`. For
example, `--threshold` <!--m:test.thresholds.ham_fpr_le_0.01.threshold:f3-->-0.129<!--/m-->
raises test spam recall to <!--m:test.thresholds.ham_fpr_le_0.01.test_spam_recall.rate:pct1-->98.1%<!--/m-->.

## Layout

```
configs/config.yaml          settings, artifact lexicon, selection rule, locked model
data/splits.json             frozen split: id, subset, label, raw-byte hash only (committed)
src/spam_svm/
  download_data.py           download + verify + safe extract
  data_loader.py             parse, dedup, frozen split, load_split()
  preprocessing.py           HTML-to-text, dedup hashing, placeholders, stemming
  features.py                stateless TextCleaner, TF-IDF / scaler pipeline factory
  eda.py                     training-split EDA
  cv.py, metrics.py          CV engine, Wilson CI, McNemar
  experiments.py             ablations, baselines, selection
  train.py                   fit + save locked pipelines
  evaluate.py                one-shot test evaluation and error analysis
  near_duplicates.py         near-copies left between train and test
  rbf_gamma.py               RBF kernel with gamma tuned
  predict.py                 CLI
  audit.py, report_tags.py   provenance flags, name redaction, doc/metrics consistency
reports/metrics.json         every reported number
reports/figures/             300-DPI figures
reports/technical_report.md  method, results, error analysis, limitations
reports/data_notes.md        corpus counts, duplicates and parsing details
notebooks/                   executed EDA + error-analysis notebook
tests/                       pytest suite
```

## Caveats

- **hard_ham is the hard part.** One in six hard_ham test emails is flagged as spam. At the
  stricter threshold chosen on training data for ≤ 0.5% ham FPR, hard_ham false positives fall
  to <!--m:test.thresholds.ham_fpr_le_0.005.test_hard_ham_fpr.k:int-->6<!--/m--> and spam recall
  to <!--m:test.thresholds.ham_fpr_le_0.005.test_spam_recall.rate:pct1-->94.4%<!--/m-->.
- **The corpus is from 2002–2005.** The vocabulary, spam tactics and mailing lists are of that
  era, and performance on modern mail is unknown.
- **Corpus artifacts remain.** Some ham signal comes from how the ham was collected
  (mailing-list tags, a news-feed template, reply markers). These features
  carry <!--m:test.coefficient_audit.a_priori_plus_post_hoc.decision_signal_share_mean_per_email:pct1-->10.6%<!--/m-->
  of the decision signal on an average test email. See the coefficient audit in the report.
- **Headers excluded.** Every header except the Subject is left out deliberately, so the score
  reflects message text only.

## Data licence

The corpus has no formal licence. Its readme offers it "as a service to spam filter
developers", keeps copyright with the original senders, and asks that the mails never be sent
into a live mail system. Raw and processed e-mails are therefore not committed, and no message
text appears in this repository's reports, figures or notebook outputs. Code: MIT (see
[`LICENSE`](LICENSE)).
