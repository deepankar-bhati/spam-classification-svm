# Project status

Milestone log only. Every number lives in `data/processed/manifest.json` (data) or `reports/metrics.json` (results).

| Date       | Phase | Milestone |
|------------|-------|-----------|
| 2026-12-17 | A | Environment inspected; `.venv` created; package installed editable. |
| 2026-12-17 | B | SpamAssassin archives downloaded and validated; corpus parsed; pre-split dedup; stratified split frozen (test-ID SHA-256 in manifest). **Stop gate #1: approved.** |
| 2026-12-17 | B closeout | Project moved to `C:\dev\SVM-Spam`, `.venv` rebuilt. `data/splits.json` (IDs, subset, label, raw-byte hash, split only) committed; reproduces test-ID SHA-256 `ce14c1c8…0c298`. Open checks below closed. |

## Phase B closeout checks

**1. Duplicates removed, by method.** Exact raw-byte SHA-256 found **no** duplicates: every
re-sent copy differs at least in its `Received`/`Date` headers. All removals came from the
normalized-body pass. No group had conflicting labels, and no message was dropped for
having no text.

| 3-way source | Archive subsets          | Exact raw-byte dupes | Normalized-body dupes |
|--------------|--------------------------|---------------------:|----------------------:|
| easy_ham     | easy_ham + easy_ham_2    | 0                    | 36 + 13 = 49          |
| hard_ham     | hard_ham                 | 0                    | 8                     |
| spam         | spam + spam_2            | 0                    | 60 + 238 = 298        |
| **total**    |                          | **0**                | **355**               |

**2. Raw spam is 1,896, not the readme's 1,897. No message was skipped.**
`20050311_spam_2.tar.bz2` holds 1,397 files: 1,396 messages plus the `cmds` build script.
The corpus readme lists `spam_2: 1397 spam messages`, but its revision history records a
later removal: *"Mar 11 2005 jm: removed a listed-as-spam mail that was really a
misclassified non-spam, namely '00529.0c8a07bb7b14576063ba0c1c4079e209' in 'spam_2'"*.
The archive we use is dated the same day (20050311). Its `cmds` file still lists 1,400
renames. Exactly 4 of the target names are absent from the archive: `00529.0c8a…` (the
removal above) and `00489`, `00563`, `00601`. Those three are consistent with the readme's
*"Apr 23 2003 jm: removed 3 messages with malicious Javascript"*, though the readme does not
name those files. 1,400 − 4 = 1,396. `20030228_spam.tar.bz2` holds 500 messages plus `cmds`,
which matches the readme. Every file other than `cmds` was parsed.

**3. Empty-body spam (15 raw, 7 after dedup).** 15 raw spam messages have no extractable
body text. 8 of them are image-only templates that collapse under the markup-keyed dedup,
leaving 7 (4 train, 3 test):
- 5 are image-only HTML (2–7 `<img>` tags, no visible text).
- 1 is a 191-character HTML part with no images and no visible text.
- 1 has an empty `text/plain` part plus an `application/octet-stream` attachment.

Each keeps its subject. `TextCleaner`
therefore turns each into a subject-only token list: no body tokens and no placeholders are
invented. They count toward the "empty/short" share in the EDA and are labelled as
subject-only in error analysis.

**4. Parser-fix unit tests.** `tests/test_parsing.py` covers the four Phase B fixes:
- Yahoo-stub rule compares *visible* text, not raw markup length.
- Unclosed `<head>`/`<style>` recovery.
- Link-only bodies keep the subject in the dedup key.
- Image-only HTML is keyed on markup.

Writing the unclosed-`<title>`/`<style>` test exposed a latent bug. Python 3.13's
`html.parser` treats an unclosed raw-text element as running to the end of the document,
which hid the whole body. `html_to_text` now closes such tags before `<body>`. Re-parsing
all 6,046 messages showed 0 changes to any stored body, subject or dedup hash: no corpus
message has that pattern. The kept set and the test-ID hash are unchanged.
