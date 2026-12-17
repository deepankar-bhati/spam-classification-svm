# spam-svm

A linear SVM email spam classifier trained on the
[Apache SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/).

> **Status:** data preparation is complete (download, parsing, deduplication, frozen
> train/test split). Feature extraction, model training and evaluation are not yet
> implemented. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the milestone log.

## Setup

Requires Python 3.10 or newer.

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The `dev` extra adds pytest and Jupyter. Leave it off (`pip install -e .`) for a minimal install.

## Preparing the data

Run the two steps in order from the project root:

```bash
spam-svm-download     # or: python -m spam_svm.download_data
spam-svm-prepare      # or: python -m spam_svm.data_loader
```

**1. Download** (`spam_svm.download_data`) fetches five archives into `data/raw/archives/`,
checks that each one is a real tar archive and not an HTML error page, records its SHA-256,
and extracts it into `data/raw/extracted/`. Archives that are already present are reused.
Pass `--force` to download them again.

| Archive                       | Subset       | Label |
|-------------------------------|--------------|-------|
| `20030228_easy_ham.tar.bz2`   | `easy_ham`   | ham   |
| `20030228_easy_ham_2.tar.bz2` | `easy_ham_2` | ham   |
| `20030228_hard_ham.tar.bz2`   | `hard_ham`   | ham   |
| `20030228_spam.tar.bz2`       | `spam`       | spam  |
| `20050311_spam_2.tar.bz2`     | `spam_2`     | spam  |

**2. Prepare** (`spam_svm.data_loader`) turns the raw messages into a clean dataset:

- **Parsing.** Each message is read with Python's standard `email` parser, with fallbacks
  for malformed headers, unknown charsets and undecodable parts. The body is the
  `text/plain` part, unless the HTML part carries more than twice as much visible text. HTML
  is rendered to visible text with scripts and styles removed. Parsing problems are recorded
  for each message, not silently ignored.
- **Deduplication** (before splitting, so no message appears in both train and test):
  1. Exact duplicates are found with a SHA-256 hash of the raw bytes.
  2. Near-duplicates are found with a hash of the normalized body: HTML stripped,
     lowercased, digits masked, whitespace collapsed.

  Of each duplicate group, the copy from the highest-priority subset is kept, with
  `hard_ham` first so the smallest and hardest class is never reduced by accident. A group
  whose copies disagree on ham/spam is dropped entirely. Messages with no text at all are
  dropped too.
- **Split.** 80/20 train/test, stratified by `easy_ham` / `hard_ham` / `spam`, with a
  fixed seed (`42`). The test IDs are stored with a SHA-256 hash, and
  `load_split("test")` refuses to load them if the hash no longer matches.

### Outputs

| File                             | Contents |
|----------------------------------|----------|
| `data/processed/emails.jsonl.gz` | One JSON record per kept email: ID, subset, label, subject, body, selected headers, parsing issues |
| `data/processed/manifest.json`   | Archive checksums, parsing statistics, every dropped message and the reason, split counts, train/test IDs |

All dataset figures (message counts, duplicates removed, split sizes) are in
`manifest.json` and are not repeated here, so they cannot go out of date.

## Using the data in code

```python
from spam_svm.data_loader import load_split, text_for_mode

train = load_split("train")
test = load_split("test")

X_train = [text_for_mode(r) for r in train]   # subject + body
y_train = [r.label for r in train]            # 0 = ham, 1 = spam
```

`text_for_mode` supports two input modes:

- `body_subject_only` (default): subject and body only.
- `with_selected_headers`: also adds `From`, `Reply-To` and `Content-Type`, for an ablation
  study.

Routing headers and SpamAssassin's own `X-Spam-*` headers are never stored, so the model
cannot learn from labels that a spam filter has already added.

## Configuration

All settings are in [configs/config.yaml](configs/config.yaml): paths (relative to the
project root), the random seed, the archive list, the deduplication priority and the split
settings. The code finds the project root from its own location, so the project still works
if the folder is moved.

## Project layout

```
configs/config.yaml       All settings
src/spam_svm/
  config.py               Loads the config, resolves paths
  download_data.py        Step 1: download, verify, extract
  data_loader.py          Step 2: parse, dedup, split; load_split() for later stages
  preprocessing.py        HTML-to-text and dedup hashing
data/raw/                 Downloaded archives and extracted emails (not committed)
data/processed/           emails.jsonl.gz + manifest.json (not committed)
models/                   Trained models (not committed)
reports/                  Metrics and figures
notebooks/                Exploration notebooks
tests/                    pytest suite
```

## Data licence and use

The SpamAssassin corpus has no formal licence. Its
[readme](https://spamassassin.apache.org/old/publiccorpus/readme.html) offers it as a
service to spam-filter developers, says copyright in the messages stays with the original
senders, and says the messages must not be sent into a live email system. For that reason,
raw and processed emails are kept out of version control and used only locally for research.

The project code is licensed under the MIT licence, as declared in `pyproject.toml`.
