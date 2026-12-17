"""Phase C: split-safe exploratory analysis of the TRAINING split only (n = 4,552).

Reads `load_split("train")` and the raw files of training emails (for MIME structure).
It never opens a test email. Writes `reports/metrics.json["eda_train"]` and the
`reports/figures/eda_*.png` figures. Text shown anywhere is aggregated tokens, never
message excerpts.

Usage:  python -m spam_svm.eda
"""

from __future__ import annotations

from collections import Counter
from email import policy
from email.parser import BytesParser
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from spam_svm import plots
from spam_svm.audit import redact, token_category
from spam_svm.config import load_config, path
from spam_svm.data_loader import load_split, raw_path
from spam_svm.features import TextCleaner, records_to_frame
from spam_svm.preprocessing import PLACEHOLDERS
from spam_svm.results import update_metrics

STOP = frozenset(ENGLISH_STOP_WORDS)


def _dist(values) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    q1, med, q3, p95, p99 = np.percentile(v, [25, 50, 75, 95, 99])
    return {"n": int(len(v)), "median": float(med), "q1": float(q1), "q3": float(q3),
            "iqr": float(q3 - q1), "p95": float(p95), "p99": float(p99), "max": float(v.max()),
            "mean": float(v.mean())}


def _mime_shape(record_id: str) -> tuple[bool, bool]:
    """(has a non-empty text/plain part, has a text/html part) from the raw training message."""
    msg = BytesParser(policy=policy.default).parsebytes(raw_path(record_id).read_bytes())
    has_plain = has_html = False
    for part in msg.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        ct = part.get_content_type()
        if ct == "text/html":
            has_html = True
        elif ct == "text/plain":
            try:
                has_plain = has_plain or bool(part.get_content().strip())
            except Exception:
                payload = part.get_payload(decode=True) or b""
                has_plain = has_plain or bool(payload.strip())
    return has_plain, has_html


def _doc_freq(token_lists, ngram: int, keep) -> Counter:
    df: Counter = Counter()
    for toks in token_lists:
        grams = set()
        for i in range(len(toks) - ngram + 1):
            g = tuple(toks[i:i + ngram])
            if keep(g):
                grams.add(" ".join(g))
        df.update(grams)
    return df


def _keep_gram(g: tuple[str, ...]) -> bool:
    return all(t not in STOP and t not in PLACEHOLDERS and len(t) > 1 or t in ("$", "!") for t in g) \
        and not all(t in ("$", "!") for t in g)


def run() -> dict[str, Any]:
    cfg = load_config()
    ecfg = cfg["eda"]
    train = load_split("train")                          # TRAINING SPLIT ONLY
    X = records_to_frame(train)
    clean = TextCleaner().fit_transform(X)               # default cleaning: placeholders on
    tokens = [t.split(" ") if t else [] for t in clean["text_words"]]
    src = np.array([r.source3 for r in train])
    classes = list(plots.CLASS_ORDER)

    shapes = [_mime_shape(r.id) for r in train]
    html_only = np.array([h and not p for p, h in shapes])
    has_html_part = np.array([h for _, h in shapes])

    raw_bytes = np.array([r.raw_bytes for r in train])
    visible_chars = np.array([len(r.subject) + len(r.body) for r in train])
    clean_chars = np.array([len(t) for t in clean["text_chars"]])
    n_tokens = np.array([len(t) for t in tokens])
    empty_body = np.array([not r.body.strip() for r in train])
    short = n_tokens < ecfg["short_message_tokens"]

    def by_class(arr):
        return {"all": _dist(arr), **{c: _dist(arr[src == c]) for c in classes}}

    lengths = {"raw_message_bytes": by_class(raw_bytes), "visible_text_chars": by_class(visible_chars),
               "cleaned_text_chars": by_class(clean_chars), "cleaned_tokens": by_class(n_tokens)}

    # Vocabulary and Zipf curves
    vocab: dict[str, Any] = {}
    zipf_curves: dict[str, np.ndarray] = {}
    lo, hi = ecfg["zipf_fit_ranks"]
    for name, mask in [("all", np.ones(len(src), bool))] + [(c, src == c) for c in classes]:
        tf = Counter(t for toks, m in zip(tokens, mask) if m for t in toks)
        df = Counter(t for toks, m in zip(tokens, mask) if m for t in set(toks))
        freqs = np.array(sorted(tf.values(), reverse=True), dtype=float)
        ranks = np.arange(1, len(freqs) + 1)
        sel = (ranks >= lo) & (ranks <= min(hi, len(freqs)))
        slope = float(np.polyfit(np.log10(ranks[sel]), np.log10(freqs[sel]), 1)[0])
        zipf_curves[name] = freqs
        vocab[name] = {"n_docs": int(mask.sum()), "tokens": int(freqs.sum()), "types": int(len(freqs)),
                       "types_df_ge_2": int(sum(1 for v in df.values() if v >= 2)),
                       "hapax_types": int(sum(1 for v in tf.values() if v == 1)),
                       "hapax_share_of_types": float(sum(1 for v in tf.values() if v == 1) / len(freqs)),
                       "zipf_slope_log10": slope, "zipf_fit_ranks": [lo, min(hi, len(freqs))]}

    # Placeholder, HTML and short-message rates
    def rate(mask_all):
        return {c: float(np.mean(mask_all[src == c])) for c in classes} | {"all": float(np.mean(mask_all))}

    has_ph = {ph: np.array([ph in set(toks) for toks in tokens]) for ph in PLACEHOLDERS}
    per100 = {ph: np.array([toks.count(ph) / max(len(toks), 1) * 100 for toks in tokens]) for ph in PLACEHOLDERS}
    properties = {
        "has_url": rate(has_ph["<URL>"]), "has_email_address": rate(has_ph["<EMAIL>"]),
        "has_number": rate(has_ph["<NUM>"]), "has_html_part": rate(has_html_part),
        "html_only": rate(html_only), "empty_body": rate(empty_body), "short_message": rate(short),
    }
    placeholder_per_100_tokens = {ph: {c: float(np.mean(per100[ph][src == c])) for c in classes}
                                  for ph in PLACEHOLDERS}
    counts_ = {"empty_body": {c: int(np.sum(empty_body[src == c])) for c in classes},
               "short_message": {c: int(np.sum(short[src == c])) for c in classes},
               "html_only": {c: int(np.sum(html_only[src == c])) for c in classes}}

    # Top-k unigrams / bigrams by document frequency (share of the class's documents)
    top: dict[str, Any] = {"unigrams": {}, "bigrams": {}}
    k = ecfg["top_k"]
    for c in classes:
        docs = [t for t, s in zip(tokens, src) if s == c]
        for n, key in ((1, "unigrams"), (2, "bigrams")):
            df = _doc_freq(docs, n, _keep_gram)
            rows = []
            for g, cnt in sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:k]:  # deterministic ties
                shown, masked = redact(g)
                rows.append({"ngram": shown, "doc_share": cnt / len(docs), "redacted": masked,
                             "artifact": next((token_category(t) for t in g.split(" ") if token_category(t)), None)})
            top[key][c] = rows

    eda = {
        "scope": "training split only (load_split('train')); the test split is never read here",
        "n_train": len(train),
        "class_counts": {c: int(np.sum(src == c)) for c in classes},
        "binary_counts": {"ham": int(np.sum(src != "spam")), "spam": int(np.sum(src == "spam"))},
        "cleaning": "TextCleaner defaults: residual-HTML strip, lowercase, <URL>/<EMAIL>/<NUM> placeholders, "
                    "no stop-word removal, no stemming",
        "lengths": lengths, "vocabulary": vocab, "properties_share": properties,
        "property_counts": counts_, "placeholders_per_100_tokens": placeholder_per_100_tokens,
        "top_ngrams_by_doc_share": top,
        "top_ngram_rules": "stop words (scikit-learn English list), placeholders and 1-char tokens excluded; "
                           "'artifact' = category from config artifact_lexicon, else null; tokens the training "
                           "text uses >= 90% as capitalised proper nouns are shown as [name] (PII redaction; "
                           "rank unchanged)",
    }
    update_metrics("eda_train", eda)
    figures = _figures(eda, zipf_curves, {"raw": visible_chars, "clean": n_tokens}, src)
    print(f"EDA on {len(train)} training emails; figures: {[f.name for f in figures]}")
    return eda


# ----------------------------------------------------------------------------- figures

def _figures(eda, zipf_curves, lens, src):
    import matplotlib.pyplot as plt
    plots.setup()
    fig_dir = path("figures_dir")
    out = []
    classes = list(plots.CLASS_ORDER)
    n = eda["class_counts"]
    label = {c: f"{c}\n(n={n[c]:,})" for c in classes}

    # 1. class balance
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    bars = ax.barh([label[c] for c in classes][::-1], [n[c] for c in classes][::-1],
                   color=[plots.CLASS_COLOR[c] for c in classes][::-1], height=0.55)
    plots.bar_end_labels(ax, bars, "{:,.0f}")
    ax.set_xlabel("Training emails")
    ax.set_title(f"Training split class balance (n={eda['n_train']:,}; spam share "
                 f"{eda['binary_counts']['spam'] / eda['n_train']:.1%})", loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(n.values()) * 1.15)
    out.append(plots.save(fig, fig_dir / "eda_class_balance.png"))

    # 2. length distributions (raw visible chars vs cleaned tokens)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    for ax, key, title, xl in ((axes[0], "raw", "Visible text (subject + body)", "Characters (log scale)"),
                               (axes[1], "clean", "After cleaning", "Tokens (log scale)")):
        data = [np.maximum(lens[key][src == c], 1) for c in classes]
        bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False,
                        whis=(5, 95), medianprops={"color": plots.INK, "linewidth": 1.2})
        for patch, c in zip(bp["boxes"], classes):
            patch.set_facecolor(plots.CLASS_COLOR[c])
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(plots.AXIS)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(1, len(classes) + 1), [label[c] for c in classes])
    fig.text(0.01, -0.04, "Boxes: interquartile range and median; whiskers: 5th-95th percentile.",
             fontsize=7.5, color=plots.INK2)
    fig.tight_layout()
    out.append(plots.save(fig, fig_dir / "eda_length_distributions.png"))

    # 3. Zipf rank-frequency
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for c in classes:
        f = zipf_curves[c]
        r = np.arange(1, len(f) + 1)
        v = eda["vocabulary"][c]
        ax.loglog(r, f, color=plots.CLASS_COLOR[c], linewidth=2,
                  label=f"{c} (n={n[c]:,}; {v['types']:,} types; slope {v['zipf_slope_log10']:.2f})")
    ax.set_xlabel("Token rank (log scale)")
    ax.set_ylabel("Token frequency (log scale)")
    ax.set_title("Rank-frequency (Zipf) curves, training split", loc="left")
    ax.legend(loc="lower left")
    out.append(plots.save(fig, fig_dir / "eda_zipf.png"))

    # 4. text properties (share of documents)
    props = [("has_url", "Contains a URL"), ("has_email_address", "Contains an e-mail address"),
             ("has_number", "Contains a number"), ("has_html_part", "Has an HTML part"),
             ("html_only", "HTML only (no plain text)"), ("short_message", "Short (< 20 tokens)"),
             ("empty_body", "Empty body (subject only)")]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    h = 0.26
    y = np.arange(len(props))[::-1]
    for i, c in enumerate(classes):
        vals = [eda["properties_share"][p][c] * 100 for p, _ in props]
        bars = ax.barh(y + (1 - i) * h, vals, height=h - 0.03, color=plots.CLASS_COLOR[c],
                       label=f"{c} (n={n[c]:,})")
        plots.bar_end_labels(ax, bars, "{:.1f}%", fontsize=6.5)
    ax.set_yticks(y, [p[1] for p in props])
    ax.set_xlabel("Share of training emails in the class (%)")
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    ax.set_title("Message properties by class, training split", loc="left")
    ax.legend(loc="lower right")
    out.append(plots.save(fig, fig_dir / "eda_text_properties.png"))

    # 5-6. top unigrams / bigrams per class
    for key, fname, title in (("unigrams", "eda_top_unigrams.png", "Top 25 unigrams"),
                              ("bigrams", "eda_top_bigrams.png", "Top 25 bigrams")):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.2))
        xmax = max(r["doc_share"] for c in classes for r in eda["top_ngrams_by_doc_share"][key][c]) * 100
        xmax = min(100, 10 * np.ceil(xmax * 1.08 / 10))          # one shared, data-sized axis
        for ax, c in zip(axes, classes):
            rows = eda["top_ngrams_by_doc_share"][key][c][::-1]
            names = [r["ngram"] + ("  †" if r["artifact"] else "") for r in rows]
            vals = [r["doc_share"] * 100 for r in rows]
            ax.barh(range(len(rows)), vals, color=plots.CLASS_COLOR[c], height=0.7)
            ax.set_yticks(range(len(rows)), names, fontsize=7)
            ax.set_xlabel("% of class documents containing it")
            ax.set_title(f"{c} (n={n[c]:,})", loc="left")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, xmax)
        fig.suptitle(f"{title} by document share, training split", x=0.01, ha="left",
                     fontsize=10, fontweight="semibold")
        fig.text(0.01, -0.035, "† = corpus-provenance token (mailing-list name, list footer, MIME/HTML residue, "
                 "mail client, URL piece or reply marker; config artifact_lexicon). Stop words and placeholders\n"
                 "excluded. [name] = token used almost only as a capitalised proper noun in the training text, "
                 "masked to keep personal names out of the report.", fontsize=7.5, color=plots.INK2)
        fig.tight_layout()
        out.append(plots.save(fig, fig_dir / fname))
    return out


def main() -> None:
    run()


if __name__ == "__main__":
    main()
