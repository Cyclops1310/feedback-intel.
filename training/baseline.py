"""TF-IDF + logistic regression baseline: the reference point for every metric."""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from training.common import REPORTS, load_split, topic_matrix, topics
from training.metrics import full_report, tune_thresholds


def main() -> None:
    names = topics()
    tr, va, te = (load_split(s) for s in ("train", "val", "test"))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
    vec.fit(tr["text"])

    def part(df, col):
        return df[df[col] == 1]

    t_tr, t_va, t_te = (part(d, "has_topic") for d in (tr, va, te))
    s_tr, s_te = part(tr, "has_sentiment"), part(te, "has_sentiment")

    topic_clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000), n_jobs=-1)
    topic_clf.fit(vec.transform(t_tr["text"]), topic_matrix(t_tr))
    # Same treatment as the transformer: thresholds tuned on val.
    thresholds = tune_thresholds(topic_clf.predict_proba(vec.transform(t_va["text"])), topic_matrix(t_va), names)

    sent_clf = LogisticRegression(C=2.0, max_iter=2000)
    sent_clf.fit(vec.transform(s_tr["text"]), s_tr["sentiment"].to_numpy())

    rep = full_report(
        topic_clf.predict_proba(vec.transform(t_te["text"])), topic_matrix(t_te), t_te["source"].tolist(),
        sent_clf.predict_proba(vec.transform(s_te["text"])), s_te["sentiment"].to_numpy(),
        names, thresholds,
    )
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics_baseline.json").write_text(json.dumps(rep, indent=2))
    print(f"baseline  topic macro-F1 {rep['topic']['macro_f1']:.4f}  micro-F1 {rep['topic']['micro_f1']:.4f}  "
          f"sentiment macro-F1 {rep['sentiment']['macro_f1']:.4f}")


if __name__ == "__main__":
    np.random.seed(0)
    main()
