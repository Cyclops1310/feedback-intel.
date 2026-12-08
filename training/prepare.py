"""Download, clean, label-map, dedupe and split the training data.

Writes data/processed/{train,val,test}.parquet with columns:
  text, source, topics (multi-hot), has_topic, sentiment (-1 if absent), has_sentiment
"""
import argparse
import json
import re
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from training.common import PROCESSED, SEED, SENTIMENT, load_label_map


def hf_parquet(dataset: str, split: str = "train") -> pd.DataFrame:
    # Use the Hub's auto-converted parquet directly: no `datasets` cache needed.
    api = f"https://huggingface.co/api/datasets/{dataset}/parquet/default/{split}"
    urls = json.load(urllib.request.urlopen(api))
    return pd.concat([pd.read_parquet(u) for u in urls], ignore_index=True)


def clean(text: str) -> str:
    text = (text or "").replace("\\n", "\n").replace("�", "'")
    return re.sub(r"\s+", " ", text).strip()


def multi_hot(labels: set[str], topics: list[str]) -> list[int]:
    return [int(t in labels) for t in topics]


def load_bitext(cfg: dict, topics: list[str]) -> pd.DataFrame:
    df = hf_parquet(cfg["dataset"])
    df = df[df["intent"].isin(cfg["intents"])]
    return pd.DataFrame({
        "text": df["instruction"].map(clean),
        "source": "bitext",
        "labels": df["intent"].map(lambda i: set(cfg["intents"][i])),
    })


def load_tickets(cfg: dict, topics: list[str]) -> pd.DataFrame:
    df = hf_parquet(cfg["dataset"])
    df = df[df["language"] == "en"]
    tag_cols = [c for c in df.columns if c.startswith("tag_")]

    def labels(row) -> set[str]:
        out: set[str] = set()
        for c in tag_cols:
            out.update(cfg["tags"].get(row[c], []))
        out.update(cfg["queues"].get(row["queue"], []))
        return out

    out = pd.DataFrame({
        "text": (df["subject"].fillna("") + ". " + df["body"].fillna("")).map(clean),
        "source": "tickets",
        "labels": df.apply(labels, axis=1),
    })
    if cfg.get("drop_unmapped"):
        out = out[out["labels"].map(len) > 0]
    return out


def load_reviews(cfg: dict, per_star: int) -> pd.DataFrame:
    df = hf_parquet(cfg["dataset"])
    df = df.groupby("label", group_keys=False).sample(n=per_star, random_state=SEED)
    stars_to_label = {int(k): v for k, v in cfg["stars_to_label"].items()}
    return pd.DataFrame({
        "text": df["text"].map(clean),
        "source": "reviews",
        "sentiment": df["label"].map(lambda l: SENTIMENT.index(stars_to_label[l + 1])),
    })


def split3(df: pd.DataFrame, strat: pd.Series) -> dict[str, pd.DataFrame]:
    # Rare strata can't be stratified; fold them into the most common stratum.
    counts = strat.value_counts()
    strat = strat.where(strat.map(counts) >= 10, counts.index[0])
    train, rest = train_test_split(df, test_size=0.2, stratify=strat, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=strat.loc[rest.index], random_state=SEED)
    return {"train": train, "val": val, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews-per-star", type=int, default=8000)
    ap.add_argument("--max-tickets", type=int, default=12000)
    args = ap.parse_args()

    lm = load_label_map()
    topics = lm["topics"]

    topic_df = pd.concat([
        load_bitext(lm["sources"]["bitext"], topics),
        load_tickets(lm["sources"]["tickets"], topics).sample(frac=1, random_state=SEED).head(args.max_tickets),
    ], ignore_index=True)
    reviews = load_reviews(lm["sentiment"], args.reviews_per_star)

    # Dedupe on normalised text, across all sources, before splitting (prevents leakage).
    for d in (topic_df, reviews):
        d["key"] = d["text"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
    before = len(topic_df) + len(reviews)
    topic_df = topic_df[topic_df["text"].str.len() > 0].drop_duplicates("key")
    reviews = reviews[reviews["text"].str.len() > 0].drop_duplicates("key")
    reviews = reviews[~reviews["key"].isin(topic_df["key"])]
    print(f"dedup: {before} -> {len(topic_df) + len(reviews)} rows")

    topic_df["topics"] = topic_df["labels"].map(lambda s: multi_hot(s, topics))
    topic_df["has_topic"] = 1
    topic_df["sentiment"] = -1
    topic_df["has_sentiment"] = 0
    reviews["topics"] = [[0] * len(topics)] * len(reviews)
    reviews["has_topic"] = 0
    reviews["has_sentiment"] = 1

    first_topic = topic_df["labels"].map(lambda s: sorted(s)[0] if s else "none")
    t_splits = split3(topic_df, topic_df["source"] + "|" + first_topic)
    s_splits = split3(reviews, reviews["sentiment"].astype(str))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    cols = ["text", "source", "topics", "has_topic", "sentiment", "has_sentiment"]
    summary = {}
    for split in ("train", "val", "test"):
        df = pd.concat([t_splits[split][cols], s_splits[split][cols]], ignore_index=True)
        df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
        df.to_parquet(PROCESSED / f"{split}.parquet", index=False)
        tm = pd.DataFrame(df.loc[df.has_topic == 1, "topics"].tolist(), columns=topics)
        summary[split] = {
            "rows": len(df),
            "by_source": df["source"].value_counts().to_dict(),
            "topic_positives": tm.sum().astype(int).to_dict(),
            "topic_none": int((tm.sum(axis=1) == 0).sum()),
            "sentiment": {SENTIMENT[k]: int(v) for k, v in df.loc[df.has_sentiment == 1, "sentiment"].value_counts().sort_index().items()},
        }
    (PROCESSED / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
