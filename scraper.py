"""
scraper.py  –  Scrape r/wallstreetbets and score with VADER
"""

import os
import logging
from datetime import datetime, timedelta
import pandas as pd
import praw
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer as SIA
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

load_dotenv("secrets.env")
nltk.download("vader_lexicon", quiet=True)

reddit = praw.Reddit(
    client_id     = os.getenv("REDDIT_CLIENT_ID"),
    client_secret = os.getenv("REDDIT_CLIENT_SECRET"),
    user_agent    = os.getenv("REDDIT_USER_AGENT", "wsb-sentiment 1.0"),
)

sia = SIA()

DD_MIN_SCORE = 50
OUT_CSV      = "headlines_scored.csv"


def vader_to_label(compound: float) -> str:
    if compound >=  0.05: return "Bullish"
    if compound <= -0.05: return "Bearish"
    return "Neutral"


def scrape(lookback_hours: int = 15, fetch_limit: int = 500) -> pd.DataFrame:
    cutoff = (datetime.utcnow() - timedelta(hours=lookback_hours)).timestamp()
    rows = []

    log.info(f"Fetching up to {fetch_limit} posts from r/wallstreetbets ...")
    for submission in reddit.subreddit("wallstreetbets").new(limit=fetch_limit):
        if submission.created_utc >= cutoff:
            rows.append({
                "id"          : submission.id,
                "Title"       : submission.title,
                "Author"      : str(submission.author) if submission.author else None,
                "Score"       : submission.score,
                "Upvote_Ratio": submission.upvote_ratio,
                "Num_Comments": submission.num_comments,
                "URL"         : submission.url,
                "Permalink"   : f"https://reddit.com{submission.permalink}",
                "Flair"       : submission.link_flair_text,
                "Created_UTC" : datetime.utcfromtimestamp(submission.created_utc).isoformat(),
            })

    df = pd.DataFrame(rows).drop_duplicates(subset=["id"]) if rows else pd.DataFrame()
    log.info(f"Collected {len(df)} posts")
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    vader_scores = df["Title"].astype(str).apply(sia.polarity_scores).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), vader_scores], axis=1)
    df["vader_pred"] = df["compound"].apply(vader_to_label)

    df["finbert_pred"]       = df["vader_pred"]
    df["finbert_confidence"] = 1.0

    for _, row in df.iterrows():
        if row["Flair"] == "DD" and row["Score"] >= DD_MIN_SCORE:
            log.warning(f"High-score DD: {row['Title']}  {row['Permalink']}")

    return df


if __name__ == "__main__":
    df = scrape()
    df = score(df)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    log.info(f"Saved → {OUT_CSV}")