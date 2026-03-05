# WSB Sentiment Intelligence

A real-time NLP pipeline that scrapes r/WallStreetBets, scores post sentiment using VADER, and delivers a live analyst digest powered by GPT-4o-mini.

<img width="1906" height="891" alt="image" src="https://github.com/user-attachments/assets/89273295-0114-4bda-b2f8-841aa9c28acc" />

## Overview

This project monitors retail investor sentiment on r/WallStreetBets in near real-time. Every 15 minutes it scrapes the newest posts, scores each title using VADER sentiment analysis, flags high-signal DD (Due Diligence) posts, and generates a concise market digest via GPT-4o-mini. Results are served through a Flask API and rendered in a live dashboard.

The motivation was to explore whether crowd sentiment on a high-activity financial forum could be captured, quantified, and presented in a format useful for understanding short-term retail market mood.

---

## Features

- **Live Reddit scraping** via PRAW — fetches up to 500 posts from the last 15 hours on a configurable schedule
- **VADER sentiment scoring** — each post title is scored and classified as Bullish, Bearish, or Neutral using compound score thresholds
- **DD alert detection** — automatically flags Due Diligence posts above a score threshold as high-signal events
- **GPT-4o-mini digest** — positive headlines are sent to OpenAI and returned as a structured analyst summary
- **Flask REST API** — `/api/data` serves scored posts as JSON; `/api/roundup` proxies the OpenAI call server-side so no keys are exposed to the browser
- **Live dashboard** — HTML/CSS/JS frontend with KPI strip, sentiment gauge, hourly distribution chart, post feed, and auto-refreshing digest panel

---

**Data flow:**
1. `scraper.py` pulls posts from Reddit → scores with VADER → saves to `headlines_scored.csv`
2. `server.py` reads the CSV and serves it as JSON on `/api/data`
3. The dashboard fetches `/api/data` every 15 minutes and renders all panels
4. On load, positive posts are sent to `/api/roundup`, which calls GPT-4o-mini and returns a digest

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data collection | PRAW (Reddit API wrapper) |
| Sentiment analysis | NLTK VADER |
| LLM integration | OpenAI GPT-4o-mini |
| Backend / API | Flask, Flask-CORS |
| Frontend | Vanilla HTML/CSS/JS, Chart.js |
| Testing | pytest |
| Config | python-dotenv |

---

## Getting Started

### Configuration

Create a `secrets.env` file in the project root:

```env
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=wsb-sentiment 1.0
OPENAI_API_KEY=your_openai_key
```

### Run

```bash
python server.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser. The scraper runs immediately on startup and refreshes every 15 minutes.


## Project Structure

```
wsb-sentiment/
├── server.py            # Flask API + background scraper scheduler
├── scraper.py           # Reddit scraping + VADER scoring pipeline
├── dashboard.html       # Live frontend dashboard
├── tests.py             # pytest unit tests
├── secrets.env          # API keys (not committed)
└── .gitignore
```

---
