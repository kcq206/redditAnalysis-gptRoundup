"""
server.py  –  Tiny Flask backend that:
  1. Runs the scraper on a schedule
  2. Serves the CSV data as JSON for the dashboard
  3. Proxies OpenAI roundup requests

Run with:  python server.py
Dashboard: http://localhost:5000
"""

import threading
import time
import logging
import os

import pandas as pd
from flask import Flask, jsonify, send_from_directory, request
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv("secrets.env")
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── import your existing pipeline ────────────────────────────────────────────
from scraper import scrape, score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__, static_folder=".")
CORS(app)

REFRESH_MINUTES = 15
CSV_PATH        = "headlines_scored.csv"
_lock           = threading.Lock()


# ── background scraper thread ─────────────────────────────────────────────────
def run_pipeline():
    while True:
        try:
            log.info("Running scraper pipeline...")
            df = scrape()
            df = score(df)
            with _lock:
                df.to_csv(CSV_PATH, index=False, encoding="utf-8")
            log.info(f"Pipeline complete — {len(df)} posts saved.")
        except Exception as e:
            log.error(f"Pipeline error: {e}")
        time.sleep(REFRESH_MINUTES * 60)


# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "wsb_dashboard.html")


@app.route("/api/data")
def api_data():
    with _lock:
        if not os.path.exists(CSV_PATH):
            return jsonify({"error": "No data yet, scraper still running..."}), 202
        df = pd.read_csv(CSV_PATH)

    df = df.where(pd.notnull(df), None)
    return jsonify({
        "rows":         df.to_dict(orient="records"),
        "last_updated": os.path.getmtime(CSV_PATH),
        "count":        len(df),
    })


@app.route("/api/roundup", methods=["POST"])
def api_roundup():
    """Generate a GPT-4o-mini roundup from the positive headlines sent by the dashboard."""
    data = request.get_json()
    headlines = data.get("headlines", [])

    if not headlines:
        return jsonify({"roundup": "No positive headlines to summarise."})

    headlines_text = "\n".join([
        f"- {h['title']} (Score: {h['score']}) — {h['url']}"
        for h in headlines
    ])

    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=600,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional financial market analyst writing a concise daily digest. "
                        "Summarise the key themes and notable posts from the provided r/WallStreetBets headlines. "
                        "Be factual, clear, and direct. Include the link for each post you mention. "
                        "Do not provide follow-up questions or options."
                    )
                },
                {
                    "role": "user",
                    "content": f"Create a brief daily digest from these positive sentiment WSB headlines:\n\n{headlines_text}"
                }
            ],
        )
        roundup = response.choices[0].message.content
        log.info("GPT roundup generated successfully.")
        return jsonify({"roundup": roundup})

    except Exception as e:
        log.error(f"OpenAI error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    t = threading.Thread(target=run_pipeline, daemon=True)
    t.start()
    return jsonify({"status": "refresh started"})


if __name__ == "__main__":
    t = threading.Thread(target=run_pipeline, daemon=True)
    t.start()
    log.info("Dashboard → http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)