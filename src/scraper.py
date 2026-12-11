# scraper.py
# Minimal review ingestion for the Metis ABSA demo.
# Two sources: (1) local sample file, (2) a simple HTML scraper for one site.
# Keep this file small — the project's value is in the ABSA model, not the scraper.

import json
import logging
from typing import List

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def load_sample_reviews(path: str) -> List[str]:
    """Load reviews from a local JSONL/text file. Always works, no network."""
    reviews = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Support both plain-text lines and JSONL with a "review" field
            try:
                rec = json.loads(line)
                reviews.append(rec.get("review", rec.get("text", "")))
            except json.JSONDecodeError:
                reviews.append(line)
    logger.info("Loaded %d sample reviews from %s", len(reviews), path)
    return [r for r in reviews if r]


def scrape_reviews(url: str, max_reviews: int = 20, timeout: int = 10) -> List[str]:
    """Fetch a page and extract review-like text blocks.

    This is a *generic* HTML scraper: it does not target a specific site's
    anti-bot defenses. It works on simple static pages (blogs, docs, test
    fixtures) and will fail on JS-heavy or bot-protected sites — by design.
    For a course demo, pair it with load_sample_reviews() as the fallback.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MetisCourseBot/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    # Heuristic: paragraphs and list items are the most common review containers.
    candidates = soup.find_all(
        ["p", "li", "div"], class_=lambda c: c and "review" in c.lower()
    )
    if not candidates:
        candidates = soup.find_all("p")

    reviews = []
    for node in candidates:
        text = node.get_text(separator=" ", strip=True)
        if len(text) >= 30:  # skip nav/footer noise
            reviews.append(text)
        if len(reviews) >= max_reviews:
            break

    logger.info("Scraped %d review-like blocks from %s", len(reviews), url)
    return reviews
