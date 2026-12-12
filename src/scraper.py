import requests
from bs4 import BeautifulSoup


def scrape_reviews(url: str) -> str:
    """
    Scrapes review text from a page on simple HTML
    """

    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        # Extract text from paragraphs or review divs
        reviews = [p.get_text(strip=True) for p in soup.find_all("p")]

        # Filter out short junk text
        clean_reviews = [r for r in reviews if len(r) > 20]

        if not clean_reviews:
            return "Could not find any reviews on this page."

        return "\n---\n".join(clean_reviews[:20])  # Return top 20
    except Exception as e:
        return f"Scraping failed: {e}"
