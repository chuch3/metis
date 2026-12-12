import os

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from scraper import scrape_reviews

load_dotenv()

"""
Single-shot Web Scraping Agent with Groq API as LLM reasoning core.

"""


@tool
def scrape_url(url: str) -> str:
    """Scrapes reviews from a product URL."""
    return scrape_reviews(url)


@tool
def analyze_sentiment(text: str, aspects: str) -> str:
    """Calls your local BERT model to get sentiment."""
    LOCAL_API_URL = "http://localhost:8000/metis"
    aspect_list = [a.strip() for a in aspects.split(",")]

    try:
        resp = requests.post(
            LOCAL_API_URL, json={"review": text, "aspects": aspect_list}, timeout=30
        )
        resp.raise_for_status()
        results = resp.json()["results"]

        output = []
        for r in results:
            output.append(
                f"Aspect: {r['aspect']} | Sentiment: {r['sentiment']} | Confidence: {r['confidence']:.2f}"
            )
        return "\n".join(output)
    except Exception as e:
        return f"Analysis failed: {e}"


# Setup the Agent
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, api_key=api_key)

tools = [scrape_url, analyze_sentiment]
agent_executor = create_react_agent(llm, tools)

if __name__ == "__main__":
    sample_url = "https://themes.shopify.com/themes/pebble/presets/bunie/reviews?surface_detail=themes-grid-first-row&surface_inter_position=1&surface_intra_position=3&surface_type=home"

    prompt = (
        f"Scrape the reviews from this URL: {sample_url}. "
        "Then analyze the sentiment for the aspects 'App' and 'templates'. "
        "Give me the final summary."
    )

    print("Agent thinking...")
    for event in agent_executor.stream({"messages": [("user", prompt)]}):
        for key, value in event.items():
            if "messages" in value:
                for msg in value["messages"]:
                    print(f"--- {key} ---")
                    print(msg.content)
