import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


@tool
def scrape_reviews(url: str) -> str:
    """
    Scrapes reviews from a URL using the RunPod remote browser.
    """

    RUNPOD_URL = "https://dv6ec0kmvukkkj-8000.proxy.runpod.net"

    try:
        resp = requests.post(RUNPOD_URL, json={"url": url}, timeout=30)
        resp.raise_for_status()
        reviews = resp.json()["reviews"]
        # Join reviews into one text block for the LLM to read
        return "\n---\n".join(reviews)
    except Exception as e:
        return f"Scraping failed: {e}"


@tool
def analyze_sentiment(text: str, aspects: str) -> str:
    """
    Calls local BERT model to get sentiment for given aspects
    ."""
    LOCAL_API_URL = "http://localhost:8000/metis"
    aspect_list = [a.strip() for a in aspects.split(",")]

    try:
        resp = requests.post(
            LOCAL_API_URL, json={"review": text, "aspects": aspect_list}, timeout=30
        )
        resp.raise_for_status()
        results = resp.json()["results"]

        # Format the output
        output = []
        for r in results:
            output.append(
                f"Aspect: {r['aspect']} | Sentiment: {r['sentiment']} | Confidence: {r['confidence']:.2f}"
            )
        return "\n".join(output)
    except Exception as e:
        return f"Analysis failed: {e}"


# AGENT SETUP

# Groq LLM for free and fast reasoning
api_key = os.environ["GROQ_API_KEY"]
print(os.getenv("GROQ_API_KEY"))

llm = ChatGroq(model="llama3-8b-8192", temperature=0)

# 2. Create the "Reasoning and Acting" ReAct agent for AI agent framwork
tools = [scrape_reviews, analyze_sentiment]
agent_executor = create_react_agent(llm, tools)


# --- EXECUTION ---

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
