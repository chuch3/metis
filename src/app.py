import os

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from scraper import scrape_reviews

load_dotenv()

API_URL = "http://localhost:8000/metis"


def create_aspect_plot(results):
    if not results:
        return None

    df = pd.DataFrame(results)
    df["sentiment"] = df["sentiment"].str.capitalize()
    df = df.sort_values(by="confidence", ascending=False)

    color_map = {"Positive": "#4caf50", "Negative": "#f44336", "Neutral": "#9e9e9e"}
    palette = [color_map.get(s, "#2196f3") for s in df["sentiment"]]

    fig, ax = plt.subplots(figsize=(7, len(df) * 0.7 + 1.5), dpi=300)

    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    sns.barplot(
        data=df,
        x="confidence",
        y="aspect",
        palette=palette,
        hue="aspect",
        legend=False,
        ax=ax,
        height=0.6,
    )

    for i, (conf, sentiment) in enumerate(zip(df["confidence"], df["sentiment"])):
        ax.text(
            conf + 0.02,
            i,
            f"{conf:.0%}",
            va="center",
            fontweight="bold",
            fontsize=12,
            color="white",
        )
        ax.text(
            0.01,
            i,
            f" {sentiment}",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_xlim(0, 1.15)
    ax.set_xlabel("")
    ax.set_ylabel("")

    sns.despine(left=True, bottom=True)

    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelsize=13, colors="white")

    plt.subplots_adjust(bottom=0.2)
    return fig


def call_service(review: str, aspects_text: str):
    if not review.strip():
        return None, [], "Please paste a text-review."

    aspects = [a.strip() for a in aspects_text.split(",") if a.strip()] or None

    try:
        resp = requests.post(
            API_URL, json={"review": review, "aspects": aspects}, timeout=30
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return None, [], f"Service error: {e}"

    data = resp.json()
    rows = [
        [r["aspect"], r["sentiment"], f"{r['confidence']:.2f}"] for r in data["results"]
    ]

    fig = create_aspect_plot(data["results"])

    note = f"Auto-suggested aspects: {', '.join(data['suggestions']) or 'none'}"
    return fig, rows, note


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


api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, api_key=api_key)
tools = [scrape_url, analyze_sentiment]
agent_executor = create_react_agent(llm, tools)


def run_agent(prompt: str):
    if not prompt.strip():
        return "Please enter a prompt."

    final_output = ""

    for event in agent_executor.stream({"messages": [("user", prompt)]}):
        for key, value in event.items():
            if "messages" in value:
                for msg in value["messages"]:
                    if msg.type == "ai" and msg.content:
                        final_output = msg.content

    return final_output


with gr.Blocks(
    theme=gr.Theme.from_hub("argilla/argilla-theme"),
    title="Metis / ABSA Reviewer Engine",
) as demo:
    gr.Markdown("# ***Metis*** 🗿\n ### Aspect-Based Sentiment Analysis\n")

    with gr.Tabs():
        with gr.TabItem("Direct Inference"):
            with gr.Row():
                with gr.Column(scale=1, min_width=400):
                    review_box = gr.Textbox(
                        label="Review",
                        lines=6,
                        placeholder="The battery is great but the screen is dim.",
                    )
                    aspects_box = gr.Textbox(
                        label="Aspects (optional)",
                        placeholder="battery, screen, price",
                    )
                    analyze_btn = gr.Button("Analyze", variant="primary")

                with gr.Column(scale=1, min_width=400):
                    sentiment_chart = gr.Plot(label="Per-Aspect Confidence")
                    table = gr.Dataframe(
                        headers=["Aspect", "Sentiment", "Confidence"],
                        label="Per-Aspect Results",
                        wrap=True,
                    )
                    status = gr.Textbox(label="Status", interactive=False)
                    gr.Examples(
                        examples=[
                            [
                                "Amazing food, but the service was rude.",
                                "food, service",
                            ],
                        ],
                        inputs=[review_box, aspects_box],
                    )

            analyze_btn.click(
                fn=call_service,
                inputs=[review_box, aspects_box],
                outputs=[sentiment_chart, table, status],
            )

        with gr.TabItem("Agent Mode"):
            with gr.Row():
                with gr.Column(scale=1, min_width=400):
                    agent_prompt_box = gr.Textbox(
                        label="Agent Prompt",
                        lines=8,
                        placeholder="Scrape the reviews from this URL: ... Then analyze the sentiment for the aspects 'App' and 'templates'. Give me the final summary.",
                    )
                    agent_run_btn = gr.Button("Run Agent", variant="primary")

                    sample_url = "https://themes.shopify.com/themes/pebble/presets/bunie/reviews?surface_detail=themes-grid-first-row&surface_inter_position=1&surface_intra_position=3&surface_type=home"
                    sample_prompt = (
                        f"Scrape the reviews from this URL: {sample_url}. "
                        "Then analyze the sentiment for the aspects 'App' and 'templates'. "
                        "Give me the final summary."
                    )

                    gr.Examples(
                        examples=[[sample_prompt]],
                        inputs=[agent_prompt_box],
                    )

                with gr.Column(scale=1, min_width=400):
                    agent_output = gr.Markdown(label="Agent Summary")

            agent_run_btn.click(
                fn=run_agent,
                inputs=[agent_prompt_box],
                outputs=[agent_output],
            )


demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
)
