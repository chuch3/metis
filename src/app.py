import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns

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


with gr.Blocks(
    theme=gr.Theme.from_hub("argilla/argilla-theme"),
    title="Metis / ABSA Reviewer Engine",
) as demo:
    gr.Markdown("# ***Metis*** 🗿\n ### Aspect-Based Sentiment Analysis\n")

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
                    ["Amazing food, but the service was rude.", "food, service"],
                ],
                inputs=[review_box, aspects_box],
            )

    analyze_btn.click(
        fn=call_service,
        inputs=[review_box, aspects_box],
        outputs=[sentiment_chart, table, status],
    )


demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
)
