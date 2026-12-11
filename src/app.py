# Gradio UI connects to FastAPI service over HTTP, like an abstraction
# layer not to the ABSA BERT-SPC model.

import gradio as gr
import requests

API_URL = "http://localhost:8000/metis"


def call_service(review: str, aspects_text: str):
    if not review.strip():
        return [], "Please paste a text-review."
    aspects = [a.strip() for a in aspects_text.split(",") if a.strip()] or None
    try:
        resp = requests.post(
            API_URL, json={"review": review, "aspects": aspects}, timeout=30
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return [], f"Service error: {e}"

    data = resp.json()
    rows = [
        [r["aspect"], r["sentiment"], f"{r['confidence']:.2f}", r["source"]]
        for r in data["results"]
    ]
    note = f"Auto-suggested aspects: {', '.join(data['suggestions']) or 'none'}"
    return rows, note


with gr.Blocks(title="Metis / ABSA Reviewer Engine") as demo:
    gr.Markdown(
        "## Metis: Aspect-Based Sentiment Analysis\n"
        "Paste a review and receive aspects will be auto-suggested with"
        "confidence predictions."
    )
    with gr.Row():
        review_box = gr.Textbox(
            label="Review",
            lines=6,
            placeholder="The class is great but the electricity is dim. Maybe the schedule is also tight and annoying.",
        )
        aspects_box = gr.Textbox(
            label="Aspects",
            placeholder="class, electricity, schedule",
        )
    analyze_btn = gr.Button("Analyze", variant="primary")
    table = gr.Dataframe(
        headers=["Aspect", "Sentiment", "Confidence", "Source"],
        label="Per-Aspect Results",
    )
    status = gr.Textbox(label="Status", interactive=False)

    analyze_btn.click(
        fn=call_service, inputs=[review_box, aspects_box], outputs=[table, status]
    )

    gr.Examples(
        examples=[
            ["The battery is great but the screen is dim.", ""],
            ["Too expensive for what you get.", ""],
            ["Amazing food, but the service was rude.", "food, service"],
        ],
        inputs=[review_box, aspects_box],
    )

demo.launch()
