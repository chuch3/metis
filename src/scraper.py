import uvicorn
from fastapi import FastAPI, HTTPException
from playwright.sync_api import sync_playwright
from pydantic import BaseModel

app = FastAPI()


class ScrapeRequest(BaseModel):
    url: str


@app.post("/scrape")
def scrape_page(req: ScrapeRequest):
    try:
        with sync_playwright() as p:
            # --disable-dev-shm-usage is needed for Docker/RunPod
            browser = p.chromium.launch(
                args=["--disable-dev-shm-usage", "--no-sandbox"]
            )
            page = browser.new_page()
            page.goto(req.url, timeout=15000)

            # Extract text from paragraphs
            page.wait_for_timeout(2000)  # Wait for JS to load
            reviews = page.locator("p").all_inner_texts()

            browser.close()

            # Clean up
            clean_reviews = [r.strip() for r in reviews if len(r.strip()) > 20]
            return {"reviews": clean_reviews[:20]}  # Return top 20

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
