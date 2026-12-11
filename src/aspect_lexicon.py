# Aspect lexicon for auto-suggestion and fallback in Gradio UI.

ASPECT_LEXICON = {
    "battery": ["battery", "charge", "charging", "power", "runtime"],
    "screen": ["screen", "display", "resolution", "brightness"],
    "price": ["price", "cost", "expensive", "cheap", "value", "affordable"],
    "shipping": ["shipping", "delivery", "arrived", "package", "shipment"],
    "quality": ["quality", "build", "material", "durable", "flimsy", "sturdy"],
    "service": ["service", "support", "staff", "customer service", "help"],
    "food": ["food", "taste", "flavor", "dish", "meal", "pasta", "pizza"],
    "size": ["size", "fit", "large", "small", "compact"],
}

POSITIVE_WORDS = {
    "great",
    "good",
    "excellent",
    "amazing",
    "love",
    "perfect",
    "awesome",
    "best",
    "happy",
    "worth",
    "recommend",
}
NEGATIVE_WORDS = {
    "bad",
    "terrible",
    "awful",
    "hate",
    "worst",
    "poor",
    "broken",
    "disappointed",
    "waste",
    "rude",
    "slow",
}


def suggest_aspects(review: str, max_suggestions: int = 5) -> list[str]:
    """
    Return aspects when keywords appear in the review.
    """
    text = review.lower()
    hits = []
    for canonical, keywords in ASPECT_LEXICON.items():
        if any(kw in text for kw in keywords):
            hits.append(canonical)
        if len(hits) >= max_suggestions:
            break
    return hits


def rule_based_fallback(review: str, aspect: str) -> dict:
    """
    Rule-based keyword-count fallback used when model confidence is low.
    """
    text = review.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in text)
    neg = sum(1 for w in NEGATIVE_WORDS if w in text)
    if pos > neg:
        label, conf = "positive", 0.55
    elif neg > pos:
        label, conf = "negative", 0.55
    else:
        label, conf = "neutral", 0.5
    return {
        "aspect": aspect,
        "sentiment": label,
        "confidence": conf,
        "source": "rule_fallback",
    }
