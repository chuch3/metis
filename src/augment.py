import time

from deep_translator import GoogleTranslator


def back_translate(text, pivot="de"):
    try:
        # English -> German
        translated = GoogleTranslator(source="en", target=pivot).translate(text)
        time.sleep(0.5)  # avoid rate limits [citation:1]
        # German -> English
        back = GoogleTranslator(source=pivot, target="en").translate(translated)
        return back
    except Exception:
        return text  # fallback to original on failure


def selective_paraphrasing():
    pass
