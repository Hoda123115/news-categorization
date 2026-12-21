import html
import re


def clean_for_model(text):
    # Fix leftovers like "#39;" (entity without "&"), then decode HTML entities
    text = re.sub(r"(?<!&)#(\d+);", r"&#\1;", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text