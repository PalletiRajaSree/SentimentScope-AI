
import re
import html
from html.parser import HTMLParser


class HTMLTextExtractor(HTMLParser):
    """
    Extract readable text from HTML content.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts = []

    def handle_data(self, data):
        self.text_parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "div"}:
            self.text_parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"p", "div"}:
            self.text_parts.append(" ")


def remove_html_tags(text):
    """
    Remove HTML markup while preserving readable text.
    """

    parser = HTMLTextExtractor()

    try:
        parser.feed(text)
        parser.close()

        cleaned = " ".join(parser.text_parts)

    except Exception:
        # Fallback for malformed HTML
        cleaned = re.sub(r"<[^>]*>", " ", text)

    return html.unescape(cleaned)


def normalize_whitespace(text):
    """
    Replace repeated whitespace with a single space.
    """

    return re.sub(r"\s+", " ", text).strip()


def clean_text(text):
    """
    Apply the initial text-cleaning pipeline.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    text = remove_html_tags(text)

    text = normalize_whitespace(text)

    return text
