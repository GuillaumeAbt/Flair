"""Text normalisation shared by the extraction rules, the collector's brand filter and the price search."""

import unicodedata


def normalize(text: str) -> str:
    """Lowercase, accent-free, whitespace-collapsed form of a text (no NFKD decomposition for ø and ß)."""
    s = unicodedata.normalize("NFKD", text.replace("’", "'"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("ø", "o").replace("Ø", "o").replace("ß", "ss")
    return " ".join(s.casefold().split())
