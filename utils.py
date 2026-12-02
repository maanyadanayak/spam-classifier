import re

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)   # URLs
    text = re.sub(r"\d{5,}", " longnumtoken ", text)          # phone numbers / codes
    text = re.sub(r"\d+", " numtoken ", text)                 # other numbers
    text = re.sub(r"[^a-z\s]", " ", text)                     # punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text