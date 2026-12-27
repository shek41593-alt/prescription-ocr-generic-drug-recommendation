import re

def normalize_text(text):
    if not text:
        return ""
    # lower case
    text = text.lower()
    # remove unwanted punctuation but keep space
    text = re.sub(r'[^\w\s]', '', text)
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text
