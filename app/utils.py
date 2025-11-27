import re
import html
import numpy as np

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
NON_ALPHANUM = re.compile(r"[^a-z0-9\s]")

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = t.lower()
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = NON_ALPHANUM.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def top_ngrams_from_tfidf(vectorizer, model_coef, top_n=20):
    try:
        feature_names = vectorizer.get_feature_names_out()
    except:
        feature_names = vectorizer.get_feature_names()

    coefs = np.array(model_coef).ravel()
    idx = np.argsort(coefs)[-top_n:][::-1]

    return [(feature_names[i], float(coefs[i])) for i in idx]
