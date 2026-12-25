import re
import sys
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nltk_resources import load_english_stopwords, tokenize_sentences  # noqa: E402


def load_t5_model(model_name='t5-small'):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def generate_t5_summary(text, tokenizer, model):
    input_text = "summarize: " + text
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_length=130,
            min_length=30,
            do_sample=False,
            num_beams=4,
            early_stopping=True
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def frequency_extractive_summary(text, num_sentences=3):
    """
    Extractive summarization using normalized word-frequency sentence scoring.

    Note: This is a lightweight frequency-based heuristic (not graph-based
    TextRank). It scores each sentence by summing normalized non-stopword
    frequencies and returns the highest-scoring sentences in original order.
    """
    if not text or not text.strip() or num_sentences <= 0:
        return ""

    stop_words = load_english_stopwords()
    sentences = tokenize_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= num_sentences:
        return ' '.join(sentences)

    clean = lambda s: re.sub(r'[^a-z\s]', '', s.lower())
    word_freq = defaultdict(int)
    for sent in sentences:
        for word in clean(sent).split():
            if word not in stop_words and len(word) > 2:
                word_freq[word] += 1

    max_freq = max(word_freq.values()) if word_freq else 1
    word_freq = {w: f / max_freq for w, f in word_freq.items()}

    candidate_sentences = sentences[:30]
    sent_scores = {
        idx: sum(word_freq.get(w, 0) for w in clean(sent).split())
        for idx, sent in enumerate(candidate_sentences)
    }

    top_indices = set(sorted(sent_scores, key=sent_scores.get, reverse=True)[:num_sentences])
    return ' '.join(candidate_sentences[i] for i in sorted(top_indices))


def textrank_summary(text, num_sentences=3):
    """Backward-compatible wrapper for frequency_extractive_summary."""
    return frequency_extractive_summary(text, num_sentences=num_sentences)
