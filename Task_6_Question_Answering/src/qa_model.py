"""
qa_model.py
Functions for loading and running Question Answering models.
"""
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering


def load_qa_pipeline(model_name="distilbert-base-cased-distilled-squad"):
    """
    Load a pre-trained transformer model fine-tuned for Question Answering.
    Returns a dict with tokenizer and model.
    """
    print(f"Loading model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    return {"tokenizer": tokenizer, "model": model}


def select_best_span(start_logits, end_logits, max_answer_len=30):
    """
    Find the highest-scoring valid (start_idx, end_idx) token span.

    Selecting start and end independently with argmax can produce invalid spans
    where end_idx < start_idx (resulting in an empty answer). This helper scores
    all valid pairs (end_idx >= start_idx and end_idx - start_idx + 1 <= max_answer_len)
    by maximizing start_logits[start_idx] + end_logits[end_idx].
    """
    if start_logits.dim() > 1:
        start_logits = start_logits.squeeze(0)
    if end_logits.dim() > 1:
        end_logits = end_logits.squeeze(0)

    seq_len = start_logits.size(0)
    if seq_len == 0 or end_logits.size(0) != seq_len:
        raise ValueError("start_logits and end_logits must be non-empty and match in length.")
    if max_answer_len < 1:
        raise ValueError("max_answer_len must be at least 1.")

    start_scores = start_logits.tolist()
    end_scores = end_logits.tolist()

    best_score = float("-inf")
    best_start = 0
    best_end = 0

    for start_idx in range(seq_len):
        max_end = min(seq_len, start_idx + max_answer_len)
        for end_idx in range(start_idx, max_end):
            span_score = start_scores[start_idx] + end_scores[end_idx]
            if span_score > best_score:
                best_score = span_score
                best_start = start_idx
                best_end = end_idx

    return best_start, best_end


def answer_question(qa_pipeline, context, question, max_answer_len=30):
    """
    Use the loaded model to extract an answer for a given question based on the context.
    Returns the answer text, its start/end token indices, and a confidence score.
    """
    tokenizer = qa_pipeline["tokenizer"]
    model = qa_pipeline["model"]

    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        outputs = model(**inputs)

    answer_start, answer_end = select_best_span(
        outputs.start_logits,
        outputs.end_logits,
        max_answer_len=max_answer_len,
    )

    answer_tokens = inputs.input_ids[0, answer_start : answer_end + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)

    start_probs = torch.softmax(outputs.start_logits, dim=-1).squeeze(0)
    end_probs = torch.softmax(outputs.end_logits, dim=-1).squeeze(0)
    score = float((start_probs[answer_start] + end_probs[answer_end]) / 2.0)

    return {
        "answer": answer.strip(),
        "score": score,
        "start": int(answer_start),
        "end": int(answer_end),
    }
