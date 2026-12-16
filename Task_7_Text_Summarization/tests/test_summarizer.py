import os
import sys

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC_DIR)

from summarizer import frequency_extractive_summary, textrank_summary


SAMPLE_ARTICLE = (
    "Natural language processing helps computers understand human language. "
    "The weather today is sunny and warm across the coast. "
    "Modern natural language processing models rely on transformers and attention. "
    "Many restaurants serve fresh coffee every morning. "
    "Transformers improved natural language processing benchmarks significantly."
)


def test_frequency_extractive_summary_ranks_high_frequency_sentences():
    summary = frequency_extractive_summary(SAMPLE_ARTICLE, num_sentences=2)

    assert isinstance(summary, str)
    assert len(summary) > 0
    assert "natural language processing" in summary.lower()
    assert "weather" not in summary.lower()
    assert "coffee" not in summary.lower()


def test_frequency_extractive_summary_preserves_short_text():
    short_text = "First short sentence. Second short sentence."
    assert frequency_extractive_summary(short_text, num_sentences=3) == short_text


def test_textrank_summary_backward_compatible_wrapper():
    expected = frequency_extractive_summary(SAMPLE_ARTICLE, num_sentences=2)
    actual = textrank_summary(SAMPLE_ARTICLE, num_sentences=2)

    assert actual == expected


def test_summarizer_empty_and_edge_cases():
    assert frequency_extractive_summary("") == ""
    assert frequency_extractive_summary("   \n\t  ") == ""
    assert frequency_extractive_summary(None) == ""
    assert frequency_extractive_summary("Sentence one. Sentence two.", num_sentences=0) == ""

    assert textrank_summary("") == ""
    assert textrank_summary("   ") == ""
