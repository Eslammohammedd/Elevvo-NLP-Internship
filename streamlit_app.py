"""
Elevvo Pathways — Interactive NLP Workspace.

Delegates resume-to-JD matching, per-term TF-IDF explainability, missing keyword
suggestions, and preprocessing previews to ``src.demo_service``.
"""
from __future__ import annotations

import html
import time
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.demo_service import MAX_INPUT_CHARS, MIN_INPUT_CHARS, score_resume_tfidf
from ui.styles import NLP_CSS

st.set_page_config(page_title="Elevvo NLP Studio", layout="wide")

NEWS_SEED_CORPUS = [
    ("Quarterly earnings beat Wall Street analyst forecasts as tech stocks rally", "Business"),
    ("Central bank holds interest rates steady amid easing inflation reports", "Business"),
    ("Oil prices rise following global supply chain and trade agreement updates", "Business"),
    ("Championship final goes to overtime after dramatic last-minute goal", "Sports"),
    ("Olympic sprinter sets new world record during international track meet", "Sports"),
    ("National football team announces starting lineup for tournament qualifier", "Sports"),
    ("New open-source machine learning compiler accelerates PyTorch GPU inference", "Sci/Tech"),
    ("Researchers unveil quantum error correction breakthrough in silicon chips", "Sci/Tech"),
    ("Cloud providers expand container orchestration and neural search APIs", "Sci/Tech"),
    ("Diplomatic summit concludes with regional climate and security accord", "World"),
    ("United Nations agencies coordinate humanitarian aid delivery overseas", "World"),
    ("Parliament debates new international maritime and border policy bill", "World"),
]


@st.cache_resource(show_spinner="Initializing cached TF-IDF + LinearSVC classifier...")
def get_news_demo_pipeline() -> Pipeline:
    texts = [t for t, _ in NEWS_SEED_CORPUS]
    labels = [y for _, y in NEWS_SEED_CORPUS]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LinearSVC(random_state=42)),
    ])
    pipe.fit(texts, labels)
    return pipe


def main() -> None:
    st.markdown(NLP_CSS, unsafe_allow_html=True)
    st.title("Elevvo Pathways — NLP Internship Interactive Suite")
    st.markdown(
        '<div class="nlp-top">'
        "<p><strong>Deployed CPU Demo vs. Offline Evaluations:</strong> Interactive tabs run lightweight CPU TF-IDF and "
        "LinearSVC models via <code>src/demo_service.py</code> (in-memory only). Offline Transformer evaluations "
        "(DistilBERT QA, T5-Small, SentenceTransformers) are documented separately in the All 8 Tasks tab.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_match, tab_news, tab_all = st.tabs(
        ["Resume-to-JD Matcher", "News Topic Classifier", "All 8 Tasks & Preprocessing"]
    )

    with tab_match:
        st.subheader("Explainable Resume-to-Job-Description Matcher")
        st.caption(
            f"Lexical TF-IDF cosine similarity ({MIN_INPUT_CHARS}–{MAX_INPUT_CHARS:,} chars). "
            "Important: Cosine similarity reflects surface keyword overlap only — it is NOT a hiring or ATS acceptance probability."
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("Load AI Intern Example", use_container_width=True):
            st.session_state["el_res"] = (
                "AI undergraduate at Cairo University. Built DenseNet121 PyTorch medical X-ray model "
                "(0.9899 AUROC, Grad-CAM, Docker, pytest) and YOLOv8n + DeepSORT perception dashboard."
            )
            st.session_state["el_jd"] = (
                "Seeking an AI Engineer Intern skilled in Python, PyTorch, Computer Vision, Docker, FastAPI, and pytest."
            )
        if c2.button("Load NLP Intern Example", use_container_width=True):
            st.session_state["el_res"] = (
                "NLP Intern at Elevvo Pathways. Built DistilBERT QA (74.2% F1), T5-Small summarization, "
                "spaCy NER, Linear SVM news classification (88.1% F1), and SentenceTransformers matching."
            )
            st.session_state["el_jd"] = (
                "Hiring an NLP Intern experienced in Python, Hugging Face Transformers, spaCy, TF-IDF, Docker, and Scikit-learn."
            )
        if c3.button("Clear / Reset", use_container_width=True):
            st.session_state["el_res"] = ""
            st.session_state["el_jd"] = ""

        col_l, col_r = st.columns(2, gap="medium")
        res_txt = col_l.text_area("Resume Text", value=st.session_state.get("el_res", ""), height=145, max_chars=MAX_INPUT_CHARS)
        jd_txt = col_r.text_area("Job Description Text", value=st.session_state.get("el_jd", ""), height=145, max_chars=MAX_INPUT_CHARS)
        col_l.caption(f"Length: {len(res_txt.strip()):,} / {MAX_INPUT_CHARS:,} chars")
        col_r.caption(f"Length: {len(jd_txt.strip()):,} / {MAX_INPUT_CHARS:,} chars")

        if st.button("Compute Explainable Similarity", type="primary"):
            try:
                result = score_resume_tfidf(res_txt, jd_txt, top_k=8)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Lexical Cosine Similarity", f"{result['similarity_pct']:.2f}%")
                m2.metric("Total Shared Terms", str(result["total_matched_terms"]))
                m3.metric("Total Missing JD Terms", str(result["total_missing_jd_terms"]))
                m4.metric("Measured CPU Latency", f"{result['latency_ms']:.2f} ms")
                st.progress(min(max(result["similarity_score"], 0.0), 1.0))

                if result["matched_terms_top_k"]:
                    st.success(
                        f"Top Shared Keywords (showing {len(result['matched_terms_top_k'])} of {result['total_matched_terms']}): "
                        + ", ".join(f"`{t}`" for t in result["matched_terms_top_k"])
                    )
                    chips = "".join(f'<span class="kw-chip kw-match">{html.escape(t)}</span>' for t in result["matched_terms_top_k"])
                    st.markdown(f"**Top-Ranked Matched Terms:** {chips}", unsafe_allow_html=True)
                else:
                    st.info("No overlapping non-stopword n-grams detected.")

                if result["missing_jd_terms_top_k"]:
                    mchips = "".join(f'<span class="kw-chip kw-miss">{html.escape(t)}</span>' for t in result["missing_jd_terms_top_k"])
                    st.markdown(
                        f"**Relevant JD Terms Not Found in Resume (top {len(result['missing_jd_terms_top_k'])} of {result['total_missing_jd_terms']}):** {mchips}",
                        unsafe_allow_html=True,
                    )

                if result["matched_contributions"]:
                    contrib_df = pd.DataFrame(result["matched_contributions"]).set_index("term")
                    st.caption("Per-Term TF-IDF Overlap Contributions")
                    st.bar_chart(contrib_df)

                with st.expander("Preprocessing Token Preview & Limitations"):
                    st.write("**Resume Tokens (normalized preview):**", ", ".join(result["resume_token_preview"]))
                    st.write("**JD Tokens (normalized preview):**", ", ".join(result["jd_token_preview"]))
                    st.caption(
                        "Limitations: TF-IDF cannot capture synonyms (e.g., 'ML' vs 'Machine Learning') or seniority context. "
                        "Use offline SentenceTransformers (`Task_8_Resume_Screening/`) for semantic embeddings."
                    )
            except ValueError as exc:
                st.warning(str(exc))

    with tab_news:
        st.subheader("4-Class News Categorization (Compact Seed Demo)")
        st.caption(
            "Note: Full AG News 120k-sample training (88.1% F1) lives in `Task_2_News_Classification/`. "
            "This interactive demo fits a compact 12-headline seed corpus for fast CPU demonstration."
        )
        ex1, ex2, ex3, ex4 = st.columns(4)
        if ex1.button("Sci/Tech Example", use_container_width=True):
            st.session_state["el_news"] = "New open-source PyTorch compiler improves GPU inference speed for developers"
        if ex2.button("Business Example", use_container_width=True):
            st.session_state["el_news"] = "Central bank holds interest rates steady as quarterly earnings beat forecasts"
        if ex3.button("Sports Example", use_container_width=True):
            st.session_state["el_news"] = "National football team wins championship final in dramatic overtime"
        if ex4.button("World Example", use_container_width=True):
            st.session_state["el_news"] = "United Nations summit concludes with new international climate accord"

        headline = st.text_input(
            "Enter a news headline:",
            value=st.session_state.get("el_news", "New open-source PyTorch compiler improves GPU inference speed for developers"),
            max_chars=500,
        )
        if st.button("Classify Headline", type="primary"):
            if not headline.strip():
                st.warning("Please enter a non-empty headline.")
            else:
                t0 = time.perf_counter()
                pred = get_news_demo_pipeline().predict([headline])[0]
                ms = (time.perf_counter() - t0) * 1000
                st.success(f"Predicted Category: **{pred}** ({ms:.2f} ms)")

    with tab_all:
        st.subheader("All 8 Internship Tasks & Preprocessing Transparency")
        st.markdown(
            "- **NLTK Reproducibility (`src/nltk_resources.py`):** Official evaluation uses `python scripts/bootstrap_nltk.py --dir .nltk_data` "
            "with `ELEVVO_STRICT_NLTK=1` (198 official NLTK stopwords, WordNet lemmatizer, punkt). Offline tests use an explicit fallback without touching user AppData.\n"
            "- **Unified Test Runner:** `python scripts/run_all_tests.py` runs root + all 8 tasks with zero double-counting."
        )
        df = pd.DataFrame(
            [
                {"Task": "1. IMDb Sentiment", "Model": "TF-IDF + Logistic Regression", "Verified Metric": "85.3% Acc, 85.1% F1", "Scope": "Offline CLI / Notebook"},
                {"Task": "2. AG News 4-Class", "Model": "TF-IDF + Linear SVM", "Verified Metric": "88.1% Acc & F1", "Scope": "Compact seed demo in app"},
                {"Task": "3. LIAR Fake News", "Model": "Regularized Linear Classifier", "Verified Metric": "62.5% Accuracy", "Scope": "Offline CLI / Notebook"},
                {"Task": "4. Named Entity Recognition", "Model": "spaCy NER + displaCy", "Verified Metric": "PER / ORG / LOC extraction", "Scope": "Offline CLI / Notebook"},
                {"Task": "5. Topic Modeling", "Model": "LDA & NMF", "Verified Metric": "Unsupervised news themes", "Scope": "Offline CLI / Notebook"},
                {"Task": "6. Extractive QA (SQuAD v1.1)", "Model": "DistilBERT (fixed span select)", "Verified Metric": "74.2% F1, 57.0% EM", "Scope": "Offline Transformer (Colab/GPU)"},
                {"Task": "7. Summarization (CNN/DM)", "Model": "T5-Small + Frequency Extractive", "Verified Metric": "0.317 ROUGE-1, 0.237 ROUGE-L", "Scope": "Offline Transformer (Colab/GPU)"},
                {"Task": "8. Resume Screening", "Model": "SentenceTransformers (all-mpnet-base-v2)", "Verified Metric": "0.7706 mean top-1 cosine", "Scope": "Explainable TF-IDF demo in app"},
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
