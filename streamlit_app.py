"""
Interactive Streamlit Live Demo for Elevvo Pathways NLP Internship (8 Tasks).
Provides CPU-friendly live inference for classical text classification and
TF-IDF semantic resume-to-JD matching, plus documented benchmark metrics for
heavy Transformer models (DistilBERT QA, T5-Small Summarization).
No visitor inputs are stored or logged.
"""
from __future__ import annotations

import time
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

st.set_page_config(
    page_title="Elevvo NLP Internship | Interactive Demo Suite",
    page_icon="🧠",
    layout="wide",
)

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


@st.cache_resource(show_spinner="Initializing cached TF-IDF + LinearSVC demo classifier...")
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
    st.title("Elevvo Pathways — NLP Internship Interactive Suite")
    st.caption(
        "Lightweight CPU deployment of the 8-task NLP portfolio "
        "(automated test suite & asset integrity verified on "
        "[GitHub Actions CI](https://github.com/Eslammohammedd/Elevvo-NLP-Internship/actions/workflows/ci.yml)). "
        "Visitor inputs are processed strictly in memory and never stored."
    )

    tab_match, tab_news, tab_all = st.tabs(
        ["Resume-to-JD Matcher (Live)", "News Topic Classifier (Demo)", "All 8 Tasks & Verified Metrics"]
    )

    with tab_match:
        st.subheader("Resume-to-Job-Description Cosine Similarity")
        st.caption(
            "Runs live TF-IDF cosine similarity on CPU. Full Task 8 repo uses "
            "`SentenceTransformers (all-mpnet-base-v2)` (0.7706 mean top-1 cosine similarity)."
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("Load AI Intern Example", use_container_width=True):
            st.session_state["el_res"] = (
                "AI undergraduate at Cairo University. Built DenseNet121 PyTorch medical X-ray model "
                "(0.9899 AUROC, Grad-CAM, Docker, 20 pytest) and YOLOv8 + DeepSORT perception dashboard."
            )
            st.session_state["el_jd"] = (
                "Seeking an AI Engineer Intern skilled in Python, PyTorch, Computer Vision, Docker, and pytest."
            )
        if c2.button("Load NLP Intern Example", use_container_width=True):
            st.session_state["el_res"] = (
                "NLP Intern at Elevvo Pathways. Built DistilBERT QA (74.2% F1), T5-Small summarization, "
                "spaCy NER, Linear SVM news classification (88.1% F1), and SentenceTransformers matching."
            )
            st.session_state["el_jd"] = (
                "Hiring an NLP Intern experienced in Python, Hugging Face Transformers, spaCy, TF-IDF, and Scikit-learn."
            )
        if c3.button("Clear / Reset", use_container_width=True):
            st.session_state["el_res"] = ""
            st.session_state["el_jd"] = ""

        col_l, col_r = st.columns(2)
        res_txt = col_l.text_area("Resume Text", value=st.session_state.get("el_res", ""), height=140)
        jd_txt = col_r.text_area("Job Description Text", value=st.session_state.get("el_jd", ""), height=140)

        if st.button("Compute Cosine Similarity", type="primary"):
            if len(res_txt.strip()) < 15 or len(jd_txt.strip()) < 15:
                st.warning("Please enter at least 15 characters in both fields (or load an example).")
            else:
                t0 = time.perf_counter()
                vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
                mat = vec.fit_transform([res_txt, jd_txt])
                score = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
                ms = (time.perf_counter() - t0) * 1000
                st.success(f"TF-IDF Cosine Similarity: **{score * 100:.1f}%** (CPU latency: {ms:.2f} ms)")

    with tab_news:
        st.subheader("4-Class News Categorization (Lightweight CPU Demo)")
        st.caption(
            "Note: Full AG News 120k-sample training (88.1% F1) lives in `Task_2_News_Classification/`. "
            "This lightweight web demo uses a compact seed corpus so free-tier CPU memory stays under 150 MB."
        )
        headline = st.text_input(
            "Enter a news headline:",
            value="New open-source PyTorch compiler improves GPU inference speed for developers",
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
        st.subheader("Verified Benchmarks Across All 8 Internship Tasks")
        st.markdown(
            "Live CI Status: [![CI](https://github.com/Eslammohammedd/Elevvo-NLP-Internship/actions/workflows/ci.yml/badge.svg)]"
            "(https://github.com/Eslammohammedd/Elevvo-NLP-Internship/actions/workflows/ci.yml) "
            "— automated task & asset-path `pytest` suite runs on every push to `main`."
        )
        df = pd.DataFrame(
            [
                {"Task": "1. IMDb Sentiment", "Model": "TF-IDF + Logistic Regression", "Verified Metric": "85.3% Acc, 85.1% F1", "Free-Tier CPU Status": "Supported locally"},
                {"Task": "2. AG News 4-Class", "Model": "TF-IDF + Linear SVM", "Verified Metric": "88.1% Acc & F1", "Free-Tier CPU Status": "Lightweight demo active"},
                {"Task": "3. LIAR Fake News", "Model": "Regularized Linear Classifier", "Verified Metric": "62.5% Accuracy", "Free-Tier CPU Status": "Supported locally"},
                {"Task": "4. Named Entity Recognition", "Model": "spaCy NER + displaCy", "Verified Metric": "PER / ORG / LOC extraction", "Free-Tier CPU Status": "Supported locally"},
                {"Task": "5. Topic Modeling", "Model": "LDA & NMF", "Verified Metric": "Unsupervised news themes", "Free-Tier CPU Status": "Supported locally"},
                {"Task": "6. Extractive QA (SQuAD v1.1)", "Model": "DistilBERT (fixed span select)", "Verified Metric": "74.2% F1, 57.0% EM", "Free-Tier CPU Status": "Heavy (~260 MB weights; run via GitHub/Colab)"},
                {"Task": "7. Summarization (CNN/DM)", "Model": "T5-Small", "Verified Metric": "0.317 ROUGE-1, 0.237 ROUGE-L", "Free-Tier CPU Status": "Heavy (~240 MB weights; run via GitHub/Colab)"},
                {"Task": "8. Resume Screening", "Model": "SentenceTransformers (all-mpnet-base-v2)", "Verified Metric": "0.7706 mean top-1 cosine similarity", "Free-Tier CPU Status": "TF-IDF live demo active"},
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
