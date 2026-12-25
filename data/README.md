# Dataset Inventory & Acquisition — Elevvo NLP Internship (8 Tasks)

Raw third-party NLP corpora are not committed to GitHub. Each task folder loads public benchmarks via standard APIs (`datasets`, `scikit-learn`, `kagglehub`, or documented public URLs):

1. **Task 1 (Sentiment Analysis):** IMDb Movie Reviews (public benchmark)
2. **Task 2 (News Classification):** AG News 4-class corpus (evaluated on 2,000 balanced test samples, 500/class)
3. **Task 3 (Fake News):** LIAR / public fake-news benchmark
4. **Task 4 (NER):** CoNLL / public news text with `spaCy`
5. **Task 5 (Topic Modeling):** 20 Newsgroups / BBC News (LDA & NMF)
6. **Task 6 (Question Answering):** SQuAD v1.1 (DistilBERT extractive QA)
7. **Task 7 (Text Summarization):** CNN/DailyMail (T5-Small abstractive summarization)
8. **Task 8 (Resume Screening):** Experimental SentenceTransformers (`all-mpnet-base-v2`, 3 jobs x 5 resumes) vs. deployed CPU TF-IDF matcher in `streamlit_app.py`.

Use `src/nlp_validation.py` to audit missing texts, duplicates, and token length distributions prior to splitting.
