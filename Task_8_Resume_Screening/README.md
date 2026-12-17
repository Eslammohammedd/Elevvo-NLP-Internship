# Task 8: Resume Screening Using NLP

## Overview
This task focuses on developing a system to screen and rank resumes based on job descriptions using Natural Language Processing. It leverages `SentenceTransformers` (specifically the `all-mpnet-base-v2` model for semantic matching) to compute dense embeddings of both resumes and job descriptions and ranks candidates based on cosine similarity.

![Pipeline Architecture](assets/architecture.png)

## Covered Topics
- Document similarity
- Semantic search in NLP

## Requirements
All required Python packages—including `PyPDF2` (used for PDF resume text extraction in `src/preprocess.py`), `sentence-transformers`, `spacy`, `streamlit`, and `pytest`—are listed in `requirements.txt`.

To install the dependencies, run:
```bash
pip install -r requirements.txt
```
Additionally, download the `en_core_web_sm` model for the NER bonus feature:
```bash
python -m spacy download en_core_web_sm
```

## Dataset
This implementation currently uses mock data generated internally for testing (`5` synthetic resumes in `data/resumes.csv` and `3` mock job descriptions in `data/jobs.csv`), and can easily be adapted to the recommended "Resume Dataset + Job Dataset" from Kaggle.
- **Resumes**: Contains a set of unstructured texts representing candidate resumes.
- **Jobs**: Contains job titles and descriptions.

## Pipeline Structure
- `src/preprocess.py`: Extracts text from documents (PDFs via `PyPDF2`, plain text) and performs basic cleaning.
- `src/ner.py`: Utilizes `spaCy` to extract Named Entities (Skills, Experience) from resume texts.
- `src/matcher.py`: Uses `SentenceTransformers` to generate embeddings and compute cosine similarity matching scores.
- `src/main.py`: The main script that runs the data through the pipeline and prints out the rankings.
- `src/generate_results.py`: Standardized evaluation outputs (`data/results_summary.json`, `data/screening_results.csv`).
- `app.py`: A Streamlit web application providing a user interface for resume uploading and matching.

## Evaluation & Verification
- **Live CUDA Execution (`NVIDIA L4`, `all-mpnet-base-v2`):**
  - `python src/main.py` — **PASSED** (`25.89s`)
  - `python src/generate_results.py` — **PASSED** (`13.88s`)
  - **Avg Top-1 Cosine Similarity:** `0.7706` across the 5 synthetic resumes × 3 mock job descriptions.
  - **Metric Clarification:** `0.7706` is an unsupervised **semantic cosine similarity score on synthetic mock data**, **NOT** classification Accuracy evaluated against ground-truth labels.
- **Unit Tests (`tests/test_pipeline.py`):** **3 / 3 `pytest` tests passed** (`test_clean_text`, `test_ner_extraction`, `test_matcher`).

## How to Run

### Command Line
Run the main matching pipeline on the default data:
```bash
python src/main.py
```

Run unit tests:
```bash
python -m pytest tests/ -v
```

### Web Interface (Bonus)
Run the Streamlit application for interactive resume screening:
```bash
streamlit run app.py
```
