# Data & Models

Trained models and full datasets are intentionally not stored in Git in most tasks so the repository stays lightweight and reproducible.

## Regenerate data

From the repository root:

```bash
python download_data.py
```

This writes task-specific `data/train.csv`, `data/test.csv`, and sample files. Small `sample_*.csv` files remain in Git so each task can be explored without a download.

### Task 8 Mock Dataset

`Task_8_Resume_Screening` uses a lightweight mock dataset (**5 candidate resumes** in `Task_8_Resume_Screening/data/resumes.csv` and **3 job descriptions** in `Task_8_Resume_Screening/data/jobs.csv`) created for semantic-matching prototyping and demonstration. To regenerate those CSVs:

```bash
python Task_8_Resume_Screening/data/generate_mock_data.py
```

## Regenerate models

Enter a task folder and run its pipeline, for example:

```bash
cd Task_2_News_Classification
python src/main.py
python src/generate_results.py
```

Each `main.py` writes artifacts to its local `models/` directory. `generate_results.py` evaluates those models and writes standardized `data/results.csv` and `data/results_summary.json` outputs.

### Regenerating Task 5 `.gensim` Artifacts

`Task_5_Topic_Modeling/models/` contains pre-generated Gensim LDA artifacts (`dictionary.gensim`, `lda_model.gensim`, and associated `.npy`/`.id2word`/`.state` files). Do not delete them if existing workflows read from `models/` directly; if you want to regenerate them cleanly from `Task_5_Topic_Modeling/src/`, run:

```bash
cd Task_5_Topic_Modeling
python src/main.py
```

`src/main.py` preprocesses `data/sample_news.csv`, trains both the Gensim LDA model and scikit-learn NMF model via `TopicModelEngine` (`src/topic_model.py`), and calls `engine.save("models")` to write `dictionary.gensim`, `lda_model.gensim*`, `nmf_model.pkl`, and `tfidf_vectorizer.pkl`.

## Notes

- `*.pkl`, `*.joblib`, `models/`, `data/train.csv`, `data/test.csv`, and `data/results.csv` are ignored by Git in `.gitignore` (the tracked Task 5 `.gensim` files remain in the repository and can be regenerated locally via `Task_5_Topic_Modeling/src/main.py`).
- Binary model files should be published as GitHub Releases if they need to be shared.
- Pickle files are not safe to load from untrusted sources; regenerate them locally instead.
