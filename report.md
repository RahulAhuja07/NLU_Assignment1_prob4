# Politics vs Sports Text Classifier

## 1. Introduction

This project implements a binary text classifier to distinguish between political and sports texts. The goal is to train several machine learning models, compare their performance quantitatively (accuracy, precision, recall, F1), and provide an interactive classifier for single-sentence predictions.

## 2. Data Collection

Data were provided as two text files in the repository: `politics.txt` and `sports.txt`. Each line in these files is treated as one document (one example). This simple collection strategy is common for small supervised classification tasks and is appropriate for classroom and prototyping experiments.

2.1 Assumptions and preprocessing

- Each non-empty line corresponds to a distinct text example.
- No additional external data were added.
- Minimal preprocessing: lines are stripped for whitespace. The training script uses raw text; vectorizers handle tokenization and n-gram extraction.

## 3. Dataset Description and Analysis

- After loading, the dataset contains two classes: `politics` and `sports`.
- The train/test split is performed with an 80/20 ratio using stratified sampling to preserve class balance.
- Exploratory checks (not shown in code) you may run locally: distribution of document lengths, top tokens per class (using `CountVectorizer`), and class counts.

## 4. Feature Representation

The pipeline uses `TfidfVectorizer` with 1-2 n-grams (unigrams and bigrams) and a maximum of 5000 features. TF-IDF helps downweight common tokens and upweight discriminative terms. N-grams capture short phrases that can be strong class signals (e.g., "prime minister" vs "world cup").

Alternative representations that can be used and compared:

- Bag-of-Words (CountVectorizer)
- TF-IDF with different `ngram_range` settings
- Word embeddings (pretrained) for more advanced experiments

## 5. Machine Learning Models

Four models are trained and compared:

- Multinomial Naive Bayes — simple baseline suitable for count / TF-IDF features.
- Logistic Regression — a linear discriminative model with regularization.
- Support Vector Machine (linear kernel) — effective in high-dimensional spaces.
- Random Forest — an ensemble non-linear model that may capture interactions.

All models are trained inside sklearn `Pipeline`s combining TF-IDF vectorization and the classifier.

## 6. Experimental Setup

- Split: 80% training, 20% test, stratified
- Random seed: 42
- Evaluation metrics: accuracy, precision (weighted), recall (weighted), F1 (weighted), and confusion matrices

## 7. Results

Run `python train_classifier.py --dir .` to produce the results. Outputs are saved to `model_output/results.csv` and `model_output/results.json`. Confusion matrices are saved as `model_output/confusion_<Model>.png`.

Example result format (CSV):

model,accuracy,precision,recall,f1,confusion_image

The precise metric numbers depend on your dataset contents in `politics.txt` and `sports.txt`.

## 8. How to use the interactive classifier

After training, the script enters an interactive mode. Type a sentence and the script will print predictions from each trained model and display the summary metrics table.

## 9. Quantitative Comparison and Discussion

- **Naive Bayes**: fast and often strong baseline for text when features are TF/TF-IDF. Tends to work well with smaller datasets.
- **Logistic Regression**: typically more robust than Naive Bayes when classes are not conditionally independent; good precision/recall trade-offs.
- **SVM**: strong separator in high-dimensional spaces; may be slower to train but often yields good generalization.
- **Random Forest**: can model non-linearities but may require more data to outperform linear models with TF-IDF features.

When comparing models, look at:

- Confusion matrices: which class is the model confusing more frequently?
- Precision vs Recall: depending on application, you may prefer higher recall (catch all relevant examples) or precision (avoid false positives).

## 10. Limitations

- Dataset size & quality: With only two small files, performance is tightly coupled to the amount and variety of text present. Models can overfit or underperform if data are too small or biased.
- Preprocessing: Minimal text cleaning was applied. More preprocessing (stopword handling, stemming) could affect performance.
- Feature choice: TF-IDF + n-grams is a reasonable baseline, but embeddings or transformer-based fine-tuning would likely improve results for difficult examples.
- Hyperparameter tuning: Models were trained with default or simple settings. Searching hyperparameters (C for LR/SVM, depth/estimators for RF) could improve performance.

## 11. Next steps (suggested)

- Expand dataset with more examples per class.
- Add cross-validation and hyperparameter search.
- Try pre-trained transformer models (e.g., fine-tune a small BERT) for improved contextual understanding.
- Add more granular labels (subtopics) or try multilingual data handling if needed.

## 12. Reproducibility

1. Create and activate a virtual environment.
2. Install dependencies from `requirements.txt`.
3. Run `python train_classifier.py --dir .`.

The script stores artifacts in `model_output/` for inspection.

---
Report generated as part of the repository. Modify `politics.txt` and `sports.txt` if you want to expand the dataset and re-run experiments.
