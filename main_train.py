#Rahul Ahuja
#b23CH1037

#main file
import json
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,precision_recall_fscore_support,confusion_matrix,classification_report,
)


DATA_FILES = {
    'politics': ('politics_train.txt', 'politics_val.txt'),
    'sports': ('sports_train.txt', 'sports_val.txt'),
}


def load_texts(base_path: Path):
    #preprocessing thee data and loding it 
    rows = []
    
    orig_files = {
        'politics': 'politics.txt',
        'sports': 'sports.txt',
    }
    
    # Check if original files exist
    for label, fname in orig_files.items():
        p = base_path / fname
        if p.exists():
            print(f'Found {fname}, loading...')
            with p.open(encoding='utf-8') as f:
                for line in f:
                    text = line.strip()
                    if text:
                        rows.append({'text': text.lower(), 'label': label})
    
    # If data is form original file
    if rows:
        return pd.DataFrame(rows)
    
    # O/w trying train/val split files
    for label, (tfile, vfile) in DATA_FILES.items():
        tp = base_path / tfile
        vp = base_path / vfile
        print(f'Checking {tfile}... {tp.exists()}, {vfile}... {vp.exists()}')
        if tp.exists():
            with tp.open(encoding='utf-8') as f:
                for line in f:
                    text = line.strip()
                    if text:
                        rows.append({'text': text.lower(), 'label': label, 'set': 'train'})
        if vp.exists():
            with vp.open(encoding='utf-8') as f:
                for line in f:
                    text = line.strip()
                    if text:
                        rows.append({'text': text.lower(), 'label': label, 'set': 'val'})
    
    if not rows:
        raise FileNotFoundError(f"No data files found in {base_path}")
    return pd.DataFrame(rows)


def plot_confusion(cm, labels, outpath):
    #for the results
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(outpath.stem)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def get_vectorizer_instance(vec_name: str):
    if vec_name == 'tfidf':
        return TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    elif vec_name == 'bow':
        return CountVectorizer(ngram_range=(1, 2), max_features=5000)
    else:  
        return CountVectorizer(ngram_range=(2, 3), max_features=5000)


def build_and_evaluate_pipeline(model_name, clf_template, vectorizer, X_train, X_test, y_train, y_test, output_dir: Path, vec_name: str):
    from sklearn.base import clone
    
    clf = clone(clf_template)
    pipe = Pipeline([('vec', vectorizer), ('clf', clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=['politics', 'sports'])
    
    key = f"{model_name}_{vec_name}"
    out_cm = output_dir / f"confusion_{key}.png"
    plot_confusion(cm, ['politics', 'sports'], out_cm)
    
    result_entry = {
        'model': model_name,
        'vectorizer': vec_name,
        'accuracy': float(acc),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }
    
    return result_entry, (key, pipe)


def train_all_models(X_train, X_test, y_train, y_test, output_dir: Path):
    #i have used 4 ML models- Naive Bayes, Logistic Regression, SVM, and Random Forest.
    
    models = {
        'NaiveBayes': MultinomialNB(),
        'LogisticRegression': LogisticRegression(max_iter=1000, solver='lbfgs'),
        'SVM': SVC(kernel='linear', probability=True),
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42)
    }
    
    results = []
    pipelines = {}
    
    for vec_name in ['tfidf', 'bow', 'ngrams']:
        vectorizer_template = get_vectorizer_instance(vec_name)
        
        for model_name, clf_template in models.items():
            #going for all possible ways (4 models * 3 vectorizers = 12 combinations)
            from sklearn.base import clone
            vectorizer = clone(vectorizer_template)
            
            result_entry, (key, pipe) = build_and_evaluate_pipeline(
                model_name, clf_template, vectorizer, X_train, X_test, y_train, y_test, output_dir, vec_name
            )
            results.append(result_entry)
            pipelines[key] = pipe
    
    return results, pipelines


def plot_accuracy_histogram(results, output_dir: Path):
    labels = [f"{r['model']}_{r['vectorizer']}" for r in results]
    accs = [r['accuracy'] for r in results]
    
    # Sort by accuracy
    sorted_pairs = sorted(zip(accs, labels), reverse=True)
    accs_sorted, labels_sorted = zip(*sorted_pairs) if sorted_pairs else ([], [])
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(accs_sorted)), accs_sorted, color='steelblue', edgecolor='black')
    plt.xticks(range(len(labels_sorted)), labels_sorted, rotation=45, ha='right', fontsize=10)
    plt.ylim(0, 1.05)
    plt.ylabel('Acc', fontsize=12)
    plt.title('Acc Comparison:', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)

    for i, v in enumerate(accs_sorted):
        plt.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    out = output_dir / 'acc_histogram.png'
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def load_and_split_data(base_path: Path):
    try:
        df = load_texts(base_path)
    except FileNotFoundError:
        found = None
        for child in base_path.iterdir():
            if child.is_dir():
                try:
                    df = load_texts(child)
                    found = child
                    break
                except FileNotFoundError:
                    continue
        if found is None:
            print('ERROR: Could not find data files.')
            return None, None, None, None
        print(f'Using data from {found}')
    
    print(f'Loaded {len(df)} samples')
    print(f'Class distribution: {df["label"].value_counts().to_dict()}')
    
    if 'set' in df.columns:
        X_train = df[df['set'] == 'train']['text'].values
        y_train = df[df['set'] == 'train']['label'].values
        X_test = df[df['set'] == 'val']['text'].values
        y_test = df[df['set'] == 'val']['label'].values
        print(f'Using pre-split data: Train {len(X_train)}, Test {len(X_test)}')
        print(f'Train classes: {[y_train[i] for i in range(min(5, len(y_train)))]}, ...')
    else:
        X = df['text'].values
        y = df['label'].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        print(f'Using 80-20 split: Train {len(X_train)}, Test {len(X_test)}')
    
    return X_train, X_test, y_train, y_test


def display_results(results, pipelines, user_sentence, X_test, y_test, out_dir):
    user_input_lower = user_sentence.lower()
    print(f'\nSentence: "{user_sentence}"\n')
    
    for key in sorted(pipelines.keys()):
        pipe = pipelines[key]
        pred = pipe.predict([user_input_lower])[0]
        print(f'  {key:35s} → {pred}')
    
    print('MODEL EVALUATION SUMMARY (TEST SET)')
    results_df = pd.DataFrame(results)
    try:
        print(results_df.to_markdown(index=False))
    except Exception:
        print(results_df.to_string(index=False))
    
    print('\nGenerating accuracy histogram...')
    histogram_path = plot_accuracy_histogram(results, out_dir)
    print(f'✓ Saved to {histogram_path}')
    
    print('DETAILED CLASSIFICATION REPORTS(per model)')
    for key in sorted(pipelines.keys()):
        pipe = pipelines[key]
        y_pred = pipe.predict(X_test)
        print(f'\n{key}:')
        print(classification_report(y_test, y_pred, zero_division=0))


def main(base_dir: str):
    base = Path(base_dir)
    
    # start msg
    print('POLITICS VS SPORTS TEXT CLASSIFIER')
    print('\nI have used 4 ML models (Naive Bayes, Logistic Regression, SVM, Random Forest) and 3 vectorizers (TF-IDF, BoW, N-grams) "\n')
    print('and predict your sentence across all of them.\n')
    
    try:
        user_sentence = input('Enter a sentence: ').strip()
    except EOFError:
        user_sentence = ''
    
    if not user_sentence:
        print('Exiting.')
        return
    
    #Load data
    print('\nLoading and preprocessing data')
    X_train, X_test, y_train, y_test = load_and_split_data(base)
    
    if X_train is None:
        return
    
    # Train ing of all models
    out_dir = base / 'model_output'
    out_dir.mkdir(exist_ok=True)
    
    print('\nTraining all model+feature combinations')
    results, pipelines = train_all_models(X_train, X_test, y_train, y_test, out_dir)
    
    # we sabe results here
    with open(out_dir / 'results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    # predict and display
    print('\n' + '=' * 70)
    print('PREDICTIONS FOR YOUR SENTENCE')
    print('=' * 70)
    
    display_results(results, pipelines, user_sentence, X_test, y_test, out_dir)

    print('\nADDITIONAL SENTENCE CLASSIFICATION')
    print('You can now enter more sentences (press Enter to quit):\n')
    while True:
        try:
            s = input('Enter sentence: ').strip()
        except EOFError:
            break
        if not s:
            break
        print('\nPredictions:')
        s_lower = s.lower()
        for key in sorted(pipelines.keys()):
            pipe = pipelines[key]
            pred = pipe.predict([s_lower])[0]
            print(f'  {key:35s} → {pred}')


parser = argparse.ArgumentParser(
    description='Train all 12 ML models and classify text'
)
parser.add_argument('--dir', default='.', help='Path to data folder')
args = parser.parse_args()
main(args.dir)
