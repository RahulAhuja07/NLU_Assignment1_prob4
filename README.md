# Topic Classifier: Politics vs Sports

Files added:
- `train_classifier.py` — training, evaluation, and interactive prediction script
- `requirements.txt` — Python dependencies
- `report.md` — detailed project report

Quick start

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run training (assumes `politics.txt` and `sports.txt` are in this folder):

```bash
python train_classifier.py --dir .
```

3. After training, results are in the `model_output/` folder: `results.csv`, `results.json`, and confusion matrix PNGs.

Interactive usage

Run the script and enter sentences when prompted to classify them.
