# Truthfulness Classification Challenge

This project implements a binary truthfulness classifier capable of:
1. Training on statements similar to those in `data.csv`
2. Predicting whether a single new statement is **True** or **False**
3. Modifying a statement with **minimal changes** to flip the prediction outcome

This solution is built as a modular Python package for easy installation and execution.

---

# 📁 Project Structure

```
truth_classifier/
│
├── truth_classifier/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── prediction.py
│   ├── modification.py
│   ├── utils.py
│   └── model.pkl            # created after training
│
├── data/
│   └── data.csv
│
├── requirements.txt
├── setup.py
└── README.md
```

---

# 🚀 Installation & Setup

## 1️⃣ Create and Activate a Virtual Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3️⃣ Install the Package Locally

```bash
pip install -e .
```

This makes the package importable as `truth_classifier`.

---

# 🧠 Model Training

```python
from truth_classifier.training import train

results = train("data/data.csv")
print(results)
```

This will:

- Load and preprocess the dataset  
- Convert the 6-way label into binary (True / False)  
- Train a TF-IDF + Logistic Regression classifier  
- Save the trained model to `truth_classifier/model.pkl`

---

# 🔍 Prediction on New Statements

```python
from truth_classifier.prediction import predict

sample = {
    "statement": "The economy grew by 10% last year.",
    "subjects": "economy$finance",
    "speaker_name": "John Smith",
    "speaker_job": "Governor",
    "speaker_state": "Texas",
    "speaker_affiliation": "republican",
    "statement_context": "TV interview"
}

result = predict(sample)
print(result)
```

---

# ✏️ Statement Modification (Prediction Reversal)

```python
from truth_classifier.modification import modify_statement

modified = modify_statement(sample)
print(modified)
```

---

# 📌 Additional Notes

- This is a baseline classifier; performance can be improved with transformer models.
- The modification logic uses TF-IDF token importance to flip predictions.

# 📊 Exploratory Data Analysis (EDA)

A complete EDA is available in:
- `eda/eda.ipynb` (recommended interactive notebook)
- `eda/eda.py` (script version)

It includes:
- Label distribution
- Statement length analysis
- Subject/topic frequency
- Speaker distributions
- WordCloud visualization
- TF-IDF feature inspection
- Correlation patterns

All plots are stored in:
`eda/plots/`


---

# 🎉 You're ready to run the Truth Classifier!
