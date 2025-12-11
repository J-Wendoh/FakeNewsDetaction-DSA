# Fake News Detection Using Machine Learning

**Author:** Joanne Wendoh
**Student ID:** 677173
**Course:** DSA1080A

---

## Description

This project implements a machine learning solution to automatically classify news articles as **real** or **fake**. Using Natural Language Processing (NLP) techniques and classification algorithms, the model analyzes text content to identify misinformation.

The notebook walks through the complete data science pipeline: data loading, exploration, preprocessing, model training, and evaluation.

---

## Dataset Summary

**Source:** FA-KES Dataset (`FA-KES-Dataset.csv`)
**Domain:** News articles about the Syrian war
**Size:** 804 articles

| Column | Description |
|--------|-------------|
| `article_content` | Full text content of the news article |
| `labels` | Classification label: **0 = Real**, **1 = Fake** |
| `article_title` | Title of the article |
| `source` | News source |
| `date` | Publication date |
| `location` | Location mentioned in the article |

---

## Project Workflow

### 1. Data Loading & Initial Exploration
- Load dataset using pandas
- Examine structure, shape, and data types
- Check label distribution

### 2. Exploratory Data Analysis
- Identify and handle missing values
- Analyze text length distributions
- Visualize class balance
- Examine word frequencies

### 3. Text Preprocessing
- Convert text to lowercase
- Remove punctuation
- Tokenize text
- Remove English stopwords
- Transform to TF-IDF features (5000 max features)

### 4. Model Development
- Split data (80% training, 20% testing)
- Train Logistic Regression model
- Train Passive Aggressive Classifier

### 5. Evaluation & Comparison
- Calculate accuracy scores
- Generate classification reports
- Visualize confusion matrices
- Compare model performance

---

## How to Run

### Prerequisites

Make sure you have Python 3.x installed with the following libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk
```

### Steps

1. Ensure `FA-KES-Dataset.csv` is in the same directory as the notebook
2. Open `fake_news_detection.ipynb` in Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook fake_news_detection.ipynb
   ```
3. Run all cells from top to bottom (Cell > Run All)

**Note:** The first run will download required NLTK data (stopwords, punkt tokenizer).

---

## Visualizations Included

| Visualization | Purpose |
|---------------|---------|
| **Text Length Histogram** | Shows distribution of article lengths |
| **Text Length Boxplot** | Compares lengths between real/fake news, reveals outliers |
| **Label Countplot** | Displays class balance (Real vs Fake) |
| **Word Frequency Bar Chart** | Top 20 most common words across all articles |
| **Confusion Matrix Heatmaps** | Shows prediction accuracy for each model |
| **Model Comparison Bar Chart** | Side-by-side accuracy comparison |

---

## Results Summary

### Models Trained

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Linear classifier, effective with sparse TF-IDF data |
| **Passive Aggressive Classifier** | Online learning algorithm, efficient for text classification |

### Evaluation Metrics

Both models are evaluated using:
- **Accuracy:** Overall correct predictions
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1-Score:** Harmonic mean of precision and recall

### Key Findings

- Both models achieve strong classification performance
- TF-IDF effectively captures distinguishing features between real and fake news
- Confusion matrices show balanced performance across both classes

---

## Project Structure

```
DSA-Project/
├── fake_news_detection.ipynb   # Main Jupyter notebook
├── FA-KES-Dataset.csv          # Dataset
└── README.md                   # Project documentation
```

---

## Technologies Used

- **Python 3.x**
- **pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Matplotlib** - Static visualizations
- **Seaborn** - Statistical visualizations
- **scikit-learn** - Machine learning models and TF-IDF
- **NLTK** - Natural language processing (tokenization, stopwords)

---

## Conclusion

This project demonstrates that traditional machine learning methods can effectively detect fake news when combined with proper text preprocessing and TF-IDF feature extraction. The models provide a practical baseline for fake news detection that can be further improved with:

- Larger and more diverse datasets
- Advanced NLP techniques (word embeddings, transformers)
- Additional features (source credibility, metadata)
- Ensemble methods

---

## References

- FA-KES Dataset (Fake News Dataset on Syrian War)
- scikit-learn Documentation
- NLTK Documentation
