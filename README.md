# Emotion Classification & Text Analytics System

A machine learning-based web application that analyzes text and classifies the expressed emotion into one of six categories: **Sadness, Joy, Love, Anger, Fear, and Surprise**.

The application uses a hybrid TF-IDF feature extraction approach with word-level and character-level features, followed by a Linear SVM classifier. The model achieved **90.2% validation accuracy**.

## Features

- Text-based emotion classification
- Hybrid Word + Character TF-IDF features
- Linear SVM classification
- Six emotion categories
- Relative SVM decision-score visualization
- Model performance metrics
- Ready-to-use example sentences
- Clear input functionality
- Interactive Streamlit interface

## Machine Learning Approach

The system follows a hybrid text classification pipeline:

```text
Input Text
    ↓
Text Preprocessing
    ↓
 ┌───────────────────────┐
 │   Word-Level TF-IDF   │
 └───────────────────────┘
            +
 ┌───────────────────────┐
 │ Character-Level TF-IDF│
 └───────────────────────┘
            ↓
    Combined Features
            ↓
       Linear SVM
            ↓
    Emotion Prediction

### 1. Text Preprocessing

Before classification, the input text is cleaned and normalized to improve the quality of the extracted features.

The preprocessing steps include:

- Converting text to lowercase
- Removing non-alphabetic characters
- Splitting the text into individual words
- Removing English stopwords using NLTK
- Applying lemmatization using the WordNet Lemmatizer

### 2. Word-Level TF-IDF

A word-level TF-IDF vectorizer is used to convert the preprocessed text into numerical features.

Configuration:

- Maximum features: **10,000**
- N-gram range: **(1, 2)**, including unigrams and bigrams
- Sublinear TF scaling: **Enabled**

Word-level TF-IDF captures important words and combinations of words that contribute to the emotional meaning of the text.

### 3. Character-Level TF-IDF

A second TF-IDF vectorizer is applied at the character level.

Configuration:

- Analyzer: **Character**
- N-gram range: **(3, 5)**
- Maximum features: **10,000**
- Sublinear TF scaling: **Enabled**

Character-level features capture subword patterns and variations in the input text, complementing the information obtained from word-level features.

### 4. Hybrid Feature Representation

The word-level and character-level TF-IDF features are combined using SciPy sparse matrix operations.

The final feature representation contains:

**20,000 features**

This hybrid approach combines word-level semantic patterns with character-level textual patterns before classification.

### 5. Linear SVM Classification

A Linear Support Vector Machine is trained using the combined TF-IDF feature representation.

The classifier is configured with:

```python
LinearSVC(
    C=1,
    class_weight="balanced"
) ```

### 6. Emotion Classes

The model classifies text into six emotion categories:

| Label | Emotion |
|---:|---|
| 0 | Sadness |
| 1 | Joy |
| 2 | Love |
| 3 | Anger |
| 4 | Fear |
| 5 | Surprise |

---

## 📊 Dataset

The project uses the **Emotion dataset**, containing 20,000 text examples divided into three predefined splits.

| Dataset Split | Number of Samples |
|---|---:|
| Training | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |
| **Total** | **20,000** |

The dataset contains six emotion categories:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

The training set is used to train the TF-IDF feature extractors and Linear SVM classifier, while the validation set is used to evaluate model performance.

---

## 📈 Model Performance

The final hybrid Word + Character TF-IDF model achieved **90.2% validation accuracy**.

| Metric | Score |
|---|---:|
| Accuracy | **90.2%** |
| Macro F1-Score | **0.87** |
| Weighted F1-Score | **0.90** |

### Classification Report

| Emotion | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Sadness | 0.93 | 0.94 | 0.93 |
| Joy | 0.93 | 0.91 | 0.92 |
| Love | 0.81 | 0.86 | 0.83 |
| Anger | 0.91 | 0.89 | 0.90 |
| Fear | 0.86 | 0.84 | 0.85 |
| Surprise | 0.78 | 0.84 | 0.81 |

---

## 🖥️ Application Workflow

```text
User enters text
       ↓
Text Preprocessing
       ↓
Word-Level TF-IDF + Character-Level TF-IDF
       ↓
Combined Feature Representation
       ↓
Linear SVM Classifier
       ↓
Predicted Emotion
       ↓
Emotion Scores and Explanation

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application and machine learning development |
| Scikit-learn | TF-IDF feature extraction and SVM classification |
| NLTK | Text preprocessing and lemmatization |
| SciPy | Combining sparse TF-IDF matrices |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Pandas | Data processing |

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
```
### 2. Navigate to the project directory

```bash
pip install -r requirements.txt
```
### 3. Install the required dependencies
```bash
pip install -r requirements.txt
```
### 4. Run the Streamlit application
```bash
streamlit run app.py
```
The application will open in your default web browser.

### Emotion Scores

The application displays relative SVM decision scores for all six emotion categories.

These scores represent the relative output of the classifier's decision function. They should not be interpreted as probability or confidence percentages.

### Future Improvements
- Probability calibration for more interpretable prediction scores
- Transformer-based emotion classification
- Multilingual emotion detection
- Additional text analytics and visualizations
- Public cloud deployment
- Continuous model improvement with additional datasets


### Author

Sahithi Reddy

Computer Science Engineering Graduate