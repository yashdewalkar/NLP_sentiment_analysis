<div align="center">

# Customer Sentiment Intelligence

### P728 — End-to-End NLP Sentiment Analysis

Turn customer product reviews into **Positive**, **Neutral**, or **Negative** sentiment predictions, explore customer feedback, and compare NLP techniques through an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20SVC-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Reviews](https://img.shields.io/badge/Dataset-1%2C440%20reviews-16866D?style=flat-square)

[🚀 Quick start](#quick-start) • [🔎 Explore the EDA](#exploratory-data-analysis) • [📊 Model results](#model-performance) • [💻 Dashboard](#dashboard-guide)

</div>

---

## Project overview

E-commerce reviews contain valuable information about customer satisfaction, product quality, performance, and recurring complaints. Reading every review manually is inefficient, particularly as the volume of feedback increases.

This project combines **TextBlob and VADER sentiment analysis**, **exploratory data analysis (EDA)**, **TF-IDF feature engineering**, and a **calibrated Linear Support Vector Classifier (Linear SVC)** to build a customer feedback analysis application.

| Reviews analyzed | Original Linear SVC accuracy | Dashboard model accuracy* | Sentiment classes |
| :---: | :---: | :---: | :---: |
| **1,440** | **81.25%** | **79.17%** | **3** |

\* "Dashboard model" refers to the probability-enabled model packaged for deployment. Both results use the same previously used 288-review test split with rating-derived reference labels. A live cloud deployment has not been verified.

## Contents

- [Project workflow](#project-workflow)
- [Dataset and target variable](#dataset-and-target-variable)
- [Exploratory data analysis](#exploratory-data-analysis)
- [Model development](#model-development)
- [Model performance](#model-performance)
- [Dashboard guide](#dashboard-guide)
- [Quick start](#quick-start)
- [Batch prediction](#batch-prediction)
- [Retrain the model](#retrain-the-model)
- [Deploy to Streamlit Cloud](#deploy-to-streamlit-cloud)
- [Repository structure](#repository-structure)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [Author](#author)

---

## Project workflow

```mermaid
flowchart TD
    A["Product reviews: title, rating, body"] --> B["Data quality checks"]
    B --> C["Combine title and body"]
    B --> D["Rating-derived target labels"]
    C --> E["TextBlob and VADER"]
    E --> F["EDA, agreement and text analysis"]
    D --> G["80/20 train-test split"]
    C --> G
    G --> H["TF-IDF: unigrams and bigrams"]
    H --> I["Compare five classification models"]
    I --> J["Linear SVC"]
    J --> K["Sigmoid probability calibration"]
    K --> L["Saved calibrated pipeline"]
    F --> M["Streamlit dashboard"]
    L --> M
    M --> N["Single and batch review analysis"]
```

**Design decision:** TextBlob and VADER support sentiment exploration and comparison. The supervised classifier takes review text as input; star ratings generate its reference labels and are not included as model features.

## Dataset and target variable

The original dataset, `P728-Dataset.xlsx`, contains 1,440 product reviews with three columns:

| Field | Description |
| --- | --- |
| `title` | Customer review headline |
| `rating` | Customer rating from 1 to 5 |
| `body` | Detailed customer review |

Initial validation found **0 missing values**, **0 exact duplicate rows**, and **0 invalid ratings**. Title and body are combined into a single review string.

### Sentiment labeling

| Star rating | Reference sentiment | Reviews | Share |
| --- | --- | ---: | ---: |
| 1–2 | 🔴 Negative | 512 | 35.56% |
| 3 | ⚪ Neutral | 199 | 13.82% |
| 4–5 | 🟢 Positive | 729 | 50.62% |

> Ratings are convenient **proxy labels**, not independently annotated text sentiment. A three-star review can contain mixed opinions, and the written feedback may disagree with the rating.

<details>
<summary><strong>Expand: individual star-rating distribution</strong></summary>

| Rating | Reviews | Share of dataset |
| --- | ---: | ---: |
| ⭐ | 386 | 26.81% |
| ⭐⭐ | 126 | 8.75% |
| ⭐⭐⭐ | 199 | 13.82% |
| ⭐⭐⭐⭐ | 310 | 21.53% |
| ⭐⭐⭐⭐⭐ | 419 | 29.10% |

The mean rating is approximately **3.17/5**. The median review length is **49 words**, and the mean is **58.26 words**.

</details>

---

## Exploratory data analysis

### Sentiment distribution: ratings vs TextBlob vs VADER

| Method | 🔴 Negative | ⚪ Neutral | 🟢 Positive |
| --- | ---: | ---: | ---: |
| Rating-based | 512 (35.56%) | 199 (13.82%) | 729 (50.62%) |
| TextBlob | 381 (26.46%) | 38 (2.64%) | 1,021 (70.90%) |
| VADER | 487 (33.82%) | 44 (3.06%) | 909 (63.12%) |

**Key finding:** Both lexicon-based methods assigned substantially more positive labels and fewer neutral labels than the rating-based reference.

| Method comparison | Agreement | Cohen's kappa |
| --- | ---: | ---: |
| Ratings vs TextBlob | 70.42% | 0.456 |
| Ratings vs VADER | 71.81% | 0.493 |
| TextBlob vs VADER | 81.74% | 0.605 |

There were **515 reviews (35.76%)** where at least one of the three labels disagreed. VADER was slightly closer to the rating-derived reference; this does not establish that it is universally more accurate.

<details>
<summary><strong>🧠 Expand: how TextBlob and VADER work</strong></summary>

| Metric | TextBlob | VADER |
| --- | --- | --- |
| Main sentiment score | Polarity (−1 to +1) | Compound (−1 to +1) |
| Additional scores | Subjectivity (0 to 1) | Positive, neutral, negative proportions |
| Positive threshold | Polarity > 0 | Compound ≥ 0.05 |
| Negative threshold | Polarity < 0 | Compound ≤ −0.05 |
| Neutral threshold | Polarity = 0 | Between −0.05 and +0.05, exclusive |

VADER accounts for punctuation, capitalization, negation, and intensity modifiers. Original text is preserved for lexicon scoring. The compound score is a normalized aggregate sentiment score, **not a probability**.

</details>

<details open>
<summary><strong>📈 Review distribution and sentiment score charts</strong></summary>

| Review length | TextBlob polarity |
| :---: | :---: |
| [![Review length distribution](charts/words.png)](charts/words.png) | [![TextBlob polarity distribution](charts/polarity.png)](charts/polarity.png) |

| TextBlob subjectivity | VADER compound score |
| :---: | :---: |
| [![TextBlob subjectivity distribution](charts/subjectivity.png)](charts/subjectivity.png) | [![VADER compound distribution](charts/vader_hist.png)](charts/vader_hist.png) |

Click a chart to open the original image.

</details>

<details>
<summary><strong>🔗 Expand: bivariate analysis, correlation and agreement</strong></summary>

| TextBlob polarity by rating | VADER score by rating |
| :---: | :---: |
| [![Polarity by rating](charts/polarity_box.png)](charts/polarity_box.png) | [![VADER by rating](charts/vader_box.png)](charts/vader_box.png) |

| Spearman correlation | TextBlob vs VADER scatter plot |
| :---: | :---: |
| [![Correlation matrix](charts/correlation.png)](charts/correlation.png) | [![Sentiment score scatter plot](charts/vader_scatter.png)](charts/vader_scatter.png) |

| Ratings vs TextBlob | Ratings vs VADER |
| :---: | :---: |
| [![Ratings and TextBlob confusion matrix](charts/rating_textblob.png)](charts/rating_textblob.png) | [![Ratings and VADER confusion matrix](charts/rating_vader.png)](charts/rating_vader.png) |

[Open TextBlob vs VADER agreement matrix](charts/textblob_vader.png)

</details>

### Voice of the customer

Text analysis includes word clouds, unigrams, bigrams, and trigrams. Selected phrase counts indicate recurring topics across sentiment groups.

| Selected bigram | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Camera quality | 104 | 56 | 145 |
| Battery life | 45 | 32 | 204 |

Counts are occurrences, not distinct customers or normalized rates. Words and phrases can have different meanings depending on the surrounding text.

<details>
<summary><strong>☁️ Expand: word clouds and N-gram charts</strong></summary>

| Negative | Neutral | Positive |
| :---: | :---: | :---: |
| [![Negative word cloud](charts/negative_cloud.png)](charts/negative_cloud.png) | [![Neutral word cloud](charts/neutral_cloud.png)](charts/neutral_cloud.png) | [![Positive word cloud](charts/positive_cloud.png)](charts/positive_cloud.png) |
| [Unigrams](charts/negative_1.png) | [Unigrams](charts/neutral_1.png) | [Unigrams](charts/positive_1.png) |
| [Bigrams](charts/negative_2.png) | [Bigrams](charts/neutral_2.png) | [Bigrams](charts/positive_2.png) |
| [Trigrams](charts/negative_3.png) | [Trigrams](charts/neutral_3.png) | [Trigrams](charts/positive_3.png) |

</details>

[↑ Back to contents](#contents)

---

## Model development

### Feature engineering and training

| Component | Configuration |
| --- | --- |
| Input | Combined review title and body |
| Target | Rating-derived sentiment |
| Vectorization | TF-IDF, 1,000 maximum features |
| N-gram range | (1, 2): unigrams and bigrams |
| Training samples | 1,152 |
| Test samples | 288 |
| Split | 80:20, random state 42 (original split, not stratified) |
| Original classifier | LinearSVC, max_iter=1,000, random_state=42 |
| Probability calibration | Sigmoid, five stratified folds on training data, ensemble=False |

TF-IDF is fitted on training data before transforming test data. For calibration, TF-IDF and Linear SVC are wrapped in a scikit-learn pipeline so feature extraction also occurs inside the calibration training folds.

### Why Linear SVC?

Linear SVC is well suited to high-dimensional sparse text vectors. It achieved the highest accuracy and macro F1 among the five original classifiers, so it was selected for the project.

<details>
<summary><strong>Expand: how probability percentages are generated</strong></summary>

Linear SVC provides decision scores rather than direct class probabilities. The dashboard pipeline uses `CalibratedClassifierCV(method="sigmoid", cv=StratifiedKFold(5, ...), ensemble=False)`.

The calibrated estimator converts decision scores into estimated class probabilities, and the dashboard displays the class with the highest probability. The three probabilities sum to approximately 100%, subject to rounding.

A prediction with a maximum probability below 60% displays an ambiguity warning. This is an interface heuristic, not a validated confidence threshold.

```python
import joblib

model = joblib.load("models/calibrated_svc.joblib")
review = "Excellent product! The battery life is amazing."

prediction = model.predict([review])[0]
probabilities = dict(zip(model.classes_, model.predict_proba([review])[0]))

print(prediction)
print({name: f"{score:.1%}" for name, score in probabilities.items()})
```

Only load trusted Joblib files, since deserialization can execute code.

</details>

---

## Model performance

### Baseline model comparison

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Logistic Regression | 79.51% | 0.614 |
| Multinomial Naive Bayes | 78.47% | 0.569 |
| Decision Tree | 63.54% | 0.499 |
| Random Forest | 78.13% | 0.577 |
| **Linear SVC (original)** | **81.25%** | **0.714** |
| Linear SVC (calibrated) | 79.17% | 0.640 |

### Accuracy vs probability trade-off

| Metric | Original Linear SVC | Calibrated Linear SVC |
| --- | ---: | ---: |
| Accuracy | **81.25%** | 79.17% |
| Macro F1 | **0.714** | 0.640 |
| Neutral recall | **31.82%** | 13.64% |
| Estimated class probabilities | No | **Yes** |

Calibration enables the probability-based interface, but its classification metrics declined on this test split. In particular, neutral recall fell from 14 of 44 reviews to 6 of 44. A stronger neutral-class evaluation is a priority before production use.

<details>
<summary><strong>📋 Expand: calibrated model classification report and confusion matrix</strong></summary>

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.836 | 0.874 | 0.855 | 111 |
| Neutral | 0.462 | 0.136 | 0.211 | 44 |
| Positive | 0.786 | 0.940 | 0.856 | 133 |
| Macro average | 0.695 | 0.650 | 0.640 | 288 |

**Confusion matrix:** rows are actual rating-derived labels; columns are predicted labels.

| Actual / predicted | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Negative | **97** | 4 | 10 |
| Neutral | 14 | **6** | 24 |
| Positive | 5 | 3 | **125** |

Calibrated log loss: **0.572**.

View the complete machine-readable evaluation: [metrics.json](data/metrics.json).

</details>

> [!IMPORTANT]
> The same 288-review split was previously used for comparing and selecting the models. These results are useful baseline comparisons, not an untouched final estimate of real-world performance. Rating-derived labels may also differ from actual sentiments.

[↑ Back to contents](#contents)

---

## Dashboard guide

The Streamlit application provides seven connected pages. Use the sidebar to navigate between them.

| Page | Interactive features |
| --- | --- |
| **Overview** | Dataset KPIs and three-method sentiment comparison |
| **Live prediction** | Enter title/body, select example reviews, view all three probabilities, download results |
| **EDA dashboard** | Star-rating filters, histograms, boxplots, correlation heatmap, saved VADER charts, CSV export |
| **Text analysis** | Sentiment selector, N-gram selector, top-phrase slider, word clouds |
| **Model performance** | Accuracy/F1 comparison toggle, calibrated confusion matrix, class report |
| **Batch prediction** | CSV upload, prediction summary, per-class probabilities, export |
| **About project** | Methodology, data and model limitations |

The rating and TextBlob numeric plots are interactive in Streamlit. The VADER-specific plots, word clouds, and original agreement matrices are saved images from the executed notebook. They describe the original dataset and are not recalculated when filters change.

[View the application source](app.py)

---

## Quick start

The project ships with the trained calibrated model and EDA assets. **No API key or original Excel dataset is required to run the dashboard.**

### 1. Get the project

Download or clone your repository, then open a terminal in the directory containing `app.py` and `requirements.txt`.

### 2. Create a virtual environment

Python **3.12 or 3.13** is recommended for use with the packaged dependencies.

<details open>
<summary><strong>Windows / PowerShell</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>macOS / Linux</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

</details>

### 3. Launch the application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) when Streamlit starts.

<details>
<summary><strong>Expand: troubleshooting</strong></summary>

- **Module not found:** activate the virtual environment and install [requirements.txt](requirements.txt).
- **Cannot load model:** verify `models/calibrated_svc.joblib` exists and the scikit-learn, NumPy, SciPy, and Joblib versions match the packaged requirements.
- **EDA files missing:** preserve the original `data/` and `charts/` folders.
- **Blank/unrecognized review:** enter descriptive English product feedback containing known vocabulary.

The model serialization, reloaded predictions and probability normalization were checked during the build. The Streamlit browser interface was not independently run in the build environment; test it locally before publishing.

</details>

## Batch prediction

1. Open **Batch prediction** in the sidebar.
2. Upload a CSV with either a `review` column or a `body` column and optional `title`.
3. Click **Analyze all reviews**.
4. Download the resulting CSV with sentiment and probability columns.

Example input:

```csv
title,body
Excellent product,Very happy with the quality.
Average experience,The phone is okay but the camera could be better.
Poor quality,The product stopped working after a few days.
```

The file keeps the original columns and adds:

- `predicted_sentiment`
- `estimated_probability`
- `negative_probability`
- `neutral_probability`
- `positive_probability`

The app accepts up to 10,000 rows per upload. CSV probabilities are fractions from 0 to 1 (e.g. 0.85 means 85%). Blank or unrecognized reviews are marked `Unscored`.

## Retrain the model

Retraining requires the original Excel file with `title`, `rating`, and `body` columns.

```bash
python -m pip install openpyxl
python train_model.py path/to/P728-Dataset.xlsx
```

This regenerates `models/calibrated_svc.joblib` and `data/metrics.json`. It does **not** update the packaged EDA files, hard-coded baseline comparisons, or notebook charts. Regenerate those separately if the dataset changes.

[View training script](train_model.py)

## Deploy to Streamlit Cloud

1. Push the project files to your GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create an app using your repository and branch; set the main file to `app.py`.
4. Choose a supported Python version compatible with the requirements (preferably 3.12).
5. Keep `models/`, `data/`, `charts/`, and `.streamlit/` in the repository.
6. Deploy and verify live prediction, EDA, batch uploads, and CSV export.

Do not upload private review data without authorization. The bundled data consists of derived numerical EDA features and phrase frequencies; the raw Excel review file is excluded.

[↑ Back to contents](#contents)

---

## Repository structure

```text
P728_Sentiment_Dashboard/
├── app.py                         # Streamlit application
├── train_model.py                 # Calibrated Linear SVC training
├── requirements.txt               # Runtime dependencies
├── README.md                      # Project documentation
├── .gitignore
├── .streamlit/
│   └── config.toml                # Dashboard theme and upload limit
├── models/
│   └── calibrated_svc.joblib      # Trained probability-enabled pipeline
├── data/
│   ├── eda_features.csv           # Derived numeric review features
│   ├── ngrams.csv                 # Phrase counts by sentiment
│   └── metrics.json               # Calibrated model evaluation
└── charts/                        # Original notebook EDA figures
```

### Technology stack

| Category | Technologies |
| --- | --- |
| Programming | Python |
| Data handling | Pandas, NumPy, Excel |
| NLP exploration | TextBlob, NLTK VADER |
| Feature engineering | TF-IDF, N-grams |
| Machine learning | scikit-learn, Linear SVC, calibration |
| Visualization | Plotly, Matplotlib, Seaborn, WordCloud |
| Deployment | Streamlit, Joblib |
| Version control | Git, GitHub |

## Limitations and future improvements

- [x] Data validation and lexicon-based sentiment exploration
- [x] EDA, N-gram analysis, and five-model baseline comparison
- [x] Linear SVC selection and sigmoid probability calibration
- [x] Dashboard implementation and model packaging
- [ ] Verify the Streamlit UI locally and publish the cloud application
- [ ] Obtain independently annotated sentiment labels, particularly for mixed or neutral reviews
- [ ] Evaluate class weighting and TF-IDF settings using stratified cross-validation
- [ ] Reserve an untouched evaluation set and compare calibration alternatives
- [ ] Assess calibration quality on fresh reviews and monitor domain shift

The current classifier is intended for English product-review text. Sarcasm, ambiguous opinions, multilingual text, and unseen product terminology can lead to incorrect predictions. Probabilities are estimates against rating-derived classes, not guaranteed correctness.

## Author

**Yash Dewalkar**  
AI / Machine Learning & NLP Project

[GitHub profile](https://github.com/yashdewalkar)

---

<div align="center">

[↑ Back to contents](#contents)

</div>
