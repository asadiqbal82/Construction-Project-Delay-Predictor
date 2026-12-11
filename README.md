# 🏗️ Construction Project Delay Predictor

**Predicting whether a construction project will be delayed, before construction starts, using Machine Learning.**

🔗 **[Live App](https://construction-project-delay-predictor-01.streamlit.app/)** · 📓 **[Notebook](construction_delay_predictor.ipynb)**

---

## 📌 The Problem

Construction delays lead to liquidated damages, cost overruns and unhappy clients. Project managers usually judge delay risk from experience alone.

This project asks: **Can a machine learning model flag high-risk projects early, using information available at the planning stage?**

As a Mechanical Engineer with 8+ years of project experience in Pakistan, the UAE and Saudi Arabia, I chose features based on the delay causes I have seen on real sites: incomplete design, weak contractors, change orders, labour shortages, imported materials and summer working conditions.

---

## 🗂️ Data

| Item | Details |
|---|---|
| Projects | 2,000 |
| Features | 10 (project type, location, budget, planned duration, contractor rating, design completion %, imported materials %, change orders, summer start, manpower shortage) |
| Target | Delayed (1) or On time (0) |
| Delayed projects | 57.8% |

> ⚠️ **Note:** The dataset is **synthetic**. It was generated with rules based on real-world construction experience, plus random noise to reflect factors not captured in the data (approvals, client decisions, etc.). The same pipeline can be retrained on a company's real historical project data.

---

## 🔍 Key Findings (EDA)

- **Contractor rating** is the strongest factor: delay rate drops from **73.6%** (rating 1) to **38.5%** (rating 5).
- **Design completion** matters: projects starting with 40–60% design had a **70.3%** delay rate vs **45.3%** for 81–100%.
- **Change orders:** delayed projects had **4.34** change orders on average vs **3.27** for on-time projects.
- **NEOM** had the highest delay rate (**67.4%**) and **Hospital** projects were the riskiest type (**64.6%**).

![Correlation with delay](images/correlation.png)

---

## 🤖 Models

Five models were compared on 400 unseen test projects (80/20 stratified split):

| Model | Train | Test | Overfitting gap |
|---|---|---|---|
| Baseline (always "Delayed") | 57.8% | 57.8% | – |
| **Logistic Regression** ✅ | 71.8% | **69.5%** | **+2.3** |
| Decision Tree (depth 3) | 67.2% | 64.5% | +2.7 |
| Random Forest (default) | 100.0% | 64.8% | +35.2 |
| Random Forest (tuned) | 78.0% | 69.2% | +8.8 |
| XGBoost | 82.5% | 66.2% | +16.2 |

![Model comparison](images/model_comparison.png)

**Why Logistic Regression?** It achieved the best test accuracy with the smallest overfitting gap, and it is the easiest model to explain to project managers. The more complex models memorised random noise in the training data (Random Forest with default settings scored 100% on training data but only 64.8% on new projects).

---

## 📊 Evaluation

At the default 50% threshold:

| Metric (Delayed class) | Score |
|---|---|
| Precision | 72.6% |
| Recall | 75.8% |
| F1-score | 74.2% |

![Confusion matrix](images/confusion_matrix.png)

### Choosing the threshold: a business decision

In construction, a **missed delay** (false negative) is far more costly than a **false alarm** (false positive), because it leads to liquidated damages, while a false alarm only means extra monitoring.

| Threshold | Accuracy | Recall | Missed delays | False alarms |
|---|---|---|---|---|
| 50% | 69.5% | 75.8% | 56 | 66 |
| **40%** ✅ | **69.2%** | **84.0%** | **37** | 86 |

**The app uses a 40% threshold:** it catches **19 more delayed projects** for 20 extra false alarms, with almost no change in accuracy.

![Threshold analysis](images/threshold.png)

---

## 🧠 What Drives Delay Risk?

The final model independently learned the same relationships found in the analysis:

| Rank | Factor | Effect |
|---|---|---|
| 1 | Change orders | ⬆️ Increases risk |
| 2 | Contractor rating | ⬇️ Reduces risk |
| 3 | Design completion % | ⬇️ Reduces risk |
| 4 | Manpower shortage | ⬆️ Increases risk |
| 5 | Imported materials % | ⬆️ Increases risk |
| 6 | Location: NEOM | ⬆️ Increases risk |

![Top factors](images/top_factors.png)

**Example predictions:**
- Hospital in NEOM, contractor rating 2, 55% design, 6 change orders → **98.3% delay risk**
- Residential in Dubai, contractor rating 5, 95% design, 1 change order → **1.9% delay risk**

---

## 🖥️ The App

The [Streamlit app](https://construction-project-delay-predictor-01.streamlit.app/) lets a project manager enter project details and instantly see:
- The **delay risk %** (low / moderate / high)
- The **main risk drivers** for that specific project

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · XGBoost · Streamlit · Google Colab · GitHub

## 📁 Project Structure

```
├── construction_delay_predictor.ipynb   # Full analysis: data, EDA, models, evaluation
├── app.py                               # Streamlit web app
├── delay_model.pkl                      # Saved model (model + columns + threshold)
├── requirements.txt                     # Python dependencies
└── images/                              # Charts used in this README
```

---

## ⚠️ Limitations & Next Steps

- The data is synthetic; the next step is to retrain on real historical project data.
- Real delays also depend on factors not in this dataset (authority approvals, client decisions, payment delays).
- Future work: predict **how many months** a project will be delayed (regression), and add more features such as consultant performance and long-lead equipment.

---

## 👤 About Me

**Asad Iqbal**, Mechanical Engineer (8+ years in project engineering across Pakistan, UAE and KSA), applying Machine Learning to construction and engineering problems.

💻 [GitHub](https://github.com/asadiqbal82)
