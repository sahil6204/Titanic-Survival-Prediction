# 🚢 Titanic Survival Prediction

An end-to-end machine learning project that analyzes historical Titanic passenger data, trains a **Random Forest** classifier to predict survival, and deploys an interactive **Gradio** web app.

## 🔄 3-Step Workflow

| Step | Notebook | What It Does |
| ----- | ----- | ----- |
| **1** | `_EDA_&_Feature_Selection.ipynb` | Cleans data, imputes missing ages, engineers `FamilySize`, and explores survival patterns. |
| **2** | `Model_training_and_its_performance_Evaluation.ipynb` | Trains a Random Forest model (stratified 85/15 split), evaluates metrics, plots feature importance, and exports `.pkl` artifacts. |
| **3** | `Titanic_Survival_Prediction_Form_.ipynb` | Loads the saved model from GitHub and launches an interactive Gradio survival prediction form. |

*(A single combined notebook, `Titanic_Survival_Prediction_Complete.ipynb`, is also included for running all steps end-to-end.)*

## Step 1: EDA & Feature Selection

Using the Titanic dataset (`891` passengers), missing `Age` values (`177`) were filled with group medians by `Sex` and `Pclass`. Five low-value or heavily missing columns were dropped (`Cabin`, `PassengerId`, `Name`, `Ticket`, `Embarked`).

**7 final features kept:** `Sex`, `Fare`, `Age`, `Pclass`, `SibSp`, `Parch`, and engineered `FamilySize` (`SibSp + Parch + 1`).

**Key Insights:**

* **Gender:** Females survived at **74.2%** (`233/314`) vs. males at **18.9%** (`109/577`).
* **Class:** 1st Class **62.96%** | 2nd Class **47.28%** | 3rd Class **24.24%**.

## Step 2: Model Training & Evaluation

A `RandomForestClassifier` (`n_estimators=150`, `max_depth=6`, `random_state=42`) was trained on a **stratified 85% train / 15% test** split (`134` test passengers, with missing `Age` imputed using training-set medians only) and saved as `titanic_model.pkl` and `model_columns.pkl`.

| Metric | Score |
| ----- | ----- |
| **Test Accuracy** | `77.61%` |
| **Precision** | `74.42%` |
| **Recall** | `62.75%` |
| **F1-Score** | `68.09%` |
| **5-Fold Cross-Validation Accuracy (`cv=5`)** | `82.38% (± 1.44%)` |

**Feature Importance (Random Forest):**

`Sex` (43.08%) · `Fare` (19.03%) · `Age` (12.79%) · `Pclass` (11.76%) · `FamilySize` (7.37%) · `SibSp` (3.26%) · `Parch` (2.72%)

> **Limitations:** Dropping `Cabin` (~77% missing) removes exact deck proximity, static records miss real-time evacuation events, and median age imputation smooths individual differences. The 5-fold CV score (`82.38% ± 1.44%`) gives a more reliable measure of overall performance than a single 134-passenger test split.

## Step 3: Interactive Prediction App

The final notebook fetches the trained model files directly from GitHub and launches a **Gradio** interface (`demo.launch(share=True)`). Enter a passenger's name, class, gender, age, family counts, and ticket fare to receive an instant **Survive / Not Survive** prediction with estimated survival probability.

## Quick Start

Clone the repo and install packages: `git clone https://github.com/sahil6204/Titanic-Survival-Prediction.git && pip install pandas matplotlib scikit-learn joblib gradio`

Run the notebooks in order: **Step 1 → Step 2 → Step 3** (or open `Titanic_Survival_Prediction_Complete.ipynb` or run directly in **Google Colab**).
