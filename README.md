# 🏙️ AIML Minor Project 2: Predict New York City Airbnb Prices Using Linear Regression

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-v1.9.1-orange.svg)](https://scikit-learn.org/)
[![License: Academic](https://img.shields.io/badge/License-Academic%20Submission-green.svg)](#license)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)

---

## 📌 Project Overview
This project applies **Ordinary Least Squares (OLS) Multiple Linear Regression** to model and predict nightly listing prices (`price` in USD) of Airbnb rental accommodations across New York City's five boroughs. Using the comprehensive `AB_NYC_2019.csv` dataset, this project implements a complete, end-to-end data science lifecycle—from exploratory data analysis and data cleansing to rigorous 95th-percentile outlier treatment, feature correlation analysis, train-test splitting, model training, evaluation on held-out test data, residual diagnostics, and error segmentation across market tiers.

---

## 🎯 Project Objectives
1. **Understand Key Price Drivers:** Uncover how geographic location (boroughs, coordinates) and listing attributes (room types, availability, minimum nights) impact nightly rates in NYC.
2. **Systematic Data Cleansing & Outlier Treatment:** Handle missing review metrics without distorting the sample, eliminate erroneous free listings (`$0`), and apply 95th-percentile capping to resolve severe right-skewed price distribution.
3. **Supervised Regression Modeling:** Implement, fit, and interpret a baseline Multiple Linear Regression model using `scikit-learn`.
4. **Empirical Evaluation on Unseen Test Data:** Evaluate model performance using $R^2$ Score, Mean Absolute Error (MAE), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE) on a strictly separated 20% test partition.
5. **Comprehensive Residual Diagnostics:** Analyze actual vs. predicted pricing, assess homoscedasticity, examine error distributions, and benchmark performance across price tiers (budget vs. economy vs. mid-scale vs. premium).

---

## 🗂️ Dataset Description
* **Dataset File:** [`dataset/AB_NYC_2019.csv`](dataset/AB_NYC_2019.csv)
* **Source:** [Inside Airbnb](http://insideairbnb.com/get-the-data/) / [Kaggle NYC Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
* **Raw Dimensions:** 48,895 rows × 16 columns
* **Target Variable:** `price` (nightly rental rate in USD)
* **Feature Schema:**
  * **Identifiers:** `id`, `name`, `host_id`, `host_name`
  * **Location Attributes:** `neighbourhood_group` (Manhattan, Brooklyn, Queens, Bronx, Staten Island), `neighbourhood` (221 local areas), `latitude`, `longitude`
  * **Accommodation Attributes:** `room_type` (Entire home/apt, Private room, Shared room)
  * **Operational Metrics:** `minimum_nights`, `calculated_host_listings_count`, `availability_365`
  * **Review & Activity Metrics:** `number_of_reviews`, `last_review`, `reviews_per_month`

---

## 🧰 Technologies & Python Libraries Used
* **Core Runtime:** Python 3.13
* **Data Processing:** `pandas` (v2.2+), `numpy` (v2.2+)
* **Machine Learning:** `scikit-learn` (v1.9.1 — `LinearRegression`, `train_test_split`, `metrics`, `LabelEncoder`)
* **Scientific Computing:** `scipy.stats`
* **Data Visualization:** `matplotlib` (v3.10+), `seaborn` (v0.13+)
* **Interactive Notebook Environment:** Jupyter Notebook / `ipykernel`

---

## 🔬 The Seven Project Steps

### Step 1: Exploratory Data Analysis (EDA)
* Loaded raw dataset and inspected structural schemas, data types, and initial descriptive statistics.
* Examined target variable distribution: raw prices exhibited extreme right-skewness (**skew = 19.12**), spanning from \$0 to \$10,000 with a median of \$106.
* Generated distributions for room types and borough market shares, identifying Manhattan (44.3%) and Brooklyn (41.1%) as accounting for over 85% of all NYC listings.

### Step 2: Data Cleaning and Handling Missing Values
* Identified 10,052 missing values in `reviews_per_month` and verified they matched listings where `number_of_reviews == 0`. Imputed these entries with `0.0`.
* Decided to drop `last_review` due to 20.56% missing values and lack of predictive utility compared to numerical review frequencies.
* Dropped non-predictive identifiers: `id`, `name`, `host_id`, and `host_name`.
* Removed 11 erroneous records with `price == 0`.
* Verified that the original raw CSV was untouched, producing a clean DataFrame of **48,884 listings × 11 columns**.

### Step 3: Outlier Identification and Treatment
* Examined severe outliers in `price` and `minimum_nights` using boxplots and distribution curves.
* Applied a mathematically principled **95th percentile trimming strategy**:
  * `price` upper bound capped at **\$355.00** (retained listings $\in [\$10, \$355]$).
  * `minimum_nights` upper bound capped at **30 nights** (retained stays $\le 30$ nights, removing long-term leases $\ge 365$ nights).
* Result: Skewness plummeted from **19.12 to 1.14**, creating a stable dataset of **45,587 listings × 11 columns**.

### Step 4: Correlation and Feature Selection
* Applied deterministic Label Encoding to categorical attributes: `neighbourhood_group`, `neighbourhood`, and `room_type`.
* Computed Pearson correlation matrix across all 11 features against `price`.
* **Key Correlation Insights:**
  * `room_type_enc` had the strongest negative correlation with price ($r = -0.569$), confirming that private and shared rooms are significantly cheaper than entire units.
  * `longitude` exhibited strong negative correlation ($r = -0.222$), reflecting higher listing prices as one moves westward toward Manhattan.
  * Operational variables (`availability_365`, `calculated_host_listings_count`) showed weak positive correlations with price.

### Step 5: Data Splitting and Preparation
* Separated features ($X$) from target vector ($y = \text{price}$).
* Partitioned data into **80% Training ($N = 36{,}598$)** and **20% Testing ($N = 9{,}150$)** partitions using `train_test_split(..., random_state=42)`.
* Verified identical feature column alignments and statistical integrity across splits with zero data leakage.

### Step 6: Linear Regression Model Training and Evaluation
* Initialized and trained `LinearRegression()` on `X_train` and `y_train`.
* Generated test predictions on `X_test` and computed model coefficients:
  * **Intercept:** $\beta_0 \approx -29{,}464.40$
  * **`room_type_enc`:** $\beta \approx -73.88$ (Entire apartment commands an average premium of ~\$74/night over private rooms).
  * **`longitude`:** $\beta \approx -350.73$ & **`latitude`:** $\beta \approx +90.17$ (Reflects prime location premiums).

### Step 7: Residual Analysis and Interpretation
* Computed residuals ($e_i = y_i - \hat{y}_i$) across all 9,150 test instances.
* Plotted Actual vs. Predicted values against a $45^\circ$ reference line ($y = x$).
* Generated residual scatter plots and histogram diagnostics (Mean residual = **+\$0.95**, demonstrating global unbiasedness).
* Benchmarked prediction errors across 4 real-world market tiers (Budget, Economy, Mid-Scale, Premium).

---

## 📊 Actual Model Evaluation Results

Evaluation performed on held-out unseen test data ($N_{\text{test}} = 9{,}150$ listings):

| Metric | Computed Value | Description |
| :--- | :---: | :--- |
| **$R^2$ Score (Coefficient of Determination)** | **0.4492** | Explains **44.92%** of price variance in NYC Airbnb listings |
| **Mean Absolute Error (MAE)** | **\$40.06** | Average magnitude of dollar error per listing |
| **Mean Squared Error (MSE)** | **2,962.73** | Mean of squared prediction errors in $\text{USD}^2$ |
| **Root Mean Squared Error (RMSE)** | **\$54.43** | Standard deviation of unexplained price residuals |

### Market Tier Performance Breakdown:
* **Budget Listings (< \$75):** MAE = \$31.78, MAPE = 66.8% (*Systematically overpredicted due to model baseline floor*).
* **Economy Listings (\$75 – \$150):** MAE = \$31.88, MAPE = 31.8% (*Balanced error distribution*).
* **Mid-Scale Listings (\$150 – \$250):** MAE = \$33.13, MAPE = **17.5%** (*Highest relative accuracy in the model*).
* **Premium Listings (\$250 – \$355):** MAE = \$120.27, MAPE = 40.9% (*Underpredicted due to linear regression toward the mean*).

---

## 📁 Repository Structure
```
Minor_Project_2_Airbnb_Price_Prediction/
│
├── dataset/
│   └── AB_NYC_2019.csv                    # Raw NYC Airbnb dataset (48,895 rows)
│
├── notebooks/
│   └── Airbnb_Price_Prediction.ipynb      # Complete 102-cell executed Jupyter Notebook
│
├── reports/
│   └── Project_Summary_Report.md          # 1-page academic summary report
│
├── visualizations/                        # 15 high-resolution exported charts (.png)
│   ├── 01_price_distribution.png
│   ├── 02_room_type_distribution.png
│   ├── 03_borough_distribution.png
│   ├── 04_missing_values.png
│   ├── 05_price_by_borough_roomtype.png
│   ├── 06_correlation_heatmap.png
│   ├── 07_outliers_before_treatment.png
│   ├── 08_outliers_before_after_comparison.png
│   ├── 08_feature_correlation.png
│   ├── 09_linear_regression_coefficients.png
│   ├── 10_actual_vs_predicted_regression.png
│   ├── 11_actual_vs_predicted_45deg.png
│   ├── 12_residual_scatter_plot.png
│   ├── 13_residual_histogram.png
│   └── 14_error_by_price_tier.png
│
├── README.md                              # Comprehensive project documentation
└── requirements.txt                       # Project dependencies
```

---

## 🚀 Installation & Execution Guide

### 1. Clone or Download the Project
```bash
cd "d:\minor proj 2\Minor_Project_2_Airbnb_Price_Prediction"
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch and Run the Jupyter Notebook
```bash
jupyter notebook notebooks/Airbnb_Price_Prediction.ipynb
```
Once opened in your browser, select **Kernel -> Restart & Run All** to execute all 44 code cells sequentially.

---

## 💡 Final Conclusion
The Ordinary Least Squares (OLS) Multiple Linear Regression model provides a mathematically sound, interpretable, and reproducible baseline for New York City Airbnb price estimation, accounting for **44.92%** of price variance with an average error of **\$40.06**.

Key takeaways include:
* **Location and Accommodation Scale Rule NYC Pricing:** Room type and proximity to Manhattan are the primary drivers of nightly rates.
* **Linear Constraints:** Because OLS assumes constant feature contributions and regresses toward the sample mean, it naturally flattens extreme prices—overestimating budget rooms and underestimating luxury penthouses.
* **Future Work:** Future commercial implementations can improve predictive power by deploying non-linear tree ensembles (**Random Forest**, **LightGBM**, **XGBoost**) and incorporating NLP sentiment features from customer reviews.

---

## 📄 License & Attribution
* **Dataset Attribution:** Data sourced from [Inside Airbnb](http://insideairbnb.com/) under Creative Commons License.
* **Academic Use:** Developed for college AIML Minor Project 2 submission. For educational and research purposes.
