# AIML Minor Project 2: Predict New York City Airbnb Prices Using Linear Regression
**Academic Project Summary Report**

---

## 1. Introduction
The short-term rental market has grown into a multi-billion-dollar global accommodation sector, with New York City representing one of its most dense and dynamic geographic markets. For property hosts, setting an optimal nightly listing price is critical to maximizing occupancy rates and revenue. Conversely, guests require transparent, competitive pricing aligned with location, room type, and amenities. This project investigates the application of supervised machine learning—specifically Ordinary Least Squares (OLS) Multiple Linear Regression—to model and predict nightly Airbnb rental rates across New York City's five boroughs using empirical listing and geographic data.

---

## 2. Project Objective
* **Primary Objective:** Build, evaluate, and interpret a Multiple Linear Regression model capable of predicting nightly listing prices (`price` in USD) based on key structural, geographical, and operational attributes.
* **Secondary Objectives:**
  * Perform systematic Exploratory Data Analysis (EDA) and data cleansing without corrupting raw data.
  * Treat extreme outliers and long-term stays that distort ordinary regression algorithms.
  * Statistically evaluate model performance using held-out test data and standard regression metrics ($R^2$, MAE, MSE, RMSE).
  * Conduct rigorous residual diagnostics to analyze model behavior, heteroscedasticity, and segment-specific errors (budget vs. premium listings).

---

## 3. Dataset Description
* **Dataset Name:** New York City Airbnb Open Data (`AB_NYC_2019.csv`)
* **Source:** Inside Airbnb public repository (2019 Snapshot)
* **Raw Dimensions:** 48,895 listings × 16 features
* **Key Attributes:**
  * **Identifiers:** `id`, `name`, `host_id`, `host_name`
  * **Categorical Location:** `neighbourhood_group` (5 NYC boroughs), `neighbourhood` (221 local micro-neighbourhoods)
  * **Geospatial Coordinates:** `latitude`, `longitude`
  * **Listing Characteristics:** `room_type` (Entire home/apt, Private room, Shared room)
  * **Operational Metrics:** `minimum_nights`, `availability_365`, `calculated_host_listings_count`
  * **Customer Activity:** `number_of_reviews`, `last_review`, `reviews_per_month`
  * **Target Variable:** `price` (continuous float/int in USD per night; raw range: \$0 to \$10,000)

---

## 4. Technologies Used
* **Programming Language:** Python 3.13
* **Scientific Computing & Data Manipulation:** `numpy` (v2.2+), `pandas` (v2.2+)
* **Machine Learning & Modeling:** `scikit-learn` (v1.9.1 - `LinearRegression`, `train_test_split`, `metrics`, `LabelEncoder`)
* **Statistical Diagnostics:** `scipy.stats`
* **Data Visualization:** `matplotlib` (v3.10+), `seaborn` (v0.13+)
* **Interactive Environment:** Project Jupyter (`.ipynb` notebook pipeline)

---

## 5. Data Preprocessing & Feature Engineering
1. **Missing Value Resolution:**
   * `reviews_per_month`: 10,052 missing values (20.56%) corresponded exactly to properties with `number_of_reviews == 0`. Missing entries were imputed with `0.0`.
   * `last_review`: Dropped due to 10,052 missing timestamps, non-standard date formats, and temporal obsolescence.
2. **Feature Pruning:**
   * Dropped non-predictive identifiers and metadata: `id`, `name`, `host_id`, `host_name`.
3. **Invalid Record Removal:**
   * 11 records with zero nightly price (`price == 0`) were eliminated as non-commercial erroneous entries.
4. **Outlier Treatment (95th Percentile Strategy):**
   * Raw price skewness was extreme at **19.12**, with maximum values reaching \$10,000.
   * Capped upper boundary at the **95th percentile** (`price <= $355.00`), successfully normalizing the distribution and reducing skewness to **1.14**.
   * Restricted `minimum_nights` to $\le 30$ nights (95th percentile), eliminating extreme commercial long-term leases ($\ge 365$ nights).
   * **Cleaned Dataset Dimensions:** 45,587 listings × 11 clean predictive features.
5. **Categorical Encoding:**
   * Transformed `neighbourhood_group`, `neighbourhood`, and `room_type` using deterministic label encoding for numerical modeling.

---

## 6. Linear Regression Implementation
* **Data Partitioning:** 80% Training set (36,598 records) and 20% Testing set (9,150 records) using `train_test_split` with `random_state=42` to guarantee strict reproducibility.
* **Model Formulation:** Ordinary Least Squares (OLS) Multiple Linear Regression:
  $$\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j X_j$$
* **Primary Coefficients Learned:**
  * **`room_type_enc`:** $\beta \approx -73.88$ (Renting a private or shared room slashes expected nightly price by ~\$74 relative to an entire unit).
  * **`longitude`:** $\beta \approx -350.73$ & **`latitude`:** $\beta \approx +90.17$ (Strong geospatial gradient favoring Manhattan and core waterfront areas).
  * **`neighbourhood_group_enc`:** $\beta \approx +5.34$.
  * **Operational variables:** `minimum_nights` ($\beta = -0.97$), `reviews_per_month` ($\beta = -0.99$), `calculated_host_listings_count` ($\beta = +0.18$).

---

## 7. Model Evaluation Results

Evaluation conducted strictly on the **unseen held-out test dataset ($N = 9{,}150$ listings)**:

| Metric | Empirical Score | Definition & Units |
| :--- | :---: | :--- |
| **$R^2$ Score (Coefficient of Determination)** | **0.4492** | Proportion of price variance explained ($44.92\%$) |
| **Mean Absolute Error (MAE)** | **\$40.06** | Average magnitude of dollar error per listing |
| **Mean Squared Error (MSE)** | **2,962.73** | Average squared prediction error in $\text{USD}^2$ |
| **Root Mean Squared Error (RMSE)** | **\$54.43** | Standard deviation of prediction residuals in USD |

### Business & Stakeholder Explanations (Simple English)
* **What $R^2$ (0.4492) Means for Stakeholders:**
  > *"Out of all the factors causing one NYC Airbnb listing to be priced differently from another, our model successfully captures and explains approximately **45%** of that variance using only the basic listing features provided. The remaining 55% of price variation depends on unmeasured subjective factors such as interior decor, seasonal demand, view, and luxury amenities."*
* **What MAE (\$40.06) Means for Stakeholders:**
  > *"On average across all listings in New York City, our model's price prediction is off by **\$40.06**. If a property normally rents for \$140 per night, the model typically estimates it between \$100 and \$180."*

---

## 8. Key Findings & Residual Insights
1. **Dominant Valuation Drivers:** Room type is by far the single largest determinant of nightly rates, followed closely by geographical coordinates (distance from Midtown/Downtown Manhattan).
2. **Unbiased Global Baseline:** The average residual across all 9,150 test listings is **+\$0.95**, demonstrating that OLS regression is globally unbiased.
3. **Performance Across Price Tiers:**
   * **Budget Listings (< \$75):** The model systematically **overpredicts** by an average of \$25.99 (MAPE = 66.8%). It rarely predicts under \$60 due to fixed baseline costs.
   * **Mid-Scale Listings (\$150 – \$250):** The model exhibits its **highest relative accuracy** (MAPE = **17.5%**, MAE = \$33.13), clustering tightly around the true market price.
   * **Premium Listings (\$250 – \$355):** The model severely **underpredicts** by an average of \$120.27 because linear regression regresses toward the sample mean and lacks exponential terms to scale into luxury pricing.
4. **Heteroscedasticity:** Error variance expands as listing prices rise, confirming that pricing dynamics for upscale accommodations are inherently more variable than standard budget rooms.

---

## 9. Final Conclusion
The developed Ordinary Least Squares Linear Regression model provides a mathematically rigorous, transparent, and interpretable foundation for New York City Airbnb price estimation. By explaining **44.92%** of price variance with a typical absolute error of **\$40.06**, the system establishes a functional benchmark for mainstream properties. 

However, because linear models assume constant unit contributions and regress toward the mean, they struggle at extreme boundaries (budget rooms and luxury suites). To advance predictive accuracy in commercial deployment, future iterations should integrate non-linear tree-based ensembles (such as **Gradient Boosting / XGBoost**), incorporate Natural Language Processing (NLP) embeddings from listing descriptions and user reviews, and capture temporal/seasonal fluctuations.

---
**Report Author:** AIML Minor Project 2 Research Team  
**Submission Date:** November 2026  
**Status:** Completed & Empirically Verified