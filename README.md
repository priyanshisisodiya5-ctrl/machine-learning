# Machine Learning

Repository for Machine Learning class notes, practical implementations, datasets, and end-to-end experiments.

---

## 📓 Notebooks

- **[Class 1: Statistics & Dataset Creation](class-1.ipynb)**
  - Dataset generation using `numpy.linspace`
  - Statistical measures (mean, median, mode, variance, standard deviation) using `statistics` & `numpy`
  - Exploratory data analysis and manipulation with `pandas`

- **[Class 2: Correlation Analysis & Feature Scaling](class-2.ipynb)**
  - Correlation matrix computation and visualization using Seaborn (`tips` dataset)
  - Feature transformation & scaling techniques (`MinMaxScaler`, `StandardScaler`)

- **[Class 3: Categorical Encoding & Missing Value Imputation](class-3.ipynb)**
  - Categorical feature encoding (`LabelEncoder`, `OneHotEncoder`)
  - Non-linear transformations (`FunctionTransformer`, `PowerTransformer`)
  - Missing value handling and imputation using `SimpleImputer`

- **[Class 4: Outlier Detection & Column Transformers](class-4.ipynb)**
  - Outlier detection and visualization (Z-score method, IQR technique, boxplots)
  - Advanced feature preprocessing using `ColumnTransformer` (combining scaling and encoding)

- **[Class 5: Introduction to Linear Regression](class-5.ipynb)**
  - Simple Linear Regression implementation using `sklearn.linear_model.LinearRegression`
  - Model fitting, slope coefficient (`m`), intercept (`c`), predictions, and best-fit regression line visualization

- **[Class 6: Linear Regression & Evaluation Metrics](class-6.ipynb)**
  - Regression evaluation metrics: Mean Squared Error (MSE), Mean Absolute Error (MAE), and Maximum Error (`max_error`)
  - Prediction accuracy and residual error evaluation

- **[Class 7: Multiple Linear Regression with Gradient Descent from Scratch](class-7.ipynb)**
  - Gradient Descent algorithm built from scratch using NumPy
  - Epoch-wise weight updates ($w_1, w_2$) and bias update ($b$) using partial derivatives
  - Cost function (MSE) convergence tracking across epochs

- **[Class 8: Multicollinearity, VIF & Statsmodels Analysis](class-8.ipynb)**
  - Detecting multicollinearity using Variance Inflation Factor (VIF) via `statsmodels`
  - Statistical linear regression analysis using `statsmodels.api` (OLS summary, p-values, and feature selection)

- **[Class 10: Logistic Regression, Hyperparameter Tuning & ROC Analysis](class-10.ipynb)**
  - Binary classification modeling with `LogisticRegression`
  - Hyperparameter tuning and model optimization using `GridSearchCV`
  - Model evaluation: Confusion Matrix, Classification Report (Precision, Recall, F1-Score)
  - Receiver Operating Characteristic (ROC) curve analysis and threshold evaluation

- **[Class 11: End-to-End Loan Prediction Pipeline & Model Serialization](class-11.ipynb)**
  - Complete data cleaning, preprocessing, and exploratory data analysis on the loan dataset
  - Feature encoding, scaling, train-test splitting, and Logistic Regression model training
  - Model persistence and deployment preparation via `joblib` (`logistic_regression.pkl`)

- **[Class 12: K-Nearest Neighbors (KNN) & Cross-Validation](class-12.ipynb)**
  - Supervised classification using `KNeighborsClassifier`
  - Hyperparameter tuning across neighbor counts (`k`) and weighting schemes
  - Model validation using `StratifiedKFold` cross-validation and `cross_val_score`

- **[Class 13: Imbalanced Dataset Sampling & Data Leakage](class-13.ipynb)**
  - Handling imbalanced datasets using `imblearn` (`RandomUnderSampler`, `RandomOverSampler`, `SMOTE`, `ADASYN`, `TomekLinks`, `NearMiss`)
  - Understanding Data Leakage (scaling leakage and imputation leakage) and prevention strategies

- **[Class 14: EDA, Skewness Analysis & Box-Cox Transformation](class-14.ipynb)**
  - Exploratory data analysis on the Wholesale Customers dataset (distributions, pie charts, grouped aggregations, and correlation heatmap)
  - Analyzing feature skewness with histograms/KDE plots and normalizing distributions via `PowerTransformer(method='box-cox')`
  - Setup for `GaussianNB` classification and evaluation metrics

- **[Class 15: Support Vector Machine (SVC) & Hyperparameter Tuning](class-15.ipynb)**
  - Multi-class classification on the Iris dataset using `SVC` (`decision_function_shape='ovr'`) and `LabelEncoder`
  - Hyperparameter tuning with `GridSearchCV` (`cv=5`) across `C`, `kernel` (`linear`, `rbf`, `sigmoid`), and `gamma` (`auto`, `scale`)

- **[Class 16: Product Sales EDA, RBF SVM Pipeline & Decision Tree Concepts](class-16.ipynb)**
  - Comprehensive EDA on the Product Sales dataset (pie charts, bar plots, boxplots, variance spread, and scatter plots across categories)
  - Multi-class classification pipeline (`StandardScaler` + `SVC` with RBF kernel)
  - Decision Tree fundamentals: Entropy, Gini Index, and Information Gain (`DecisionTreeClassifier`)

- **[Class 17: Decision Tree Classifier & Tree Theory](class17.ipynb)**
  - Detailed notes on Decision Tree mechanics: Entropy, Gini Index, Information Gain, splitting workflow, and Pruning
  - Implementation of `DecisionTreeClassifier` (`splitter='random'`) on the Titanic dataset

---

## 📂 Datasets & Models

- **[`bikes.csv`](bikes.csv)** - Dataset of used bikes with specifications, mileage, power, and pricing.
- **[`Loan_default.csv`](Loan_default.csv)** - Comprehensive loan default prediction dataset.
- **[`cleaned_loan_dataset.csv`](cleaned_loan_dataset.csv)** - Cleaned and preprocessed dataset for loan eligibility prediction.
- **[`train_u6lujuX_CVtuZ9i.csv`](train_u6lujuX_CVtuZ9i.csv)** - Training dataset for loan prediction.
- **[`test_Y3wMUE5_7gLdaTN.csv`](test_Y3wMUE5_7gLdaTN.csv)** - Testing dataset for loan prediction.
- **[`Wholesale customers data.csv`](Wholesale%20customers%20data.csv)** - Wholesale customers annual spending dataset across product categories.
- **[`dynamic_supply_chain_logistics_dataset.csv`](dynamic_supply_chain_logistics_dataset.csv)** - Supply chain logistics dataset with port congestion, operational metrics, and risk classification.
- **[`logistic_regression.pkl`](logistic_regression.pkl)** - Serialized, pre-trained Logistic Regression model saved with `joblib`.
- **[`gb.pkl`](gb.pkl)** - Serialized, pre-trained Gaussian Naive Bayes (`GaussianNB`) model.

---

*Maintained by [priyanshisisodiya5-ctrl](https://github.com/priyanshisisodiya5-ctrl)*
