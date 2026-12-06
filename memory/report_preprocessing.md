---
name: report-preprocessing
description: Dataset and preprocessing analysis
metadata:
  type: project
---
# Dataset and Preprocessing Analysis

## Dataset Characteristics

- **Rows:** 10,000 customer records
- **Columns:** 14 original columns
  - Identifier columns: RowNumber, CustomerId, Surname (dropped before modeling)
  - Demographics: CreditScore (int), Geography (categorical: France/Germany/Spain), Gender (categorical: Male/Female)
  - Financials: Age (int), Tenure (int), Balance (float), NumOfProducts (int), HasCrCard (int), IsActiveMember (int), EstimatedSalary (float)
  - Target: Exited (binary: 0=Not Churn, 1=Churn)

## Class Imbalance

- Exited=0 (Not Churn): 7,963 customers (79.63%)
- Exited=1 (Churn): 2,037 customers (20.37%)
- **Significant class imbalance** — churn event rate ~20%

## Missing Values

- **Zero missing values** across all 14 columns (churn_data.isnull().sum() = 0 for all columns)

## Outlier Analysis

| Feature | Outlier Count | Percentage |
|---------|--------------|------------|
| CreditScore | 15 | 0.15% |
| Age | 359 | 3.59% |
| Tenure | 0 | 0.00% |
| Balance | 0 | 0.00% |
| NumOfProducts | 60 | 0.60% |
| HasCrCard | 0 | 0.00% |
| IsActiveMember | 0 | 0.00% |
| EstimatedSalary | 0 | 0.00% |

**Key findings:**
- Age has notable outliers (359 records, 3.59%) spanning ages 63-92
- NumOfProducts has 60 outliers (all values=4, the max category)
- CreditScore outliers are minimal (15 records outside 383-919 range)
- No scaling-induced outliers for Balance or HasCrCard/IsActiveMember

## Categorical Feature Analysis

| Feature | Categories | Distribution |
|---------|-----------|-------------|
| Geography | 3 (France, Germany, Spain) | France: 5,014; Germany: 2,509; Spain: 2,477 |
| Gender | 2 (Male, Female) | Male: 5,457; Female: 4,543 |

**Geography vs Churn relationship:**
- France: 16.15% churn rate
- Germany: 32.44% churn rate **(highest)**
- Spain: 16.67% churn rate

**Gender vs Churn relationship:**
- Female: 25.07% churn rate
- Male: 16.46% churn rate

## Preprocessing Choices

### Feature and Target Separation
- Dropped: RowNumber, CustomerId, Surname (as documented)
- Features: 10 columns after dropping identifiers + target

### Encoding: One-Hot Encoding (Geo + Gender)
- Method: `pd.get_dummies()` with `drop_first=True` OR `OneHotEncoder(drop="first", handle_unknown="ignore")`
- Geography: 3 categories → 2 binary features (Geography_Germany, Geography_Spain)
- Gender: 2 categories → 1 binary feature (Gender_Male)
- **Total encoded features:** 11 (8 numeric + 3 encoded categorical)

### Scaling
- **StandardScaler** applied to all 8 numeric features: CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- **Median imputation** for missing numerical values (though dataset has 0 missing values)
- **OneHotEncoder** with `drop="first"` and `handle_unknown="ignore"` for categorical features

### Pipeline Order
1. Impute (median for numeric, most_frequent for categorical)
2. Scale (StandardScaler for numeric)
3. Encode (OneHotEncoder for categorical)
4. SMOTE (oversampling - applied AFTER preprocessing inside pipeline)
5. Classifier

### Critical Preprocessing Issues

1. **SMOTE applied AFTER preprocessing but the pipeline structure needs verification** - need to confirm SMOTE is inside the training pipeline only, not before train/test split
2. **All 8 numeric features scaled** - appropriate for Logistic Regression but Decision Tree/Random Forest don't require scaling; including it is harmless but unnecessary
3. **One-hot encoding with drop_first** avoids multicollinearity but creates sparse features
4. **handle_unknown="ignore"** allows unseen categories in production, but the Streamlit app must use the same encoder