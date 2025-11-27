# Customer Segmentation Using Machine Learning and Self-Organizing Maps

## Overview
This project performs customer segmentation on a marketing campaign dataset using multiple machine learning techniques, including K-Means, PCA, Agglomerative Clustering, and Self-Organizing Maps (SOM).  
The goal is to identify meaningful customer groups based on demographics, spending behavior, and engagement metrics to support targeted marketing strategies.

## 1. Data Preprocessing

### Preprocessing steps:
- Removed constant-value columns.
- Identified missing values and imputed them:
  - Numeric columns filled with mean.
  - Categorical columns filled with mode.
- Encoded categorical variables:
  - 'Education' mapped to numeric ordinal values.
  - 'Marital_Status' label encoded.
- Engineered new features:
  - 'Age' (current year minus birth year).
  - 'Customer_For_Days' (days since customer joined).
- Dropped redundant columns:
  - 'ID', 'Year_Birth', 'Dt_Customer'.
- Outlier handling:
  - Used IQR clipping for all continuous variables.
  - Replotted boxplots to verify reductions.
- Standardized data using StandardScaler before clustering.

---

## 2. K-Means Clustering (Raw Scaled Data)
- Computed WCSS for k = 1…7.
- Calculated silhouette scores for all k ≥ 2.
- Used KneeLocator to identify the elbow point.
- Trained the K-Means model using optimal cluster count and assigned labels 'Segment_KM'.
- Generated cluster summaries using the mean of all variables per cluster.
- Calculated cluster size and proportion of each segment.
- Different clusters are primarily influenced by different key variables.
- Selected the best-performing cluster group for marketing focus based on segment characteristics.
- Visualized clusters using an Age–Income scatterplot.

---

## 3. PCA Transformation and K-Means on PCA Data
- Performed PCA on the standardized dataset.
- Evaluated variance ratio and selected 12 components capturing ~80% total variance.
- Created PCA component dataset (Variable_1 … Variable_12) and appended to the main dataframe.
- Repeated WCSS and silhouette analysis using PCA component scores.
- Identified optimal cluster count with KneeLocator.
- Trained K-Means using PCA features and created label 'Segment_KM_PCA'.
- Generated PCA-based cluster summaries with mean values per segment.
- Calculated cluster sizes and proportions.
- Different PCA-based clusters are influenced by different principal components.
- Selected the best-performing PCA-based cluster group after evaluating segment characteristics.
- Visualized PCA clusters using Variable_1 vs. Variable_2 scatterplots.

---

## 4. Agglomerative Clustering (Raw Scaled Data)
- Constructed dendrograms using Ward linkage.
- Selected the number of clusters based on dendrogram threshold.
- Trained Agglomerative Clustering and assigned 'segment_HC'.
- Visualized clusters using Income vs. Age.


---

## 5. Agglomerative Clustering on PCA Data
- Built dendrograms based on PCA-transformed features.
- Selected cut-level based on dendrogram height.
- Applied Agglomerative Clustering on PCA data and created 'segment_HC_PCA'.
- Visualized PCA-based HC clusters using Variable_1 vs. Variable_2.
- 
---

## 6. Self-Organizing Maps (SOM)
- Selected behavioral and demographic variables as SOM inputs.
- Scaled inputs using MinMaxScaler.
- Performed hyperparameter optimization using Optuna:
  - SOM grid size
  - Sigma
  - Learning rate
  - Number of iterations
- Trained optimized MiniSom model.
- Visualized U-matrix (distance map) and cluster boundaries.
- Mapped customers onto SOM nodes to observe cluster structure.

---

## 7. SOM-based Anomaly Detection
- Generated SOM distance map and identified nodes exceeding a defined threshold.
- Extracted customers belonging to high-distance nodes (anomalous behavior).
- Inverse-transformed anomaly points back to original scale.
- Merged anomalies with main dataset using 'is_anomaly' column (1 = anomaly, 0 = normal).

---

## Outputs
The final dataset includes:
- Engineered features: 'Age', 'Customer_For_Days'
- PCA components: 'Variable_1' … 'Variable_12'
- Clustering outputs:
  - 'Segment_KM'
  - 'Segment_KM_PCA'
  - 'segment_HC'
  - 'segment_HC_PCA'
- SOM anomaly detection output:
  - 'is_anomaly'
