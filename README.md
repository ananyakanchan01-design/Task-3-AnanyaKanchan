# Customer Segmentation Using Unsupervised Learning

## DecodeLabs – Data Science Internship | Project 3

### Project Overview

This project focuses on customer segmentation using **Unsupervised Machine Learning** techniques. The objective is to identify distinct customer groups based on purchasing behaviour, spending patterns, demographics, and campaign interactions.

Using Exploratory Data Analysis (EDA), Feature Engineering, Principal Component Analysis (PCA), and K-Means Clustering, this project transforms raw customer data into meaningful segments that can support data-driven marketing and business decisions.

### Objectives

- Perform data cleaning and preprocessing.
- Explore customer demographics and purchasing behaviour.
- Handle missing values and outliers.
- Create meaningful features for customer analysis.
- Apply dimensionality reduction using PCA.
- Implement K-Means clustering.
- Evaluate clustering performance using the Elbow Method and Silhouette Score.
- Identify customer segments and develop business-oriented customer personas.

### Dataset

**Customer Personality Analysis**

Source: [Kaggle – Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)

The dataset contains customer demographics, income, product spending, purchase channels, and marketing campaign responses.

### Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib

### Project Workflow

**1. Data Understanding**

- Loaded and examined the dataset.
- Analysed data types, dimensions, missing values, and duplicates.

**2. Data Cleaning & Preprocessing**

- Handled missing income values using median imputation.
- Converted customer registration dates into datetime format.
- Removed duplicate records.
- Treated outliers using percentile-based clipping.

**3. Feature Engineering**
Created additional features, including:

- Age
- Customer Tenure
- Total Spending
- Total Purchases
- Family with Kids
- Total Campaigns Accepted

**4. Exploratory Data Analysis**

- Analysed income and spending distributions.
- Examined education-level distribution.
- Studied correlations between numerical features.
- Generated visualizations to understand customer behaviour.

**5. Feature Scaling**
Applied StandardScaler to standardize numerical features before clustering.

**6. Dimensionality Reduction**
Used Principal Component Analysis (PCA) to:

- Reduce feature dimensions.
- Visualize customer data in 2D and 3D.
- Examine explained variance.

**7. Customer Clustering**
Implemented K-Means clustering and evaluated different cluster counts using:

- Elbow Method
- Silhouette Score

**8. Customer Profiling**
Analysed cluster characteristics and developed customer personas based on spending, income, and purchasing behaviour.

### Visualizations

The project generates visualizations for:

- Income Distribution
- Spending Distribution
- Education Distribution
- Correlation Heatmap
- PCA Explained Variance
- PCA 2D and 3D Visualization
- Elbow Method
- Silhouette Score
- Customer Clusters
- Cluster Spending Comparison
- Cluster Distribution

### Project Structure

```text
task3decodelabs/
│
├── data/
│   └── marketing_campaign.csv
│
├── notebooks/
│   └── eda_analysis.py
│
├── outputs/
│   ├── plots/
│   ├── models/
│   ├── cleaned_customer_data.csv
│   ├── scaled_customer_features.csv
│   ├── pca_2d_results.csv
│   ├── pca_3d_results.csv
│   ├── customer_segments.csv
│   ├── customer_persona_profiles.csv
│   └── model_evaluation.csv
│
├── requirements.txt
└── README.md
```

### How to Run the Project

**1. Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/task3decodelabs.git
```

**2. Navigate to the project directory**

```bash
cd task3decodelabs
```

**3. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the project**

```bash
python notebooks/eda_analysis.py
```

The generated datasets, visualizations, and trained models will be saved in the `outputs/` directory.

### Key Learning Outcomes

- Practical understanding of unsupervised machine learning.
- Experience with data preprocessing and feature engineering.
- Hands-on implementation of PCA and K-Means clustering.
- Understanding cluster evaluation techniques.
- Ability to interpret customer behaviour and derive business insights.
- Experience building an end-to-end data science workflow.

### Conclusion

This project demonstrates how unsupervised machine learning can be used to discover meaningful customer segments from raw business data. The resulting clusters and customer personas can help businesses understand purchasing behaviour, improve customer targeting, and develop more effective marketing strategies.

### Author

**Ananya Harish Kanchan**

B.E. Information Technology | Data Science | Data Analytics&#x20;

---

*Developed as part of the DecodeLabs Data Science Internship – Project 3.*
