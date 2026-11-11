# Lagos Malaria Risk Prediction Using Physiological and enviromental factors ( Climate data)

## 1. Project Overview

This project demonstrates the application of data science and machine learning techniques to malaria risk analysis using climate data from Lagos State, Nigeria.

The project examines monthly rainfall and temperature patterns between January 2015 and December 2024 and develops a Random Forest regression model to estimate malaria positivity rates using previous-month rainfall and current-month temperature.

The project was developed as part of a Data Science capstone project under the Future Tech Fellowship.

**Important data note:** The malaria outcome dataset used in this project is synthetic (simulated) data created for demonstration and model development because Lagos-specific historical malaria surveillance data was unavailable within the project timeline. Therefore, the model is a demonstration and has not been validated for real-world malaria forecasting.

## 2. Project Aim

To demonstrate how climate data and machine learning can be applied to estimate malaria positivity rates and support future malaria surveillance and public health research in Lagos State.

## 3. Project Objectives

- Examine monthly rainfall patterns in Lagos State from 2015 to 2024.
- Analyse monthly temperature variations over the study period.
- Explore the relationship between rainfall and temperature.
- Develop a Random Forest regression model using climate variables to estimate malaria positivity rates in a simulated dataset.
- Evaluate model performance using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²).
- Examine the relative importance of the model predictors.

## 4. Study Area and Period

The study focuses on Lagos State, Nigeria, using monthly climate observations covering January 2015 to December 2024.

## 5. Data Sources

### Climate Data
- **Rainfall:** Climate Hazards Group InfraRed Precipitation with Station data (CHIRPS).
- **Temperature:** NASA POWER climate data service.
- **Geographical boundary:** Lagos State administrative boundary data.

### Malaria Data
A synthetic malaria dataset containing simulated malaria tests, confirmed cases, positivity rates, and ACT treatments was generated for the modelling demonstration.

The simulated malaria outcomes must not be interpreted as actual reported malaria cases or official Lagos State surveillance statistics.

## 6. Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Rasterio
- GeoPandas
- Shapely
- Joblib
- Git and GitHub

## 7. Project Methodology

The project followed these major stages:

1. Data acquisition and extraction of rainfall and temperature observations.
2. Data cleaning, processing, and integration.
3. Exploratory Data Analysis (EDA).
4. Generation of a synthetic malaria outcome dataset for demonstration.
5. Feature engineering using previous-month rainfall.
6. Chronological training and testing split.
7. Development of a Random Forest regression model.
8. Comparison with a baseline prediction model.
9. Model evaluation and feature importance analysis.
10. Saving the trained model and prediction outputs.

### Machine Learning Configuration

The Random Forest model was developed using:

- Number of estimators: 200
- Maximum depth: 5
- Minimum samples split: 5
- Minimum samples leaf: 2
- Random state: 42

**Predictor variables:**
- Previous month's rainfall (`rainfall_lag1`)
- Current month's temperature (`temperature_c`)

**Target variable:**
- Malaria positivity rate (`malaria_positivity_rate`)

## 8. Model Performance

The Random Forest model was evaluated against a baseline model using a chronological test dataset.

| Evaluation Metric | Baseline Model | Random Forest |
|---|---:|---:|
| MAE | 6.2250 | 2.0359 |
| RMSE | 7.3855 | 2.5399 |
| R² | -0.1738 | 0.8612 |

The Random Forest model performed better than the baseline model across all three evaluation metrics on the simulated test dataset.

**Interpretation:** The R² value of 0.8612 indicates that the model explained approximately 86.12% of the variation in the simulated test-set target values. This is not equivalent to 86.12% prediction accuracy and does not establish real-world forecasting performance.

## 9. Feature Importance

The Random Forest model identified the following relative feature importance values:

| Feature | Importance |
|---|---:|
| Previous month's rainfall | 68.53% |
| Current month's temperature | 31.47% |

These values describe how the fitted model used its predictors. They should not be interpreted as causal effects of rainfall or temperature on malaria transmission.

## 10. Repository Structure

The project files are organised into data, notebooks, models, outputs, and reports.

```text
MALARIA-RISK-PREDICTION/
│
├── SRC/
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   │
│   ├── notebooks/
│   │
│   └── models/
│       └── random_forest_malaria_model.pkl
│
├── reports/
│   ├── Project_Report.docx
│   └── Project_Report.pdf
│
├── README.md
├── requirements.txt
└── .gitignore
```

The structure above describes the intended organisation. Update folder names and report filenames to match the actual files in the repository.

## 11. Installation and Usage

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate into the project directory

```bash
cd MALARIA-RISK-PREDICTION
```

### Step 3: Install the required dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

Open the relevant project notebook and execute the cells in their intended order.

### Loading the Trained Model

The saved Random Forest model can be loaded using Joblib:

```python
import joblib

model = joblib.load(
    "SRC/models/random_forest_malaria_model.pkl"
)

print("Random Forest model loaded successfully.")
```

Run this from the project root directory.

## 12. Limitations

- The malaria outcome dataset is synthetic and does not represent observed Lagos State surveillance records.
- Model performance reflects the simulated data-generating process and should not be generalised to actual malaria transmission.
- Only rainfall and temperature were used as predictors.
- Other relevant factors, including mosquito abundance, population density, sanitation, land use, access to healthcare, and intervention coverage, were not incorporated.
- The model requires validation using real, quality-assured malaria surveillance data before any operational public health application.

## 13. Recommendations and Future Improvements

Future development of this project should include:

- Obtaining verified monthly malaria surveillance data from Lagos State health authorities.
- Incorporating additional environmental, demographic, and epidemiological variables.
- Comparing other machine learning algorithms.
- Conducting external validation using independent surveillance data.
- Developing an interactive malaria risk monitoring dashboard using Power BI or another suitable visualisation platform.
- Exploring the integration of the model into public health surveillance and early-warning research.

## 14. Conclusion

This project demonstrates a data science workflow combining geospatial climate data processing, exploratory analysis, feature engineering, and machine learning.

The results show that a Random Forest model can fit and estimate malaria positivity rates within the simulated dataset. However, real-world application requires verified epidemiological data, further validation, and incorporation of additional malaria risk factors.

The project provides a foundation for further research at the intersection of medical laboratory science, epidemiology, climate data, and machine learning.

## 15. Author : 
Victor Inya

**Project:** Lagos Malaria Risk Prediction Using Physiological and environmental factors (Climate Data)

**Track:** Data Science

**Programme:** Future Tech Fellowship
