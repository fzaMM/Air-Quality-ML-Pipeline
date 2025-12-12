# Air Quality ML Pipeline

A machine learning pipeline for air quality prediction using time-series data with geographic features.

## Overview

[Describe your project objectives and business context here]
Air quality is a critical environmental and health issue. PM2.5 (particulate matter ≤ 2.5 micrometers) is particularly dangerous as these tiny particles can penetrate deep into lungs and bloodstream.
Using authentic measurement data from African cities, we'll train several models to predict PM2.5.

## Dataset Description

[Provide details about your dataset:
- Data source and collection period
- Number of records and features
- Key variables and their meanings
- Data quality notes]

The Dataset we're using is split to :

- Training data : includes 8071 observations
- Test data : includes 2783 observations
The data includes 80 features (target included).

**Key variables**

- Direct Pollutant Measurements features : nitrogendioxide_tropospheric_no2_column_number_density, carbonmonoxide_co_column_number_density, formaldehyde_tropospheric_hcho_column_number_density, sulphurdioxide_so2_column_number_density...
These gases often correlate with combustion, industrial activity, or atmospheric chemistry processes that generate PM2.5.
- Aerosol Indicators : uvaerosolindex_absorbing_aerosol_index, uvaerosollayerheight_aerosol_height...
Aerosol is directly related to particulate matter.
- Temporal/Spatial Features : city, country, site_latitude, site_longitude, date...

The data covers 4 cities : Lagos, Nairobi, Bujumbura and Kampala within a date range that goes from 2023-01-01 to 2024-02-26.
Data quality

**Missing values** (training data):

- 7 features are missing from more than 90% of the observations.
- 48 features are missing from 30% to 65% of the observations.
- 15 features are missing from less than 2% of the observations.
10 features, including temporal and spatial features and the target, are never missing.



The excessively missing values (>70%) are not very abundant (<9% of the features), so they can be dropped.
There is a possibility to handle the other missing data within each city due to the temporal dependencies where adjacent time points are correlated.

Unequal spatial coverage :

- Kampala : 61% of the data
- Nairobi : 16% of the data
- Lagos : 9% of the data
- Bujumbura : 1,3% of the data
There is a risk that the model would be biased toward Kampala's patterns and with higher uncertainty for other underrepresented cities.

## Project Structure

[Describe your project organization here]


```
AIR-QUALITY-FGH/
├── data/
│   ├── test.cvs                # test data
│   └── train.csv               # training data
├── mlruns/
├── notebooks/
│   └── air_quality.ipynb       # The exploratory notebook code
├── scripts/
│   ├── crypto_utils.py
│   ├── run_pipeline.py         # ML Pipeline
│   └── run_tests.py            # Test runner
├── src/
│   ├── pipeline/
│   │   ├── data_processor.py   # Data preprocessing module
│   │   ├── evaluator.py        # Model evaluation module
│   │   ├── feature_engineer.py # Feature engineering module
│   │   └── model_trainer.py    # Model training module
│   └── utils/
│       └── config.py           # Configuration
├── tests/                      # Pipeline tests
├── pyproject.toml              # Project configuration
└── README.md                   # Project documentation
```




## Installation

```bash
# Extract the project files
cd air_quality

# Install dependencies and package with uv
uv sync --extra dev

# Verify installation
uv run python scripts/run_tests.py --quick
```

## Usage

### Basic Pipeline

```bash
# Run basic pipeline
uv run python scripts/run_pipeline.py

# Different feature selection methods
uv run python scripts/run_pipeline.py --model linear --method rfe --n-features 15
```

### Advanced Models

[Add your advanced models usage here]

XGBoost: Industry-standard gradient boosting with optimized performance
LightGBM: Fast gradient boosting using histogram-based algorithms

Both models are ensemble methods that iteratively improve predictions,
handle missing data natively, and provide robust performance on tabular data.
MLflow Experiment Tracking

### MLflow Experiment Tracking

[Add your MLflow usage here]

## Key Findings

[Summarize your main analytical findings here:
- Key patterns discovered in the data
- Most important features for prediction
- Model performance comparisons
- Business insights and recommendations]

## Model Performance

[Document your model results:
- Performance metrics (RMSE, MAE, R²)
- Cross-validation results
- Feature importance rankings
- Comparison between different models]
### Model: linear, Selection Method: selectkbest
```
🎯 [23:56:58] RESULTS SUMMARY
├── Model: linear
├── RMSE: 34.988
├── R²: -1.976
├── Features: 15
├── Selection Method: selectkbest
├── Optimized: False
├── Execution Time: 17.0 seconds


ℹ️  Top 15 features selected by selectkbest:

 Feature        Score
1             carbonmonoxide_co_column_number_density  1543.495304
5   nitrogendioxide_tropospheric_no2_column_number...   790.580644
4           nitrogendioxide_no2_column_number_density   783.306277
6     nitrogendioxide_no2_slant_column_number_density   639.154147
14                                           location   545.865640
10                          ozone_solar_azimuth_angle   442.589616
9                  uvaerosolindex_solar_azimuth_angle   441.400153
3                  carbonmonoxide_solar_azimuth_angle   429.469927
0                  sulphurdioxide_solar_azimuth_angle   420.617939
8                    formaldehyde_solar_azimuth_angle   418.661066
7                 nitrogendioxide_solar_azimuth_angle   417.926555
12                          cloud_solar_azimuth_angle   416.751991
11                               cloud_surface_albedo   409.845674
2                      carbonmonoxide_sensor_altitude   374.145415
13                                               year   373.267510

Creating Geographic Folds
├── ℹ️  Fold distribution by city:
├── ℹ️    Fold 1: ['Kampala'] (5596 samples)
├── ℹ️    Fold 2: ['Nairobi'] (1500 samples)
├── ℹ️    Fold 3: ['Lagos'] (852 samples)
├── ℹ️    Fold 4: ['Bujumbura'] (123 samples)

ℹ️  Cross-validating LinearRegression...
ℹ️  Fold 1: RMSE=43.316, MAE=12.051, R2=-8.117
ℹ️  Fold 2: RMSE=25.208, MAE=10.349, R2=-0.019
ℹ️  Fold 3: RMSE=51.141, MAE=25.833, R2=0.062
ℹ️  Fold 4: RMSE=20.285, MAE=12.249, R2=0.170
  Average: RMSE=34.988±12.670

```
- selectkbest prioritizes features related to CO, NO2, aerosol indices, O3, Categorical features (location, year) and Solar angles.
- R2 is negative : the provided predictions are worse than predicting by the mean.
- RMSE is unstable across the folds (sd=12.670), the model depends highly on the training data.
- Linear model is too simple for this prediction problem

### Model: xgboost, Selection Method: selectkbest
```
🎯 [00:10:24] RESULTS SUMMARY
├── Model: xgboost
├── RMSE: 27.644
├── R²: 0.090
├── Features: 15
├── Selection Method: selectkbest
├── Optimized: True
├── Execution Time: 1m 45.3s

                                              year   373.26751
Creating Geographic Folds
├── ℹ️  Fold distribution by city:
├── ℹ️    Fold 1: ['Kampala'] (5596 samples)
├── ℹ️    Fold 2: ['Nairobi'] (1500 samples)
├── ℹ️    Fold 3: ['Lagos'] (852 samples)
├── ℹ️    Fold 4: ['Bujumbura'] (123 samples)

ℹ️  Cross-validating XGBRegressor...
ℹ️  Fold 1: RMSE=13.314, MAE=9.017, R2=0.139
ℹ️  Fold 2: RMSE=25.006, MAE=10.677, R2=-0.003
ℹ️  Fold 3: RMSE=52.486, MAE=25.024, R2=0.012
ℹ️  Fold 4: RMSE=19.768, MAE=11.821, R2=0.212
  Average: RMSE=27.644±14.929


```
- Better RMSE and R2, but the model is still unstable and can't distinguish between the WH0 airquality categories.

### Model: xgboost, Selection Method: rfe

```
🎯 [00:29:58] RESULTS SUMMARY
├── Model: xgboost
├── RMSE: 27.257
├── R²: 0.121
├── Features: 15
├── Selection Method: rfe
├── Optimized: True
├── Execution Time: 2m 10.3s

ℹ️  Top 15 features selected by RFE:
                                              Feature  Coefficient
0            sulphurdioxide_so2_column_number_density            1
1        sulphurdioxide_so2_column_number_density_amf            1
2      sulphurdioxide_so2_slant_column_number_density            1
3       sulphurdioxide_so2_column_number_density_15km            1
4             carbonmonoxide_co_column_number_density            1
5           nitrogendioxide_no2_column_number_density            1
6   nitrogendioxide_tropospheric_no2_column_number...            1
7   nitrogendioxide_stratospheric_no2_column_numbe...            1
8     nitrogendioxide_no2_slant_column_number_density            1
9   formaldehyde_tropospheric_hcho_column_number_d...            1
10      formaldehyde_hcho_slant_column_number_density            1
11                     ozone_o3_column_number_density            1
12                 ozone_o3_column_number_density_amf            1
13               ozone_o3_slant_column_number_density            1
14                               cloud_surface_albedo            1

ℹ️  Cross-validating XGBRegressor...
ℹ️  Fold 1: RMSE=13.161, MAE=8.867, R2=0.158
ℹ️  Fold 2: RMSE=24.956, MAE=10.797, R2=0.001
ℹ️  Fold 3: RMSE=52.388, MAE=25.035, R2=0.016
ℹ️  Fold 4: RMSE=18.524, MAE=11.679, R2=0.308
  Average: RMSE=27.257±15.098

```
The model is even more unstable and can't distinguish between the WH0 airquality categories.

### Model: lightgbm, Selection Method: rfe

```
🎯 [01:06:07] RESULTS SUMMARY
├── Model: lightgbm
├── RMSE: 27.667
├── R²: 0.083
├── Features: 15
├── Selection Method: selectkbest
├── Optimized: True
├── Execution Time: 31m 22.4s

ℹ️  Cross-validating LGBMRegressor...
ℹ️  Fold 1: RMSE=13.669, MAE=9.213, R2=0.092
ℹ️  Fold 2: RMSE=25.007, MAE=10.710, R2=-0.003
ℹ️  Fold 3: RMSE=52.408, MAE=24.722, R2=0.015
ℹ️  Fold 4: RMSE=19.582, MAE=11.783, R2=0.226
  Average: RMSE=27.667±14.837
```
### Model: lightgbm, Selection Method: rfe


```
🎯 [01:49:53] RESULTS SUMMARY
├── Model: lightgbm
├── RMSE: 27.223
├── R²: 0.114
├── Features: 15
├── Selection Method: rfe
├── Optimized: True
├── Execution Time: 34m 6.9s

  Top 15 features selected by RFE:
                                              Feature  Coefficient
0            sulphurdioxide_so2_column_number_density            1
1        sulphurdioxide_so2_column_number_density_amf            1
2      sulphurdioxide_so2_slant_column_number_density            1
3       sulphurdioxide_so2_column_number_density_15km            1
4             carbonmonoxide_co_column_number_density            1
5           nitrogendioxide_no2_column_number_density            1
6   nitrogendioxide_tropospheric_no2_column_number...            1
7   nitrogendioxide_stratospheric_no2_column_numbe...            1
8     nitrogendioxide_no2_slant_column_number_density            1
9   formaldehyde_tropospheric_hcho_column_number_d...            1
10      formaldehyde_hcho_slant_column_number_density            1
11                     ozone_o3_column_number_density            1
12                 ozone_o3_column_number_density_amf            1
13               ozone_o3_slant_column_number_density            1
14                               cloud_surface_albedo            1

ℹ️  Cross-validating LGBMRegressor...
ℹ️  Fold 1: RMSE=13.683, MAE=9.038, R2=0.090
ℹ️  Fold 2: RMSE=24.972, MAE=10.589, R2=0.000
ℹ️  Fold 3: RMSE=52.221, MAE=24.598, R2=0.022
ℹ️  Fold 4: RMSE=18.015, MAE=11.848, R2=0.345
  Average: RMSE=27.223±14.984

```
- RFE prioritizes major pollutant column densities (SO2, CO, NO2, HCHO, O3), multiple measurement variants (AMF, slant columns) and Cloud surface albedo. It is curious that no temporal-spatial features were included.

### Model: lightgbm, Selection Method: rfe, 20 features

```
🎯 [11:38:46] RESULTS SUMMARY
├── Model: lightgbm
├── RMSE: 27.442
├── R²: 0.089
├── Features: 20
├── Selection Method: rfe
├── Optimized: True
├── Execution Time: -979.5 seconds

ℹ️  Cross-validating LGBMRegressor...
ℹ️  Fold 1: RMSE=14.009, MAE=9.341, R2=0.046
ℹ️  Fold 2: RMSE=24.870, MAE=10.457, R2=0.008
ℹ️  Fold 3: RMSE=51.781, MAE=24.565, R2=0.039
ℹ️  Fold 4: RMSE=19.109, MAE=11.992, R2=0.263
  Average: RMSE=27.442±14.568

```

After testing 3 different models with several configurations and optimized hyperparameters, the best result achieved is:

R² = 0.121 (explains only 12% of PM2.5 variation)
RMSE = 27.22 ± 15.0 (wildly inconsistent predictions) Model : lightgbm optimized, 15 features 
This means the models are barely better than random guessing or predicting the average PM2.5 value for every observation. Moreover, it can't distinguish between the WH0 airquality categories.
There is a significant geographic overfitting : The model learns Kampala's patterns (over represented city) reasonably well in comparison with others.

## Methodology

[Describe your analytical approach:
- Data preprocessing steps
- Feature engineering strategy
- Model selection rationale
- Evaluation methodology]

- Data preprocessing steps : 
     - Loading the data
     - Handling missing values (forward, backward fillin + dropping excessively missing values)
     - Creating geographic folds
- Feature engineering strategy :
     - Extracting temporal features (day, month, hour...)
     - Extracting geographic features (latitude_longitude instead of latitude and longitude)
     - Encoding Categorical features (ex : location)
     - Feature selection : Statistical method (selectkbes), RFE
- Model selection :
     - Models tested : linar regression, LightGBM, XGboost
     Linear Regression as a baseline to understand if relationships are linear, XGBoost and LightGBM because they handle non-linear relationships and are robust to overfitting
- Evaluation methodology : 
     - Metrics : R2, RMSE
    R2 calculates the percentage of variance explained by the model. (the higher the better)
    RMSE calculates the route mean squared error. (The lower the better)
    The stability of the model accross the folds was also taken into account

## Authors

[Add team member names and task distribution:
- **ALAOUI-MRANI Fatima-ezzahra**: Notebook, Evaluator, MLOPS, Evaluation and business impact.
- **AJARRA Ghita**: Notebook, Model trainer, MLOPS, Evaluation and business impact.
- **SALAME Hajar**: Notebook, Feature engineering, MLOPS, Evaluation and business impact.

Example:
- **Alice Dupont**: Data preprocessing, feature engineering, model evaluation
- **Bob Martin**: Model training, hyperparameter optimization, documentation]
