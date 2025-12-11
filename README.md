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

## Methodology

[Describe your analytical approach:
- Data preprocessing steps
- Feature engineering strategy
- Model selection rationale
- Evaluation methodology]

## Authors

[Add team member names and task distribution:
- **Student 1 Name**: [Specific tasks and contributions]
- **Student 2 Name**: [Specific tasks and contributions]

Example:
- **Alice Dupont**: Data preprocessing, feature engineering, model evaluation
- **Bob Martin**: Model training, hyperparameter optimization, documentation]
