# EPL Champion Prediction Using Dynamic Bayesian Networks

## Project Overview

This project implements a **Dynamic Bayesian Network (DBN)** approach to predict English Premier League (EPL) championship winners based on historical team performance statistics. The project consists of two main components:

1. **Discrete Bayesian Network (Alhagie)** - A probabilistic graphical model that captures relationships between team characteristics, performance metrics, and championship outcomes using static inference.

2. **Hidden Markov Model (Adrian)** - A temporal model that captures sequential patterns and state transitions in team performance over time.

Together, these models provide complementary approaches to EPL champion prediction, combining static probabilistic reasoning with temporal sequence modeling.

**Key Features:**
- Predicts champion probability for individual teams based on their statistics
- Predicts top 5 most likely champions for any given year
- Uses quantile-based discretization for continuous variables
- Implements Variable Elimination algorithm for probabilistic inference
- Models temporal dynamics of team performance

---

## Contributors

- **Alhagie** - Bayesian Network developer 
- **Adrian** - Hidden Markov Model developer

---

## Project Structure

### Folders

- **`Alhagie/`** - Contains the Bayesian Network implementation for EPL champion prediction
  - `train_bayesian_network.py` - Training script that builds the Bayesian Network model from historical EPL data (2014-2024), performs discretization, defines network structure, and saves the trained model
  - `predict_champion.py` - Prediction script for individual teams that loads the trained model, accepts team statistics as input, discretizes values, and returns the probability of becoming champion
  - `predict_top5_any_year.py` - Batch prediction script that evaluates all teams for a given year, calculates average statistics from historical data, ranks teams by champion probability, and displays the top 5 most likely champions
  - `trained_bayesian_model.pkl` - Serialized trained model file containing the Bayesian Network structure, learned parameters, inference engine, and preprocessing data (created after running `train_bayesian_network.py`)
  - `README_PREDICTION.md` - Quick reference guide for command-line usage examples of the prediction scripts

- **`Adrian/`** - Contains the Hidden Markov Model implementation for EPL champion prediction
  - `HMM.ipynb` - Jupyter notebook containing the HMM implementation (to be documented by Adrian)

- **`data/`** - Contains the EPL dataset
  - `epl data 2014-2024.csv` - Historical EPL data from 2014-2024 used for training both models

- **`eda.ipynb`** - Jupyter notebook containing exploratory data analysis of the EPL dataset

---

## Installation and Setup

### Required Libraries

Install the following Python packages using pip:

```bash
pip install pandas numpy pgmpy scikit-learn hmmlearn
```

**Library Details:**
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computations
- **pgmpy** - Probabilistic Graphical Models library for Bayesian Networks
- **scikit-learn** - Machine learning utilities (used for train_test_split)
- **hmmlearn** - Hidden Markov Models library (for Adrian's HMM component)

### Data Requirements

The project requires the EPL dataset file located at:
```
data/epl data 2014-2024.csv
```

Ensure this file exists in the `data` folder before running any scripts.

---

## Compiling and Running

## Part 1: Bayesian Network Component (Alhagie)

### Step 1: Train the Bayesian Network Model

Navigate to the `Alhagie` folder and train the Bayesian Network model using historical data:

```bash
cd Alhagie
python train_bayesian_network.py
```

**What this does:**
- Loads EPL data from 2014-2024
- Creates binary target variable (Champion = 1 if Position == 1)
- Discretizes continuous variables (Points, Goals, GD, etc.) into Low/Medium/High categories
- Defines network structure with 10 nodes and 12 edges
- Trains model using Maximum Likelihood Estimation
- Saves model to `trained_bayesian_model.pkl`

**Expected Output:**
- Training progress messages
- Model statistics (nodes, edges, CPDs)
- Confirmation that model is saved

**Note:** This step only needs to be run once, or when you want to retrain the model with new data.

### Step 2: Make Predictions with Bayesian Network

#### Option A: Predict for a Single Team

Predict champion probability for a specific team:

```bash
# Current year prediction (default)
python predict_champion.py --team "Liverpool" --points 99 --gd 52 --goals_for 85 --last_yr_position 2 --team_value 1000

# Next year prediction
python predict_champion.py --team "Liverpool" --points 95 --gd 50 --goals_for 88 --last_yr_position 3 --team_value 1000 --type next
```

**Required Arguments:**
- `--points`: Total points (int/float)
- `--gd`: Goal difference (int/float)
- `--goals_for`: Goals scored (int/float)
- `--last_yr_position`: Last year's position (1-20, int)
- `--team_value`: Team market value (float)

**Optional Arguments:**
- `--team`: Team name (for display purposes)
- `--goals_against`: Goals conceded
- `--shots_on_target`: Shots on target
- `--num_injuries`: Number of injuries
- `--wins`: Number of wins
- `--draws`: Number of draws
- `--losses`: Number of losses
- `--type`: Prediction type - `current` (default) or `next`
- `--model`: Path to model file (default: `trained_bayesian_model.pkl`)

#### Option B: Predict Top 5 Champions for Any Year

Predict the top 5 most likely champions for a given year:

```bash
# Predict for 2025
python predict_top5_any_year.py --year 2025

# Predict for 2018 (for validation)
python predict_top5_any_year.py --year 2018

# Save full results to CSV
python predict_top5_any_year.py --year 2025 --save predictions_2025.csv
```

**Arguments:**
- `--year`: Year to predict for (int, e.g., 2018, 2019, 2025)
- `--model`: Path to model file (default: `trained_bayesian_model.pkl`)
- `--save`: Optional CSV filename to save full results

**How Top-5 Predictions Work:**
- Calculates average statistics for each team from all historical data (2014 to year-1)
- Uses the previous year's position as `Last_Yr_Position`
- Predicts probability for each team using the Bayesian Network
- Ranks teams by probability and displays top 5 with normalized probabilities

---

## Part 2: Hidden Markov Model Component (Adrian)

*This section will be completed by Adrian. Please add documentation for:*
- *How to train the HMM model*
- *How to run predictions*
- *Input arguments and parameters*
- *Expected outputs and results*

---

## Results and Outputs

## Bayesian Network Results (Alhagie)

### Model Training Output

**Location:** `Alhagie/trained_bayesian_model.pkl`

**Contents:**
- Trained Bayesian Network model
- Variable Elimination inference engine
- Original training data (for quantile calculations)
- Network structure (edges)
- List of continuous variables

**Usage:** This file is automatically loaded by prediction scripts.

### Prediction Outputs

#### Single Team Prediction (`predict_champion.py`)

**Console Output:**
- Team name
- Prediction type (Current Year or Next Year)
- Champion probability (as decimal and percentage)
- Evidence used (discretized values)

**Example Output:**
```
============================================================
EPL CHAMPION PREDICTION - CURRENT YEAR
============================================================

Team: Liverpool
Prediction Type: CURRENT YEAR

Champion Probability: 0.2692 (26.92%)

Evidence used (discretized values):
  Points_Disc: High
  GD_Disc: High
  Goals_For_Disc: Medium
  Last_Yr_Position_Disc: Top4
  Team_Value_Disc: High
```

**Return Value:** Dictionary with:
- `team_name`: Team name
- `probability`: Probability (0.0 to 1.0)
- `probability_percent`: Probability as percentage
- `evidence_used`: Discretized evidence dictionary
- `prediction_type`: 'current' or 'next'
- `error`: Error message if prediction failed

#### Top 5 Prediction (`predict_top5_any_year.py`)

**Console Output:**
- Top 5 teams ranked by champion probability
- Normalized probabilities (sum to 100%)
- Detailed statistics table showing:
  - Normalized probability percentage
  - Raw probability percentage
  - Average points, goal difference, goals from historical data
  - Previous year's position

**Example Output:**
```
============================================================
TOP 5 PREDICTED CHAMPIONS FOR 2025
============================================================

Manchester City - 28.5%
Liverpool - 24.3%
Arsenal - 18.7%
Chelsea - 15.2%
Tottenham - 13.3%

============================================================

Detailed Information (Based on Historical Average Statistics):
------------------------------------------------------------
Team            Normalized_%  Raw_%  Points_Avg  GD_Avg  Goals_Avg  Pos_Prev
Manchester City        28.5   28.5       89.2    52.3       85.1         1
Liverpool              24.3   24.3       87.5    48.7       82.3         2
...
```

**CSV Output (if `--save` is used):**
- Full results for all teams
- Columns: Team, Probability, Probability_%, Probability_Normalized, Probability_Normalized_%, Points_Avg, GD_Avg, Goals_For_Avg, Position_Previous, Team_Value_Avg
- Sorted by probability (descending)

**Location:** Specified filename (e.g., `Alhagie/predictions_2025.csv`)

### Interpreting Bayesian Network Results

**Probability Values:**
- **0.0 - 0.3 (0% - 30%)**: Low probability of becoming champion
- **0.3 - 0.5 (30% - 50%)**: Moderate probability
- **0.5 - 1.0 (50% - 100%)**: High probability

**Normalized Probabilities (Top 5):**
- Normalized probabilities sum to 100% and represent relative chances among the top 5 teams
- Raw probabilities are independent predictions and may sum to more or less than 100%

**Evidence Values:**
- **Low/Medium/High**: Discretized categories based on quantile thresholds from training data
- **Top4/MidTable/Bottom**: Position categories (Top4: positions 1-4, MidTable: 5-10, Bottom: 11-20)

---

## Hidden Markov Model Results (Adrian)

*This section will be completed by Adrian. Please add documentation for:*
- *Location of model outputs*
- *Format of prediction results*
- *How to interpret HMM outputs*
- *Comparison with Bayesian Network results*

---

## Model Architecture

## Bayesian Network Architecture (Alhagie)

### Network Structure

- **Nodes:** 10 variables
  - Champion (target, binary: 0 or 1)
  - Points_Disc, Goals_For_Disc, Goals_Against_Disc, GD_Disc
  - Team_Value_Disc, Last_Yr_Position_Disc
  - W_Disc, D_Disc, L_Disc

- **Edges:** 12 directed edges representing causal relationships
  - Team characteristics → Performance metrics
  - Performance metrics → Goal difference
  - Performance metrics → Points
  - Points, GD, Goals_For, Last_Yr_Position → Champion

### Discretization

- **Continuous Variables:** Quantile-based binning into 3 categories
  - Low: ≤ 33rd percentile
  - Medium: 33rd - 67th percentile
  - High: > 67th percentile

- **Position Variable:** Fixed bins
  - Top4: Positions 1-4
  - MidTable: Positions 5-10
  - Bottom: Positions 11-20

### Training Method

- **Algorithm:** Maximum Likelihood Estimation (MLE)
- **Inference:** Variable Elimination
- **Data Split:** 80% training, 20% test (stratified by Champion)

---

## Hidden Markov Model Architecture (Adrian)

*This section will be completed by Adrian. Please add documentation for:*
- *HMM structure (states, observations, transitions)*
- *Training methodology*
- *Inference algorithm*
- *Model parameters*

---

