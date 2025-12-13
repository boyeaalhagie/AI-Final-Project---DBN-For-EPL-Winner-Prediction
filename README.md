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
  - `HMM.ipynb` - Jupyter notebook containing the HMM implementation 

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

### Overview

The Hidden Markov Model (HMM) is implemented as a Jupyter notebook that trains a temporal model to predict EPL championship winners. Unlike the Bayesian Network which uses static statistics, the HMM captures the temporal dynamics of team performance across multiple seasons, modeling how teams transition between hidden performance states over time.

### Step 1: Open and Run the HMM Notebook

Navigate to the `Adrian` folder and open the Jupyter notebook:

```bash
cd Adrian
jupyter notebook HMM.ipynb
```

### Step 2: Train the HMM Model

The HMM notebook executes all steps sequentially.

**What the training process does:**

1. **Data Loading and Preprocessing**
   - Loads EPL data from 2014-2024
   - Creates binary target variable (`Won_col`: 1 if Position == 1)
   - Sorts data by Team and Season to create temporal sequences

2. **Feature Engineering**
   - Selects 7 features: Wins (W), Draws (D), Losses (L), Goal Difference (GD), Points, Position, Team_Value
   - Builds temporal sequences for each team across all seasons
   - Standardizes features using StandardScaler (zero mean, unit variance)

3. **HMM Training**
   - Trains a 4-state Gaussian HMM using the Baum-Welch algorithm
   - Learns transition matrix (how teams move between performance states)
   - Learns emission distributions (what feature values characterize each state)
   - Uses diagonal covariance for numerical stability
   - Maximum 1000 iterations for convergence

4. **State-to-Outcome Mapping**
   - Computes posterior state probabilities using Forward-Backward algorithm
   - Estimates P(Championship | Hidden State) through weighted counting
   - Applies Laplace smoothing (α=0.01) to avoid zero probabilities

**Expected Output:**
- Training progress and convergence messages
- HMM model with learned parameters (transition matrix, state means, covariances)
- State-to-championship probability mapping
- Model is stored in memory (not saved to disk)


### Step 3: Make Predictions with HMM

The notebook includes three prediction modes:

#### Mode A: Predict for Specific Teams (Interactive)

The notebook cell tests predictions for multiple teams from the 2024 season:

```python
# Example from notebook - predicts for all 2024 teams
test_teams = cl_value[cl_value['Season'] == 2024]['Team'].unique()

for team in test_teams:
    res = predict_team_win_prob_future(cl_value, gammas, model, row_to_seqpos, team, p_win_given_state)
    if res is not None:
        print(f"\n{team}:")
        print(f"  Championship probability: {res['p_win_next']:.6f}")
```

**To predict for a custom team:** Modify the `test_teams` variable or call `predict_team_win_prob_future()` directly with desired team name.

**Function Parameters:**
- `cl_value`: Complete dataset DataFrame
- `gammas`: Posterior state probabilities
- `model`: Trained HMM model
- `row_to_seqpos`: Mapping from data rows to sequence positions
- `team`: Team name (string, must match team name in dataset)
- `p_win_given_state`: P(Win | State) array

#### Mode B: Historical Validation

Validates model accuracy by predicting past championships:

```python
# Tests on multiple historical seasons
test_seasons = [2017, 2019, 2021, 2023, 2024]

for season in test_seasons:
    predictions = predict_historical_season(season, cl_value, feature_cols)
    # Compares predictions with actual winners
```

**How Historical Validation Works:**
- Trains HMM using only data BEFORE target season
- Predicts championship probabilities for target season
- Compares predictions with actual winner
- Reports accuracy metrics: exact match, top-3 accuracy, average rank

**To test different seasons:** Modify the `test_seasons` list.

#### Mode C: Future Championship Prediction (2025)

Predicts championship for the upcoming season:

```python
# Uses all 2014-2024 data to predict 2025
teams_2024 = cl_value[cl_value['Season'] == 2024]['Team'].unique()

for team in teams_2024:
    res = predict_team_win_prob_future(cl_value, gammas, model, row_to_seqpos, team, p_win_given_state)
    predictions_2025[team] = res['p_win_next']
```

**How 2025 Predictions Work:**
- Uses each team's 2024 season performance as current state
- Projects forward one season using learned transition matrix
- Calculates championship probability from projected state
- Ranks all teams by probability

**To predict for different future years:** The model always predicts one season ahead based on the most recent season in the data.

### Model Parameters

Key parameters can be adjusted in the notebook:

**HMM Training Parameters:**
- `n_states`: Number of hidden states (default: 4)
  - Represents performance levels: Poor, Average, Good, Elite
- `n_iter`: Maximum training iterations (default: 1000)
- `covariance_type`: Covariance structure (default: "diag")
  - "diag": Diagonal covariance (assumes feature independence)
  - "full": Full covariance (more complex, may be unstable)
- `random_state`: Random seed for reproducibility (default: 42)

**Smoothing Parameters:**
- `smoothing`: Laplace smoothing parameter (default: 0.01)
  - Used in P(Win | State) estimation to avoid zero probabilities

**Feature Selection:**
- Modify `feature_cols` list to add/remove features
- Default: `['W', 'D', 'L', 'GD', 'Points', 'Position', 'Team_Value']`

### Expected Outputs

See the "Hidden Markov Model Results" section below for detailed output formats and interpretation.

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

### Model Training Output

**Location:** Model exists in notebook memory only (not saved to disk)

**Contents:**
- Trained Gaussian HMM with 4 hidden states
- Transition matrix (4×4): State transition probabilities
- State means and covariances for 7 features
- Posterior state probabilities (gammas) for all team-seasons
- P(Win | State) mapping for each hidden state
- StandardScaler object for feature normalization

**Usage:** Model must be retrained each time by running the notebook cells.

### Prediction Outputs

#### Individual Team Prediction

**Console Output:**
- Team name
- Current state distribution (probability of being in each hidden state)
- Predicted next season state distribution
- Championship probability (as decimal, 0.0 to 1.0)

**Example Output:**
```
Manchester City:
  Current state distribution (gamma_last): [0.01 0.05 0.15 0.79]
  Predicted next state distribution (pi_next): [0.01 0.04 0.18 0.77]
  Championship probability: 0.285432

Liverpool:
  Current state distribution (gamma_last): [0.02 0.08 0.25 0.65]
  Predicted next state distribution (pi_next): [0.02 0.08 0.28 0.62]
  Championship probability: 0.243187
```

**State Interpretation:**
- States are indexed 0-3, typically representing: [Poor, Average, Good, Elite]
- State 0: Low performance (rarely wins championship)
- State 1: Below-average performance
- State 2: Above-average performance (occasional championship contender)
- State 3: Elite performance (frequent championship contender)

**Return Value (from `predict_team_win_prob_future()`):** Dictionary with:
- `gamma_last`: Current state distribution (numpy array, shape: [4])
- `pi_next`: Next season state distribution (numpy array, shape: [4])
- `p_win_next`: Championship probability (float, 0.0 to 1.0)
- `win_given_state`: P(Win | State) for all states (numpy array, shape: [4])
- `transmat`: Full transition matrix (numpy array, shape: [4, 4])

#### Historical Validation Output

**Console Output:**
- Predictions for each test season
- Actual winner vs predicted winner
- Top 5 predicted teams with probabilities
- Accuracy metrics and summary statistics

**Example Output:**
```
HISTORICAL CHAMPIONSHIP PREDICTION VALIDATION

SEASON 2024 PREDICTION
ACTUAL WINNER: Manchester City
TOP 5 PREDICTED:
  1. Manchester City              - 28.543200% ✓✓✓
  2. Liverpool                    - 24.318700%
  3. Arsenal                      - 18.765400%
  4. Chelsea                      - 15.234500%
  5. Tottenham                    - 13.138200%

  Actual winner rank: 1
  Actual winner probability: 28.543200%
  Correct
  In top 3

============================================================
VALIDATION SUMMARY
============================================================

Seasons tested: 5
Exact predictions (predicted winner = actual winner): 3/5 (60.0%)
Top-3 accuracy (actual winner in top 3 predictions): 5/5 (100.0%)
Average rank of actual winner: 1.6
Average probability assigned to actual winner: 24.5%
```

**Validation Metrics:**
- **Exact Match Accuracy**: Percentage of times the top prediction matches actual winner
- **Top-3 Accuracy**: Percentage of times actual winner is in top 3 predictions
- **Average Rank**: Mean ranking position of actual winner
- **Average Probability**: Mean probability assigned to actual winners

#### 2025 Championship Prediction Output

**Console Output:**
- Top 10 championship contenders ranked by probability
- Current state distribution for each team
- Summary statistics (most/least likely, average probability, total probability)

**Example Output:**
```
2025 EPL CHAMPIONSHIP PREDICTION

Using HMM trained on data from 2014-2024
Predicting for 20 teams from 2024 season

TOP 10 CHAMPIONSHIP CONTENDERS FOR 2025
============================================================
Rank   Team                           Win Prob     Current State Distribution
1      Manchester City                28.5432%     [0.01, 0.05, 0.15, 0.79]
2      Liverpool                      24.3187%     [0.02, 0.08, 0.25, 0.65]
3      Arsenal                        18.7654%     [0.03, 0.12, 0.35, 0.50]
4      Chelsea                        15.2345%     [0.05, 0.18, 0.42, 0.35]
5      Tottenham                      13.1382%     [0.08, 0.25, 0.45, 0.22]
6      Newcastle                       8.5432%     [0.15, 0.35, 0.35, 0.15]
7      Manchester United               6.7891%     [0.20, 0.40, 0.30, 0.10]
8      Aston Villa                     4.2341%     [0.25, 0.45, 0.25, 0.05]
9      Brighton                        2.8765%     [0.30, 0.50, 0.18, 0.02]
10     West Ham                        1.9876%     [0.35, 0.48, 0.15, 0.02]

============================================================
PREDICTION SUMMARY
============================================================

Most likely winner: Manchester City (28.54%)
Least likely winner: Sheffield United (0.05%)
Average win probability: 5.00%
Median win probability: 2.15%
Total probability (should ~= 1.0): 1.0023
```

**Note:** Total probability may slightly exceed 1.0 due to numerical rounding, but should be close to 1.0.

### Interpreting HMM Results

**Championship Probability Values:**
- **0.00 - 0.05 (0% - 5%)**: Very low probability - unlikely championship contender
- **0.05 - 0.15 (5% - 15%)**: Low to moderate probability - potential dark horse
- **0.15 - 0.25 (15% - 25%)**: Strong contender - realistic championship chance
- **0.25+ (25%+)**: Elite contender - highly likely championship winner

**State Distribution Interpretation:**
- **Dominant State 3 (Elite)**: High proportion (>0.5) indicates consistent top-tier performance
- **Dominant State 2 (Good)**: Moderate proportion indicates solid mid-to-upper table team
- **Mixed States**: Spread across multiple states indicates inconsistent or transitional performance
- **State Transition**: Compare `gamma_last` to `pi_next` to see if team is improving or declining

**Transition Dynamics:**
- If `pi_next[3] > gamma_last[3]`: Team is projected to improve toward elite status
- If `pi_next[3] < gamma_last[3]`: Team is projected to decline from elite status
- Stable distributions: Team is in steady state, consistent performance expected

**Model Confidence:**
- Higher probabilities (>25%) indicate high model confidence
- More concentrated state distributions indicate clearer performance classification
- Total probability near 1.0 indicates well-calibrated model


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

### Model Structure

**Hidden States:**
- **Number of States:** 4 (representing latent performance levels)
- **State Interpretation:** Poor → Average → Good → Elite
- **State Space:** Continuous probability distributions over states
- **Temporal Structure:** States form a Markov chain over seasons

**Observations (Features):**
- **Number of Features:** 7 continuous variables
- **Feature List:**
  1. `W` - Wins
  2. `D` - Draws
  3. `L` - Losses
  4. `GD` - Goal Difference
  5. `Points` - Total Points
  6. `Position` - League Position (1-20)
  7. `Team_Value` - Team Market Value

- **Feature Preprocessing:** StandardScaler normalization (μ=0, σ=1)

**Emission Model:**
- **Type:** Gaussian (Normal) distribution
- **Covariance:** Diagonal (assumes feature independence within each state)
- **Parameters:** Each state has mean vector (7-dim) and covariance matrix (7×7 diagonal)

**Transition Model:**
- **Type:** First-order Markov chain
- **Transition Matrix:** 4×4 matrix A where A[i,j] = P(state_t+1 = j | state_t = i)
- **Properties:** 
  - Rows sum to 1.0
  - Learned from data (not fixed)
  - Captures temporal dynamics (team improvement/decline)

### Training Methodology

**Algorithm:** Baum-Welch (Expectation-Maximization for HMMs)

**Training Process:**

1. **Sequence Construction:**
   - Group data by team, sort by season
   - Create temporal sequences (one per team)
   - Variable length sequences (teams may have different history lengths)

2. **Feature Standardization:**
   - Fit StandardScaler on all training data
   - Transform features to zero mean, unit variance
   - Ensures numerical stability and equal feature weighting

3. **Parameter Initialization:**
   - Initial state probabilities: Uniform or random
   - Transition matrix: Random with row normalization
   - Emission means/covariances: K-means initialization

4. **Iterative Optimization:**
   - **E-Step:** Compute forward-backward probabilities (posteriors)
   - **M-Step:** Update model parameters to maximize likelihood
   - Repeat for max 1000 iterations or until convergence
   - **Convergence Criterion:** Change in log-likelihood < threshold

5. **State-to-Outcome Mapping:**
   - Use Forward-Backward algorithm to compute γ(t, i) = P(state_t = i | observations)
   - Estimate P(Championship | State) via weighted counting:
     ```
     P(Win | State i) = (Σ γ(t,i) × Won(t) + α) / (Σ γ(t,i) + 2α)
     ```
   - Laplace smoothing (α=0.01) prevents zero probabilities

**Training Parameters:**
- `n_components`: 4 (number of hidden states)
- `covariance_type`: "diag" (diagonal covariance matrices)
- `n_iter`: 1000 (maximum iterations)
- `random_state`: 42 (for reproducibility)
- `init_params`: "stmc" (initialize start, transition, means, covariances)
- `params`: "stmc" (learn all parameters)

#
