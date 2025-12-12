# Bayesian Network Implementation for EPL Champion Prediction

This folder contains the Bayesian Network component of the Dynamic Bayesian Network project for EPL champion prediction.

For the complete project documentation, including both Bayesian Network and HMM components, please see the main `README.md` in the project root.

## Quick Start

```bash
# 1. Train the model
python train_bayesian_network.py

# 2. Make predictions
python predict_champion.py --team "Liverpool" --points 99 --gd 52 --goals_for 85 --last_yr_position 2 --team_value 1000

# Or predict top 5 for a year
python predict_top5_any_year.py --year 2025
```

## Files

- `train_bayesian_network.py` - Trains the model from 2014-2024 data
- `predict_champion.py` - Predicts probability for a single team
- `predict_top5_any_year.py` - Predicts top 5 champions for any year
- `trained_bayesian_model.pkl` - Saved model (created after training)
- `README_PREDICTION.md` - Quick reference for command-line usage

See the main `README.md` for full documentation.
