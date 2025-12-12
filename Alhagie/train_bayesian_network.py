#!/usr/bin/env python
"""
Training script for Bayesian Network EPL champion prediction model.

This script trains a Discrete Bayesian Network model to predict EPL championship winners
based on team performance statistics. It loads historical data, discretizes variables,
defines network structure, trains the model using Maximum Likelihood Estimation, and saves
the trained model to a pickle file.

Author: Alhagie
Project: AI Final Project - DBN For EPL Winner Prediction
"""

import pandas as pd
import numpy as np
import pickle
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


def discretize_variable(data, column, bins=3, labels=None):
    """
    Discretizes a continuous variable into categorical bins using quantile-based binning.

    :param data: The DataFrame containing the column to discretize
    :param column: Name of the continuous column to discretize
    :param bins: Number of bins to create (default: 3)
    :param labels: Custom labels for bins. If None, defaults to ['Low', 'Medium', 'High'] for 3 bins
    :return: DataFrame with new column '{column}_Disc' containing discretized values
    """
    if labels is None:
        labels = ['Low', 'Medium', 'High'] if bins == 3 else [f'Bin_{i+1}' for i in range(bins)]
    
    # Use quantile-based binning for better distribution
    data[f'{column}_Disc'] = pd.qcut(data[column], q=bins, labels=labels, duplicates='drop')
    return data

def main():
    """
    Trains the Bayesian Network model using historical EPL data and saves it to a pickle file.

    :return: None
    """
    print("="*60)
    print("BAYESIAN NETWORK TRAINING FOR EPL CHAMPION PREDICTION")
    print("="*60)
    
    # Step 1: Load the dataset
    print("\n[1/6] Loading dataset...")
    df = pd.read_csv('../data/epl data 2014-2024.csv')
    
    print(f"Training dataset shape: {df.shape}")
    print(f"Seasons in training data: {df['Season'].min()} to {df['Season'].max()}")
    
    # Step 2: Create target variable
    print("\n[2/6] Creating target variable...")
    df_processed = df.copy()
    df_processed['Champion'] = (df_processed['Position'] == 1).astype(int)
    print(f"Number of champions: {df_processed['Champion'].sum()}")
    print(f"Champion distribution:\n{df_processed['Champion'].value_counts()}")
    
    # Step 3: Discretize continuous variables
    print("\n[3/6] Discretizing continuous variables...")
    continuous_vars = ['Points', 'Goals_For', 'Goals_Against', 'GD', 'Team_Value', 'W', 'D', 'L']
    
    for var in continuous_vars:
        df_processed = discretize_variable(df_processed, var, bins=3)
    
    # Discretize Last_Yr_Position
    df_processed['Last_Yr_Position_Disc'] = pd.cut(df_processed['Last_Yr_Position'], 
                                                    bins=[0, 4, 10, 20], 
                                                    labels=['Top4', 'MidTable', 'Bottom'])
    
    print("Discretization completed!")
    
    # Step 4: Prepare data for Bayesian Network
    print("\n[4/6] Preparing data for Bayesian Network...")
    bn_columns = ['Champion', 'Points_Disc', 'Goals_For_Disc', 'Goals_Against_Disc', 
                  'GD_Disc', 'Team_Value_Disc', 'Last_Yr_Position_Disc', 'W_Disc', 'D_Disc', 'L_Disc']
    
    df_bn = df_processed[bn_columns].copy()
    
    # Convert to string type (required by pgmpy)
    for col in df_bn.columns:
        df_bn[col] = df_bn[col].astype(str)
    
    print(f"Bayesian Network dataset shape: {df_bn.shape}")
    
    # Step 5: Define network structure
    print("\n[5/6] Creating network structure...")
    manual_edges = [
        # Team characteristics influence performance
        ('Team_Value_Disc', 'Goals_For_Disc'),
        ('Team_Value_Disc', 'Goals_Against_Disc'),
        ('Last_Yr_Position_Disc', 'Points_Disc'),
        
        # Performance metrics influence each other
        ('Goals_For_Disc', 'GD_Disc'),
        ('Goals_Against_Disc', 'GD_Disc'),
        ('W_Disc', 'Points_Disc'),
        ('D_Disc', 'Points_Disc'),
        ('L_Disc', 'Points_Disc'),
        
        # Final outcome
        ('Points_Disc', 'Champion'),
        ('GD_Disc', 'Champion'),
        ('Goals_For_Disc', 'Champion'),
        ('Last_Yr_Position_Disc', 'Champion'),
    ]
    
    model = DiscreteBayesianNetwork(manual_edges)
    print(f"Number of nodes: {len(model.nodes())}")
    print(f"Number of edges: {len(model.edges())}")
    
    # Step 6: Train the model
    print("\n[6/6] Training the model...")
    # Split data into train and test sets
    train_data, test_data = train_test_split(df_bn, test_size=0.2, random_state=42, stratify=df_bn['Champion'])
    
    print(f"Training set size: {len(train_data)}")
    print(f"Test set size: {len(test_data)}")
    
    # Learn parameters using Maximum Likelihood Estimation
    model.fit(train_data, estimator=MaximumLikelihoodEstimator)
    
    print("Model parameters learned successfully!")
    print(f"Number of CPDs: {len(model.get_cpds())}")
    
    # Create inference engine
    inference = VariableElimination(model)
    
    # Step 7: Save the model and necessary data
    print("\n[7/7] Saving model and preprocessing data...")
    
    # Save the model, inference engine, and original training data (for quantile calculations)
    model_data = {
        'model': model,
        'inference': inference,
        'training_df': df,  
        'network_edges': manual_edges,
        'continuous_vars': continuous_vars
    }
    
    with open('trained_bayesian_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("Model saved to 'trained_bayesian_model.pkl'")
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nYou can now use 'predict_champion.py' to make predictions.")
    print("\nExample usage:")
    print("  python predict_champion.py --team 'Liverpool' --points 99 --gd 52 --goals_for 85 --last_yr_position 2 --team_value 1000")

if __name__ == "__main__":
    main()

