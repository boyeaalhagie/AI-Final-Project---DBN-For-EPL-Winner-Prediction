#!/usr/bin/env python
"""
Predicts the top 5 EPL champions for any year using Bayesian Network.

This script predicts the top 5 most likely champions for any given year by evaluating all teams
in the Premier League. It calculates average statistics from historical data and uses the
most recent season's position to make predictions.

Author: Alhagie
Project: AI Final Project - DBN For EPL Winner Prediction
"""

import pandas as pd
import numpy as np
import pickle
import argparse
import sys
from predict_champion import predict_champion_probability

def predict_top5_for_year(year, model_path='trained_bayesian_model.pkl'):
    """
    Predicts champion probabilities for all teams and ranks them for a given year using historical averages.

    :param year: Year to predict for (e.g., 2018, 2019, 2025). Must be >= 2015
    :param model_path: Path to trained model file (default: 'trained_bayesian_model.pkl')
    :return: DataFrame with teams ranked by probability, or None if error occurs
    """
    try:
        # Load the trained model to get training data for discretization
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        training_df = model_data['training_df']
        
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found.")
        print("Please run 'train_bayesian_network.py' first.")
        return None
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None
    
    # Load historical data
    try:
        df_all = pd.read_csv('../data/epl data 2014-2024.csv')
        
        print(f"Loaded training dataset: {df_all.shape[0]} records from {df_all['Season'].min()} to {df_all['Season'].max()}")
        
        # Get data from the year BEFORE the prediction year
        # For 2018 prediction, use 2017 data
        # For 2019 prediction, use 2018 data
        # For 2025 prediction, use 2024 data
        previous_year = year - 1
        
        # Calculate average statistics across all years up to previous_year
        df_historical = df_all[df_all['Season'] <= previous_year].copy()
        
        if df_historical.empty:
            print(f"Error: No data found for years up to {previous_year}.")
            return None
        
        # Calculate average statistics across all historical years for each team
        numeric_cols = ['Points', 'GD', 'Goals_For', 'Goals_Against', 'W', 'D', 'L', 'Team_Value']
        
        # Group by team and calculate averages
        team_averages = df_historical.groupby('Team')[numeric_cols].mean().reset_index()
        
        # Get most recent position (previous_year) for Last_Yr_Position
        df_previous = df_all[df_all['Season'] == previous_year].copy()
        
        if df_previous.empty:
            # Fallback to most recent available season
            latest_season = df_historical['Season'].max()
            df_previous = df_all[df_all['Season'] == latest_season].copy()
            print(f"Warning: {previous_year} data not found. Using {latest_season} data for positions.")
        
        # Merge averages with most recent positions
        df_predict = team_averages.merge(
            df_previous[['Team', 'Position']], 
            on='Team', 
            how='left'
        )
        
        # Handle missing positions
        df_predict['Position'] = df_predict['Position'].fillna(10).astype(int)
        
        # Round numeric values
        for col in numeric_cols:
            if col in df_predict.columns:
                df_predict[col] = df_predict[col].round(1)
        
        # Filter out teams with missing critical data
        df_predict = df_predict.dropna(subset=['Points', 'GD', 'Goals_For', 'Team_Value'])
        
        print(f"Using average statistics from {df_historical['Season'].min()}-{previous_year} to predict {year} season")
        print(f"Found {len(df_predict)} teams with historical data")
        print(f"Using {previous_year} positions as Last_Yr_Position for context")
        
    except Exception as e:
        print(f"Error loading historical data: {str(e)}")
        import traceback
        traceback.print_exc()
        return None
    
    # Check required columns
    required_cols = ['Team', 'Points', 'GD', 'Goals_For', 'Position', 'Team_Value']
    missing_cols = [col for col in required_cols if col not in df_predict.columns]
    
    if missing_cols:
        print(f"Error: Missing required columns: {missing_cols}")
        return None
    
    # Predict probability for each team
    results = []
    
    print(f"\nPredicting champion probabilities for {year} season...")
    print("="*60)
    print(f"Using average statistics from historical data as input for {year} prediction")
    print("="*60)
    
    for idx, row in df_predict.iterrows():
        team_name = row['Team']
        
        # Get required stats
        points = row['Points']
        gd = row['GD']
        goals_for = row['Goals_For']
        current_position = int(row['Position'])
        team_value = row['Team_Value']
        
        # Optional stats
        goals_against = row.get('Goals_Against', None)
        wins = row.get('W', None)
        draws = row.get('D', None)
        losses = row.get('L', None)
        
        # Predict probability
        result = predict_champion_probability(
            team_name=team_name,
            points=points,
            gd=gd,
            goals_for=goals_for,
            goals_against=goals_against,
            last_yr_position=current_position,
            team_value=team_value,
            wins=wins,
            draws=draws,
            losses=losses,
            model_path=model_path,
            prediction_type='next'
        )
        
        if result.get('error'):
            print(f"Warning: Error predicting for {team_name}: {result['error']}")
            continue
        
        prob = result.get('probability', 0.0)
        
        results.append({
            'Team': team_name,
            'Probability': prob,
            'Probability_%': prob * 100,
            'Points_Avg': points,
            'GD_Avg': gd,
            'Goals_For_Avg': goals_for,
            'Position_Previous': current_position,
            'Team_Value_Avg': team_value
        })
    
    # Create DataFrame and sort by probability
    df_results = pd.DataFrame(results)
    
    if df_results.empty:
        print("Error: No predictions generated.")
        return None
    
    # Sort by probability (descending)
    df_results = df_results.sort_values('Probability', ascending=False)
    
    # Normalize probabilities so they sum to 100% (for better presentation)
    total_prob = df_results['Probability'].sum()
    if total_prob > 0:
        df_results['Probability_Normalized'] = df_results['Probability'] / total_prob
        df_results['Probability_Normalized_%'] = df_results['Probability_Normalized'] * 100
    else:
        df_results['Probability_Normalized'] = df_results['Probability']
        df_results['Probability_Normalized_%'] = df_results['Probability_%']
    
    # Reset index
    df_results = df_results.reset_index(drop=True)
    
    return df_results

def display_top5(df_results, year):
    """
    Formats and displays the top 5 predicted champions for a given year.

    :param df_results: DataFrame returned by predict_top5_for_year() with teams ranked by probability
    :param year: Year being predicted (for display purposes)
    :return: Subset of df_results containing only the top 5 teams
    """
    if df_results is None or df_results.empty:
        print("No results to display.")
        return
    
    print("\n" + "="*60)
    print(f"TOP 5 PREDICTED CHAMPIONS FOR {year}")
    print("="*60)
    print()
    
    # Display top 5
    top5 = df_results.head(5)
    
    for idx, row in top5.iterrows():
        team = row['Team']
        prob_pct = row.get('Probability_Normalized_%', row['Probability_%'])
        print(f"{team} - {prob_pct:.1f}%")
    
    print()
    print("="*60)
    
    # Additional details
    print(f"\nDetailed Information (Based on Historical Average Statistics):")
    print("-"*60)
    if 'Probability_Normalized_%' in top5.columns:
        display_cols = ['Team', 'Probability_Normalized_%', 'Probability_%', 'Points_Avg', 'GD_Avg', 'Goals_For_Avg', 'Position_Previous']
        top5_display = top5[display_cols].copy()
        top5_display.columns = ['Team', 'Normalized_%', 'Raw_%', 'Points_Avg', 'GD_Avg', 'Goals_Avg', 'Pos_Prev']
    else:
        display_cols = ['Team', 'Probability_%', 'Points_Avg', 'GD_Avg', 'Goals_For_Avg', 'Position_Previous']
        top5_display = top5[display_cols].copy()
        top5_display.columns = ['Team', 'Probability_%', 'Points_Avg', 'GD_Avg', 'Goals_Avg', 'Pos_Prev']
    print(top5_display.to_string(index=False))
    
    # Show total probability sum
    total_raw = df_results['Probability'].sum() * 100
    print(f"\nNote: Raw probabilities sum to {total_raw:.1f}% (independent predictions)")
    if 'Probability_Normalized_%' in df_results.columns:
        print(f"Normalized probabilities sum to 100% (relative chances)")
    
    return top5

def main():
    """
    Main function for command-line interface that generates predictions and displays top 5 results.

    :return: Full results DataFrame with all teams ranked by probability, or None if prediction fails
    """
    parser = argparse.ArgumentParser(
        description='Predict Top 5 EPL Champions for any year',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict for 2018 (uses 2017 data)
  python predict_top5_any_year.py --year 2018
  
  # Predict for 2019 (uses 2018 data)
  python predict_top5_any_year.py --year 2019
  
  # Predict for 2025 (uses 2024 data)
  python predict_top5_any_year.py --year 2025
        """
    )
    
    parser.add_argument('--year', type=int, required=True,
                       help='Year to predict for (e.g., 2018, 2019, 2025)')
    parser.add_argument('--model', type=str, default='trained_bayesian_model.pkl',
                       help='Path to trained model file (default: trained_bayesian_model.pkl)')
    parser.add_argument('--save', type=str, default=None,
                       help='Save results to CSV file (optional)')
    
    args = parser.parse_args()
    
    # Predict top 5
    df_results = predict_top5_for_year(
        year=args.year,
        model_path=args.model
    )
    
    if df_results is None:
        sys.exit(1)
    
    # Display results
    top5 = display_top5(df_results, args.year)
    
    # Save if requested
    if args.save:
        df_results.to_csv(args.save, index=False)
        print(f"\nFull results saved to: {args.save}")
    
    return df_results

if __name__ == "__main__":
    main()

