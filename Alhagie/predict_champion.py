#!/usr/bin/env python
"""
Prediction script for Bayesian Network EPL Champion Prediction Model

This script loads a trained model and makes predictions for a team based on their statistics.
Supports two types of predictions:
1. Current Year: Predict champion for the current season
2. Next Year: Predict champion for the next season

Usage:
    # Current year prediction (default)
    python predict_champion.py --team "Team Name" --points 95 --gd 60 --goals_for 90 --last_yr_position 2 --team_value 800
    
    # Next year prediction
    python predict_champion.py --team "Team Name" --points 95 --gd 60 --goals_for 90 --last_yr_position 2 --team_value 800 --type next
    
    Or use as a function:
    from predict_champion import predict_champion_probability
    # Current year
    prob = predict_champion_probability(team_name="Liverpool", points=99, gd=52, goals_for=85, 
                                        last_yr_position=2, team_value=1000, prediction_type='current')
    # Next year
    prob = predict_champion_probability(team_name="Liverpool", points=95, gd=50, goals_for=88, 
                                        last_yr_position=3, team_value=1000, prediction_type='next')
"""

import pandas as pd
import numpy as np
import pickle
import argparse
import sys

def get_discrete_value(value, column, train_data):
    """
    Discretize a value based on training data quantiles
    """
    if pd.isna(value) or value is None:
        return None
    
    # Get quantiles from training data
    q33 = train_data[column].quantile(0.33)
    q67 = train_data[column].quantile(0.67)
    
    if value <= q33:
        return 'Low'
    elif value <= q67:
        return 'Medium'
    else:
        return 'High'

def predict_champion_probability(team_name=None, points=None, gd=None, goals_for=None, 
                                 goals_against=None, last_yr_position=None, team_value=None,
                                 shots_on_target=None, num_injuries=None, wins=None, 
                                 draws=None, losses=None, model_path='trained_bayesian_model.pkl',
                                 prediction_type='current'):
    """
    Predict champion probability for a team given their statistics
    
    Parameters:
    -----------
    team_name : str, optional
        Name of the team
    points : int/float
        Total points (current season for 'current', projected for 'next')
    gd : int/float
        Goal difference (current season for 'current', projected for 'next')
    goals_for : int/float
        Goals scored (current season for 'current', projected for 'next')
    goals_against : int/float, optional
        Goals conceded (current season for 'current', projected for 'next')
    last_yr_position : int
        Last year's position in the league (for 'current')
        OR current year's position (for 'next')
    team_value : float
        Team market value
    shots_on_target : int/float, optional
        Shots on target (current season for 'current', projected for 'next')
    num_injuries : int/float, optional
        Number of injuries (current season for 'current', projected for 'next')
    wins : int/float, optional
        Number of wins (current season for 'current', projected for 'next')
    draws : int/float, optional
        Number of draws (current season for 'current', projected for 'next')
    losses : int/float, optional
        Number of losses (current season for 'current', projected for 'next')
    model_path : str
        Path to the saved model file
    prediction_type : str
        Type of prediction: 'current' (current year) or 'next' (next year)
        Default: 'current'
        
    Returns:
    --------
    dict : Dictionary with prediction results
    """
    try:
        # Load the trained model
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        inference = model_data['inference']
        training_df = model_data['training_df']
        
    except FileNotFoundError:
        return {
            'error': f"Model file '{model_path}' not found. Please run 'train_bayesian_network.py' first.",
            'probability': None
        }
    except Exception as e:
        return {
            'error': f"Error loading model: {str(e)}",
            'probability': None
        }
    
    # Convert continuous values to discrete (using same bins as training)
    evidence = {}
    
    # Required parameters
    if points is not None:
        disc_val = get_discrete_value(points, 'Points', training_df)
        if disc_val:
            evidence['Points_Disc'] = disc_val
    
    if gd is not None:
        disc_val = get_discrete_value(gd, 'GD', training_df)
        if disc_val:
            evidence['GD_Disc'] = disc_val
    
    if goals_for is not None:
        disc_val = get_discrete_value(goals_for, 'Goals_For', training_df)
        if disc_val:
            evidence['Goals_For_Disc'] = disc_val
    
    if last_yr_position is not None:
        if last_yr_position <= 4:
            evidence['Last_Yr_Position_Disc'] = 'Top4'
        elif last_yr_position <= 10:
            evidence['Last_Yr_Position_Disc'] = 'MidTable'
        else:
            evidence['Last_Yr_Position_Disc'] = 'Bottom'
    
    if team_value is not None:
        disc_val = get_discrete_value(team_value, 'Team_Value', training_df)
        if disc_val:
            evidence['Team_Value_Disc'] = disc_val
    
    # Optional parameters
    if goals_against is not None:
        disc_val = get_discrete_value(goals_against, 'Goals_Against', training_df)
        if disc_val:
            evidence['Goals_Against_Disc'] = disc_val
    
    if shots_on_target is not None:
        disc_val = get_discrete_value(shots_on_target, 'Shots_On_Target', training_df)
        if disc_val:
            evidence['Shots_On_Target_Disc'] = disc_val
    
    if num_injuries is not None:
        disc_val = get_discrete_value(num_injuries, 'Num_Injuries', training_df)
        if disc_val:
            evidence['Num_Injuries_Disc'] = disc_val
    
    if wins is not None:
        disc_val = get_discrete_value(wins, 'W', training_df)
        if disc_val:
            evidence['W_Disc'] = disc_val
    
    if draws is not None:
        disc_val = get_discrete_value(draws, 'D', training_df)
        if disc_val:
            evidence['D_Disc'] = disc_val
    
    if losses is not None:
        disc_val = get_discrete_value(losses, 'L', training_df)
        if disc_val:
            evidence['L_Disc'] = disc_val
    
    # Perform inference
    try:
        if not evidence:
            return {
                'error': 'No evidence provided. Please provide at least points, gd, goals_for, last_yr_position, and team_value.',
                'probability': None
            }
        
        query_result = inference.query(variables=['Champion'], evidence=evidence)
        
        # Handle different return formats from pgmpy
        if hasattr(query_result, 'values'):
            values = query_result.values
            if len(values) >= 2:
                # Check the state names to determine which is champion
                if hasattr(query_result, 'state_names') and 'Champion' in query_result.state_names:
                    state_names = query_result.state_names['Champion']
                    if '1' in state_names:
                        champ_idx = state_names.index('1')
                        prob_champion = float(values[champ_idx])
                    else:
                        prob_champion = float(values[1])  # Default to index 1
                else:
                    prob_champion = float(values[1])  # Default to index 1 for '1'
            else:
                prob_champion = float(values[0])
        else:
            prob_champion = 0.5  # Fallback
        
        result = {
            'team_name': team_name or 'Unknown',
            'probability': prob_champion,
            'probability_percent': prob_champion * 100,
            'evidence_used': evidence,
            'prediction_type': prediction_type,
            'error': None
        }
        
        return result
        
    except Exception as e:
        return {
            'error': f"Inference error: {str(e)}",
            'probability': None,
            'evidence_used': evidence
        }

def main():
    parser = argparse.ArgumentParser(
        description='Predict EPL Champion Probability using Bayesian Network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Current year prediction (default)
  python predict_champion.py --team "Liverpool" --points 99 --gd 52 --goals_for 85 --last_yr_position 2 --team_value 1000
  
  # Current year prediction (explicit)
  python predict_champion.py --team "Liverpool" --points 99 --gd 52 --goals_for 85 --last_yr_position 2 --team_value 1000 --type current
  
  # Next year prediction
  python predict_champion.py --team "Liverpool" --points 95 --gd 50 --goals_for 88 --last_yr_position 3 --team_value 1000 --type next
  
  # With additional parameters
  python predict_champion.py --team "Manchester City" --points 98 --gd 67 --goals_for 102 --last_yr_position 1 --team_value 1050 --goals_against 35 --type current
        """
    )
    
    parser.add_argument('--team', type=str, help='Team name')
    parser.add_argument('--points', type=float, required=True, help='Total points (current season for --type current, projected for --type next)')
    parser.add_argument('--gd', type=float, required=True, help='Goal difference (current season for --type current, projected for --type next)')
    parser.add_argument('--goals_for', type=float, required=True, help='Goals scored (current season for --type current, projected for --type next)')
    parser.add_argument('--goals_against', type=float, help='Goals conceded (current season for --type current, projected for --type next)')
    parser.add_argument('--last_yr_position', type=int, required=True, 
                       help='Last year position (1-20) for --type current, OR current year position for --type next')
    parser.add_argument('--team_value', type=float, required=True, help='Team market value')
    parser.add_argument('--shots_on_target', type=float, help='Shots on target (current season for --type current, projected for --type next)')
    parser.add_argument('--num_injuries', type=float, help='Number of injuries (current season for --type current, projected for --type next)')
    parser.add_argument('--wins', type=float, help='Number of wins (current season for --type current, projected for --type next)')
    parser.add_argument('--draws', type=float, help='Number of draws (current season for --type current, projected for --type next)')
    parser.add_argument('--losses', type=float, help='Number of losses (current season for --type current, projected for --type next)')
    parser.add_argument('--type', type=str, choices=['current', 'next'], default='current',
                       help='Prediction type: "current" for current year, "next" for next year (default: current)')
    parser.add_argument('--model', type=str, default='trained_bayesian_model.pkl', 
                       help='Path to trained model file (default: trained_bayesian_model.pkl)')
    
    args = parser.parse_args()
    
    # Make prediction
    result = predict_champion_probability(
        team_name=args.team,
        points=args.points,
        gd=args.gd,
        goals_for=args.goals_for,
        goals_against=args.goals_against,
        last_yr_position=args.last_yr_position,
        team_value=args.team_value,
        shots_on_target=args.shots_on_target,
        num_injuries=args.num_injuries,
        wins=args.wins,
        draws=args.draws,
        losses=args.losses,
        model_path=args.model,
        prediction_type=args.type
    )
    
    # Display results
    print("="*60)
    prediction_title = "EPL CHAMPION PREDICTION - CURRENT YEAR" if result['prediction_type'] == 'current' else "EPL CHAMPION PREDICTION - NEXT YEAR"
    print(prediction_title)
    print("="*60)
    
    if result['error']:
        print(f"\n Error: {result['error']}")
        sys.exit(1)
    
    print(f"\nTeam: {result['team_name']}")
    print(f"Prediction Type: {result['prediction_type'].upper()} YEAR")
    
    print(f"\nChampion Probability: {result['probability']:.4f} ({result['probability_percent']:.2f}%)")
    
    if result['probability'] > 0.5:
        print("High probability of becoming champion!")
    elif result['probability'] > 0.3:
        print("Moderate probability of becoming champion")
    else:
        print("Low probability of becoming champion")
    
    print(f"\nEvidence used (discretized values):")
    for key, value in result['evidence_used'].items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*60)
    
    return result

if __name__ == "__main__":
    main()

