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
        
        # Ensure all evidence values are strings (required by pgmpy)
        evidence_str = {k: str(v) for k, v in evidence.items()}
        
        try:
            query_result = inference.query(variables=['Champion'], evidence=evidence_str)
        except Exception as e:
            # If inference fails, return error
            return {
                'error': f'Inference failed: {str(e)}',
                'probability': None,
                'evidence_used': evidence_str
            }
        
        # Handle different return formats from pgmpy
        if hasattr(query_result, 'values'):
            values = query_result.values
            if len(values) >= 2:
                # Check the state names to determine which is champion
                if hasattr(query_result, 'state_names') and 'Champion' in query_result.state_names:
                    state_names = query_result.state_names['Champion']
                    # Find the index for '1' (champion)
                    if '1' in state_names:
                        champ_idx = state_names.index('1')
                        prob_champion = float(values[champ_idx])
                    elif '0' in state_names:
                        # If only '0' exists, champion probability is 0
                        prob_champion = 0.0
                    else:
                        # Try to infer: usually ['0', '1'] or [0, 1]
                        # If state_names[1] exists and looks like champion, use values[1]
                        if len(state_names) >= 2:
                            # Check if second state is champion
                            if str(state_names[1]) in ['1', 'True', 'Champion']:
                                prob_champion = float(values[1])
                            else:
                                prob_champion = float(values[0])
                        else:
                            prob_champion = float(values[0])
                else:
                    # No state names - assume standard order: [P(0), P(1)]
                    # Index 1 should be P(Champion=1)
                    prob_champion = float(values[1])
            else:
                # Only one value - this shouldn't happen for binary variable
                prob_champion = float(values[0])
        else:
            # Query result doesn't have 'values' - this is unexpected
            # Try alternative methods to extract probability
            try:
                # Sometimes pgmpy returns a Factor object with different structure
                if hasattr(query_result, 'get_value'):
                    try:
                        prob_champion = float(query_result.get_value(Champion='1'))
                    except:
                        prob_champion = 0.0
                elif hasattr(query_result, 'to_factor'):
                    factor = query_result.to_factor()
                    if hasattr(factor, 'values'):
                        if len(factor.values) >= 2:
                            prob_champion = float(factor.values[1])
                        else:
                            prob_champion = float(factor.values[0])
                    else:
                        prob_champion = 0.0
                elif hasattr(query_result, 'values'):
                    # Maybe it's nested
                    if len(query_result.values) >= 2:
                        prob_champion = float(query_result.values[1])
                    else:
                        prob_champion = float(query_result.values[0])
                else:
                    # Last resort: return 0 (not champion)
                    prob_champion = 0.0
            except Exception as e:
                # If all extraction methods fail, return 0
                prob_champion = 0.0
        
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
    
    # if result['probability'] > 0.5:
    #     print("High probability of becoming champion!")
    # elif result['probability'] > 0.3:
    #     print("Moderate probability of becoming champion")
    # else:
    #     print("Low probability of becoming champion")
    
    print(f"\nEvidence used (discretized values):")
    for key, value in result['evidence_used'].items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*60)
    
    return result

if __name__ == "__main__":
    main()

