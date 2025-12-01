<!-- current year prediction -->
python predict_champion.py --team "Liverpool" --points 99 --gd 52 --goals_for 85 --last_yr_position 2 --team_value 1000

<!-- next year prediction -->
python predict_champion.py --team "Liverpool" --points 95 --gd 50 --goals_for 88 --last_yr_position 3 --team_value 1000 --type next

#### Required Parameters:
- `--points`: Total points
- `--gd`: Goal difference
- `--goals_for`: Goals scored
- `--last_yr_position`: Last year's position (1-20)
- `--team_value`: Team market value

#### Optional Parameters:
- `--team`: Team name (for display)
- `--goals_against`: Goals conceded
- `--shots_on_target`: Shots on target
- `--num_injuries`: Number of injuries
- `--wins`: Number of wins
- `--draws`: Number of draws
- `--losses`: Number of losses