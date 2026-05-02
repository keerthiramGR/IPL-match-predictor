import pandas as pd
import numpy as np
import random
from datetime import timedelta, datetime

def generate_dummy_data():
    teams = ['Chennai Super Kings', 'Mumbai Indians', 'Royal Challengers Bangalore', 
             'Kolkata Knight Riders', 'Delhi Capitals', 'Sunrisers Hyderabad',
             'Rajasthan Royals', 'Punjab Kings']
    venues = ['M Chinnaswamy Stadium', 'Wankhede Stadium', 'Eden Gardens', 'Feroz Shah Kotla', 'Chepauk']
    players = [f"Player_{i}" for i in range(1, 100)]
    
    # 1. Matches Data
    matches_data = []
    start_date = datetime(2014, 4, 1)
    
    for i in range(1, 601): # 600 matches (approx 10 seasons)
        t1, t2 = random.sample(teams, 2)
        toss_winner = random.choice([t1, t2])
        toss_decision = random.choice(['bat', 'field'])
        venue = random.choice(venues)
        
        t1_weight = 1.5 if t1 in ['Chennai Super Kings', 'Mumbai Indians'] else 1.0
        t2_weight = 1.5 if t2 in ['Chennai Super Kings', 'Mumbai Indians'] else 1.0
        
        winner = t1 if random.random() < (t1_weight / (t1_weight + t2_weight)) else t2
        
        date = start_date + timedelta(days=i)
        season = 2014 + (i // 60)
        
        matches_data.append([
            i, season, 'City', date.strftime('%Y-%m-%d'), 
            t1, t2, toss_winner, toss_decision, 'normal', 0, winner, 
            random.randint(0, 50), random.randint(0, 10), random.choice(players), venue, 'Ump1', 'Ump2', 'Ump3'
        ])
        
    matches_df = pd.DataFrame(matches_data, columns=[
        'id','season','city','date','team1','team2','toss_winner','toss_decision','result',
        'dl_applied','winner','win_by_runs','win_by_wickets','player_of_match','venue','umpire1','umpire2','umpire3'
    ])
    matches_df.to_csv('matches.csv', index=False)
    print("Generated matches.csv with 600 records (10 seasons).")
    
    # 2. Deliveries Data (Player Level Data)
    deliveries_data = []
    for match_id in range(1, 601):
        # Generate ~200 deliveries per match (simplified)
        for ball in range(1, 121): 
            batsman = random.choice(players)
            bowler = random.choice(players)
            batsman_runs = random.choices([0, 1, 2, 3, 4, 6], weights=[40, 30, 10, 2, 10, 8])[0]
            player_dismissed = batsman if random.random() < 0.05 else None
            dismissal_kind = random.choice(['caught', 'bowled', 'lbw', 'run out']) if player_dismissed else None
            
            deliveries_data.append([
                match_id, 1, 'BatTeam', 'BowlTeam', (ball//6)+1, (ball%6)+1, batsman, 'NonStriker', bowler, 
                0, 0, 0, 0, 0, 0, batsman_runs, 0, batsman_runs, player_dismissed, dismissal_kind, 'Fielder'
            ])
            
    deliveries_df = pd.DataFrame(deliveries_data, columns=[
        'match_id', 'inning', 'batting_team', 'bowling_team', 'over', 'ball', 'batsman', 'non_striker', 'bowler', 
        'is_super_over', 'wide_runs', 'bye_runs', 'legbye_runs', 'noball_runs', 'penalty_runs', 'batsman_runs', 
        'extra_runs', 'total_runs', 'player_dismissed', 'dismissal_kind', 'fielder'
    ])
    deliveries_df.to_csv('deliveries.csv', index=False)
    print(f"Generated deliveries.csv with {len(deliveries_df)} records for player stats.")

if __name__ == '__main__':
    generate_dummy_data()
