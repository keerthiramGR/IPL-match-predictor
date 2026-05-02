import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

def scrape_squads():
    print("Scraping team links...")
    base_url = 'https://www.iplt20.com/teams'
    res = requests.get(base_url)
    soup = BeautifulSoup(res.text, 'html.parser')
    
    links = soup.find_all('a', href=True)
    team_links = list(set([l['href'] for l in links if '/teams/' in l['href'] and len(l['href'].split('/')) > 4]))
    
    # Clean links
    valid_teams = []
    for link in team_links:
        if not link.startswith('http'):
            link = 'https://www.iplt20.com' + link
        valid_teams.append(link)
        
    all_players = []
    
    for url in valid_teams:
        team_slug = url.split('/')[-1]
        team_name = team_slug.replace('-', ' ').title()
        
        # Mapping to our dataset standard names
        mapping = {
            'Punjab Kings': 'Punjab Kings',
            'Delhi Capitals': 'Delhi Capitals',
            'Rajasthan Royals': 'Rajasthan Royals',
            'Mumbai Indians': 'Mumbai Indians',
            'Gujarat Titans': 'Gujarat Titans',
            'Lucknow Super Giants': 'Lucknow Super Giants',
            'Sunrisers Hyderabad': 'Sunrisers Hyderabad',
            'Chennai Super Kings': 'Chennai Super Kings',
            'Kolkata Knight Riders': 'Kolkata Knight Riders',
            'Royal Challengers Bengaluru': 'Royal Challengers Bengaluru'
        }
        std_team_name = mapping.get(team_name, team_name)
        
        print(f"Scraping {std_team_name}...")
        try:
            r = requests.get(url)
            s = BeautifulSoup(r.text, 'html.parser')
            players = s.select('.ih-p-name')
            for p in players:
                name = p.text.strip()
                if name:
                    all_players.append({'Team': std_team_name, 'Player': name})
            time.sleep(1) # Be polite
        except Exception as e:
            print(f"Error on {url}: {e}")
            
    df = pd.DataFrame(all_players)
    # Drop duplicates just in case
    df = df.drop_duplicates()
    df.to_csv('current_squads.csv', index=False)
    print(f"Saved {len(df)} players to current_squads.csv")

if __name__ == '__main__':
    scrape_squads()
