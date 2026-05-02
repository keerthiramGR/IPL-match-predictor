import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px

# --- PAGE CONFIG ---
st.set_page_config(page_title="IPL Analytics Pro", page_icon="🏏", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1A2980 0%, #26D0CE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        color: #26D0CE;
        font-weight: bold;
    }
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #1A2980 0%, #26D0CE 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 15px rgba(38, 208, 206, 0.4);
    }
    .player-card {
        background-color: #1e1e1e;
        border-left: 4px solid #26D0CE;
        padding: 10px;
        margin-bottom: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(ttl=60)
def load_ml_artifacts():
    if not os.path.exists('models/best_model.pkl') or not os.path.exists('models/encoders.pkl'):
        return None, None
    with open('models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

@st.cache_data(ttl=60)
def load_data():
    squads = pd.read_csv('current_squads.csv') if os.path.exists('current_squads.csv') else None
    real_stats = pd.read_csv('real_player_stats.csv') if os.path.exists('real_player_stats.csv') else None
    
    deliv = None
    matches = None
    if os.path.exists('deliveries.csv') and os.path.exists('matches.csv'):
        deliv = pd.read_csv('deliveries.csv')
        matches = pd.read_csv('matches.csv')
        deliv = deliv.merge(matches[['id', 'season']], left_on='match_id', right_on='id', how='left')
        
    return squads, real_stats, deliv, matches

model, encoders = load_ml_artifacts()

if model is None:
    st.error("Model not found! Please run `python train_pipeline.py` first to train the model.")
    st.stop()

df = encoders['raw_df']
teams = sorted(encoders['team_encoder'].classes_)
venues = sorted(encoders['venue_encoder'].classes_)
toss_decisions = sorted(encoders['toss_decision_encoder'].classes_)

squads_df, real_stats_df, deliv_df, matches_df = load_data()

st.sidebar.markdown("<h2 style='text-align: center; color: #26D0CE;'>IPL PRO HUB</h2>", unsafe_allow_html=True)
page = st.sidebar.radio("", ["🤖 Match Predictor (Live Squads)", "🛡️ Current Squads", "📊 Team Dashboards", "⚔️ Head-to-Head", "⭐ Player Statistics", "🏆 IPL Hall of Fame"])

st.sidebar.markdown("---")
st.sidebar.info("🧠 The Machine Learning models are currently trained on **Simulated Data** for testing. To train on real historical outcomes, place the official IPL `matches.csv` in this directory and run `python train_pipeline.py`!")

# Helper Function for Player Power
def calculate_squad_power(selected_players, real_stats, deliv):
    power = 0
    experience = 0
    if real_stats is not None:
        for p in selected_players:
            player_stat = real_stats[real_stats['Player'].str.contains(p, case=False, na=False)]
            if len(player_stat) > 0:
                power += float(player_stat.iloc[0]['SR']) * 0.1 # Weight strike rate
                power += float(player_stat.iloc[0]['Runs']) * 0.01 # Weight runs
                experience += float(player_stat.iloc[0]['Mat'])
    return power, experience

# ----------------- PAGE 1: PREDICTOR -----------------
if page == "🤖 Match Predictor (Live Squads)":
    st.markdown("<h1 class='main-header'>Match Prediction Engine</h1>", unsafe_allow_html=True)
    st.markdown("Use the advanced machine learning model combined with **Live Official Squad Analysis** to simulate outcomes.")
    
    with st.container():
        st.markdown("### 🏟️ Match Setup")
        col1, col2 = st.columns(2)
        with col1:
            team1 = st.selectbox("Team 1 (Home/Batting First)", teams)
            toss_winner = st.selectbox("Toss Winner", [team1, team2] if 'team2' in locals() else teams)
        with col2:
            team2 = st.selectbox("Team 2 (Away/Bowling First)", teams, index=1 if len(teams) > 1 else 0)
            toss_decision = st.selectbox("Toss Decision", toss_decisions)
            
        venue = st.selectbox("Select Venue", venues)
        
    st.markdown("---")
    st.markdown("### 🏏 Select Playing XI")
    st.info("Select 11 players for each team. The AI will cross-reference your selections with their Official Hall of Fame stats and mathematically adjust the team's chance of winning based on real-world firepower!")
    
    col_t1, col_t2 = st.columns(2)
    
    if squads_df is not None:
        t1_squad = squads_df[squads_df['Team'] == team1]['Player'].tolist()
        t2_squad = squads_df[squads_df['Team'] == team2]['Player'].tolist()
    else:
        t1_squad = [f"{team1} Player {i}" for i in range(1, 15)]
        t2_squad = [f"{team2} Player {i}" for i in range(1, 15)]
        
    with col_t1:
        st.markdown(f"**{team1} Squad**")
        t1_playing_11 = st.multiselect(f"Select 11 for {team1}", t1_squad, default=t1_squad[:11] if len(t1_squad)>=11 else t1_squad)
        
    with col_t2:
        st.markdown(f"**{team2} Squad**")
        t2_playing_11 = st.multiselect(f"Select 11 for {team2}", t2_squad, default=t2_squad[:11] if len(t2_squad)>=11 else t2_squad)
    
    if team1 == team2:
        st.error("⚠️ Team 1 and Team 2 cannot be the same!")
    elif len(t1_playing_11) != 11 or len(t2_playing_11) != 11:
        st.warning("⚠️ Please select exactly 11 players for both teams to unlock the prediction engine.")
    else:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Predict Match Outcome", use_container_width=True):
            with st.spinner("Crunching AI Models and calculating Squad Firepower..."):
                t_tuple = tuple(sorted([team1, team2]))
                if t_tuple in encoders['h2h_stats']:
                    wins = encoders['h2h_stats'][t_tuple]['team1_wins']
                    total = encoders['h2h_stats'][t_tuple]['total']
                    h2h_win_rate = (wins / total) if total > 0 else 0.5
                    if team1 != t_tuple[0]: h2h_win_rate = 1.0 - h2h_win_rate
                else:
                    h2h_win_rate = 0.5
                
                team1_enc = encoders['team_encoder'].transform([team1])[0]
                team2_enc = encoders['team_encoder'].transform([team2])[0]
                venue_enc = encoders['venue_encoder'].transform([venue])[0]
                toss_winner_is_team1 = 1 if toss_winner == team1 else 0
                toss_decision_enc = encoders['toss_decision_encoder'].transform([toss_decision])[0]
                
                team1_str = encoders['team_win_rate'].get(team1, 0.5)
                team2_str = encoders['team_win_rate'].get(team2, 0.5)
                
                input_data = pd.DataFrame([[
                    team1_enc, team2_enc, venue_enc, toss_winner_is_team1, toss_decision_enc,
                    team1_str, team2_str, team1_str, team2_str, h2h_win_rate
                ]], columns=encoders['features'])
                
                num_cols = ['team1_strength', 'team2_strength', 'team1_recent_form', 'team2_recent_form', 'h2h_win_rate']
                input_data[num_cols] = encoders['scaler'].transform(input_data[num_cols])
                
                prob = model.predict_proba(input_data)[0]
                
                t1_power, t1_exp = calculate_squad_power(t1_playing_11, real_stats_df, deliv_df)
                t2_power, t2_exp = calculate_squad_power(t2_playing_11, real_stats_df, deliv_df)
                
                power_diff = t1_power - t2_power
                shift = max(min(power_diff * 0.001, 0.20), -0.20) # Max 20% swing based on squad power
                
                final_prob_t1 = min(max(prob[1] + shift, 0.05), 0.95)
                final_prob_t2 = 1.0 - final_prob_t1
                
                pred_class = 1 if final_prob_t1 > final_prob_t2 else 0
                winner = team1 if pred_class == 1 else team2
                
                st.markdown("---")
                st.markdown(f"<h2 style='text-align: center;'>🏆 Predicted Winner: <span style='color:#26D0CE;'>{winner}</span></h2>", unsafe_allow_html=True)
                
                c1, c2 = st.columns(2)
                c1.metric(f"{team1} Squad Power Rating", f"{int(t1_power)} pts")
                c2.metric(f"{team2} Squad Power Rating", f"{int(t2_power)} pts")
                
                fig = px.pie(
                    names=[team1, team2], 
                    values=[final_prob_t1*100, final_prob_t2*100],
                    title="Final AI Confidence (Baseline ML + Selected Player Power Adjusted)",
                    color_discrete_sequence=['#26D0CE', '#FF4B4B'] if pred_class == 1 else ['#FF4B4B', '#26D0CE'],
                    hole=0.5
                )
                fig.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#000000', width=2)))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 2: CURRENT SQUADS -----------------
elif page == "🛡️ Current Squads":
    st.markdown("<h1 class='main-header'>Official Active Squads</h1>", unsafe_allow_html=True)
    st.markdown("Explore the official rosters for the current IPL season, extracted live from the official records.")
    
    if squads_df is not None:
        selected_team = st.selectbox("Select Team Roster", sorted(squads_df['Team'].unique()))
        team_squad = squads_df[squads_df['Team'] == selected_team]['Player'].tolist()
        
        st.markdown(f"### {selected_team} ({len(team_squad)} Players)")
        
        cols = st.columns(4)
        for i, player in enumerate(team_squad):
            with cols[i % 4]:
                st.markdown(f"<div class='player-card'>👤 <b>{player}</b></div>", unsafe_allow_html=True)
    else:
        st.error("Squads data not found. Please run `python scrape_squads.py`.")

# ----------------- PAGE 3: TEAM DASHBOARDS -----------------
elif page == "📊 Team Dashboards":
    st.markdown("<h1 class='main-header'>Tournament Analytics</h1>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Seasons Tracked", len(df['season'].unique()))
    col2.metric("Total Matches", len(df))
    col3.metric("Venues Covered", len(df['venue'].unique()))
    st.markdown("---")
    wins_df = df['winner'].value_counts().reset_index()
    wins_df.columns = ['Team', 'Wins']
    fig_wins = px.bar(wins_df, x='Wins', y='Team', orientation='h', title="All-Time Most Successful Teams", color='Wins', color_continuous_scale='viridis')
    fig_wins.update_layout(yaxis={'categoryorder':'total ascending'}, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_wins, use_container_width=True)

# ----------------- PAGE 4: HEAD-TO-HEAD -----------------
elif page == "⚔️ Head-to-Head":
    st.markdown("<h1 class='main-header'>Head-to-Head Analytics</h1>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    t1 = col1.selectbox("Select First Team", teams, key='h2h_t1')
    t2 = col2.selectbox("Select Second Team", teams, index=1 if len(teams) > 1 else 0, key='h2h_t2')
    
    if t1 == t2:
        st.warning("Please select different teams.")
    else:
        h2h_matches = df[((df['team1'] == t1) & (df['team2'] == t2)) | ((df['team1'] == t2) & (df['team2'] == t1))]
        st.markdown("---")
        if len(h2h_matches) > 0:
            c1, c2, c3 = st.columns(3)
            t1_wins = len(h2h_matches[h2h_matches['winner'] == t1])
            t2_wins = len(h2h_matches[h2h_matches['winner'] == t2])
            c1.metric(f"{t1} Wins", t1_wins)
            c2.metric("Total Encounters", len(h2h_matches))
            c3.metric(f"{t2} Wins", t2_wins)
            fig_pie = px.pie(names=[t1, t2], values=[t1_wins, t2_wins], title="Win Distribution", hole=0.4, color_discrete_sequence=['#1A2980', '#26D0CE'])
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pie, use_container_width=True)
            st.subheader("Last 5 Encounters")
            recent = h2h_matches[['date', 'venue', 'toss_winner', 'toss_decision', 'winner']].sort_values('date', ascending=False).head(5)
            st.dataframe(recent, use_container_width=True)
        else:
            st.info("No historical matches found between these two teams.")

# ----------------- PAGE 5: PLAYER STATISTICS -----------------
elif page == "⭐ Player Statistics":
    st.markdown("<h1 class='main-header'>Player Analytics</h1>", unsafe_allow_html=True)
    st.markdown("Deep dive into the 10-season historical stats of any player, and filter players easily by their current IPL franchise.")
    
    if deliv_df is None:
        st.warning("Player level data (`deliveries.csv`) not found. Please run `python generate_dummy_data.py` to generate sample data.")
    else:
        if squads_df is not None:
            team_filter = st.selectbox("Filter Players by Current Team", ["All Teams"] + sorted(squads_df['Team'].unique().tolist()))
            if team_filter != "All Teams":
                valid_players = squads_df[squads_df['Team'] == team_filter]['Player'].tolist()
            else:
                valid_players = sorted(deliv_df['batsman'].dropna().unique().tolist() + (squads_df['Player'].tolist() if squads_df is not None else []))
        else:
            valid_players = sorted(deliv_df['batsman'].dropna().unique().tolist())
            
        selected_player = st.selectbox("Search for a Player", set(valid_players))
        
        st.markdown("---")
        
        if real_stats_df is not None:
            off_stat = real_stats_df[real_stats_df['Player'].str.contains(selected_player, case=False, na=False)]
            if len(off_stat) > 0:
                st.success(f"🏆 Official Hall of Fame Record Found for **{selected_player}**!")
                r = off_stat.iloc[0]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Official IPL Runs", r['Runs'])
                c2.metric("Official Strike Rate", r['SR'])
                c3.metric("Batting Average", r['Avg'])
                c4.metric("Centuries (100s)", r['100'])
                st.markdown("---")
        
        player_data = deliv_df[deliv_df['batsman'] == selected_player]
        if len(player_data) > 0:
            season_runs = player_data.groupby('season')['batsman_runs'].sum().reset_index()
            total_runs = player_data['batsman_runs'].sum()
            total_balls = len(player_data)
            strike_rate = (total_runs / total_balls) * 100 if total_balls > 0 else 0
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Historical Data Runs", total_runs)
            c2.metric("Balls Faced", total_balls)
            c3.metric("Dataset Strike Rate", f"{strike_rate:.2f}")
            
            st.markdown("### Runs Scored per Season (Last 10 Years)")
            fig_runs = px.line(season_runs, x='season', y='batsman_runs', markers=True, title=f"{selected_player}'s Run Progression", labels={'season': 'IPL Season', 'batsman_runs': 'Total Runs'}, color_discrete_sequence=['#26D0CE'])
            fig_runs.update_traces(line=dict(width=3), marker=dict(size=8))
            fig_runs.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis=dict(dtick=1))
            st.plotly_chart(fig_runs, use_container_width=True)
            
            st.markdown("### Dismissal Analysis")
            dismissals = player_data[player_data['player_dismissed'] == selected_player]['dismissal_kind'].value_counts().reset_index()
            dismissals.columns = ['Dismissal Type', 'Count']
            if len(dismissals) > 0:
                fig_out = px.pie(dismissals, names='Dismissal Type', values='Count', hole=0.4, color_discrete_sequence=px.colors.sequential.Teal)
                fig_out.update_layout(paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_out, use_container_width=True)
        else:
            st.info("No ball-by-ball history found for this player in the dataset.")

# ----------------- PAGE 6: REAL DATA HALL OF FAME -----------------
elif page == "🏆 IPL Hall of Fame":
    st.markdown("<h1 class='main-header'>IPL Hall of Fame (Official Most Runs)</h1>", unsafe_allow_html=True)
    st.markdown("Live extracted real data from the **official IPLT20 website**, containing the Top 50 highest run-scorers in IPL history.")
    if real_stats_df is not None:
        real_df = real_stats_df
        st.markdown("### 👑 Top 3 All-Time Scorer Kings")
        c1, c2, c3 = st.columns(3)
        top1 = real_df.iloc[0]
        top2 = real_df.iloc[1]
        top3 = real_df.iloc[2]
        c1.metric(f"🥇 {top1['Player']}", f"{top1['Runs']} Runs", f"{top1['Team']} | Avg: {top1['Avg']}")
        c2.metric(f"🥈 {top2['Player']}", f"{top2['Runs']} Runs", f"{top2['Team']} | Avg: {top2['Avg']}")
        c3.metric(f"🥉 {top3['Player']}", f"{top3['Runs']} Runs", f"{top3['Team']} | Avg: {top3['Avg']}")
        st.markdown("---")
        st.markdown("### Top 15 Run Machines")
        top_15 = real_df.head(15).sort_values('Runs', ascending=True)
        fig_runs = px.bar(top_15, x='Runs', y='Player', orientation='h', color='Runs', color_continuous_scale='plasma', text='Runs')
        fig_runs.update_traces(textposition='outside')
        fig_runs.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_runs, use_container_width=True)
        st.markdown("### Consistency vs Explosiveness (Strike Rate vs Average)")
        fig_scatter = px.scatter(real_df, x='Avg', y='SR', size='Runs', color='100', hover_name='Player', title="Higher is better for both Avg & Strike Rate. Bubble size = Total Runs", labels={'Avg': 'Batting Average', 'SR': 'Strike Rate', '100': 'Centuries'}, color_continuous_scale='viridis')
        fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.markdown("### 📋 Official Top 50 Leaderboard")
        st.dataframe(real_df.drop(columns=['POS']), use_container_width=True, hide_index=True)
    else:
        st.error("Could not find the official stats file.")
