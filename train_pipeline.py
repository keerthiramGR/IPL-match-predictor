import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

def load_data(matches_path):
    print("Loading data...")
    try:
        matches = pd.read_csv(matches_path)
        # Drop matches with no result
        matches = matches.dropna(subset=['winner', 'team1', 'team2', 'toss_winner', 'toss_decision', 'venue'])
        
        # Standardize team names
        team_mapping = {
            'Delhi Daredevils': 'Delhi Capitals',
            'Kings XI Punjab': 'Punjab Kings',
            'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
            'Deccan Chargers': 'Sunrisers Hyderabad'
        }
        matches.replace(team_mapping, inplace=True)
        
        # Keep ONLY the active 10 franchises
        active_teams = [
            'Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans',
            'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians',
            'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bengaluru',
            'Sunrisers Hyderabad'
        ]
        # Standardize venue names
        venue_mapping = {
            'M Chinnaswamy Stadium': 'M. Chinnaswamy Stadium',
            'M.Chinnaswamy Stadium': 'M. Chinnaswamy Stadium',
            'MA Chidambaram Stadium, Chepauk': 'M. A. Chidambaram Stadium',
            'MA Chidambaram Stadium': 'M. A. Chidambaram Stadium',
            'Feroz Shah Kotla': 'Arun Jaitley Stadium',
            'Sardar Patel Stadium, Motera': 'Narendra Modi Stadium',
            'Narendra Modi Stadium, Ahmedabad': 'Narendra Modi Stadium',
            'Rajiv Gandhi International Stadium, Uppal': 'Rajiv Gandhi International Cricket Stadium',
            'Rajiv Gandhi Intl. Cricket Stadium': 'Rajiv Gandhi International Cricket Stadium',
            'Wankhede Stadium, Mumbai': 'Wankhede Stadium',
            'Punjab Cricket Association Stadium, Mohali': 'Maharaja Yadavindra Singh International Cricket Stadium',
            'Punjab Cricket Association IS Bindra Stadium, Mohali': 'Maharaja Yadavindra Singh International Cricket Stadium',
            'Ekana Cricket Stadium': 'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium',
            'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow': 'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium',
            'Himachal Pradesh Cricket Association Stadium, Dharamsala': 'Himachal Pradesh Cricket Association Stadium',
            'Barsapara Cricket Stadium, Guwahati': 'Barsapara Cricket Stadium'
        }
        matches['venue'] = matches['venue'].replace(venue_mapping)
        
        active_venues = [
            'Narendra Modi Stadium', 'M. Chinnaswamy Stadium', 'M. A. Chidambaram Stadium',
            'Arun Jaitley Stadium', 'Rajiv Gandhi International Cricket Stadium',
            'Sawai Mansingh Stadium', 'Eden Gardens',
            'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium',
            'Wankhede Stadium', 'Maharaja Yadavindra Singh International Cricket Stadium',
            'Himachal Pradesh Cricket Association Stadium',
            'Shaheed Veer Narayan Singh International Stadium',
            'Barsapara Cricket Stadium'
        ]
        
        matches = matches[matches['team1'].isin(active_teams) & matches['team2'].isin(active_teams)]
        matches = matches[matches['venue'].isin(active_venues)]
        
        return matches
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def compute_recent_form(df):
    """Computes the recent form (win % in last 5 matches) for each team before the given match."""
    df['date'] = pd.to_datetime(df['date'], format='mixed', dayfirst=True)
    df = df.sort_values(by='date').reset_index(drop=True)
    
    team_recent_form = {}
    team1_form = []
    team2_form = []
    
    for idx, row in df.iterrows():
        t1, t2 = row['team1'], row['team2']
        
        if t1 not in team_recent_form: team_recent_form[t1] = []
        form1 = sum(team_recent_form[t1][-5:]) / len(team_recent_form[t1][-5:]) if len(team_recent_form[t1]) > 0 else 0.5
        team1_form.append(form1)
        
        if t2 not in team_recent_form: team_recent_form[t2] = []
        form2 = sum(team_recent_form[t2][-5:]) / len(team_recent_form[t2][-5:]) if len(team_recent_form[t2]) > 0 else 0.5
        team2_form.append(form2)
        
        team_recent_form[t1].append(1 if row['winner'] == t1 else 0)
        team_recent_form[t2].append(1 if row['winner'] == t2 else 0)
        
    df['team1_recent_form'] = team1_form
    df['team2_recent_form'] = team2_form
    return df

def feature_engineering(df):
    print("Performing advanced feature engineering...")
    df = compute_recent_form(df)
    
    # 1. Team strength (Historical win rate)
    team_wins = df['winner'].value_counts()
    team_matches = df['team1'].value_counts() + df['team2'].value_counts()
    team_win_rate = (team_wins / team_matches).fillna(0.5).to_dict()
    
    df['team1_strength'] = df['team1'].map(team_win_rate)
    df['team2_strength'] = df['team2'].map(team_win_rate)
    
    # 2. Head-to-Head historical win rate
    h2h_stats = {}
    h2h_feature = []
    for idx, row in df.iterrows():
        teams = tuple(sorted([row['team1'], row['team2']]))
        if teams not in h2h_stats:
            h2h_stats[teams] = {'team1_wins': 0, 'total': 0}
            
        # Calculate historical h2h win rate for team1
        wins = h2h_stats[teams]['team1_wins']
        total = h2h_stats[teams]['total']
        h2h_win_rate = (wins / total) if total > 0 else 0.5
        
        # If the row's team1 is not the sorted first team, invert the win rate
        if row['team1'] != teams[0]:
            h2h_win_rate = 1.0 - h2h_win_rate
            
        h2h_feature.append(h2h_win_rate)
        
        # Update stats
        if row['winner'] == teams[0]:
            h2h_stats[teams]['team1_wins'] += 1
        h2h_stats[teams]['total'] += 1

    df['h2h_win_rate'] = h2h_feature

    # 3. Toss impact
    df['toss_winner_is_team1'] = (df['toss_winner'] == df['team1']).astype(int)
    
    # Encode categorical variables
    encoder = LabelEncoder()
    teams = pd.concat([df['team1'], df['team2']]).unique()
    encoder.fit(teams)
    
    df['team1_encoded'] = encoder.transform(df['team1'])
    df['team2_encoded'] = encoder.transform(df['team2'])
    
    venue_encoder = LabelEncoder()
    df['venue_encoded'] = venue_encoder.fit_transform(df['venue'])
    
    toss_decision_encoder = LabelEncoder()
    df['toss_decision_encoded'] = toss_decision_encoder.fit_transform(df['toss_decision'])
    
    # Target variable: 1 if team1 wins, 0 if team2 wins
    df['target'] = (df['winner'] == df['team1']).astype(int)
    
    # Time-based Sample Weighting (recent matches have higher weight)
    # Using 'season' or 'id' to create decaying weights
    min_season = df['season'].min()
    max_season = df['season'].max()
    if max_season > min_season:
        df['sample_weight'] = 1.0 + (df['season'] - min_season) / (max_season - min_season)
    else:
        df['sample_weight'] = 1.0
        
    features = [
        'team1_encoded', 'team2_encoded', 'venue_encoded', 
        'toss_winner_is_team1', 'toss_decision_encoded', 
        'team1_strength', 'team2_strength',
        'team1_recent_form', 'team2_recent_form', 'h2h_win_rate'
    ]
    
    X = df[features].copy()
    y = df['target'].copy()
    weights = df['sample_weight'].copy()
    
    # Normalize numerical features
    scaler = StandardScaler()
    num_cols = ['team1_strength', 'team2_strength', 'team1_recent_form', 'team2_recent_form', 'h2h_win_rate']
    X.loc[:, num_cols] = scaler.fit_transform(X[num_cols])
    
    encoders = {
        'team_encoder': encoder,
        'venue_encoder': venue_encoder,
        'toss_decision_encoder': toss_decision_encoder,
        'scaler': scaler,
        'team_win_rate': team_win_rate,
        'h2h_stats': h2h_stats,
        'features': features,
        'raw_df': df # Saving raw data for the dashboard
    }
    
    return X, y, weights, encoders

def train_models(X, y, weights):
    print("Splitting dataset and performing hyperparameter tuning...")
    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(X, y, weights, test_size=0.2, random_state=42)
    
    # 1. Simple Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train, sample_weight=w_train)
    
    # 2. Hyperparameter Tuning for Random Forest
    rf_params = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10],
        'min_samples_split': [2, 5]
    }
    print("Tuning Random Forest...")
    rf_search = RandomizedSearchCV(RandomForestClassifier(random_state=42), rf_params, n_iter=3, cv=3, random_state=42)
    rf_search.fit(X_train, y_train)
    
    # 3. Hyperparameter Tuning for XGBoost
    xgb_params = {
        'n_estimators': [50, 100],
        'learning_rate': [0.01, 0.1],
        'max_depth': [3, 5]
    }
    print("Tuning XGBoost...")
    xgb_search = RandomizedSearchCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42), xgb_params, n_iter=3, cv=3, random_state=42)
    xgb_search.fit(X_train, y_train)

    models = {
        'Logistic Regression': lr_model,
        'Random Forest (Tuned)': rf_search.best_estimator_,
        'XGBoost (Tuned)': xgb_search.best_estimator_
    }
    
    results = {}
    best_model = None
    best_acc = 0
    best_model_name = ""
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': acc,
            'confusion_matrix': cm
        }
        print(f"{name} - Test Accuracy: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with Accuracy: {best_acc:.4f}")
    return results, best_model, best_model_name, X_test, y_test

def visualize_results(results, best_model_name, X, best_model):
    print("Generating visualizations...")
    os.makedirs('plots', exist_ok=True)
    
    names = list(results.keys())
    accuracies = [results[n]['accuracy'] for n in names]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=names, y=accuracies, palette='viridis')
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.0)
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', va='bottom')
    plt.savefig('plots/accuracy_comparison.png')
    plt.close()
    
    cm = results[best_model_name]['confusion_matrix']
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('plots/confusion_matrix.png')
    plt.close()
    
    if hasattr(best_model, 'feature_importances_'):
        plt.figure(figsize=(10, 6))
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = X.columns
        
        sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette='magma')
        plt.title(f'Feature Importance - {best_model_name}')
        plt.tight_layout()
        plt.savefig('plots/feature_importance.png')
        plt.close()
    print("Visualizations saved in 'plots' directory.")

def save_artifacts(model, encoders):
    print("Saving model and encoders...")
    os.makedirs('models', exist_ok=True)
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('models/encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    print("Saved successfully.")

if __name__ == "__main__":
    if not os.path.exists("matches.csv"):
        print("Please place 'matches.csv' in the project root directory and run again.")
    else:
        df = load_data("matches.csv")
        if df is not None:
            X, y, weights, encoders = feature_engineering(df)
            results, best_model, best_model_name, X_test, y_test = train_models(X, y, weights)
            visualize_results(results, best_model_name, X, best_model)
            save_artifacts(best_model, encoders)
            print("\nPipeline completed successfully! You can now run `streamlit run app.py` to start the UI.")
