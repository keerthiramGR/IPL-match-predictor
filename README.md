# 🏏 Advanced IPL Match Predictor & Analytics Hub

An elite, production-grade Machine Learning project designed to predict Indian Premier League (IPL) match outcomes and provide deep historical player & team analytics. 

This project utilizes 15 years of historical Kaggle data and dynamically scrapes the **Live 2026 IPL Official Squads** and **Hall of Fame Stats** to supercharge its predictions!

## 🌟 Key Features

### 🤖 Player-Driven Machine Learning Predictor
- **Dynamic Squad Selection:** Predict outcomes by selecting the exact Playing XI from the real, active IPL Squads.
- **Squad Power Heuristics:** The ML Baseline (Logistic Regression / XGBoost) automatically adjusts its confidence probability by cross-referencing your selected XI with their **Official Hall of Fame** run-scoring records and strike rates!
- **Advanced Feature Engineering:** Computes Time-Series decay weighting, Head-to-Head win rates, Toss Impact, and Team Momentum.

### 📊 Comprehensive Interactive Dashboards (Streamlit + Plotly)
- **🏆 Official Hall of Fame:** Automatically scraped live data from `iplt20.com` showing the all-time Top 50 Run-Scorers, with advanced Consistency vs Explosiveness scatter plots.
- **🛡️ Active Squads:** Explores the official, live rosters for all 10 active IPL Franchises.
- **⚔️ Head-to-Head Analytics:** Choose any two franchises to see their historical win distribution pie charts and recent past encounters.
- **⭐ Player Progression:** Track any player's run-scoring trends across 10 years of IPL history with dynamic line charts and dismissal analysis.

## 🛠️ Project Structure
```text
.
├── README.md                  # Instructions and documentation
├── requirements.txt           # Python dependencies
├── app.py                     # The massive Streamlit Multi-Page Analytics Hub
├── train_pipeline.py          # ML training pipeline and Hyperparameter Tuner
├── scrape_squads.py           # Web scraper to pull live official IPL Squads
├── download_kaggle_data.py    # Script to download the 15-year Kaggle dataset
├── generate_dummy_data.py     # Script to generate a test dataset instantly
├── models/                    # Pickled AI Models and Data Encoders
└── plots/                     # AI Feature Importance and Confusion Matrices
```

## 🚀 Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the Real Dataset
The actual historical data contains over 70,000 ball-by-ball deliveries. Download it directly using the script:
```bash
python download_kaggle_data.py
```

### 3. Fetch the Live IPL Squads
To ensure your predictor is using the most up-to-date IPL rosters:
```bash
python scrape_squads.py
```

### 4. Train the AI Models
Run the machine learning pipeline to generate Head-to-Head statistics, tune the Random Forest and XGBoost models, and save the intelligence:
```bash
python train_pipeline.py
```

### 5. Launch the Web Application
Start the massive Streamlit dashboard:
```bash
streamlit run app.py
```
*Your browser will automatically open at `http://localhost:8501`.*
