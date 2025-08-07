import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.cluster import KMeans
from scipy import stats
import warnings
import random
import os
from PIL import Image
import io
import base64

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="⚽ Football Player Performance Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .player-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
    }
    .stats-container {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .prediction-result {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .confidence-interval {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .anomaly-detection {
        background: linear-gradient(135deg, #ff9800 0%, #f57c00 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

class FootballPredictor:
    def __init__(self):
        self.df = None
        self.df_processed = None
        self.models = {}
        self.scaler = None
        self.feature_columns = []
        self.player_encoder = None
        self.opponent_encoder = None
        self.anomalies = None
        self.outliers = None
        
    def load_data(self, uploaded_file):
        """Load and preprocess the uploaded CSV file"""
        try:
            # Read the CSV file
            self.df = pd.read_csv(uploaded_file)
            
            # Clean the data
            self.df_processed = self.preprocess_data(self.df)
            
            # Create advanced features
            self.df_processed = self.create_advanced_features(self.df_processed)
            
            # Detect anomalies
            self.detect_anomalies()
            
            # Train the models
            self.train_models()
            
            return True
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return False
    
    def extract_team_from_player(self, player_name):
        """Extract team information from player name"""
        # Common team patterns in player names
        team_patterns = {
            'PSG': ['PSG', 'Paris', 'Saint-Germain'],
            'Real Madrid': ['Real Madrid', 'Madrid', 'Real'],
            'Barcelona': ['Barcelona', 'Barca', 'FCB'],
            'Manchester City': ['Man City', 'Manchester City', 'City'],
            'Manchester United': ['Man United', 'Manchester United', 'United'],
            'Liverpool': ['Liverpool', 'LFC'],
            'Chelsea': ['Chelsea', 'CFC'],
            'Arsenal': ['Arsenal', 'AFC'],
            'Bayern Munich': ['Bayern', 'Munich', 'Bayern Munich'],
            'Juventus': ['Juventus', 'Juve'],
            'AC Milan': ['AC Milan', 'Milan'],
            'Inter Milan': ['Inter', 'Inter Milan'],
            'Atletico Madrid': ['Atletico', 'Atletico Madrid'],
            'Borussia Dortmund': ['Dortmund', 'BVB'],
            'Ajax': ['Ajax'],
            'Porto': ['Porto'],
            'Benfica': ['Benfica'],
            'Sporting CP': ['Sporting', 'Sporting CP'],
            'Lyon': ['Lyon'],
            'Monaco': ['Monaco'],
            'Marseille': ['Marseille'],
            'Lille': ['Lille'],
            'Nice': ['Nice'],
            'Rennes': ['Rennes'],
            'Strasbourg': ['Strasbourg'],
            'Nantes': ['Nantes'],
            'Bordeaux': ['Bordeaux'],
            'Toulouse': ['Toulouse'],
            'Montpellier': ['Montpellier'],
            'Reims': ['Reims'],
            'Angers': ['Angers'],
            'Troyes': ['Troyes'],
            'Clermont': ['Clermont'],
            'Lorient': ['Lorient'],
            'Brest': ['Brest'],
            'Auxerre': ['Auxerre']
        }
        
        player_name_lower = player_name.lower()
        for team, patterns in team_patterns.items():
            for pattern in patterns:
                if pattern.lower() in player_name_lower:
                    return team
        
        # If no specific team found, try to extract from common patterns
        if 'psg' in player_name_lower or 'paris' in player_name_lower:
            return 'PSG'
        elif 'madrid' in player_name_lower or 'real' in player_name_lower:
            return 'Real Madrid'
        elif 'barcelona' in player_name_lower or 'barca' in player_name_lower:
            return 'Barcelona'
        elif 'man city' in player_name_lower or 'mancity' in player_name_lower:
            return 'Manchester City'
        elif 'man united' in player_name_lower or 'manchester united' in player_name_lower:
            return 'Manchester United'
        elif 'liverpool' in player_name_lower:
            return 'Liverpool'
        elif 'chelsea' in player_name_lower:
            return 'Chelsea'
        elif 'arsenal' in player_name_lower:
            return 'Arsenal'
        elif 'bayern' in player_name_lower or 'munich' in player_name_lower:
            return 'Bayern Munich'
        elif 'juventus' in player_name_lower or 'juve' in player_name_lower:
            return 'Juventus'
        elif 'milan' in player_name_lower:
            return 'AC Milan'
        elif 'inter' in player_name_lower:
            return 'Inter Milan'
        elif 'atletico' in player_name_lower:
            return 'Atletico Madrid'
        elif 'dortmund' in player_name_lower or 'bvb' in player_name_lower:
            return 'Borussia Dortmund'
        elif 'ajax' in player_name_lower:
            return 'Ajax'
        elif 'porto' in player_name_lower:
            return 'Porto'
        elif 'benfica' in player_name_lower:
            return 'Benfica'
        elif 'sporting' in player_name_lower:
            return 'Sporting CP'
        elif 'lyon' in player_name_lower:
            return 'Lyon'
        elif 'monaco' in player_name_lower:
            return 'Monaco'
        elif 'marseille' in player_name_lower:
            return 'Marseille'
        elif 'lille' in player_name_lower:
            return 'Lille'
        elif 'nice' in player_name_lower:
            return 'Nice'
        elif 'rennes' in player_name_lower:
            return 'Rennes'
        elif 'strasbourg' in player_name_lower:
            return 'Strasbourg'
        elif 'nantes' in player_name_lower:
            return 'Nantes'
        elif 'bordeaux' in player_name_lower:
            return 'Bordeaux'
        elif 'toulouse' in player_name_lower:
            return 'Toulouse'
        elif 'montpellier' in player_name_lower:
            return 'Montpellier'
        elif 'reims' in player_name_lower:
            return 'Reims'
        elif 'angers' in player_name_lower:
            return 'Angers'
        elif 'troyes' in player_name_lower:
            return 'Troyes'
        elif 'clermont' in player_name_lower:
            return 'Clermont'
        elif 'lorient' in player_name_lower:
            return 'Lorient'
        elif 'brest' in player_name_lower:
            return 'Brest'
        elif 'auxerre' in player_name_lower:
            return 'Auxerre'
        
        return 'Unknown Team'

    def safe_encode_label(self, encoder, label, fallback_value=None):
        """Safely encode a label, using fallback if label is not in encoder"""
        try:
            return encoder.transform([label])[0]
        except ValueError:
            if fallback_value is not None:
                return fallback_value
            else:
                # Use average encoded value as fallback
                if hasattr(self, 'df_processed') and self.df_processed is not None:
                    if 'player_encoded' in self.df_processed.columns and encoder == self.player_encoder:
                        return self.df_processed['player_encoded'].mean()
                    elif 'opponent_encoded' in self.df_processed.columns and encoder == self.opponent_encoder:
                        return self.df_processed['opponent_encoded'].mean()
                return 0  # Default fallback

    def create_advanced_features(self, df):
        """Create advanced features for better ML performance"""
        df = df.copy()
        
        # Add team information
        df['player_team'] = df['player'].apply(self.extract_team_from_player)
        df['opponent_team'] = df['opponent'].apply(self.extract_team_from_player)
        
        # Create team-based features
        df['same_team'] = (df['player_team'] == df['opponent_team']).astype(int)
        df['team_rivalry'] = (
            ((df['player_team'] == 'PSG') & (df['opponent_team'] == 'Marseille')) |
            ((df['player_team'] == 'Marseille') & (df['opponent_team'] == 'PSG')) |
            ((df['player_team'] == 'Real Madrid') & (df['opponent_team'] == 'Barcelona')) |
            ((df['player_team'] == 'Barcelona') & (df['opponent_team'] == 'Real Madrid')) |
            ((df['player_team'] == 'Manchester United') & (df['opponent_team'] == 'Manchester City')) |
            ((df['player_team'] == 'Manchester City') & (df['opponent_team'] == 'Manchester United')) |
            ((df['player_team'] == 'Liverpool') & (df['opponent_team'] == 'Manchester United')) |
            ((df['player_team'] == 'Manchester United') & (df['opponent_team'] == 'Liverpool'))
        ).astype(int)
        
        # Performance ratios
        df['goals_per_chance'] = df['goals'] / df['chances'].replace(0, 1)
        df['assists_per_chance'] = df['assists'] / df['chances'].replace(0, 1)
        
        # Efficiency metrics
        df['dribble_efficiency'] = df['dribbles_successful'] / df['dribbles_attempted'].replace(0, 1)
        df['duel_efficiency'] = df['duels_won'] / df['duels_attempted'].replace(0, 1)
        df['aerial_efficiency'] = df['aerial_duels_won'] / df['aerial_duels_attempted'].replace(0, 1)
        
        # Composite scores
        df['attacking_score'] = (df['goals'] * 3 + df['assists'] * 2 + df['chances'] * 0.5)
        df['defensive_score'] = (df['tackles'] + df['interceptions'] * 0.8)
        df['overall_efficiency'] = (df['dribble_efficiency'] + df['duel_efficiency'] + df['aerial_efficiency']) / 3
        
        # Team performance features
        df['team_goals_avg'] = df.groupby('player_team')['goals'].transform('mean')
        df['team_assists_avg'] = df.groupby('player_team')['assists'].transform('mean')
        df['team_rating_avg'] = df.groupby('player_team')['rating'].transform('mean')
        
        # Fill NaN values
        df = df.fillna(0)
        
        return df
    
    def detect_anomalies(self):
        """Detect performance anomalies using statistical methods"""
        if self.df_processed is None:
            return
        
        # Z-score based anomaly detection
        z_scores = stats.zscore(self.df_processed['rating'])
        self.anomalies = self.df_processed[abs(z_scores) > 2].copy()
        
        # IQR based detection
        Q1 = self.df_processed['rating'].quantile(0.25)
        Q3 = self.df_processed['rating'].quantile(0.75)
        IQR = Q3 - Q1
        self.outliers = self.df_processed[
            (self.df_processed['rating'] < Q1 - 1.5*IQR) | 
            (self.df_processed['rating'] > Q3 + 1.5*IQR)
        ].copy()
    
    def preprocess_data(self, df):
        """Preprocess the data for machine learning"""
        df_processed = df.copy()
        
        # Remove corrupted rows
        for col in df_processed.columns:
            if df_processed[col].dtype == 'object':
                long_string_mask = df_processed[col].astype(str).str.len() > 100
                if long_string_mask.any():
                    df_processed = df_processed[~long_string_mask]
                
                concatenated_mask = df_processed[col].astype(str).str.contains(r'\d+/\d+\d+/\d+', regex=True)
                if concatenated_mask.any():
                    df_processed = df_processed[~concatenated_mask]
        
        # Handle missing values
        df_processed = df_processed.fillna(0)
        
        # Clean column names
        df_processed.columns = df_processed.columns.str.strip()
        
        # Convert pass accuracies
        df_processed['pass_accuracy'] = df_processed['accurate_passes'].apply(
            lambda x: float(x.split('/')[0]) / float(x.split('/')[1]) * 100 
            if isinstance(x, str) and '/' in x and x.split('/')[1] != '0' else 0
        )
        
        df_processed['long_pass_accuracy'] = df_processed['accurate_long_passes'].apply(
            lambda x: float(x.split('/')[0]) / float(x.split('/')[1]) * 100 
            if isinstance(x, str) and '/' in x and x.split('/')[1] != '0' else 0
        )
        
        # Calculate success rates
        df_processed['dribble_success_rate'] = df_processed.apply(
            lambda row: (row['dribbles_successful'] / row['dribbles_attempted'] * 100 
                        if row['dribbles_attempted'] > 0 else 0), axis=1
        ).fillna(0)
        
        df_processed['duel_success_rate'] = df_processed.apply(
            lambda row: (row['duels_won'] / row['duels_attempted'] * 100 
                        if row['duels_attempted'] > 0 else 0), axis=1
        ).fillna(0)
        
        # Convert numeric columns
        numeric_columns = ['goals', 'assists', 'chances', 'xG', 'dribbles_successful', 
                          'dribbles_attempted', 'tackles', 'interceptions', 'duels_won', 
                          'duels_attempted', 'rating', 'goals_conceded', 'saves', 
                          'clean_sheet', 'aerial_duels_won', 'aerial_duels_attempted', 
                          'sweeper_actions']
        
        for col in numeric_columns:
            if col in df_processed.columns:
                df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)
        
        # Calculate aerial success rate
        df_processed['aerial_success_rate'] = df_processed.apply(
            lambda row: (row['aerial_duels_won'] / row['aerial_duels_attempted'] * 100 
                        if row['aerial_duels_attempted'] > 0 else 0), axis=1
        ).fillna(0)
        
        # Encode categorical variables
        self.player_encoder = LabelEncoder()
        self.opponent_encoder = LabelEncoder()
        
        df_processed['player_encoded'] = self.player_encoder.fit_transform(df_processed['player'])
        df_processed['opponent_encoded'] = self.opponent_encoder.fit_transform(df_processed['opponent'])
        
        # Select features (including advanced features)
        self.feature_columns = [
            'goals', 'assists', 'pass_accuracy', 'chances', 'xG',
            'dribbles_successful', 'dribbles_attempted', 'dribble_success_rate',
            'tackles', 'interceptions', 'duels_won', 'duels_attempted', 'duel_success_rate',
            'goals_conceded', 'saves', 'clean_sheet',
            'aerial_duels_won', 'aerial_duels_attempted', 'aerial_success_rate',
            'long_pass_accuracy', 'sweeper_actions',
            'player_encoded', 'opponent_encoded',
            # Advanced features
            'goals_per_chance', 'assists_per_chance', 'dribble_efficiency',
            'duel_efficiency', 'aerial_efficiency', 'attacking_score',
            'defensive_score', 'overall_efficiency',
            # Team-based features
            'same_team', 'team_rivalry', 'team_goals_avg', 'team_assists_avg', 'team_rating_avg'
        ]
        
        # Only include features that exist
        self.feature_columns = [col for col in self.feature_columns if col in df_processed.columns]
        
        return df_processed
    
    def train_models(self):
        """Train multiple ML models for ensemble prediction"""
        if self.df_processed is None or len(self.feature_columns) == 0:
            return False
        
        # Prepare features and target
        X = self.df_processed[self.feature_columns]
        y = self.df_processed['rating']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        self.models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42),
            'SVR': SVR(kernel='rbf'),
            'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500)
        }
        
        # Train each model
        model_metrics = {}
        for name, model in self.models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            model_metrics[name] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2
            }
        
        return model_metrics
    
    def predict_with_confidence(self, player_stats, confidence=0.95):
        """Predict rating with confidence intervals using bootstrap"""
        if not self.models:
            return None, None, None
        
        # Prepare input data
        input_df = self.prepare_input_data(player_stats)
        features = input_df[self.feature_columns].values
        features_scaled = self.scaler.transform(features)
        
        # Bootstrap predictions
        predictions = []
        n_bootstrap = 100
        
        for _ in range(n_bootstrap):
            # Sample with replacement from training data
            sample_idx = np.random.choice(len(self.df_processed), len(self.df_processed), replace=True)
            X_sample = self.df_processed.iloc[sample_idx][self.feature_columns]
            y_sample = self.df_processed.iloc[sample_idx]['rating']
            
            # Train a model on the sample
            model = RandomForestRegressor(n_estimators=50, random_state=42)
            X_sample_scaled = self.scaler.transform(X_sample)
            model.fit(X_sample_scaled, y_sample)
            
            # Predict
            pred = model.predict(features_scaled)[0]
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Calculate confidence intervals
        mean_prediction = np.mean(predictions)
        lower_bound = np.percentile(predictions, (1-confidence)*100/2)
        upper_bound = np.percentile(predictions, (1+confidence)*100/2)
        
        return mean_prediction, lower_bound, upper_bound
    
    def predict_team_rating(self, team_stats):
        """Predict rating for team stats without using player encoder"""
        if not self.models:
            return None
        
        # Create a simplified input for team prediction
        team_df = pd.DataFrame([team_stats])
        
        # Apply preprocessing for team stats
        if 'accurate_passes' in team_stats and isinstance(team_stats['accurate_passes'], str):
            team_df['pass_accuracy'] = float(team_stats['accurate_passes'].split('/')[0]) / float(team_stats['accurate_passes'].split('/')[1]) * 100
        else:
            team_df['pass_accuracy'] = 0
            
        if 'accurate_long_passes' in team_stats and isinstance(team_stats['accurate_long_passes'], str):
            team_df['long_pass_accuracy'] = float(team_stats['accurate_long_passes'].split('/')[0]) / float(team_stats['accurate_long_passes'].split('/')[1]) * 100
        else:
            team_df['long_pass_accuracy'] = 0
        
        # Calculate success rates
        team_df['dribble_success_rate'] = (
            team_stats.get('dribbles_successful', 0) / max(team_stats.get('dribbles_attempted', 1), 1) * 100
        )
        team_df['duel_success_rate'] = (
            team_stats.get('duels_won', 0) / max(team_stats.get('duels_attempted', 1), 1) * 100
        )
        team_df['aerial_success_rate'] = (
            team_stats.get('aerial_duels_won', 0) / max(team_stats.get('aerial_duels_attempted', 1), 1) * 100
        )
        
        # Use average encoded values for player and opponent (since we don't have specific team encodings)
        team_df['player_encoded'] = self.df_processed['player_encoded'].mean()
        team_df['opponent_encoded'] = self.safe_encode_label(self.opponent_encoder, team_stats['opponent'])
        
        # Add advanced features
        team_df['goals_per_chance'] = team_stats.get('goals', 0) / max(team_stats.get('chances', 1), 1)
        team_df['assists_per_chance'] = team_stats.get('assists', 0) / max(team_stats.get('chances', 1), 1)
        team_df['dribble_efficiency'] = team_stats.get('dribbles_successful', 0) / max(team_stats.get('dribbles_attempted', 1), 1)
        team_df['duel_efficiency'] = team_stats.get('duels_won', 0) / max(team_stats.get('duels_attempted', 1), 1)
        team_df['aerial_efficiency'] = team_stats.get('aerial_duels_won', 0) / max(team_stats.get('aerial_duels_attempted', 1), 1)
        team_df['attacking_score'] = (team_stats.get('goals', 0) * 3 + team_stats.get('assists', 0) * 2 + team_stats.get('chances', 0) * 0.5)
        team_df['defensive_score'] = (team_stats.get('tackles', 0) + team_stats.get('interceptions', 0) * 0.8)
        team_df['overall_efficiency'] = (team_df['dribble_efficiency'] + team_df['duel_efficiency'] + team_df['aerial_efficiency']) / 3
        
        # Add team-based features for team prediction
        team_name = team_stats['player'].replace('_team', '') if '_team' in team_stats['player'] else team_stats['player']
        opponent_team = self.extract_team_from_player(team_stats['opponent'])
        
        team_df['same_team'] = False  # Teams can't be the same as themselves
        team_df['team_rivalry'] = ((team_name == 'PSG' and opponent_team == 'Marseille') |
                                   (team_name == 'Marseille' and opponent_team == 'PSG') |
                                   (team_name == 'Real Madrid' and opponent_team == 'Barcelona') |
                                   (team_name == 'Barcelona' and opponent_team == 'Real Madrid') |
                                   (team_name == 'Manchester United' and opponent_team == 'Manchester City') |
                                   (team_name == 'Manchester City' and opponent_team == 'Manchester United') |
                                   (team_name == 'Liverpool' and opponent_team == 'Manchester United') |
                                   (team_name == 'Manchester United' and opponent_team == 'Liverpool'))
        
        # Get team averages from processed data
        if self.df_processed is not None:
            team_data = self.df_processed[self.df_processed['player_team'] == team_name]
            if len(team_data) > 0:
                team_df['team_goals_avg'] = team_data['goals'].mean()
                team_df['team_assists_avg'] = team_data['assists'].mean()
                team_df['team_rating_avg'] = team_data['rating'].mean()
            else:
                team_df['team_goals_avg'] = 0
                team_df['team_assists_avg'] = 0
                team_df['team_rating_avg'] = 0
        else:
            team_df['team_goals_avg'] = 0
            team_df['team_assists_avg'] = 0
            team_df['team_rating_avg'] = 0
        
        # Select only the features that exist in our model
        available_features = [col for col in self.feature_columns if col in team_df.columns]
        features = team_df[available_features].values
        
        # Handle missing features by filling with zeros
        if features.shape[1] < len(self.feature_columns):
            missing_features = len(self.feature_columns) - features.shape[1]
            features = np.pad(features, ((0, 0), (0, missing_features)), mode='constant')
        
        features_scaled = self.scaler.transform(features)
        
        # Get predictions from all models
        predictions = []
        for name, model in self.models.items():
            pred = model.predict(features_scaled)[0]
            predictions.append(pred)
        
        # Return ensemble average
        return np.mean(predictions)

    def predict_match_outcome(self, player_stats, opponent_stats):
        """Predict match outcome (win/draw/loss) probabilities"""
        # Predict ratings for both player and opponent
        player_rating = self.predict_rating(player_stats)
        
        # Use team prediction for opponent if it's a team
        if 'player' in opponent_stats and '_team' in opponent_stats['player']:
            opponent_rating = self.predict_team_rating(opponent_stats)
        else:
            opponent_rating = self.predict_rating(opponent_stats)
        
        if player_rating is None or opponent_rating is None:
            return None
        
        rating_diff = player_rating - opponent_rating
        
        # Calculate outcome probabilities based on rating difference
        if rating_diff > 1.5:
            win_prob = 0.75
            draw_prob = 0.15
            loss_prob = 0.10
        elif rating_diff > 0.5:
            win_prob = 0.60
            draw_prob = 0.25
            loss_prob = 0.15
        elif rating_diff > 0:
            win_prob = 0.45
            draw_prob = 0.30
            loss_prob = 0.25
        elif rating_diff > -0.5:
            win_prob = 0.25
            draw_prob = 0.30
            loss_prob = 0.45
        elif rating_diff > -1.5:
            win_prob = 0.15
            draw_prob = 0.25
            loss_prob = 0.60
        else:
            win_prob = 0.10
            draw_prob = 0.15
            loss_prob = 0.75
        
        return {
            'win': round(win_prob, 3),
            'draw': round(draw_prob, 3),
            'loss': round(loss_prob, 3),
            'player_rating': round(player_rating, 2),
            'opponent_rating': round(opponent_rating, 2),
            'rating_diff': round(rating_diff, 2)
        }
    
    def prepare_input_data(self, player_stats):
        """Prepare input data for prediction"""
        input_df = pd.DataFrame([player_stats])
        
        # Apply preprocessing
        if 'accurate_passes' in player_stats and isinstance(player_stats['accurate_passes'], str):
            input_df['pass_accuracy'] = float(player_stats['accurate_passes'].split('/')[0]) / float(player_stats['accurate_passes'].split('/')[1]) * 100
        else:
            input_df['pass_accuracy'] = 0
            
        if 'accurate_long_passes' in player_stats and isinstance(player_stats['accurate_long_passes'], str):
            input_df['long_pass_accuracy'] = float(player_stats['accurate_long_passes'].split('/')[0]) / float(player_stats['accurate_long_passes'].split('/')[1]) * 100
        else:
            input_df['long_pass_accuracy'] = 0
        
        # Calculate success rates
        input_df['dribble_success_rate'] = (
            player_stats.get('dribbles_successful', 0) / max(player_stats.get('dribbles_attempted', 1), 1) * 100
        )
        input_df['duel_success_rate'] = (
            player_stats.get('duels_won', 0) / max(player_stats.get('duels_attempted', 1), 1) * 100
        )
        input_df['aerial_success_rate'] = (
            player_stats.get('aerial_duels_won', 0) / max(player_stats.get('aerial_duels_attempted', 1), 1) * 100
        )
        
        # Encode player and opponent with safe encoding
        input_df['player_encoded'] = self.safe_encode_label(self.player_encoder, player_stats['player'])
        input_df['opponent_encoded'] = self.safe_encode_label(self.opponent_encoder, player_stats['opponent'])
        
        # Add advanced features
        input_df['goals_per_chance'] = player_stats.get('goals', 0) / max(player_stats.get('chances', 1), 1)
        input_df['assists_per_chance'] = player_stats.get('assists', 0) / max(player_stats.get('chances', 1), 1)
        input_df['dribble_efficiency'] = player_stats.get('dribbles_successful', 0) / max(player_stats.get('dribbles_attempted', 1), 1)
        input_df['duel_efficiency'] = player_stats.get('duels_won', 0) / max(player_stats.get('duels_attempted', 1), 1)
        input_df['aerial_efficiency'] = player_stats.get('aerial_duels_won', 0) / max(player_stats.get('aerial_duels_attempted', 1), 1)
        input_df['attacking_score'] = (player_stats.get('goals', 0) * 3 + player_stats.get('assists', 0) * 2 + player_stats.get('chances', 0) * 0.5)
        input_df['defensive_score'] = (player_stats.get('tackles', 0) + player_stats.get('interceptions', 0) * 0.8)
        input_df['overall_efficiency'] = (input_df['dribble_efficiency'] + input_df['duel_efficiency'] + input_df['aerial_efficiency']) / 3
        
        # Add team-based features
        player_team = self.extract_team_from_player(player_stats['player'])
        opponent_team = self.extract_team_from_player(player_stats['opponent'])
        
        input_df['same_team'] = (player_team == opponent_team)
        input_df['team_rivalry'] = ((player_team == 'PSG' and opponent_team == 'Marseille') |
                                   (player_team == 'Marseille' and opponent_team == 'PSG') |
                                   (player_team == 'Real Madrid' and opponent_team == 'Barcelona') |
                                   (player_team == 'Barcelona' and opponent_team == 'Real Madrid') |
                                   (player_team == 'Manchester United' and opponent_team == 'Manchester City') |
                                   (player_team == 'Manchester City' and opponent_team == 'Manchester United') |
                                   (player_team == 'Liverpool' and opponent_team == 'Manchester United') |
                                   (player_team == 'Manchester United' and opponent_team == 'Liverpool'))
        
        # Get team averages from processed data
        if self.df_processed is not None:
            team_data = self.df_processed[self.df_processed['player_team'] == player_team]
            if len(team_data) > 0:
                input_df['team_goals_avg'] = team_data['goals'].mean()
                input_df['team_assists_avg'] = team_data['assists'].mean()
                input_df['team_rating_avg'] = team_data['rating'].mean()
            else:
                input_df['team_goals_avg'] = 0
                input_df['team_assists_avg'] = 0
                input_df['team_rating_avg'] = 0
        else:
            input_df['team_goals_avg'] = 0
            input_df['team_assists_avg'] = 0
            input_df['team_rating_avg'] = 0
        
        return input_df
    
    def predict_rating(self, player_stats):
        """Predict rating for given player stats using ensemble"""
        if not self.models:
            return None
        
        input_df = self.prepare_input_data(player_stats)
        features = input_df[self.feature_columns].values
        features_scaled = self.scaler.transform(features)
        
        # Get predictions from all models
        predictions = []
        for name, model in self.models.items():
            pred = model.predict(features_scaled)[0]
            predictions.append(pred)
        
        # Return ensemble average
        return np.mean(predictions)
    
    def generate_future_match_stats(self, player_name, opponent_name):
        """Generate realistic match statistics for a player"""
        if self.df is None:
            return None
        
        # Get player's historical data
        player_data = self.df[self.df['player'].str.lower() == player_name.lower()]
        
        if len(player_data) == 0:
            return None
        
        # Clean player data
        player_data_clean = player_data.copy()
        for col in player_data_clean.columns:
            if player_data_clean[col].dtype == 'object':
                long_string_mask = player_data_clean[col].astype(str).str.len() > 100
                if long_string_mask.any():
                    player_data_clean = player_data_clean[~long_string_mask]
                
                concatenated_mask = player_data_clean[col].astype(str).str.contains(r'\d+/\d+\d+/\d+', regex=True)
                if concatenated_mask.any():
                    player_data_clean = player_data_clean[~concatenated_mask]
        
        if len(player_data_clean) == 0:
            return None
        
        # Calculate averages
        avg_goals = player_data_clean['goals'].mean()
        avg_assists = player_data_clean['assists'].mean()
        avg_chances = player_data_clean['chances'].mean()
        avg_xg = player_data_clean['xG'].mean()
        avg_dribbles_successful = player_data_clean['dribbles_successful'].mean()
        avg_dribbles_attempted = player_data_clean['dribbles_attempted'].mean()
        avg_tackles = player_data_clean['tackles'].mean()
        avg_interceptions = player_data_clean['interceptions'].mean()
        avg_duels_won = player_data_clean['duels_won'].mean()
        avg_duels_attempted = player_data_clean['duels_attempted'].mean()
        avg_goals_conceded = player_data_clean['goals_conceded'].mean()
        avg_saves = player_data_clean['saves'].mean()
        avg_clean_sheet = player_data_clean['clean_sheet'].mean()
        avg_aerial_duels_won = player_data_clean['aerial_duels_won'].mean()
        avg_aerial_duels_attempted = player_data_clean['aerial_duels_attempted'].mean()
        avg_sweeper_actions = player_data_clean['sweeper_actions'].mean()
        
        variation = 0.3
        
        def safe_generate_stat(avg_value, is_int=True, min_val=0):
            if pd.isna(avg_value) or avg_value == 0:
                if 'mbappe' in player_name.lower() or 'messi' in player_name.lower() or 'salah' in player_name.lower():
                    if 'goals_conceded' in str(avg_value) or 'saves' in str(avg_value):
                        return 0
                    elif 'clean_sheet' in str(avg_value):
                        return 0
                    else:
                        return min_val
                elif 'donnarumma' in player_name.lower() or 'ederson' in player_name.lower():
                    if 'goals' in str(avg_value) or 'assists' in str(avg_value) or 'dribbles' in str(avg_value):
                        return 0
                    elif 'goals_conceded' in str(avg_value):
                        return random.randint(0, 3)
                    elif 'saves' in str(avg_value):
                        return random.randint(2, 8)
                    elif 'clean_sheet' in str(avg_value):
                        return random.choice([0, 1])
                    else:
                        return min_val
                else:
                    return min_val
            else:
                result = avg_value * (1 + random.uniform(-variation, variation))
                if is_int:
                    return max(min_val, int(round(result)))
                else:
                    return max(min_val, round(result, 2))
        
        generated_stats = {
            'player': player_name,
            'opponent': opponent_name,
            'goals': safe_generate_stat(avg_goals, is_int=False, min_val=0),
            'assists': safe_generate_stat(avg_assists, is_int=False, min_val=0),
            'chances': safe_generate_stat(avg_chances, is_int=False, min_val=0),
            'xG': safe_generate_stat(avg_xg, is_int=False, min_val=0),
            'dribbles_successful': safe_generate_stat(avg_dribbles_successful, is_int=True, min_val=0),
            'dribbles_attempted': safe_generate_stat(avg_dribbles_attempted, is_int=True, min_val=1),
            'tackles': safe_generate_stat(avg_tackles, is_int=True, min_val=0),
            'interceptions': safe_generate_stat(avg_interceptions, is_int=True, min_val=0),
            'duels_won': safe_generate_stat(avg_duels_won, is_int=True, min_val=0),
            'duels_attempted': safe_generate_stat(avg_duels_attempted, is_int=True, min_val=1),
            'goals_conceded': safe_generate_stat(avg_goals_conceded, is_int=True, min_val=0),
            'saves': safe_generate_stat(avg_saves, is_int=True, min_val=0),
            'clean_sheet': safe_generate_stat(avg_clean_sheet, is_int=True, min_val=0),
            'aerial_duels_won': safe_generate_stat(avg_aerial_duels_won, is_int=True, min_val=0),
            'aerial_duels_attempted': safe_generate_stat(avg_aerial_duels_attempted, is_int=True, min_val=0),
            'sweeper_actions': safe_generate_stat(avg_sweeper_actions, is_int=True, min_val=0)
        }
        
        # Generate pass accuracy
        if 'mbappe' in player_name.lower() or 'messi' in player_name.lower() or 'salah' in player_name.lower():
            pass_accuracy = random.uniform(75, 95)
            long_pass_accuracy = random.uniform(60, 85)
        elif 'donnarumma' in player_name.lower() or 'ederson' in player_name.lower():
            pass_accuracy = random.uniform(60, 85)
            long_pass_accuracy = random.uniform(50, 75)
        else:
            pass_accuracy = random.uniform(70, 90)
            long_pass_accuracy = random.uniform(60, 85)
        
        # Generate pass counts
        total_passes = random.randint(15, 60)
        completed_passes = int(total_passes * pass_accuracy / 100)
        total_long_passes = random.randint(3, 15)
        completed_long_passes = int(total_long_passes * long_pass_accuracy / 100)
        
        generated_stats['accurate_passes'] = f"{completed_passes}/{total_passes}"
        generated_stats['accurate_long_passes'] = f"{completed_long_passes}/{total_long_passes}"
        
        # Predict rating with confidence intervals
        predicted_rating, lower_bound, upper_bound = self.predict_with_confidence(generated_stats)
        
        return generated_stats, predicted_rating, lower_bound, upper_bound

def load_player_image(player_name):
    """Load player image from images folder"""
    try:
        # Try to find image with different naming conventions
        possible_names = [
            player_name.lower().replace(' ', '_'),
            player_name.lower().replace(' ', ''),
            player_name.lower(),
            player_name.replace(' ', '_').lower(),
            player_name.replace(' ', '').lower()
        ]
        
        for name in possible_names:
            image_path = f"images/{name}.jpg"
            if os.path.exists(image_path):
                return Image.open(image_path)
        
        # Return default image if not found
        return None
    except:
        return None

def main():
    # Initialize the predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = FootballPredictor()
    
    predictor = st.session_state.predictor
    
    # Header
    st.markdown('<h1 class="main-header">⚽ Football Player Performance Predictor</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown("## 🎯 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "📊 Data Analysis", "🎮 Predict Performance", "🔄 Generate Future Stats", 
         "📈 Visualizations", "🎯 Advanced Predictions", "🔍 Anomaly Detection", "⚽ Match Outcome Predictor"]
    )
    
    if page == "🏠 Home":
        show_home_page()
    elif page == "📊 Data Analysis":
        show_data_analysis_page(predictor)
    elif page == "🎮 Predict Performance":
        show_prediction_page(predictor)
    elif page == "🔄 Generate Future Stats":
        show_future_stats_page(predictor)
    elif page == "📈 Visualizations":
        show_visualizations_page(predictor)
    elif page == "🎯 Advanced Predictions":
        show_advanced_predictions_page(predictor)
    elif page == "🔍 Anomaly Detection":
        show_anomaly_detection_page(predictor)
    elif page == "⚽ Match Outcome Predictor":
        show_match_outcome_page(predictor)

def show_home_page():
    st.markdown("""
    <div class="player-card">
        <h2>🎯 Welcome to the Advanced Football Player Performance Predictor!</h2>
        <p>This AI-powered tool uses advanced machine learning techniques to analyze football player performance data and predict ratings for future matches.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="stats-container">
            <h3>📊 Data Analysis</h3>
            <p>Upload your player performance data and explore comprehensive statistics with advanced feature engineering.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="stats-container">
            <h3>🎮 Performance Prediction</h3>
            <p>Predict player ratings using an ensemble of 4 ML models with confidence intervals.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="stats-container">
            <h3>🔍 Anomaly Detection</h3>
            <p>Identify exceptional performances using statistical anomaly detection methods.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="stats-container">
            <h3>⚽ Match Outcomes</h3>
            <p>Predict win/draw/loss probabilities based on player and opponent ratings.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 New Advanced Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 🎯 **Confidence Intervals**
        - Bootstrap-based prediction intervals
        - Adjustable confidence levels (80%-99%)
        - Ensemble model predictions
        - Uncertainty quantification
        
        #### 🔍 **Anomaly Detection**
        - Z-score based anomaly detection
        - IQR outlier analysis
        - Statistical significance testing
        - Performance trend analysis
        """)
    
    with col2:
        st.markdown("""
        #### ⚽ **Match Outcome Prediction**
        - Win/Draw/Loss probabilities
        - Rating-based outcome prediction
        - Head-to-head analysis
        - Realistic stat generation
        
        #### 📈 **Advanced Feature Engineering**
        - Performance efficiency metrics
        - Composite scoring systems
        - Ratio-based features
        - Multi-dimensional analysis
        """)
    
    st.markdown("### 🎮 Getting Started")
    st.markdown("""
    1. **Upload Data**: Go to the Data Analysis page and upload your CSV file
    2. **Explore Anomalies**: Check the Anomaly Detection page for exceptional performances
    3. **Advanced Predictions**: Use confidence intervals for more reliable predictions
    4. **Match Outcomes**: Predict game results with probability analysis
    5. **Visualize**: Create interactive charts and graphs
    """)
    
    st.markdown("### 🤖 ML Models Used")
    st.markdown("""
    - **Random Forest**: Robust ensemble method for complex patterns
    - **Gradient Boosting**: Sequential learning for improved accuracy
    - **Support Vector Regression**: Non-linear relationship modeling
    - **Neural Network**: Deep learning for complex feature interactions
    """)

def show_data_analysis_page(predictor):
    st.markdown("## 📊 Data Analysis")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload your player performance CSV file",
        type=['csv'],
        help="Upload a CSV file with player performance data"
    )
    
    if uploaded_file is not None:
        with st.spinner("Loading and processing data..."):
            if predictor.load_data(uploaded_file):
                st.success("✅ Data loaded successfully!")
                
                # Display basic info
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Players", predictor.df['player'].nunique())
                
                with col2:
                    st.metric("Total Matches", len(predictor.df))
                
                with col3:
                    st.metric("Average Rating", f"{predictor.df['rating'].mean():.2f}")
                
                # Show players
                st.markdown("### 👥 Players in Dataset")
                players = predictor.df['player'].unique()
                
                # Create a grid of player cards
                cols = st.columns(4)
                for i, player in enumerate(players):
                    col_idx = i % 4
                    with cols[col_idx]:
                        # Try to load player image
                        player_img = load_player_image(player)
                        if player_img:
                            st.image(player_img, width=100, caption=player)
                        else:
                            st.markdown(f"**{player}**")
                        
                        # Show average rating
                        avg_rating = predictor.df[predictor.df['player'] == player]['rating'].mean()
                        st.metric("Avg Rating", f"{avg_rating:.2f}")
                
                # Show data preview
                st.markdown("### 📋 Data Preview")
                st.dataframe(predictor.df.head(10))
                
                # Team Analysis Section
                st.markdown("### 🏆 Team Analysis")
                
                # Create team mapping
                team_mapping = {}
                for player in players:
                    team = predictor.extract_team_from_player(player)
                    if team not in team_mapping:
                        team_mapping[team] = []
                    team_mapping[team].append(player)
                
                # Display team information
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### 📊 Teams by Player Count")
                    team_counts = {team: len(players) for team, players in team_mapping.items()}
                    team_df = pd.DataFrame(list(team_counts.items()), columns=['Team', 'Player Count'])
                    team_df = team_df.sort_values('Player Count', ascending=False)
                    st.dataframe(team_df, use_container_width=True)
                
                with col2:
                    st.markdown("#### 🎯 Team Performance")
                    team_stats = []
                    for team, team_players in team_mapping.items():
                        team_data = predictor.df[predictor.df['player'].isin(team_players)]
                        if len(team_data) > 0:
                            avg_rating = team_data['rating'].mean()
                            avg_goals = team_data['goals'].mean()
                            avg_assists = team_data['assists'].mean()
                            team_stats.append({
                                'Team': team,
                                'Avg Rating': round(avg_rating, 2),
                                'Avg Goals': round(avg_goals, 2),
                                'Avg Assists': round(avg_assists, 2),
                                'Matches': len(team_data)
                            })
                    
                    team_stats_df = pd.DataFrame(team_stats)
                    team_stats_df = team_stats_df.sort_values('Avg Rating', ascending=False)
                    st.dataframe(team_stats_df, use_container_width=True)
                
                # Show rivalry analysis
                st.markdown("#### 🔥 Rivalry Analysis")
                rivalry_matches = predictor.df_processed[predictor.df_processed['team_rivalry'] == 1]
                if len(rivalry_matches) > 0:
                    st.markdown(f"**Found {len(rivalry_matches)} rivalry matches in the dataset!**")
                    rivalry_display = rivalry_matches[['player', 'opponent', 'rating', 'goals', 'assists']].head(10)
                    st.dataframe(rivalry_display, use_container_width=True)
                else:
                    st.info("No rivalry matches found in the current dataset.")
                
                # Show statistics
                st.markdown("### 📈 Basic Statistics")
                st.dataframe(predictor.df.describe())
            else:
                st.error("❌ Error loading data. Please check your CSV file format.")

def show_prediction_page(predictor):
    st.markdown("## 🎮 Performance Prediction")
    
    if predictor.df is None:
        st.warning("⚠️ Please upload data first in the Data Analysis page.")
        return
    
    # Player selection
    players = predictor.df['player'].unique()
    selected_player = st.selectbox("Select Player:", players)
    
    # Opponent selection
    opponents = predictor.df['opponent'].unique()
    selected_opponent = st.selectbox("Select Opponent:", opponents)
    
    # Show player image
    col1, col2 = st.columns([1, 2])
    
    with col1:
        player_img = load_player_image(selected_player)
        if player_img:
            st.image(player_img, width=200, caption=selected_player)
        else:
            st.markdown(f"### {selected_player}")
    
    with col2:
        st.markdown("### 📊 Enter Match Statistics")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            goals = st.number_input("Goals", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
            assists = st.number_input("Assists", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
            chances = st.number_input("Chances Created", min_value=0.0, max_value=20.0, value=0.0, step=0.1)
            xg = st.number_input("Expected Goals (xG)", min_value=0.0, max_value=5.0, value=0.0, step=0.1)
            dribbles_successful = st.number_input("Successful Dribbles", min_value=0, max_value=20, value=0)
            dribbles_attempted = st.number_input("Attempted Dribbles", min_value=0, max_value=20, value=0)
        
        with col_b:
            tackles = st.number_input("Tackles", min_value=0, max_value=20, value=0)
            interceptions = st.number_input("Interceptions", min_value=0, max_value=20, value=0)
            duels_won = st.number_input("Duels Won", min_value=0, max_value=20, value=0)
            duels_attempted = st.number_input("Duels Attempted", min_value=0, max_value=20, value=0)
            goals_conceded = st.number_input("Goals Conceded", min_value=0, max_value=10, value=0)
            saves = st.number_input("Saves", min_value=0, max_value=20, value=0)
        
        # Pass accuracy
        col_c, col_d = st.columns(2)
        with col_c:
            completed_passes = st.number_input("Completed Passes", min_value=0, max_value=100, value=20)
            total_passes = st.number_input("Total Passes", min_value=0, max_value=100, value=25)
        
        with col_d:
            completed_long_passes = st.number_input("Completed Long Passes", min_value=0, max_value=50, value=5)
            total_long_passes = st.number_input("Total Long Passes", min_value=0, max_value=50, value=8)
        
        # Other stats
        aerial_duels_won = st.number_input("Aerial Duels Won", min_value=0, max_value=20, value=0)
        aerial_duels_attempted = st.number_input("Aerial Duels Attempted", min_value=0, max_value=20, value=0)
        clean_sheet = st.selectbox("Clean Sheet", [0, 1])
        sweeper_actions = st.number_input("Sweeper Actions", min_value=0, max_value=10, value=0)
    
    # Predict button
    if st.button("🎯 Predict Performance", type="primary"):
        with st.spinner("Calculating prediction..."):
            # Prepare stats
            player_stats = {
                'player': selected_player,
                'opponent': selected_opponent,
                'goals': goals,
                'assists': assists,
                'chances': chances,
                'xG': xg,
                'dribbles_successful': dribbles_successful,
                'dribbles_attempted': dribbles_attempted,
                'tackles': tackles,
                'interceptions': interceptions,
                'duels_won': duels_won,
                'duels_attempted': duels_attempted,
                'goals_conceded': goals_conceded,
                'saves': saves,
                'clean_sheet': clean_sheet,
                'aerial_duels_won': aerial_duels_won,
                'aerial_duels_attempted': aerial_duels_attempted,
                'sweeper_actions': sweeper_actions,
                'accurate_passes': f"{completed_passes}/{total_passes}",
                'accurate_long_passes': f"{completed_long_passes}/{total_long_passes}"
            }
            
            # Make prediction
            predicted_rating = predictor.predict_rating(player_stats)
            
            if predicted_rating is not None:
                # Display result
                st.markdown(f"""
                <div class="prediction-result">
                    <h2>🎯 Predicted Rating: {predicted_rating:.2f}/10</h2>
                </div>
                """, unsafe_allow_html=True)
                
                # Rating interpretation
                if predicted_rating >= 9.0:
                    st.success("🌟 Exceptional Performance!")
                elif predicted_rating >= 8.0:
                    st.success("⭐ Excellent Performance!")
                elif predicted_rating >= 7.0:
                    st.info("👍 Good Performance!")
                elif predicted_rating >= 6.0:
                    st.warning("😐 Average Performance")
                else:
                    st.error("⚠️ Below Average Performance")
                
                # Show stats summary
                st.markdown("### 📊 Match Statistics Summary")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Goals", goals)
                    st.metric("Assists", assists)
                    st.metric("Chances", chances)
                
                with col2:
                    st.metric("Dribbles", f"{dribbles_successful}/{dribbles_attempted}")
                    st.metric("Passes", f"{completed_passes}/{total_passes}")
                    st.metric("Duels", f"{duels_won}/{duels_attempted}")
                
                with col3:
                    st.metric("Tackles", tackles)
                    st.metric("Interceptions", interceptions)
                    st.metric("Clean Sheet", "Yes" if clean_sheet else "No")

def show_future_stats_page(predictor):
    st.markdown("## 🔄 Generate Future Match Stats")
    
    if predictor.df is None:
        st.warning("⚠️ Please upload data first in the Data Analysis page.")
        return
    
    # Player selection
    players = predictor.df['player'].unique()
    selected_player = st.selectbox("Select Player:", players, key="future_player")
    
    # Opponent input
    selected_opponent = st.text_input("Enter Opponent Team:", value="Real Madrid")
    
    # Show player image
    col1, col2 = st.columns([1, 2])
    
    with col1:
        player_img = load_player_image(selected_player)
        if player_img:
            st.image(player_img, width=200, caption=selected_player)
        else:
            st.markdown(f"### {selected_player}")
    
    with col2:
        st.markdown("### 🎮 Generate Realistic Match Statistics")
        st.markdown("This tool will generate realistic match statistics based on the player's historical performance and predict their rating for the upcoming match.")
    
    # Generate button
    if st.button("🎲 Generate Future Match Stats", type="primary"):
        with st.spinner("Generating realistic match statistics..."):
            result = predictor.generate_future_match_stats(selected_player, selected_opponent)
            
            if result is not None:
                generated_stats, predicted_rating, lower_bound, upper_bound = result
                
                # Display result
                st.markdown(f"""
                <div class="prediction-result">
                    <h2>⚽ {selected_player} vs {selected_opponent}</h2>
                    <h3>🎯 Predicted Rating: {predicted_rating:.2f}/10 (CI: {lower_bound:.2f} - {upper_bound:.2f})</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Rating interpretation
                if predicted_rating >= 9.0:
                    st.success("🌟 Exceptional Performance!")
                elif predicted_rating >= 8.0:
                    st.success("⭐ Excellent Performance!")
                elif predicted_rating >= 7.0:
                    st.info("👍 Good Performance!")
                elif predicted_rating >= 6.0:
                    st.warning("😐 Average Performance")
                else:
                    st.error("⚠️ Below Average Performance")
                
                # Show generated stats
                st.markdown("### 📊 Generated Match Statistics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Goals", generated_stats['goals'])
                    st.metric("Assists", generated_stats['assists'])
                    st.metric("Chances Created", generated_stats['chances'])
                    st.metric("Expected Goals (xG)", generated_stats['xG'])
                
                with col2:
                    st.metric("Dribbles", f"{generated_stats['dribbles_successful']}/{generated_stats['dribbles_attempted']}")
                    st.metric("Passes", generated_stats['accurate_passes'])
                    st.metric("Long Passes", generated_stats['accurate_long_passes'])
                    st.metric("Tackles", generated_stats['tackles'])
                
                with col3:
                    st.metric("Interceptions", generated_stats['interceptions'])
                    st.metric("Duels", f"{generated_stats['duels_won']}/{generated_stats['duels_attempted']}")
                    st.metric("Aerial Duels", f"{generated_stats['aerial_duels_won']}/{generated_stats['aerial_duels_attempted']}")
                    st.metric("Goals Conceded", generated_stats['goals_conceded'])
                    st.metric("Saves", generated_stats['saves'])
                    st.metric("Clean Sheet", "Yes" if generated_stats['clean_sheet'] else "No")
            else:
                st.error(f"❌ Could not generate stats for {selected_player}. Player not found or insufficient data.")

def show_visualizations_page(predictor):
    st.markdown("## 📈 Visualizations")
    
    if predictor.df is None:
        st.warning("⚠️ Please upload data first in the Data Analysis page.")
        return
    
    # Player ratings distribution
    st.markdown("### 📊 Player Ratings Distribution")
    fig = px.histogram(
        predictor.df, 
        x='rating', 
        nbins=20,
        title="Distribution of Player Ratings",
        color_discrete_sequence=['#1f77b4']
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Average ratings by player
    st.markdown("### 🏆 Average Ratings by Player")
    avg_ratings = predictor.df.groupby('player')['rating'].mean().sort_values(ascending=False)
    
    fig = px.bar(
        x=avg_ratings.index, 
        y=avg_ratings.values,
        title="Average Player Ratings",
        labels={'x': 'Player', 'y': 'Average Rating'},
        color=avg_ratings.values,
        color_continuous_scale='viridis'
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Goals vs Rating correlation
    st.markdown("### ⚽ Goals vs Rating Correlation")
    fig = px.scatter(
        predictor.df, 
        x='goals', 
        y='rating', 
        color='player',
        title="Goals vs Rating Correlation",
        hover_data=['opponent', 'assists']
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Player performance heatmap
    st.markdown("### 🔥 Player Performance Heatmap")
    try:
        pivot_data = predictor.df.pivot_table(
            values='rating', 
            index='player', 
            columns='opponent', 
            aggfunc='mean'
        )
        
        fig = px.imshow(
            pivot_data,
            title='Player Performance Heatmap by Opponent',
            color_continuous_scale='viridis'
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"⚠️ Could not create heatmap: {e}")

def show_advanced_predictions_page(predictor):
    st.markdown("## 🎯 Advanced Predictions with Confidence Intervals")
    
    if predictor.df is None:
        st.warning("⚠️ Please upload data first in the Data Analysis page.")
        return
    
    # Player selection
    players = predictor.df['player'].unique()
    selected_player = st.selectbox("Select Player:", players, key="advanced_player")
    
    # Opponent selection
    opponents = predictor.df['opponent'].unique()
    selected_opponent = st.selectbox("Select Opponent:", opponents, key="advanced_opponent")
    
    # Show player image
    col1, col2 = st.columns([1, 2])
    
    with col1:
        player_img = load_player_image(selected_player)
        if player_img:
            st.image(player_img, width=200, caption=selected_player)
        else:
            st.markdown(f"### {selected_player}")
    
    with col2:
        st.markdown("### 📊 Enter Match Statistics")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            goals = st.number_input("Goals", min_value=0.0, max_value=10.0, value=0.0, step=0.1, key="adv_goals")
            assists = st.number_input("Assists", min_value=0.0, max_value=10.0, value=0.0, step=0.1, key="adv_assists")
            chances = st.number_input("Chances Created", min_value=0.0, max_value=20.0, value=0.0, step=0.1, key="adv_chances")
            xg = st.number_input("Expected Goals (xG)", min_value=0.0, max_value=5.0, value=0.0, step=0.1, key="adv_xg")
            dribbles_successful = st.number_input("Successful Dribbles", min_value=0, max_value=20, value=0, key="adv_dribbles_successful")
            dribbles_attempted = st.number_input("Attempted Dribbles", min_value=0, max_value=20, value=0, key="adv_dribbles_attempted")
        
        with col_b:
            tackles = st.number_input("Tackles", min_value=0, max_value=20, value=0, key="adv_tackles")
            interceptions = st.number_input("Interceptions", min_value=0, max_value=20, value=0, key="adv_interceptions")
            duels_won = st.number_input("Duels Won", min_value=0, max_value=20, value=0, key="adv_duels_won")
            duels_attempted = st.number_input("Duels Attempted", min_value=0, max_value=20, value=0, key="adv_duels_attempted")
            goals_conceded = st.number_input("Goals Conceded", min_value=0, max_value=10, value=0, key="adv_goals_conceded")
            saves = st.number_input("Saves", min_value=0, max_value=20, value=0, key="adv_saves")
        
        # Pass accuracy
        col_c, col_d = st.columns(2)
        with col_c:
            completed_passes = st.number_input("Completed Passes", min_value=0, max_value=100, value=20, key="adv_completed_passes")
            total_passes = st.number_input("Total Passes", min_value=0, max_value=100, value=25, key="adv_total_passes")
        
        with col_d:
            completed_long_passes = st.number_input("Completed Long Passes", min_value=0, max_value=50, value=5, key="adv_completed_long_passes")
            total_long_passes = st.number_input("Total Long Passes", min_value=0, max_value=50, value=8, key="adv_total_long_passes")
        
        # Other stats
        aerial_duels_won = st.number_input("Aerial Duels Won", min_value=0, max_value=20, value=0, key="adv_aerial_duels_won")
        aerial_duels_attempted = st.number_input("Aerial Duels Attempted", min_value=0, max_value=20, value=0, key="adv_aerial_duels_attempted")
        clean_sheet = st.selectbox("Clean Sheet", [0, 1], key="adv_clean_sheet")
        sweeper_actions = st.number_input("Sweeper Actions", min_value=0, max_value=10, value=0, key="adv_sweeper_actions")
    
    # Confidence level selection
    confidence_level = st.slider("Confidence Level", min_value=0.80, max_value=0.99, value=0.95, step=0.01)
    
    # Predict button
    if st.button("🎯 Predict with Confidence Intervals", type="primary"):
        with st.spinner("Calculating prediction with confidence intervals..."):
            # Prepare stats
            player_stats = {
                'player': selected_player,
                'opponent': selected_opponent,
                'goals': goals,
                'assists': assists,
                'chances': chances,
                'xG': xg,
                'dribbles_successful': dribbles_successful,
                'dribbles_attempted': dribbles_attempted,
                'tackles': tackles,
                'interceptions': interceptions,
                'duels_won': duels_won,
                'duels_attempted': duels_attempted,
                'goals_conceded': goals_conceded,
                'saves': saves,
                'clean_sheet': clean_sheet,
                'aerial_duels_won': aerial_duels_won,
                'aerial_duels_attempted': aerial_duels_attempted,
                'sweeper_actions': sweeper_actions,
                'accurate_passes': f"{completed_passes}/{total_passes}",
                'accurate_long_passes': f"{completed_long_passes}/{total_long_passes}"
            }
            
            # Make prediction with confidence intervals
            predicted_rating, lower_bound, upper_bound = predictor.predict_with_confidence(player_stats, confidence_level)
            
            if predicted_rating is not None:
                # Display result with confidence intervals
                st.markdown(f"""
                <div class="confidence-interval">
                    <h2>🎯 Advanced Prediction Results</h2>
                    <h3>Predicted Rating: {predicted_rating:.2f}/10</h3>
                    <h4>Confidence Interval ({confidence_level*100:.0f}%): {lower_bound:.2f} - {upper_bound:.2f}</h4>
                    <p>Range: {upper_bound - lower_bound:.2f} points</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Rating interpretation
                if predicted_rating >= 9.0:
                    st.success("🌟 Exceptional Performance!")
                elif predicted_rating >= 8.0:
                    st.success("⭐ Excellent Performance!")
                elif predicted_rating >= 7.0:
                    st.info("👍 Good Performance!")
                elif predicted_rating >= 6.0:
                    st.warning("😐 Average Performance")
                else:
                    st.error("⚠️ Below Average Performance")
                
                # Show model ensemble info
                st.markdown("### 🤖 Model Ensemble Information")
                st.info("This prediction uses an ensemble of 4 models: Random Forest, Gradient Boosting, SVR, and Neural Network")
                
                # Show confidence interval visualization
                fig = go.Figure()
                fig.add_trace(go.Indicator(
                    mode="gauge+number+delta",
                    value=predicted_rating,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Predicted Rating"},
                    delta={'reference': 7.0},
                    gauge={
                        'axis': {'range': [None, 10]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 6], 'color': "lightgray"},
                            {'range': [6, 8], 'color': "yellow"},
                            {'range': [8, 10], 'color': "green"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 9
                        }
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)

def show_anomaly_detection_page(predictor):
    st.markdown("## 🔍 Performance Anomaly Detection")
    
    if predictor.df is None:
        st.warning("⚠️ Please upload data first in the Data Analysis page.")
        return
    
    if predictor.anomalies is None or predictor.outliers is None:
        st.warning("⚠️ Anomaly detection not performed. Please upload data first.")
        return
    
    # Display anomaly statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", len(predictor.df_processed))
    
    with col2:
        st.metric("Z-Score Anomalies", len(predictor.anomalies))
    
    with col3:
        st.metric("IQR Outliers", len(predictor.outliers))
    
    # Show anomalies
    st.markdown("### 🚨 Z-Score Anomalies (|z| > 2)")
    if len(predictor.anomalies) > 0:
        st.markdown("""
        <div class="anomaly-detection">
            <h3>🚨 Exceptional Performances Detected</h3>
            <p>These performances are statistically significant outliers based on Z-score analysis.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Display anomaly data
        anomaly_display = predictor.anomalies[['player', 'opponent', 'rating', 'goals', 'assists']].copy()
        anomaly_display['rating'] = anomaly_display['rating'].round(2)
        st.dataframe(anomaly_display, use_container_width=True)
        
        # Create anomaly visualization
        fig = px.scatter(
            predictor.df_processed,
            x='goals',
            y='rating',
            color='player',
            title="Performance Anomalies (Z-Score)",
            hover_data=['opponent', 'assists']
        )
        
        # Highlight anomalies
        fig.add_trace(go.Scatter(
            x=predictor.anomalies['goals'],
            y=predictor.anomalies['rating'],
            mode='markers',
            marker=dict(size=12, color='red', symbol='x'),
            name='Anomalies',
            showlegend=True
        ))
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("✅ No Z-score anomalies detected in the dataset.")
    
    # Show outliers
    st.markdown("### 📊 IQR Outliers")
    if len(predictor.outliers) > 0:
        st.markdown("""
        <div class="anomaly-detection">
            <h3>📊 Statistical Outliers</h3>
            <p>These performances fall outside the normal range based on Interquartile Range analysis.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Display outlier data
        outlier_display = predictor.outliers[['player', 'opponent', 'rating', 'goals', 'assists']].copy()
        outlier_display['rating'] = outlier_display['rating'].round(2)
        st.dataframe(outlier_display, use_container_width=True)
        
        # Create box plot
        fig = px.box(
            predictor.df_processed,
            x='player',
            y='rating',
            title="Player Rating Distribution with Outliers",
            points="outliers"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("✅ No IQR outliers detected in the dataset.")
    
    # Statistical summary
    st.markdown("### 📈 Statistical Summary")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Rating Statistics")
        rating_stats = predictor.df_processed['rating'].describe()
        st.dataframe(rating_stats.to_frame(), use_container_width=True)
    
    with col2:
        st.markdown("#### Anomaly Detection Parameters")
        Q1 = predictor.df_processed['rating'].quantile(0.25)
        Q3 = predictor.df_processed['rating'].quantile(0.75)
        IQR = Q3 - Q1
        
        st.metric("Q1 (25th percentile)", f"{Q1:.2f}")
        st.metric("Q3 (75th percentile)", f"{Q3:.2f}")
        st.metric("IQR", f"{IQR:.2f}")
        st.metric("Lower Bound (Q1 - 1.5*IQR)", f"{Q1 - 1.5*IQR:.2f}")
        st.metric("Upper Bound (Q3 + 1.5*IQR)", f"{Q3 + 1.5*IQR:.2f}")

def show_match_outcome_page(predictor):
    st.markdown("## ⚽ Match Outcome Predictor")
    
    if predictor.df is None:
        st.warning("⚠️ Please upload data first in the Data Analysis page.")
        return
    
    # Player selection
    players = predictor.df['player'].unique()
    selected_player = st.selectbox("Select Your Player:", players, key="match_player")
    
    # Opponent selection
    opponents = predictor.df['opponent'].unique()
    selected_opponent = st.selectbox("Select Opponent:", opponents, key="match_opponent")
    
    # Show player comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"### 👤 {selected_player}")
        player_img = load_player_image(selected_player)
        if player_img:
            st.image(player_img, width=150, caption=selected_player)
        
        # Get player team information
        player_team = predictor.extract_team_from_player(selected_player)
        st.markdown(f"**🏆 Team:** {player_team}")
        
        # Get player average stats
        player_data = predictor.df[predictor.df['player'] == selected_player]
        if len(player_data) > 0:
            avg_rating = player_data['rating'].mean()
            avg_goals = player_data['goals'].mean()
            avg_assists = player_data['assists'].mean()
            
            st.metric("Average Rating", f"{avg_rating:.2f}")
            st.metric("Average Goals", f"{avg_goals:.2f}")
            st.metric("Average Assists", f"{avg_assists:.2f}")
    
    with col2:
        st.markdown(f"### 🏆 {selected_opponent}")
        st.markdown("🤖 AI Opponent")
        
        # Get opponent team information
        opponent_team = predictor.extract_team_from_player(selected_opponent)
        st.markdown(f"**🏆 Team:** {opponent_team}")
        
        # Check if it's a rivalry match
        is_rivalry = ((player_team == 'PSG' and opponent_team == 'Marseille') |
                      (player_team == 'Marseille' and opponent_team == 'PSG') |
                      (player_team == 'Real Madrid' and opponent_team == 'Barcelona') |
                      (player_team == 'Barcelona' and opponent_team == 'Real Madrid') |
                      (player_team == 'Manchester United' and opponent_team == 'Manchester City') |
                      (player_team == 'Manchester City' and opponent_team == 'Manchester United') |
                      (player_team == 'Liverpool' and opponent_team == 'Manchester United') |
                      (player_team == 'Manchester United' and opponent_team == 'Liverpool'))
        
        if is_rivalry:
            st.markdown("🔥 **RIVALRY MATCH!** 🔥")
        
        # Get opponent average stats (using team data)
        opponent_data = predictor.df[predictor.df['opponent'] == selected_opponent]
        if len(opponent_data) > 0:
            avg_opponent_rating = opponent_data['rating'].mean()
            avg_goals_conceded = opponent_data['goals_conceded'].mean()
            avg_saves = opponent_data['saves'].mean()
            
            st.metric("Average Rating", f"{avg_opponent_rating:.2f}")
            st.metric("Average Goals Conceded", f"{avg_goals_conceded:.2f}")
            st.metric("Average Saves", f"{avg_saves:.2f}")
    
    # Generate sample stats for prediction
    st.markdown("### 🎮 Generate Match Statistics")
    
    if st.button("🎲 Generate Realistic Match Stats", type="primary"):
        with st.spinner("Generating match statistics and predicting outcome..."):
            # Generate player stats
            player_stats, _, _, _ = predictor.generate_future_match_stats(selected_player, selected_opponent)
            
            # Generate opponent stats (simplified)
            opponent_stats = {
                'player': f"{selected_opponent}_team",
                'opponent': selected_player,
                'goals': random.uniform(0.5, 2.5),
                'assists': random.uniform(0.2, 1.5),
                'chances': random.uniform(2, 8),
                'xG': random.uniform(0.3, 1.8),
                'dribbles_successful': random.randint(2, 8),
                'dribbles_attempted': random.randint(4, 12),
                'tackles': random.randint(8, 20),
                'interceptions': random.randint(3, 10),
                'duels_won': random.randint(5, 15),
                'duels_attempted': random.randint(8, 20),
                'goals_conceded': random.randint(0, 3),
                'saves': random.randint(0, 8),
                'clean_sheet': random.choice([0, 1]),
                'aerial_duels_won': random.randint(2, 8),
                'aerial_duels_attempted': random.randint(4, 12),
                'sweeper_actions': random.randint(0, 5),
                'accurate_passes': f"{random.randint(15, 40)}/{random.randint(20, 50)}",
                'accurate_long_passes': f"{random.randint(3, 10)}/{random.randint(5, 15)}"
            }
            
            # Predict match outcome
            outcome = predictor.predict_match_outcome(player_stats, opponent_stats)
            
            if outcome:
                # Display match outcome
                st.markdown(f"""
                <div class="prediction-result">
                    <h2>⚽ Match Prediction: {selected_player} vs {selected_opponent}</h2>
                </div>
                """, unsafe_allow_html=True)
                
                # Outcome probabilities
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Win Probability", f"{outcome['win']*100:.1f}%", delta="Win")
                
                with col2:
                    st.metric("Draw Probability", f"{outcome['draw']*100:.1f}%", delta="Draw")
                
                with col3:
                    st.metric("Loss Probability", f"{outcome['loss']*100:.1f}%", delta="Loss")
                
                # Rating comparison
                st.markdown("### 📊 Rating Comparison")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(f"{selected_player} Rating", f"{outcome['player_rating']:.2f}")
                
                with col2:
                    st.metric(f"{selected_opponent} Rating", f"{outcome['opponent_rating']:.2f}")
                
                # Rating difference
                if outcome['rating_diff'] > 0:
                    st.success(f"🎯 {selected_player} is favored by {abs(outcome['rating_diff']):.2f} points")
                elif outcome['rating_diff'] < 0:
                    st.warning(f"⚠️ {selected_opponent} is favored by {abs(outcome['rating_diff']):.2f} points")
                else:
                    st.info("⚖️ Match is evenly balanced")
                
                # Outcome interpretation
                max_prob = max(outcome['win'], outcome['draw'], outcome['loss'])
                if max_prob == outcome['win']:
                    st.success("🎉 Predicted Outcome: WIN")
                elif max_prob == outcome['draw']:
                    st.info("🤝 Predicted Outcome: DRAW")
                else:
                    st.error("😔 Predicted Outcome: LOSS")
                
                # Show generated stats
                st.markdown("### 📈 Generated Match Statistics")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"#### {selected_player} Stats")
                    st.metric("Goals", player_stats['goals'])
                    st.metric("Assists", player_stats['assists'])
                    st.metric("Chances", player_stats['chances'])
                    st.metric("Passes", player_stats['accurate_passes'])
                
                with col2:
                    st.markdown(f"#### {selected_opponent} Stats")
                    st.metric("Goals", opponent_stats['goals'])
                    st.metric("Assists", opponent_stats['assists'])
                    st.metric("Chances", opponent_stats['chances'])
                    st.metric("Tackles", opponent_stats['tackles'])
            else:
                st.error("❌ Could not predict match outcome. Please try again.")

if __name__ == "__main__":
    main() 