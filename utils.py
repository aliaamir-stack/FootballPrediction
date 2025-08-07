import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class PlayerPerformanceAnalyzer:
    def __init__(self, data_path='data/player_stats.csv'):
        self.data_path = data_path
        self.df = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.feature_columns = []
        
    def load_data(self):
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✅ Data loaded successfully! Shape: {self.df.shape}")
            print(f"📊 Players in dataset: {self.df['player'].nunique()}")
            print(f"🏟️  Total matches: {len(self.df)}")
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        if self.df is None:
            print("❌ Please load data first!")
            return False
            
        df_processed = self.df.copy()
        
        df_processed = df_processed.fillna(0)
        
        df_processed['pass_accuracy'] = df_processed['accurate_passes'].apply(
            lambda x: float(x.split('/')[0]) / float(x.split('/')[1]) * 100 if isinstance(x, str) and '/' in x else 0
        )
        
        df_processed['long_pass_accuracy'] = df_processed['accurate_long_passes'].apply(
            lambda x: float(x.split('/')[0]) / float(x.split('/')[1]) * 100 if isinstance(x, str) and '/' in x else 0
        )
        
        df_processed['dribble_success_rate'] = (
            df_processed['dribbles_successful'] / df_processed['dribbles_attempted'] * 100
        ).fillna(0)
        
        df_processed['duel_success_rate'] = (
            df_processed['duels_won'] / df_processed['duels_attempted'] * 100
        ).fillna(0)
        
        df_processed['aerial_success_rate'] = (
            df_processed['aerial_duels_won'] / df_processed['aerial_duels_attempted'] * 100
        ).fillna(0)
        
        df_processed['player_encoded'] = self.label_encoder.fit_transform(df_processed['player'])
        df_processed['opponent_encoded'] = LabelEncoder().fit_transform(df_processed['opponent'])
        
        self.feature_columns = [
            'goals', 'assists', 'pass_accuracy', 'chances', 'xG',
            'dribbles_successful', 'dribbles_attempted', 'dribble_success_rate',
            'tackles', 'interceptions', 'duels_won', 'duels_attempted', 'duel_success_rate',
            'goals_conceded', 'saves', 'clean_sheet',
            'aerial_duels_won', 'aerial_duels_attempted', 'aerial_success_rate',
            'long_pass_accuracy', 'sweeper_actions',
            'player_encoded', 'opponent_encoded'
        ]
        
        self.df_processed = df_processed
        print("✅ Data preprocessing completed!")
        return True
    
    def train_model(self, test_size=0.2, random_state=42):
        if not hasattr(self, 'df_processed'):
            print("❌ Please preprocess data first!")
            return False
            
        X = self.df_processed[self.feature_columns]
        y = self.df_processed['rating']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(n_estimators=100, random_state=random_state)
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print("🎯 Model Training Results:")
        print(f"   RMSE: {rmse:.3f}")
        print(f"   MAE: {mae:.3f}")
        print(f"   R² Score: {r2:.3f}")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
    
    def predict_rating(self, player_stats):
        if self.model is None:
            print("❌ Please train model first!")
            return None
            
        input_df = pd.DataFrame([player_stats])
        
        if 'accurate_passes' in player_stats and isinstance(player_stats['accurate_passes'], str):
            input_df['pass_accuracy'] = float(player_stats['accurate_passes'].split('/')[0]) / float(player_stats['accurate_passes'].split('/')[1]) * 100
        else:
            input_df['pass_accuracy'] = 0
            
        if 'accurate_long_passes' in player_stats and isinstance(player_stats['accurate_long_passes'], str):
            input_df['long_pass_accuracy'] = float(player_stats['accurate_long_passes'].split('/')[0]) / float(player_stats['accurate_long_passes'].split('/')[1]) * 100
        else:
            input_df['long_pass_accuracy'] = 0
            
        input_df['dribble_success_rate'] = (
            player_stats.get('dribbles_successful', 0) / max(player_stats.get('dribbles_attempted', 1), 1) * 100
        )
        input_df['duel_success_rate'] = (
            player_stats.get('duels_won', 0) / max(player_stats.get('duels_attempted', 1), 1) * 100
        )
        input_df['aerial_success_rate'] = (
            player_stats.get('aerial_duels_won', 0) / max(player_stats.get('aerial_duels_attempted', 1), 1) * 100
        )
        
        input_df['player_encoded'] = self.label_encoder.transform([player_stats['player']])[0]
        input_df['opponent_encoded'] = LabelEncoder().fit_transform([player_stats['opponent']])[0]
        
        features = input_df[self.feature_columns].values
        features_scaled = self.scaler.transform(features)
        
        predicted_rating = self.model.predict(features_scaled)[0]
        return predicted_rating
    
    def get_player_stats(self, player_name):
        if self.df is None:
            print("❌ Please load data first!")
            return None
            
        player_data = self.df[self.df['player'].str.lower() == player_name.lower()]
        if len(player_data) == 0:
            print(f"❌ Player '{player_name}' not found in dataset")
            return None
            
        avg_stats = player_data.mean(numeric_only=True)
        total_matches = len(player_data)
        
        print(f"📊 {player_name.title()} - Average Stats ({total_matches} matches):")
        print(f"   Goals per match: {avg_stats['goals']:.2f}")
        print(f"   Assists per match: {avg_stats['assists']:.2f}")
        print(f"   Average rating: {avg_stats['rating']:.2f}")
        print(f"   Chances created: {avg_stats['chances']:.2f}")
        print(f"   Expected Goals (xG): {avg_stats['xG']:.2f}")
        
        return player_data
    
    def plot_player_comparison(self, players):
        if self.df is None:
            print("❌ Please load data first!")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Player Performance Comparison', fontsize=16, fontweight='bold')
        
        for player in players:
            player_data = self.df[self.df['player'].str.lower() == player.lower()]
            if len(player_data) == 0:
                continue
                
            axes[0, 0].hist(player_data['rating'], alpha=0.7, label=player.title(), bins=10)
            axes[0, 0].set_title('Rating Distribution')
            axes[0, 0].set_xlabel('Rating')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].legend()
            
            axes[0, 1].scatter(player_data['goals'], player_data['rating'], alpha=0.7, label=player.title())
            axes[0, 1].set_title('Goals vs Rating')
            axes[0, 1].set_xlabel('Goals')
            axes[0, 1].set_ylabel('Rating')
            axes[0, 1].legend()
            
            axes[1, 0].scatter(player_data['assists'], player_data['rating'], alpha=0.7, label=player.title())
            axes[1, 0].set_title('Assists vs Rating')
            axes[1, 0].set_xlabel('Assists')
            axes[1, 0].set_ylabel('Rating')
            axes[1, 0].legend()
            
            axes[1, 1].scatter(player_data['xG'], player_data['rating'], alpha=0.7, label=player.title())
            axes[1, 1].set_title('Expected Goals (xG) vs Rating')
            axes[1, 1].set_xlabel('xG')
            axes[1, 1].set_ylabel('Rating')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self):
        if self.model is None:
            print("❌ Please train model first!")
            return
            
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(feature_importance)), feature_importance['importance'])
        plt.yticks(range(len(feature_importance)), feature_importance['feature'])
        plt.xlabel('Feature Importance')
        plt.title('Feature Importance for Player Rating Prediction')
        plt.tight_layout()
        plt.show()
    
    def create_interactive_dashboard(self):
        if self.df is None:
            print("❌ Please load data first!")
            return
            
        fig1 = px.scatter(self.df, x='opponent', y='rating', color='player',
                          title='Player Ratings by Opponent',
                          hover_data=['goals', 'assists', 'xG'])
        fig1.show()
        
        avg_ratings = self.df.groupby('player')['rating'].mean().sort_values(ascending=False)
        fig2 = px.bar(x=avg_ratings.index, y=avg_ratings.values,
                      title='Average Player Ratings',
                      labels={'x': 'Player', 'y': 'Average Rating'})
        fig2.show()
        
        fig3 = px.scatter(self.df, x='goals', y='assists', color='player',
                          title='Goals vs Assists Correlation',
                          size='rating', hover_data=['opponent', 'xG'])
        fig3.show()
        
        return fig1, fig2, fig3 