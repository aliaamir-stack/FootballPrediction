import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import PlayerPerformanceAnalyzer
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    st.set_page_config(
        page_title="⚽ Football Player Performance Predictor",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("⚽ Football Player Performance Predictor")
    st.markdown("---")
    
    analyzer = PlayerPerformanceAnalyzer()
    
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Dashboard", "📈 Data Analysis", "🤖 Model Training", "🎯 Predictions", "📊 Player Comparison"]
    )
    
    if analyzer.load_data():
        analyzer.preprocess_data()
        
        if page == "🏠 Dashboard":
            show_dashboard(analyzer)
        elif page == "📈 Data Analysis":
            show_data_analysis(analyzer)
        elif page == "🤖 Model Training":
            show_model_training(analyzer)
        elif page == "🎯 Predictions":
            show_predictions(analyzer)
        elif page == "📊 Player Comparison":
            show_player_comparison(analyzer)
    else:
        st.error("❌ Failed to load data. Please check if the CSV file exists in the data folder.")

def show_dashboard(analyzer):
    st.header("🏠 Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Players", analyzer.df['player'].nunique())
    
    with col2:
        st.metric("Total Matches", len(analyzer.df))
    
    with col3:
        st.metric("Average Rating", f"{analyzer.df['rating'].mean():.2f}")
    
    with col4:
        st.metric("Total Goals", int(analyzer.df['goals'].sum()))
    
    st.subheader("🏆 Top Players by Average Rating")
    avg_ratings = analyzer.df.groupby('player')['rating'].agg(['mean', 'count']).round(2)
    avg_ratings = avg_ratings.sort_values('mean', ascending=False).head(10)
    avg_ratings.columns = ['Average Rating', 'Matches Played']
    
    fig = px.bar(avg_ratings, x=avg_ratings.index, y='Average Rating',
                  title="Top 10 Players by Average Rating",
                  color='Average Rating',
                  color_continuous_scale='viridis')
    fig.update_layout(xaxis_title="Player", yaxis_title="Average Rating")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📊 Rating Distribution")
    fig = px.histogram(analyzer.df, x='rating', nbins=20,
                       title="Distribution of Player Ratings",
                       color_discrete_sequence=['#1f77b4'])
    st.plotly_chart(fig, use_container_width=True)

def show_data_analysis(analyzer):
    st.header("📈 Data Analysis")
    
    players = analyzer.df['player'].unique()
    selected_player = st.selectbox("Select a player for detailed analysis:", players)
    
    if selected_player:
        player_data = analyzer.get_player_stats(selected_player)
        
        if player_data is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader(f"📊 {selected_player.title()} - Performance Metrics")
                
                avg_stats = player_data.mean(numeric_only=True)
                st.metric("Average Rating", f"{avg_stats['rating']:.2f}")
                st.metric("Goals per Match", f"{avg_stats['goals']:.2f}")
                st.metric("Assists per Match", f"{avg_stats['assists']:.2f}")
                st.metric("Expected Goals (xG)", f"{avg_stats['xG']:.2f}")
                st.metric("Chances Created", f"{avg_stats['chances']:.2f}")
            
            with col2:
                st.subheader("📈 Performance Trends")
                
                fig = px.line(player_data.reset_index(), x=player_data.index, y='rating',
                             title=f"{selected_player.title()} - Rating Progression",
                             labels={'x': 'Match Number', 'y': 'Rating'})
                st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("📋 Match-by-Match Statistics")
            st.dataframe(player_data[['opponent', 'goals', 'assists', 'rating', 'xG', 'chances']].round(2))

def show_model_training(analyzer):
    st.header("🤖 Model Training")
    
    if st.button("🚀 Train Model"):
        with st.spinner("Training model..."):
            results = analyzer.train_model()
            
            if results:
                st.success("✅ Model trained successfully!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("RMSE", f"{results['rmse']:.3f}")
                with col2:
                    st.metric("MAE", f"{results['mae']:.3f}")
                with col3:
                    st.metric("R² Score", f"{results['r2']:.3f}")
                
                fig = px.scatter(x=results['y_test'], y=results['y_pred'],
                                title="Predicted vs Actual Ratings",
                                labels={'x': 'Actual Rating', 'y': 'Predicted Rating'})
                fig.add_trace(go.Scatter(x=[6, 10], y=[6, 10], mode='lines', 
                                        name='Perfect Prediction', line=dict(dash='dash')))
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("🔍 Feature Importance")
                analyzer.plot_feature_importance()
    
    else:
        st.info("Click the button above to train the machine learning model.")

def show_predictions(analyzer):
    st.header("🎯 Performance Predictions")
    
    if analyzer.model is None:
        st.warning("⚠️ Please train the model first in the 'Model Training' section.")
        return
    
    st.subheader("📝 Enter Player Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        player_name = st.text_input("Player Name:", value="mbappe")
        opponent = st.text_input("Opponent:", value="Man City")
        goals = st.number_input("Goals:", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
        assists = st.number_input("Assists:", min_value=0.0, max_value=5.0, value=0.0, step=0.1)
        chances = st.number_input("Chances Created:", min_value=0.0, max_value=10.0, value=2.0, step=0.1)
        xg = st.number_input("Expected Goals (xG):", min_value=0.0, max_value=5.0, value=0.8, step=0.1)
    
    with col2:
        dribbles_successful = st.number_input("Successful Dribbles:", min_value=0, max_value=10, value=2)
        dribbles_attempted = st.number_input("Dribbles Attempted:", min_value=0, max_value=15, value=4)
        tackles = st.number_input("Tackles:", min_value=0, max_value=10, value=0)
        interceptions = st.number_input("Interceptions:", min_value=0, max_value=10, value=1)
        duels_won = st.number_input("Duels Won:", min_value=0, max_value=15, value=3)
        duels_attempted = st.number_input("Duels Attempted:", min_value=0, max_value=20, value=6)
    
    st.subheader("⚽ Passing Statistics")
    col1, col2 = st.columns(2)
    
    with col1:
        passes_completed = st.number_input("Passes Completed:", min_value=0, max_value=100, value=25)
        passes_attempted = st.number_input("Passes Attempted:", min_value=0, max_value=100, value=30)
    
    with col2:
        long_passes_completed = st.number_input("Long Passes Completed:", min_value=0, max_value=50, value=5)
        long_passes_attempted = st.number_input("Long Passes Attempted:", min_value=0, max_value=50, value=8)
    
    st.subheader("🥅 Goalkeeper Statistics (if applicable)")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        goals_conceded = st.number_input("Goals Conceded:", min_value=0, max_value=10, value=0)
    with col2:
        saves = st.number_input("Saves:", min_value=0, max_value=20, value=0)
    with col3:
        clean_sheet = st.checkbox("Clean Sheet")
    
    if st.button("🎯 Predict Rating"):
        player_stats = {
            'player': player_name,
            'opponent': opponent,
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
            'clean_sheet': 1 if clean_sheet else 0,
            'aerial_duels_won': 0,
            'aerial_duels_attempted': 0,
            'sweeper_actions': 0,
            'accurate_passes': f"{passes_completed}/{passes_attempted}",
            'accurate_long_passes': f"{long_passes_completed}/{long_passes_attempted}"
        }
        
        predicted_rating = analyzer.predict_rating(player_stats)
        
        if predicted_rating is not None:
            st.success(f"🎯 Predicted Rating: **{predicted_rating:.2f}/10**")
            
            if predicted_rating >= 9.0:
                st.info("🌟 Exceptional Performance!")
            elif predicted_rating >= 8.0:
                st.info("⭐ Excellent Performance!")
            elif predicted_rating >= 7.0:
                st.info("👍 Good Performance!")
            elif predicted_rating >= 6.0:
                st.info("😐 Average Performance")
            else:
                st.warning("⚠️ Below Average Performance")

def show_player_comparison(analyzer):
    st.header("📊 Player Comparison")
    
    players = analyzer.df['player'].unique()
    selected_players = st.multiselect(
        "Select players to compare (max 4):",
        players,
        default=players[:3] if len(players) >= 3 else players
    )
    
    if len(selected_players) > 4:
        st.warning("⚠️ Please select maximum 4 players for comparison.")
        return
    
    if selected_players:
        comparison_data = []
        for player in selected_players:
            player_data = analyzer.df[analyzer.df['player'] == player]
            avg_stats = player_data.mean(numeric_only=True)
            comparison_data.append({
                'Player': player,
                'Avg Rating': avg_stats['rating'],
                'Avg Goals': avg_stats['goals'],
                'Avg Assists': avg_stats['assists'],
                'Avg xG': avg_stats['xG'],
                'Avg Chances': avg_stats['chances'],
                'Matches': len(player_data)
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        st.subheader("📋 Statistical Comparison")
        st.dataframe(comparison_df.round(2))
        
        st.subheader("📈 Visual Comparison")
        
        fig1 = px.bar(comparison_df, x='Player', y='Avg Rating',
                      title="Average Ratings Comparison",
                      color='Avg Rating',
                      color_continuous_scale='viridis')
        st.plotly_chart(fig1, use_container_width=True)
        
        fig2 = px.scatter(comparison_df, x='Avg Goals', y='Avg Assists',
                          title="Goals vs Assists Comparison",
                          size='Avg Rating',
                          color='Player',
                          hover_data=['Matches'])
        st.plotly_chart(fig2, use_container_width=True)
        
        if len(selected_players) <= 3:
            st.subheader("🎯 Performance Radar Chart")
            
            radar_data = comparison_df[['Avg Rating', 'Avg Goals', 'Avg Assists', 'Avg xG', 'Avg Chances']].copy()
            radar_data = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())
            
            fig3 = go.Figure()
            
            for i, player in enumerate(selected_players):
                fig3.add_trace(go.Scatterpolar(
                    r=radar_data.iloc[i].values,
                    theta=['Rating', 'Goals', 'Assists', 'xG', 'Chances'],
                    fill='toself',
                    name=player
                ))
            
            fig3.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=True,
                title="Performance Radar Chart"
            )
            
            st.plotly_chart(fig3, use_container_width=True)

if __name__ == "__main__":
    main() 