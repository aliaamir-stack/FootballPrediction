# ⚽ Football Player Performance Predictor

A comprehensive machine learning application that predicts football player performance, analyzes team dynamics, and provides advanced statistical insights using Streamlit.

## 🚀 Features

### Core Functionality
- **Performance Prediction**: Predict player ratings using ensemble ML models
- **Match Outcome Prediction**: Forecast win/draw/loss probabilities
- **Confidence Intervals**: Get prediction uncertainty with bootstrap methods
- **Advanced Feature Engineering**: Create sophisticated performance metrics
- **Anomaly Detection**: Identify exceptional performances using statistical methods

### Team Recognition & Analysis
- **Automatic Team Detection**: Players are automatically recognized by their teams
- **Rivalry Analysis**: Special handling for classic football rivalries
- **Team Performance Metrics**: Average team statistics and performance trends
- **Team-based Features**: Enhanced predictions using team context

### Data Visualization
- **Interactive Charts**: Plotly-powered visualizations
- **Performance Trends**: Historical data analysis
- **Anomaly Visualization**: Highlight exceptional performances
- **Team Comparisons**: Side-by-side team analysis

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd finalFootball
   ```

2. **Install required packages**
   ```bash
   pip install streamlit pandas numpy plotly scikit-learn scipy pillow
   ```

3. **Run the application**
   ```bash
   python -m streamlit run streamlit_app.py
   ```

4. **Access the application**
   - Open your browser and go to `http://localhost:8501`
   - The app will automatically open in your default browser

## 📊 Data Format

The application expects a CSV file with the following columns:

| Column | Description | Type |
|--------|-------------|------|
| `player` | Player name | String |
| `opponent` | Opponent name | String |
| `goals` | Goals scored | Numeric |
| `assists` | Assists provided | Numeric |
| `rating` | Performance rating | Numeric |
| `chances` | Chances created | Numeric |
| `xG` | Expected goals | Numeric |
| `dribbles_successful` | Successful dribbles | Numeric |
| `dribbles_attempted` | Attempted dribbles | Numeric |
| `tackles` | Tackles made | Numeric |
| `interceptions` | Interceptions | Numeric |
| `duels_won` | Duels won | Numeric |
| `duels_attempted` | Duels attempted | Numeric |
| `goals_conceded` | Goals conceded | Numeric |
| `saves` | Saves made | Numeric |
| `clean_sheet` | Clean sheet (0/1) | Binary |
| `aerial_duels_won` | Aerial duels won | Numeric |
| `aerial_duels_attempted` | Aerial duels attempted | Numeric |
| `sweeper_actions` | Sweeper actions | Numeric |
| `accurate_passes` | Accurate passes (format: "X/Y") | String |
| `accurate_long_passes` | Accurate long passes (format: "X/Y") | String |

## 🎯 Application Pages

### 1. 🏠 Home
- Overview of features and capabilities
- Quick start guide
- Model information

### 2. 📊 Data Analysis
- Upload and process CSV data
- Team recognition and analysis
- Rivalry match detection
- Basic statistics and data preview

### 3. 🎮 Performance Prediction
- Input player statistics
- Get predicted performance rating
- Real-time prediction updates

### 4. 🔮 Future Stats Generator
- Generate realistic future match statistics
- Confidence intervals for predictions
- Historical performance analysis

### 5. 📈 Visualizations
- Interactive performance charts
- Team comparison visualizations
- Historical trend analysis

### 6. 🎯 Advanced Predictions
- Confidence interval predictions
- Bootstrap-based uncertainty quantification
- Gauge visualizations for predictions

### 7. 🔍 Anomaly Detection
- Z-score based anomaly detection
- IQR statistical outliers
- Performance anomaly visualization

### 8. ⚽ Match Outcome Predictor
- Player vs opponent analysis
- Win/draw/loss probability prediction
- Team rivalry detection
- Realistic match statistics generation

## 🤖 Machine Learning Models

The application uses an ensemble of multiple ML models:

- **Random Forest Regressor**: Robust tree-based predictions
- **Gradient Boosting Regressor**: Sequential learning for improved accuracy
- **Support Vector Regression (SVR)**: Non-linear pattern recognition
- **Neural Network (MLP)**: Deep learning capabilities

### Advanced Features
- **Feature Engineering**: Goals per chance, efficiency metrics, composite scores
- **Team-based Features**: Same team matches, rivalry detection, team averages
- **Ensemble Averaging**: Combines predictions from all models for better accuracy

## 🏆 Team Recognition

The application automatically recognizes players by their teams using pattern matching:

### Supported Teams
- **French League**: PSG, Marseille, Lyon, Monaco, Lille, Nice, Rennes, etc.
- **Spanish League**: Real Madrid, Barcelona, Atletico Madrid
- **English League**: Manchester United, Manchester City, Liverpool, Chelsea, Arsenal
- **German League**: Bayern Munich, Borussia Dortmund
- **Italian League**: Juventus, AC Milan, Inter Milan
- **Portuguese League**: Porto, Benfica, Sporting CP
- **Dutch League**: Ajax

### Rivalry Detection
Special handling for classic rivalries:
- PSG vs Marseille
- Real Madrid vs Barcelona
- Manchester United vs Manchester City
- Liverpool vs Manchester United

## 📈 Advanced Analytics

### Performance Metrics
- **Efficiency Ratios**: Dribble, duel, and aerial success rates
- **Composite Scores**: Attacking and defensive performance indices
- **Team Averages**: Historical team performance metrics

### Statistical Analysis
- **Anomaly Detection**: Z-score and IQR-based outlier identification
- **Confidence Intervals**: Bootstrap resampling for prediction uncertainty
- **Trend Analysis**: Historical performance patterns

## 🎨 User Interface

### Modern Design
- **Responsive Layout**: Works on desktop and mobile devices
- **Interactive Elements**: Real-time updates and dynamic content
- **Beautiful Visualizations**: Plotly-powered charts and graphs
- **Team-themed Styling**: Football-inspired color scheme

### User Experience
- **Intuitive Navigation**: Sidebar-based page navigation
- **Real-time Feedback**: Loading indicators and progress bars
- **Error Handling**: Graceful error messages and recovery
- **Data Validation**: Input validation and format checking

## 🔧 Technical Details

### Dependencies
```
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.21.0
plotly>=5.0.0
scikit-learn>=1.1.0
scipy>=1.9.0
pillow>=9.0.0
```

### Architecture
- **Frontend**: Streamlit web application
- **Backend**: Python with pandas and scikit-learn
- **Data Processing**: Advanced feature engineering pipeline
- **ML Pipeline**: Ensemble model training and prediction

### Performance Optimizations
- **Efficient Data Processing**: Optimized pandas operations
- **Model Caching**: Trained models are cached for faster predictions
- **Memory Management**: Efficient handling of large datasets
- **Parallel Processing**: Bootstrap sampling for confidence intervals

## 🚀 Usage Examples

### Basic Prediction
1. Upload your CSV data
2. Navigate to "Performance Prediction"
3. Select player and opponent
4. Input match statistics
5. Get predicted rating

### Match Outcome Analysis
1. Go to "Match Outcome Predictor"
2. Select player and opponent
3. Generate match statistics
4. View win/draw/loss probabilities

### Anomaly Detection
1. Upload data with performance history
2. Navigate to "Anomaly Detection"
3. View exceptional performances
4. Analyze statistical outliers

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Streamlit**: For the amazing web app framework
- **Scikit-learn**: For the machine learning capabilities
- **Plotly**: For the interactive visualizations
- **Pandas**: For the data manipulation tools

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/your-repo/issues) page
2. Create a new issue with detailed information
3. Include your data format and error messages

## 🔄 Version History

- **v1.0.0**: Initial release with basic prediction functionality
- **v1.1.0**: Added team recognition and rivalry analysis
- **v1.2.0**: Implemented confidence intervals and anomaly detection
- **v1.3.0**: Enhanced UI and added advanced visualizations

---

**⚽ Made with ❤️ for football analytics enthusiasts** 