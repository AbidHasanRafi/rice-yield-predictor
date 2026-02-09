# app.py
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, date
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import os

# Page configuration
st.set_page_config(
    page_title="Rice Yield Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal styling
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] * {font-size: 12px !important;}
    h1, h2, h3, h4, h5 {font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True
)

# API Configuration
API_BASE_URL = "http://localhost:3000/api"

class APIClient:
    @staticmethod
    def get_realtime_data():
        try:
            response = requests.get(f"{API_BASE_URL}/realtime", timeout=5)
            if response.status_code == 200:
                return response.json()['data']
            else:
                return None
        except:
            return None

def send_telegram_message(token, chat_id, message):
    """Send message via Telegram bot"""
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage?chat_id={chat_id}&text={message}"
        response = requests.get(url)
        return response.status_code == 200
    except Exception as e:
        st.error(f"Failed to send Telegram message: {str(e)}")
        return False

# Custom Models
class OptimizedRF:
    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_leaf=5,
            min_samples_split=10, max_features=0.7, max_samples=0.8,
            bootstrap=True, random_state=42, n_jobs=-1
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

class OptimizedExtraTrees:
    def __init__(self):
        self.model = ExtraTreesRegressor(
            n_estimators=200, max_depth=16, min_samples_leaf=4,
            min_samples_split=8, max_features=0.75, bootstrap=False,
            random_state=42, n_jobs=-1
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

class StackedEnsemble:
    def __init__(self):
        self.rf = RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=6,
            min_samples_split=12, max_features=0.7, random_state=42, n_jobs=-1
        )
        self.et = ExtraTreesRegressor(
            n_estimators=150, max_depth=15, min_samples_leaf=5,
            min_samples_split=10, max_features=0.75, random_state=43, n_jobs=-1
        )
        self.meta = Ridge(alpha=1.0, random_state=42)

    def fit(self, X, y):
        self.rf.fit(X, y)
        self.et.fit(X, y)
        rf_pred = self.rf.predict(X)
        et_pred = self.et.predict(X)
        meta_features = np.column_stack([rf_pred, et_pred])
        self.meta.fit(meta_features, y)
        return self

    def predict(self, X):
        rf_pred = self.rf.predict(X)
        et_pred = self.et.predict(X)
        meta_features = np.column_stack([rf_pred, et_pred])
        return self.meta.predict(meta_features)

def train_models(df):
    """Train models on uploaded CSV data"""
    st.info("Training models... This may take a few minutes.")
    
    # Extract categorical options from the data
    categorical_options = {
        'district': sorted(df['district'].unique()) if 'district' in df.columns else ['District_A', 'District_B', 'District_C'],
        'rice_type': sorted(df['rice_type'].unique()) if 'rice_type' in df.columns else ['Aman', 'Aus', 'Boro'],
        'season': sorted(df['season'].unique()) if 'season' in df.columns else ['Spring', 'Summer', 'Fall', 'Winter']
    }
    
    # Define features based on your dataset structure
    feature_cols = ['Temp_C', 'Humidity', 'Cloud Cover (%)', 'Wind Speed',
                   'temp_variance', 'rolling_rainfall', 'day_of_year',
                   'district', 'rice_type', 'month', 'season']
    
    # Use available columns
    available_features = [col for col in feature_cols if col in df.columns]
    X = df[available_features]
    y = df['Favorability_Score']
    
    numeric_features = [col for col in ['Temp_C', 'Humidity', 'Cloud Cover (%)', 'Wind Speed',
                                       'temp_variance', 'rolling_rainfall', 'day_of_year'] 
                       if col in available_features]
    categorical_features = [col for col in ['district', 'rice_type', 'month', 'season'] 
                           if col in available_features]
    
    # Create preprocessor
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    # Preprocess and split data
    X_processed = preprocessor.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    # Train models
    models = {
        'Random Forest': OptimizedRF(),
        'Extra Trees': OptimizedExtraTrees(),
        'Stacked Ensemble': StackedEnsemble()
    }
    
    performance_metrics = {}
    progress_bar = st.progress(0)
    
    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        metrics = {
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'test_r2': r2_score(y_test, y_pred),
            'test_mae': mean_absolute_error(y_test, y_pred)
        }
        performance_metrics[name] = metrics
        progress_bar.progress((i + 1) / len(models))
    
    # Determine best model
    best_model_name = min(performance_metrics.keys(), 
                         key=lambda x: performance_metrics[x]['test_rmse'])
    
    # Save everything in session state
    st.session_state.models = models
    st.session_state.preprocessor = preprocessor
    st.session_state.performance_metrics = performance_metrics
    st.session_state.best_model_name = best_model_name
    st.session_state.categorical_options = categorical_options
    st.session_state.feature_columns = available_features
    st.session_state.numeric_features = numeric_features
    st.session_state.categorical_features = categorical_features
    st.session_state.is_trained = True
    
    return performance_metrics

def make_prediction(input_data, model_name=None):
    """Make prediction using trained models"""
    if not st.session_state.is_trained:
        return None
    
    try:
        # Prepare input DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Ensure all feature columns are present
        for col in st.session_state.feature_columns:
            if col not in input_df.columns:
                input_df[col] = None
        
        input_df = input_df[st.session_state.feature_columns]
        
        # Preprocess and predict
        processed_features = st.session_state.preprocessor.transform(input_df)
        
        if model_name == 'best' or model_name is None:
            model = st.session_state.models[st.session_state.best_model_name]
            used_model = st.session_state.best_model_name
        else:
            model = st.session_state.models[model_name]
            used_model = model_name
        
        prediction = model.predict(processed_features)[0]
        
        return {
            'prediction': prediction,
            'model_used': used_model
        }
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

def display_prediction_result(result, district, rice_type, data_source):
    """Display prediction results and update history"""
    if result:
        st.subheader("Prediction Result")
        col_x, col_y = st.columns(2)
        with col_x:
            st.metric("Yield Score", f"{result['prediction']:.4f}")
        with col_y:
            st.metric("Model Used", result['model_used'])

        score = result['prediction']
        if score > 0.7:
            status = "High Yield Potential"
            emoji = "🟢"
        elif score > 0.4:
            status = "Moderate Yield Potential"
            emoji = "🟡"
        else:
            status = "Low Yield Potential"
            emoji = "🔴"
        st.write(f"Outlook: {status}")

        # Send Telegram notification
        telegram_enabled = st.session_state.get('telegram_enabled', False)
        if telegram_enabled:
            telegram_token = st.session_state.get('telegram_token')
            telegram_chat_id = st.session_state.get('telegram_chat_id')
            
            if telegram_token and telegram_chat_id:
                message = f"""
🌾 Rice Yield Prediction Alert

📊 Prediction Result:
• Yield Score: {result['prediction']:.4f}
• Model: {result['model_used']}
• Status: {emoji} {status}

📍 Location:
• District: {district}
• Rice Type: {rice_type}
• Season: {st.session_state.get('current_season', 'N/A')}

📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
🔧 Data Source: {data_source}
                """
                
                if send_telegram_message(telegram_token, telegram_chat_id, message):
                    st.success("Telegram notification sent!")
                else:
                    st.error("Failed to send Telegram notification")

        st.session_state.prediction_history.append({
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'score': result['prediction'],
            'model': result['model_used'],
            'district': district,
            'rice_type': rice_type,
            'data_source': data_source,
            'status': status
        })

def main():
    st.title("Rice Yield Prediction")
    
    # Initialize session state
    if 'is_trained' not in st.session_state:
        st.session_state.is_trained = False
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    if 'realtime_data' not in st.session_state:
        st.session_state.realtime_data = None
    if 'telegram_enabled' not in st.session_state:
        st.session_state.telegram_enabled = False
    
    # Sidebar: training controls and Telegram settings
    with st.sidebar:
        st.header("Model Training")
        uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
        if uploaded_file is not None:
            df = None
            try:
                df = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"Error reading file: {e}")
            else:
                st.write(f"Loaded rows: {len(df)}")
                with st.expander("Preview"):
                    st.dataframe(df.head(), use_container_width=True)
                if 'Favorability_Score' not in df.columns:
                    st.error("Missing 'Favorability_Score' column")
                else:
                    if st.button("Train Models", use_container_width=True):
                        performance_metrics = train_models(df)
                        st.success("Training complete")
                        res_df = pd.DataFrame.from_dict(performance_metrics, orient='index')
                        st.write(f"Best Model: {st.session_state.best_model_name}")
        
        st.header("Telegram Notifications")
        telegram_enabled = st.checkbox("Enable Telegram Notifications", value=st.session_state.telegram_enabled)
        st.session_state.telegram_enabled = telegram_enabled
        
        if telegram_enabled:
            telegram_token = st.text_input("Bot Token", type="password", 
                                         placeholder="Enter your Telegram bot token")
            telegram_chat_id = st.text_input("Chat ID", 
                                           placeholder="Enter your chat ID")
            
            if telegram_token:
                st.session_state.telegram_token = telegram_token
            if telegram_chat_id:
                st.session_state.telegram_chat_id = telegram_chat_id
            
            if telegram_token and telegram_chat_id:
                st.success("Telegram configured!")
            else:
                st.info("Enter bot token and chat ID to enable notifications")

    # Main area: prediction
    st.header("Make Prediction")
    if not st.session_state.is_trained:
        st.info("Please upload and train models first")
    else:
        # Data source selection
        data_source = st.radio("Data Source", ["Manual Input", "Real-time API"])

        # Categorical inputs (always from trained data)
        col_a, col_b = st.columns(2)
        with col_a:
            district = st.selectbox("District", st.session_state.categorical_options['district'])
            rice_type = st.selectbox("Rice Type", st.session_state.categorical_options['rice_type'])
        with col_b:
            season = st.selectbox("Season", st.session_state.categorical_options['season'])
            selected_date = st.date_input("Date", date.today())
            day_of_year = selected_date.timetuple().tm_yday
            month = selected_date.month

        # Store current season for Telegram message
        st.session_state.current_season = season

        # Numeric inputs based on data source
        if data_source == "Manual Input":
            col_c, col_d = st.columns(2)
            with col_c:
                temp = st.number_input("Temperature (°C)", value=25.0)
                humidity = st.number_input("Humidity (%)", value=75.0)
                cloud_cover = st.number_input("Cloud Cover (%)", value=30.0)
            with col_d:
                wind_speed = st.number_input("Wind Speed (km/h)", value=12.0)
                temp_variance = st.number_input("Temperature Variance", value=2.5)
                rolling_rainfall = st.number_input("Rolling Rainfall (mm)", value=15.0)
            
        else:  # Real-time API
            if st.button("Fetch Real-time Data"):
                realtime_data = APIClient.get_realtime_data()
                if realtime_data:
                    st.session_state.realtime_data = realtime_data
                    st.success("Fetched real-time data successfully!")
                    st.rerun()
                else:
                    st.error("Failed to fetch real-time data")

            if st.session_state.realtime_data is not None:
                realtime_data = st.session_state.realtime_data
                col_c, col_d = st.columns(2)
                with col_c:
                    temp = st.number_input("Temperature (°C)", value=float(realtime_data['Temp_C']))
                    humidity = st.number_input("Humidity (%)", value=float(realtime_data['Humidity']))
                    cloud_cover = st.number_input("Cloud Cover (%)", value=float(realtime_data['Cloud_Cover']))
                with col_d:
                    wind_speed = st.number_input("Wind Speed (km/h)", value=float(realtime_data['Wind_Speed']))
                    temp_variance = st.number_input("Temperature Variance", value=float(realtime_data['temp_variance']))
                    rolling_rainfall = st.number_input("Rolling Rainfall (mm)", value=float(realtime_data['rolling_rainfall']))
            else:
                st.info("Click 'Fetch Real-time Data' to get current sensor readings")
                return

        # Model selection and prediction button
        model_choice = st.selectbox("Select Model", ['best'] + list(st.session_state.models.keys()))
        
        if st.button("Predict Yield", type="primary", use_container_width=True):
            input_data = {
                'Temp_C': temp,
                'Humidity': humidity,
                'Cloud Cover (%)': cloud_cover,
                'Wind Speed': wind_speed,
                'temp_variance': temp_variance,
                'rolling_rainfall': rolling_rainfall,
                'day_of_year': day_of_year,
                'district': district,
                'rice_type': rice_type,
                'month': month,
                'season': season
            }

            result = make_prediction(input_data, model_choice)
            display_prediction_result(result, district, rice_type, data_source)
        
        # Show prediction history
        if st.session_state.prediction_history:
            st.header("Recent Predictions")
            history_df = pd.DataFrame(st.session_state.prediction_history[-5:])
            st.dataframe(history_df, use_container_width=True)

if __name__ == "__main__":
    main()