from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import plotly.graph_objs as go
import plotly.express as px
import plotly.utils
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fraud_detection_secret_key'

# Load financial transactions for fraud detection
def load_transaction_data():
    """Load banking transaction data for fraud analysis"""
    df = pd.read_csv("bank_transactions_data_2.csv")
    return df

def prepare_features(df):
    """Prepare features for ML-based anomaly detection"""
    # Use TransactionAmount directly (it's already numeric)
    df['clean_amount'] = pd.to_numeric(df['TransactionAmount'], errors='coerce')
    
    # Create additional features for better fraud detection
    # US cities - consider transactions outside major US cities as potentially suspicious
    major_us_cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 
                       'San Antonio', 'San Diego', 'Dallas', 'San Jose', 'Austin', 'Jacksonville',
                       'Fort Worth', 'Columbus', 'Charlotte', 'Seattle', 'Denver', 'Boston', 'Detroit']
    df['foreign_transaction'] = ~df['Location'].isin(major_us_cities)
    df['transaction_hour'] = pd.to_datetime(df['TransactionDate']).dt.hour
    
    # Encode categorical variables
    df['is_online'] = (df['TransactionType'] == 'Online').astype(int)
    df['is_atm'] = (df['TransactionType'] == 'ATM').astype(int)
    df['is_debit'] = (df['TransactionType'] == 'Debit').astype(int)
    df['is_credit'] = (df['TransactionType'] == 'Credit').astype(int)
    
    # Add new features from the rich dataset
    df['high_login_attempts'] = (df['LoginAttempts'] > 3).astype(int)
    df['long_duration'] = (df['TransactionDuration'] > 200).astype(int)  # Transactions taking longer than 200 units
    df['low_balance_ratio'] = df['clean_amount'] / (df['AccountBalance'] + 1)  # Transaction amount relative to balance
    
    # Age-based risk factors
    df['young_customer'] = (df['CustomerAge'] < 25).astype(int)
    df['elderly_customer'] = (df['CustomerAge'] > 65).astype(int)
    
    # Occupation-based features
    df['student_account'] = (df['CustomerOccupation'] == 'Student').astype(int)
    df['retired_account'] = (df['CustomerOccupation'] == 'Retired').astype(int)
    
    return df

def detect_anomalies_zscore(df):
    """Method 1: Statistical Z-Score Analysis"""
    mean_amount = df['clean_amount'].mean()
    std_amount = df['clean_amount'].std()
    
    # Calculate z-scores for transaction amounts
    df['zscore'] = (df['clean_amount'] - mean_amount) / std_amount
    df['zscore_anomaly'] = (np.abs(df['zscore']) > 3).astype(int)  # 3-sigma rule
    return df

def detect_anomalies_iqr(df):
    """Method 2: Interquartile Range (IQR) Analysis"""
    Q1 = df['clean_amount'].quantile(0.25)
    Q3 = df['clean_amount'].quantile(0.75)
    IQR = Q3 - Q1
    
    # Define outlier bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Flag transactions outside IQR bounds
    df['iqr_anomaly'] = ((df['clean_amount'] < lower_bound) | 
                         (df['clean_amount'] > upper_bound)).astype(int)
    return df

def detect_anomalies_isolation_forest(df):
    """Method 3: Isolation Forest (Machine Learning - Unsupervised)"""
    # Prepare features for ML model with enhanced dataset features
    features = ['clean_amount', 'transaction_hour', 'is_online', 'is_atm', 
                'LoginAttempts', 'TransactionDuration', 'low_balance_ratio', 
                'high_login_attempts', 'long_duration', 'CustomerAge']
    X = df[features].fillna(0)
    
    # Train Isolation Forest
    isolation_forest = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
    df['isolation_score'] = isolation_forest.fit_predict(X)
    
    # Convert to binary anomaly indicator (Isolation Forest returns -1 for anomalies, 1 for normal)
    df['isolation_anomaly'] = (df['isolation_score'] == -1).astype(int)
    
    # Get anomaly scores for better interpretability
    df['isolation_score'] = isolation_forest.decision_function(X)
    
    return df

def detect_anomalies_lof(df):
    """Method 4: Local Outlier Factor (Machine Learning - Density-based)"""
    # Prepare features for ML model with enhanced dataset features
    features = ['clean_amount', 'transaction_hour', 'is_online', 'is_atm', 
                'LoginAttempts', 'TransactionDuration', 'low_balance_ratio', 
                'high_login_attempts', 'long_duration', 'CustomerAge']
    X = df[features].fillna(0)
    
    # Apply Local Outlier Factor
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
    df['lof_score'] = lof.fit_predict(X)
    
    # Convert to binary anomaly indicator
    df['lof_anomaly'] = (df['lof_score'] == -1).astype(int)
    
    # Get negative outlier factor scores
    df['lof_score'] = lof.negative_outlier_factor_
    
    return df

def ensemble_fraud_detection(df):
    """Advanced Ensemble Method - Combines all detection techniques"""
    # Calculate ensemble score (weighted combination)
    weights = {
        'zscore': 0.25,
        'iqr': 0.20,
        'isolation': 0.30,
        'lof': 0.25
    }
    
    df['ensemble_score'] = (
        weights['zscore'] * df['zscore_anomaly'] +
        weights['iqr'] * df['iqr_anomaly'] +
        weights['isolation'] * df['isolation_anomaly'] +
        weights['lof'] * df['lof_anomaly']
    )
    
    # Final fraud prediction (ensemble threshold)
    df['final_fraud_prediction'] = (df['ensemble_score'] >= 0.5).astype(int)
    
    # Risk level categorization
    conditions = [
        df['ensemble_score'] >= 0.75,
        df['ensemble_score'] >= 0.5,
        df['ensemble_score'] >= 0.25,
        df['ensemble_score'] < 0.25
    ]
    choices = ['CRITICAL RISK', 'HIGH RISK', 'MEDIUM RISK', 'LOW RISK']
    df['risk_level'] = np.select(conditions, choices, default='LOW RISK')
    
    # Additional business rules (updated for USD amounts and US cities)
    df['high_value_alert'] = df['clean_amount'] > 1000  # $1000+ for USD
    df['foreign_alert'] = ~df['Location'].isin(['New York', 'Los Angeles', 'Chicago', 'Houston'])
    
    # Override risk level for critical business scenarios
    df.loc[(df['high_value_alert'] & df['foreign_alert']), 'risk_level'] = 'CRITICAL RISK'
    
    return df

def advanced_fraud_detection_system(df):
    """
    Multi-Technique Anti-Money Laundering (AML) Detection System
    Combines Statistical + Machine Learning approaches for robust fraud detection
    """
    # Prepare features
    df = prepare_features(df)
    
    # Apply all detection methods
    df = detect_anomalies_zscore(df)
    df = detect_anomalies_iqr(df)
    df = detect_anomalies_isolation_forest(df)
    df = detect_anomalies_lof(df)
    
    # Ensemble decision
    df = ensemble_fraud_detection(df)
    
    return df

@app.route("/")
def advanced_fraud_dashboard():
    """Advanced Multi-Technique Fraud Detection Dashboard"""
    df = load_transaction_data()
    df = advanced_fraud_detection_system(df)
    
    # Prepare comprehensive data for display (using new column names)
    display_columns = ['TransactionID', 'AccountID', 'TransactionAmount', 'MerchantID', 
                      'Location', 'TransactionType', 'risk_level', 'ensemble_score',
                      'zscore_anomaly', 'iqr_anomaly', 'isolation_anomaly', 'lof_anomaly']
    
    display_df = df[display_columns].round(3)
    
    # Rename columns for better presentation
    display_df.columns = ['Transaction ID', 'Account ID', 'Amount ($)', 'Merchant', 
                         'Location', 'Type', 'Risk Level', 'Ensemble Score',
                         'Z-Score', 'IQR', 'Isolation Forest', 'LOF']
    
    # Convert dataframe to HTML table
    table = display_df.to_html(classes='table table-striped table-banking', 
                              index=False, escape=False)
    
    # Enhanced fraud statistics
    total_transactions = len(df)
    fraud_detected = len(df[df['final_fraud_prediction'] == 1])
    fraud_rate = (fraud_detected / total_transactions) * 100 if total_transactions > 0 else 0
    avg_transaction = df['clean_amount'].mean()
    
    stats = {
        'total_transactions': total_transactions,
        'fraud_detected': fraud_detected,
        'fraud_rate': round(fraud_rate, 2),
        'average_amount': round(avg_transaction, 2)
    }
    
    return render_template("simple_dashboard.html", 
                         fraud_table=table, 
                         fraud_stats=stats,
                         system_name="Enhanced Multi-Technique AML Detection System")

if __name__ == "__main__":
    print("🚀 Starting Enhanced Fraud Detection System...")
    print("📊 Dataset: Bank Transactions (2500+ records)")
    print("🤖 ML Algorithms: Z-Score, IQR, Isolation Forest, LOF")
    print("🌐 Access: http://localhost:5002")
    app.run(debug=True, host='0.0.0.0', port=5002)