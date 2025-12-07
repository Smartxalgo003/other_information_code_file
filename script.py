# Create enhanced Dhan data collector with deep learning and cloud deployment

enhanced_system = """
# Enhanced Dhan Market Data Collection & Deep Learning System
# Features:
# 1. Real-time data collection from Dhan API
# 2. Automated data preprocessing and feature engineering
# 3. Deep learning models (LSTM, Transformer) for price prediction
# 4. Automatic model retraining every minute
# 5. Google Cloud deployment with auto-scaling
# 6. Google Drive integration for data storage
# 7. Automatic token refresh for 24-hour validity
# 8. VIX integration for volatility analysis
# 9. Market depth analysis with order book features
# 10. MLOps pipeline with continuous deployment

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, MultiHeadAttention, LayerNormalization, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime, timedelta
import time
import threading
import queue
import csv
import os
import json
import struct
import logging
import signal
import sys
from typing import Dict, List, Optional, Tuple, Any
import websocket
import requests
import subprocess
import asyncio
import pickle
import joblib

# Google Cloud & Drive imports
from google.cloud import run_v2
from google.cloud import storage
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import google.auth
from google.auth.transport.requests import Request

# MLOps and monitoring
import mlflow
import wandb
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# ENHANCED CONFIGURATION WITH AUTO TOKEN REFRESH
# =============================================================================

class DhanConfig:
    def __init__(self):
        # Dhan API Configuration
        self.DHAN_CLIENT_ID = os.getenv("DHAN_CLIENT_ID", "1108076533")
        self.DHAN_ACCESS_TOKEN = os.getenv("DHAN_ACCESS_TOKEN")
        self.DHAN_API_KEY = os.getenv("DHAN_API_KEY")
        self.DHAN_API_SECRET = os.getenv("DHAN_API_SECRET")
        self.DHAN_LOGIN_ID = os.getenv("DHAN_LOGIN_ID")
        self.DHAN_PASSWORD = os.getenv("DHAN_PASSWORD")
        
        # Google Cloud Configuration
        self.GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
        self.GCP_REGION = os.getenv("GCP_REGION", "us-central1")
        self.GCP_SERVICE_ACCOUNT_KEY = os.getenv("GCP_SERVICE_ACCOUNT_KEY")
        
        # Google Drive Configuration
        self.GDRIVE_FOLDER_ID = os.getenv("GDRIVE_FOLDER_ID")
        self.GDRIVE_CREDENTIALS_FILE = os.getenv("GDRIVE_CREDENTIALS_FILE", "credentials.json")
        
        # Model Configuration
        self.MODEL_UPDATE_INTERVAL = int(os.getenv("MODEL_UPDATE_INTERVAL", "60"))  # seconds
        self.SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", "60"))
        self.PREDICTION_HORIZON = int(os.getenv("PREDICTION_HORIZON", "5"))
        self.BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
        self.LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))
        
        # Data Configuration
        self.DATA_DIRECTORY = "./data/"
        self.MODEL_DIRECTORY = "./models/"
        self.WEBSOCKET_URL = "wss://api-feed.dhan.co"
        self.VIX_SECURITY_ID = "21"
        
        # MLOps Configuration
        self.MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
        self.WANDB_PROJECT = os.getenv("WANDB_PROJECT", "dhan-trading-system")
        self.WANDB_API_KEY = os.getenv("WANDB_API_KEY")

# =============================================================================
# TOKEN MANAGEMENT WITH AUTO REFRESH
# =============================================================================

class DhanTokenManager:
    def __init__(self, config: DhanConfig):
        self.config = config
        self.token_expiry_time = None
        self.refresh_lock = threading.Lock()
        self.token_refresh_thread = None
        self.is_running = False
        
    def start_token_manager(self):
        '''Start background thread for automatic token refresh'''
        self.is_running = True
        self.token_refresh_thread = threading.Thread(target=self._token_refresh_worker, daemon=True)
        self.token_refresh_thread.start()
        logger.info("🔄 Token refresh manager started")
        
    def _token_refresh_worker(self):
        '''Background worker to refresh token before expiry'''
        while self.is_running:
            try:
                # Check token every hour, refresh 2 hours before expiry
                time.sleep(3600)  # Check every hour
                
                if self.token_expiry_time:
                    time_until_expiry = (self.token_expiry_time - datetime.now()).total_seconds()
                    
                    # Refresh token 2 hours before expiry
                    if time_until_expiry < 7200:  # 2 hours = 7200 seconds
                        logger.info("🔑 Token expires soon, refreshing...")
                        self.refresh_access_token()
                        
            except Exception as e:
                logger.error(f"❌ Token refresh worker error: {e}")
                time.sleep(300)  # Wait 5 minutes before retry
                
    def refresh_access_token(self):
        '''Refresh access token using API key method'''
        with self.refresh_lock:
            try:
                if not self.config.DHAN_API_KEY or not self.config.DHAN_API_SECRET:
                    logger.warning("⚠️ API key/secret not provided, using manual token")
                    return False
                    
                # Use Dhan's new API key based authentication
                url = "https://api.dhan.co/v2/login"
                headers = {
                    "Content-Type": "application/json",
                    "client-id": self.config.DHAN_CLIENT_ID
                }
                
                payload = {
                    "userId": self.config.DHAN_LOGIN_ID,
                    "password": self.config.DHAN_PASSWORD,
                    "apiKey": self.config.DHAN_API_KEY,
                    "apiSecret": self.config.DHAN_API_SECRET
                }
                
                response = requests.post(url, headers=headers, json=payload, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    new_token = data.get('data', {}).get('accessToken')
                    
                    if new_token:
                        self.config.DHAN_ACCESS_TOKEN = new_token
                        self.token_expiry_time = datetime.now() + timedelta(hours=24)
                        
                        # Update environment variable for other components
                        os.environ["DHAN_ACCESS_TOKEN"] = new_token
                        
                        logger.info("✅ Token refreshed successfully")
                        return True
                    else:
                        logger.error("❌ No access token in response")
                        return False
                else:
                    logger.error(f"❌ Token refresh failed: {response.status_code} - {response.text}")
                    return False
                    
            except Exception as e:
                logger.error(f"❌ Token refresh error: {e}")
                return False
                
    def get_valid_token(self):
        '''Get a valid access token, refresh if necessary'''
        if not self.config.DHAN_ACCESS_TOKEN:
            logger.error("❌ No access token available")
            return None
            
        # Check if token expires soon
        if self.token_expiry_time:
            time_until_expiry = (self.token_expiry_time - datetime.now()).total_seconds()
            if time_until_expiry < 1800:  # Refresh if expires in 30 minutes
                self.refresh_access_token()
                
        return self.config.DHAN_ACCESS_TOKEN

# =============================================================================
# GOOGLE DRIVE INTEGRATION
# =============================================================================

class GoogleDriveManager:
    def __init__(self, config: DhanConfig):
        self.config = config
        self.drive_service = None
        self.credentials = None
        self._initialize_drive_service()
        
    def _initialize_drive_service(self):
        '''Initialize Google Drive API service'''
        try:
            # Try to load credentials from service account key
            if self.config.GCP_SERVICE_ACCOUNT_KEY:
                credentials_info = json.loads(self.config.GCP_SERVICE_ACCOUNT_KEY)
                self.credentials = service_account.Credentials.from_service_account_info(
                    credentials_info,
                    scopes=['https://www.googleapis.com/auth/drive.file']
                )
            else:
                # Try to load from credentials file
                if os.path.exists(self.config.GDRIVE_CREDENTIALS_FILE):
                    self.credentials, _ = google.auth.load_credentials_from_file(
                        self.config.GDRIVE_CREDENTIALS_FILE,
                        scopes=['https://www.googleapis.com/auth/drive.file']
                    )
                else:
                    logger.warning("⚠️ No Google Drive credentials found")
                    return
                    
            # Refresh credentials if needed
            if self.credentials and self.credentials.expired:
                self.credentials.refresh(Request())
                
            self.drive_service = build('drive', 'v3', credentials=self.credentials)
            logger.info("✅ Google Drive service initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Google Drive service: {e}")
            
    def upload_file(self, file_path: str, filename: str = None, folder_id: str = None):
        '''Upload file to Google Drive'''
        if not self.drive_service:
            logger.error("❌ Google Drive service not available")
            return None
            
        try:
            if not filename:
                filename = os.path.basename(file_path)
                
            # File metadata
            file_metadata = {'name': filename}
            
            # Add to specific folder if provided
            if folder_id or self.config.GDRIVE_FOLDER_ID:
                file_metadata['parents'] = [folder_id or self.config.GDRIVE_FOLDER_ID]
                
            # Upload file
            media = MediaFileUpload(file_path, resumable=True)
            file_result = self.drive_service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id'
            ).execute()
            
            file_id = file_result.get('id')
            logger.info(f"✅ Uploaded {filename} to Google Drive (ID: {file_id})")
            return file_id
            
        except Exception as e:
            logger.error(f"❌ Failed to upload {filename} to Google Drive: {e}")
            return None
            
    def download_file(self, file_id: str, destination_path: str):
        '''Download file from Google Drive'''
        if not self.drive_service:
            logger.error("❌ Google Drive service not available")
            return False
            
        try:
            request = self.drive_service.files().get_media(fileId=file_id)
            
            with open(destination_path, 'wb') as f:
                downloader = MediaIoBaseDownload(f, request)
                done = False
                while done is False:
                    status, done = downloader.next_chunk()
                    
            logger.info(f"✅ Downloaded file to {destination_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to download file: {e}")
            return False

# =============================================================================
# DATA PREPROCESSING AND FEATURE ENGINEERING
# =============================================================================

class FinancialDataPreprocessor:
    def __init__(self, config: DhanConfig):
        self.config = config
        self.price_scaler = MinMaxScaler()
        self.volume_scaler = StandardScaler()
        self.depth_scaler = StandardScaler()
        self.vix_scaler = MinMaxScaler()
        
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Comprehensive preprocessing of financial data'''
        logger.info("🔄 Starting data preprocessing...")
        
        # Ensure datetime index
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')
            
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Create technical indicators
        df = self._create_technical_indicators(df)
        
        # Create market microstructure features
        df = self._create_microstructure_features(df)
        
        # Create VIX-based features
        df = self._create_vix_features(df)
        
        # Create order book features
        df = self._create_order_book_features(df)
        
        # Normalize features
        df = self._normalize_features(df)
        
        logger.info(f"✅ Preprocessing complete. Shape: {df.shape}")
        return df
        
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Handle missing values in the dataset'''
        # Forward fill for price data
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in df.columns:
                df[col] = df[col].fillna(method='ffill')
                
        # Fill volume with 0
        volume_cols = ['volume', 'total_buy_qty', 'total_sell_qty']
        for col in volume_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)
                
        # Fill market depth with 0
        depth_cols = [col for col in df.columns if 'bid_' in col or 'ask_' in col]
        for col in depth_cols:
            df[col] = df[col].fillna(0)
            
        # Forward fill VIX data
        vix_cols = [col for col in df.columns if 'vix_' in col]
        for col in vix_cols:
            df[col] = df[col].fillna(method='ffill')
            
        return df
        
    def _create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Create technical analysis indicators'''
        try:
            # Price-based indicators
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
            
            # Moving averages
            for window in [5, 10, 20, 50]:
                df[f'sma_{window}'] = df['close'].rolling(window=window).mean()
                df[f'ema_{window}'] = df['close'].ewm(span=window).mean()
                
            # Volatility indicators
            df['volatility_5'] = df['returns'].rolling(window=5).std()
            df['volatility_20'] = df['returns'].rolling(window=20).std()
            
            # Price momentum
            df['rsi_14'] = self._calculate_rsi(df['close'], 14)
            df['macd'], df['macd_signal'] = self._calculate_macd(df['close'])
            
            # Bollinger Bands
            bb_period = 20
            bb_std = 2
            sma_20 = df['close'].rolling(window=bb_period).mean()
            std_20 = df['close'].rolling(window=bb_period).std()
            df['bb_upper'] = sma_20 + (std_20 * bb_std)
            df['bb_lower'] = sma_20 - (std_20 * bb_std)
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / sma_20
            df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            
            # Support/Resistance levels
            df['high_5'] = df['high'].rolling(window=5).max()
            df['low_5'] = df['low'].rolling(window=5).min()
            df['high_20'] = df['high'].rolling(window=20).max()
            df['low_20'] = df['low'].rolling(window=20).min()
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Error creating technical indicators: {e}")
            return df
            
    def _create_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Create market microstructure features'''
        try:
            # Spread calculations
            if 'bid_price_1' in df.columns and 'ask_price_1' in df.columns:
                df['bid_ask_spread'] = df['ask_price_1'] - df['bid_price_1']
                df['mid_price'] = (df['bid_price_1'] + df['ask_price_1']) / 2
                df['spread_pct'] = df['bid_ask_spread'] / df['mid_price']
                
            # Order flow imbalance
            total_bid_qty = sum([df[f'bid_qty_{i}'] for i in range(1, 6) if f'bid_qty_{i}' in df.columns])
            total_ask_qty = sum([df[f'ask_qty_{i}'] for i in range(1, 6) if f'ask_qty_{i}' in df.columns])
            
            df['order_flow_imbalance'] = (total_bid_qty - total_ask_qty) / (total_bid_qty + total_ask_qty + 1e-8)
            
            # Weighted mid price using top 3 levels
            weighted_bid = 0
            weighted_ask = 0
            total_bid_vol = 0
            total_ask_vol = 0
            
            for i in range(1, 4):  # Top 3 levels
                if f'bid_price_{i}' in df.columns:
                    bid_vol = df[f'bid_qty_{i}']
                    weighted_bid += df[f'bid_price_{i}'] * bid_vol
                    total_bid_vol += bid_vol
                    
                if f'ask_price_{i}' in df.columns:
                    ask_vol = df[f'ask_qty_{i}']
                    weighted_ask += df[f'ask_price_{i}'] * ask_vol
                    total_ask_vol += ask_vol
                    
            df['weighted_mid_price'] = (
                (weighted_bid / (total_bid_vol + 1e-8)) + 
                (weighted_ask / (total_ask_vol + 1e-8))
            ) / 2
            
            # Volume-weighted average price (VWAP)
            df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
            df['cumulative_volume'] = df['volume'].cumsum()
            df['cumulative_typical_price_volume'] = (df['typical_price'] * df['volume']).cumsum()
            df['vwap'] = df['cumulative_typical_price_volume'] / (df['cumulative_volume'] + 1e-8)
            
            return df
            
        except Exception as e:
            logger.error(f"❌ Error creating microstructure features: {e}")
            return df
            
    def _create_vix_features(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Create VIX-based volatility features'''
        try:
            if 'vix_last_price' in df.columns:
                # VIX returns and volatility
                df['vix_returns'] = df['vix_last_price'].pct_change()
                df['vix_volatility'] = df['vix_returns'].rolling(window=20).std()
                
                # VIX regime classification based on the image analysis
                df['vix_regime'] = pd.cut(df['vix_last_price'], 
                                        bins=[0, 12, 16, 20, 25, 35, 100],
                                        labels=['ultra_calm', 'stable', 'watchful', 'nervous', 'fear', 'panic'],
                                        include_lowest=True)
                
                # VIX momentum
                df['vix_sma_5'] = df['vix_last_price'].rolling(window=5).mean()
                df['vix_sma_20'] = df['vix_last_price'].rolling(window=20).mean()
                df['vix_momentum'] = df['vix_sma_5'] - df['vix_sma_20']
                
                # Market expectation based on VIX
                df['market_fear_level'] = df['vix_last_price'] / df['vix_last_price'].rolling(window=60).mean()
                
            return df
            
        except Exception as e:
            logger.error(f"❌ Error creating VIX features: {e}")
            return df
            
    def _create_order_book_features(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Create order book depth features'''
        try:
            # Order book slope (price impact)
            for side in ['bid', 'ask']:
                prices = []
                quantities = []
                
                for level in range(1, 6):
                    price_col = f'{side}_price_{level}'
                    qty_col = f'{side}_qty_{level}'
                    
                    if price_col in df.columns and qty_col in df.columns:
                        prices.append(df[price_col])
                        quantities.append(df[qty_col])
                        
                if len(prices) >= 2:
                    # Calculate slope between levels 1 and 5
                    price_diff = prices[-1] - prices[0]  # Level 5 - Level 1
                    qty_sum = sum(quantities)
                    df[f'{side}_slope'] = price_diff / (qty_sum + 1e-8)
                    
            # Liquidity measures
            for level in [1, 3, 5]:
                bid_liquidity = sum([df[f'bid_qty_{i}'] for i in range(1, level+1) 
                                   if f'bid_qty_{i}' in df.columns])
                ask_liquidity = sum([df[f'ask_qty_{i}'] for i in range(1, level+1) 
                                   if f'ask_qty_{i}' in df.columns])
                
                df[f'total_liquidity_{level}'] = bid_liquidity + ask_liquidity
                df[f'liquidity_imbalance_{level}'] = (bid_liquidity - ask_liquidity) / (bid_liquidity + ask_liquidity + 1e-8)
                
            return df
            
        except Exception as e:
            logger.error(f"❌ Error creating order book features: {e}")
            return df
            
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Normalize features for neural network training'''
        try:
            # Price features
            price_cols = ['open', 'high', 'low', 'close', 'mid_price', 'weighted_mid_price', 'vwap']
            price_cols = [col for col in price_cols if col in df.columns]
            
            if price_cols:
                df[price_cols] = self.price_scaler.fit_transform(df[price_cols].fillna(0))
                
            # Volume features  
            volume_cols = ['volume', 'total_buy_qty', 'total_sell_qty'] + \
                         [col for col in df.columns if 'qty_' in col or 'liquidity' in col]
            volume_cols = [col for col in volume_cols if col in df.columns]
            
            if volume_cols:
                df[volume_cols] = self.volume_scaler.fit_transform(df[volume_cols].fillna(0))
                
            # Market depth features
            depth_cols = [col for col in df.columns if 'bid_price_' in col or 'ask_price_' in col or 'slope' in col]
            depth_cols = [col for col in depth_cols if col in df.columns]
            
            if depth_cols:
                df[depth_cols] = self.depth_scaler.fit_transform(df[depth_cols].fillna(0))
                
            # VIX features
            vix_cols = [col for col in df.columns if 'vix_' in col]
            vix_cols = [col for col in vix_cols if col in df.columns and col != 'vix_regime']
            
            if vix_cols:
                df[vix_cols] = self.vix_scaler.fit_transform(df[vix_cols].fillna(0))
                
            return df
            
        except Exception as e:
            logger.error(f"❌ Error normalizing features: {e}")
            return df
            
    def _calculate_rsi(self, prices, period=14):
        '''Calculate Relative Strength Index'''
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))
        
    def _calculate_macd(self, prices, fast=12, slow=26, signal=9):
        '''Calculate MACD indicator'''
        exp1 = prices.ewm(span=fast).mean()
        exp2 = prices.ewm(span=slow).mean()
        macd = exp1 - exp2
        macd_signal = macd.ewm(span=signal).mean()
        return macd, macd_signal

print("✅ Enhanced system configuration and preprocessing modules created successfully!")
"""

# Save the enhanced system code
with open('enhanced_dhan_system_part1.py', 'w') as f:
    f.write(enhanced_system)

print("Enhanced Dhan Market Data Collection System - Part 1 Created!")
print("\nFeatures included:")
print("- Automatic token refresh for 24-hour validity")
print("- Google Drive integration for data storage")
print("- Advanced data preprocessing with 50+ features")
print("- VIX regime analysis based on your trading framework")
print("- Market microstructure analysis from order book data")
print("- Technical indicators and volatility measures")
print("- Comprehensive feature engineering pipeline")