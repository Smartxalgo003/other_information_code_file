
# Enhanced Dhan Market Data Collection & Deep Learning System

## Setup Instructions

### 1. Prerequisites

#### System Requirements
- Python 3.9+
- CUDA-compatible GPU (optional, for faster training)
- Minimum 8GB RAM (16GB recommended)
- 50GB free disk space

#### Accounts Required
- Dhan trading account with API access
- Google Cloud Platform account
- Google Drive account
- MLflow tracking server (optional)
- Weights & Biases account (optional)

### 2. Dhan API Setup

1. **Login to Dhan Web Platform**
   - Go to https://web.dhan.co
   - Login with your credentials

2. **Generate API Credentials**
   - Navigate to "My Profile" → "Access DhanHQ APIs"
   - Generate API Key and Secret (1 year validity)
   - Generate Access Token (24 hours validity)
   - Note down your Client ID

3. **Set Environment Variables**
   ```bash
   export DHAN_CLIENT_ID="your_client_id"
   export DHAN_ACCESS_TOKEN="your_access_token"  
   export DHAN_API_KEY="your_api_key"
   export DHAN_API_SECRET="your_api_secret"
   export DHAN_LOGIN_ID="your_login_id"
   export DHAN_PASSWORD="your_password"
   ```

### 3. Google Cloud Setup

1. **Create GCP Project**
   ```bash
   gcloud projects create your-project-id
   gcloud config set project your-project-id
   ```

2. **Enable Required APIs**
   ```bash
   gcloud services enable cloudbuild.googleapis.com
   gcloud services enable run.googleapis.com
   gcloud services enable storage.googleapis.com
   gcloud services enable drive.googleapis.com
   ```

3. **Create Service Account**
   ```bash
   gcloud iam service-accounts create dhan-trading-system \
       --display-name="Dhan Trading System"

   gcloud projects add-iam-policy-binding your-project-id \
       --member="serviceAccount:dhan-trading-system@your-project-id.iam.gserviceaccount.com" \
       --role="roles/storage.admin"

   gcloud projects add-iam-policy-binding your-project-id \
       --member="serviceAccount:dhan-trading-system@your-project-id.iam.gserviceaccount.com" \
       --role="roles/run.admin"
   ```

4. **Create Service Account Key**
   ```bash
   gcloud iam service-accounts keys create credentials.json \
       --iam-account=dhan-trading-system@your-project-id.iam.gserviceaccount.com
   ```

5. **Set Environment Variables**
   ```bash
   export GCP_PROJECT_ID="your-project-id"
   export GCP_REGION="us-central1"
   export GCP_SERVICE_ACCOUNT_KEY="$(cat credentials.json)"
   ```

### 4. Google Drive Setup

1. **Create Google Drive Folder**
   - Create a folder in Google Drive for data storage
   - Get the folder ID from the URL: `https://drive.google.com/drive/folders/FOLDER_ID`

2. **Set Environment Variable**
   ```bash
   export GDRIVE_FOLDER_ID="your_folder_id"
   export GDRIVE_CREDENTIALS_FILE="credentials.json"
   ```

### 5. MLOps Setup (Optional)

#### MLflow Setup
1. **Setup MLflow Tracking Server**
   ```bash
   # Local setup
   mlflow server --host 0.0.0.0 --port 5000

   # Or use MLflow Cloud/Databricks
   export MLFLOW_TRACKING_URI="your_mlflow_uri"
   ```

#### Weights & Biases Setup
1. **Create W&B Account**
   - Sign up at https://wandb.ai
   - Get your API key from settings

2. **Set Environment Variables**
   ```bash
   export WANDB_API_KEY="your_wandb_api_key"
   export WANDB_PROJECT="dhan-trading-system"
   ```

### 6. Installation

1. **Clone/Download the System**
   ```bash
   # Download all the Python files to a directory
   mkdir dhan-trading-system
   cd dhan-trading-system
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set Additional Configuration**
   ```bash
   # Model configuration
   export MODEL_UPDATE_INTERVAL="60"     # seconds
   export SEQUENCE_LENGTH="60"           # time steps
   export PREDICTION_HORIZON="5"         # minutes ahead
   export BATCH_SIZE="32"
   export LEARNING_RATE="0.001"
   ```

### 7. Running the System

#### Local Execution
```bash
python main.py
```

#### Docker Execution  
```bash
# Build image
docker build -t dhan-trading-system .

# Run container
docker run -d \
    -e DHAN_CLIENT_ID="$DHAN_CLIENT_ID" \
    -e DHAN_ACCESS_TOKEN="$DHAN_ACCESS_TOKEN" \
    -e GCP_PROJECT_ID="$GCP_PROJECT_ID" \
    -e GDRIVE_FOLDER_ID="$GDRIVE_FOLDER_ID" \
    -e MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
    -e WANDB_API_KEY="$WANDB_API_KEY" \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/models:/app/models \
    --name dhan-system \
    dhan-trading-system
```

#### Google Cloud Run Deployment
```bash
# Update deploy.sh with your project details
chmod +x deploy.sh
./deploy.sh
```

### 8. System Features

#### Data Collection
- **Real-time market data**: OHLCV, volume, market depth (5 levels)
- **VIX data**: Volatility index for market sentiment
- **Technical indicators**: 40+ indicators (RSI, MACD, Bollinger Bands, etc.)
- **Market microstructure**: Order flow imbalance, spread analysis
- **Automatic token refresh**: Handles 24-hour token expiry

#### Machine Learning
- **LSTM Model**: Enhanced with bidirectional layers and attention
- **Transformer Model**: With positional encoding for time series
- **Hybrid Model**: Combines LSTM and Transformer architectures
- **Online Learning**: Models retrain every minute with new data
- **Multi-target Prediction**: Price direction, volatility, regime changes

#### Data Storage & Backup
- **Local CSV files**: Raw data, processed features, predictions
- **Google Drive**: Automatic backup every 5 minutes
- **Model Persistence**: Auto-save models every 10 training cycles
- **Metrics Tracking**: Performance metrics logged to MLflow/W&B

#### Monitoring & Alerts
- **Real-time metrics**: Throughput, prediction accuracy, system health
- **VIX regime alerts**: Based on volatility levels (your framework)
- **Model performance**: MSE, MAE, directional accuracy
- **System statistics**: Memory usage, queue sizes, error rates

### 9. VIX Trading Framework Integration

The system implements your VIX volatility framework with these regimes:

- **Ultra Calm (VIX < 12)**: Low volatility, complacent market
- **Stable (VIX 12-16)**: Bull run, healthy consolidation  
- **Watchful (VIX 16-20)**: Ahead of events, cautious sentiment
- **Nervous (VIX 20-25)**: High uncertainty, choppy conditions
- **Fear (VIX 25-35)**: Sharp corrections, geopolitical stress
- **Panic (VIX 35-50+)**: Market crashes, extreme volatility

Trading signals are generated based on:
- **VIX regime transitions** (rising/falling VIX)
- **Market depth imbalances** (order flow analysis)  
- **Technical momentum** (multi-timeframe analysis)
- **ML predictions** (ensemble model consensus)

### 10. File Structure

```
dhan-trading-system/
├── main.py                          # Main executable
├── enhanced_dhan_system_part1.py    # Config, token management, preprocessing
├── enhanced_dhan_system_part2.py    # Deep learning models, online learning
├── enhanced_dhan_system_part3.py    # System integration, WebSocket handling
├── requirements.txt                 # Python dependencies
├── Dockerfile                       # Container configuration
├── deploy.sh                       # GCP deployment script
├── setup_instructions.md           # This file
├── data/                           # Data storage directory
│   ├── ohlc_depth_features_*.csv   # Processed market data
│   ├── predictions_*.csv           # Model predictions
│   └── model_metrics_*.csv         # Performance metrics
├── models/                         # Model storage directory
│   ├── lstm_model.pth             # LSTM model weights
│   ├── transformer_model.pth      # Transformer model weights
│   └── hybrid_model.pth           # Hybrid model weights
└── credentials.json               # GCP service account key
```

### 11. Troubleshooting

#### Common Issues

**Token Expiry Error**
- The system auto-refreshes tokens, but if manual intervention is needed:
  ```bash
  # Generate new token from Dhan web platform
  export DHAN_ACCESS_TOKEN="new_token"
  ```

**Memory Issues**
- Reduce batch size: `export BATCH_SIZE="16"`
- Increase sequence length interval: `export MODEL_UPDATE_INTERVAL="120"`

**Google Drive Upload Failures**
- Check credentials: `gcloud auth application-default login`
- Verify folder permissions in Google Drive

**Model Training Errors**
- Ensure sufficient historical data (minimum 1000 samples)
- Check CUDA availability for GPU acceleration
- Monitor memory usage during training

**WebSocket Disconnections**  
- System automatically reconnects with exponential backoff
- Check network stability and firewall settings

### 12. Performance Optimization

#### Hardware Recommendations
- **CPU**: 8+ cores for parallel processing
- **RAM**: 16GB+ for large datasets and model training
- **GPU**: RTX 3060+ for faster deep learning training
- **Storage**: SSD with 100GB+ free space

#### System Tuning
```bash
# For high-frequency data
export MODEL_UPDATE_INTERVAL="30"    # More frequent updates
export SEQUENCE_LENGTH="120"         # Longer sequences
export BATCH_SIZE="64"              # Larger batches

# For resource-constrained environments  
export MODEL_UPDATE_INTERVAL="300"   # Less frequent updates
export SEQUENCE_LENGTH="30"          # Shorter sequences
export BATCH_SIZE="16"              # Smaller batches
```

### 13. Support & Documentation

- **Dhan API Documentation**: https://dhanhq.co/docs/
- **Google Cloud Documentation**: https://cloud.google.com/docs
- **MLflow Documentation**: https://mlflow.org/docs/
- **W&B Documentation**: https://docs.wandb.ai/

For system-specific issues, check the logs:
```bash
# Container logs
docker logs dhan-system

# Cloud Run logs  
gcloud logging read "resource.type=cloud_run_revision"
```

### 14. License & Disclaimer

This system is for educational and research purposes. Please ensure compliance with:
- Dhan API terms of service
- Market data usage policies  
- Applicable financial regulations
- Risk management guidelines

**Disclaimer**: Trading involves substantial risk of loss. Past performance does not guarantee future results. Use this system at your own risk.
