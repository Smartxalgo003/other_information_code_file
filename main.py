

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import all system components
try:
    # Import from part 1: Configuration, Token Management, Google Drive, Preprocessing
    exec(open('enhanced_dhan_system_part1.py').read())

    # Import from part 2: Deep Learning Models, Online Learning
    exec(open('enhanced_dhan_system_part2.py').read())

    # Import from part 3: Main System Integration
    exec(open('enhanced_dhan_system_part3.py').read())

    print("✅ All system components loaded successfully!")

except Exception as e:
    print(f"❌ Error loading system components: {e}")
    print("Please ensure all part files are in the same directory")
    sys.exit(1)

def main():
    '''Main function to start the enhanced system'''
    print("=" * 80)
    print("🚀 ENHANCED DHAN MARKET DATA COLLECTION & DEEP LEARNING SYSTEM")
    print("=" * 80)
    print()
    print("Features:")
    print("✅ Real-time market data collection from Dhan WebSocket API")  
    print("✅ Automatic token refresh (24-hour validity management)")
    print("✅ Advanced preprocessing with 60+ technical indicators")
    print("✅ VIX volatility regime analysis")
    print("✅ Market microstructure analysis from order book data")
    print("✅ Deep learning models: Enhanced LSTM, Transformer, Hybrid")
    print("✅ Online/incremental learning with real-time model updates")
    print("✅ Google Drive integration for automatic data backup")
    print("✅ MLOps integration (MLflow + Weights & Biases)")
    print("✅ Google Cloud Run deployment ready")
    print("✅ Prometheus metrics for system monitoring")
    print()

    # Environment check
    print("🔧 Environment Check:")
    required_vars = [
        'DHAN_CLIENT_ID', 'DHAN_ACCESS_TOKEN', 'GCP_PROJECT_ID', 
        'GDRIVE_FOLDER_ID', 'MLFLOW_TRACKING_URI', 'WANDB_API_KEY'
    ]

    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
            print(f"⚠️  {var} not set")
        else:
            print(f"✅ {var} configured")

    if missing_vars:
        print()
        print("❌ Missing required environment variables.")
        print("Please set the following environment variables:")
        for var in missing_vars:
            print(f"   export {var}='your_value_here'")
        print()
        print("See setup_instructions.md for detailed configuration steps.")
        return False

    print()
    print("🚀 Starting Enhanced Dhan System...")

    try:
        # Create and start the main collector
        collector = EnhancedDhanMarketCollector()
        collector.start()

    except KeyboardInterrupt:
        print("\n🛑 System stopped by user")
        return True

    except Exception as e:
        print(f"\n❌ System error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
