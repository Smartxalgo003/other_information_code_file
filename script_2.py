# Create Part 3: Main System Integration and Cloud Deployment

part3_code = """
# =============================================================================
# MAIN ENHANCED DHAN MARKET COLLECTOR WITH DEEP LEARNING
# =============================================================================

class EnhancedDhanMarketCollector:
    '''Main system that integrates data collection, preprocessing, and ML training'''
    def __init__(self):
        # Initialize configuration
        self.config = DhanConfig()
        
        # Initialize managers
        self.token_manager = DhanTokenManager(self.config)
        self.drive_manager = GoogleDriveManager(self.config)
        self.preprocessor = FinancialDataPreprocessor(self.config)
        
        # Set device for deep learning
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.learning_manager = OnlineLearningManager(self.config, self.device)
        
        # Data storage
        os.makedirs(self.config.DATA_DIRECTORY, exist_ok=True)
        os.makedirs(self.config.MODEL_DIRECTORY, exist_ok=True)
        
        # Initialize files
        self.init_csv_files()
        
        # Load stock list
        self.stocks = self.load_stocks()
        
        # Data queues and storage
        self.data_queue = queue.Queue(maxsize=100000)
        self.minute_data = {}
        self.processed_features = {}
        self.last_minute_saved = None
        self.is_running = False
        
        # VIX data
        self.vix_data = {
            'open': 0, 'high': 0, 'low': 0, 'close': 0, 
            'last_price': 0, 'timestamp': None
        }
        self.vix_lock = threading.Lock()
        
        # Statistics and metrics
        self.ticks_processed = 0
        self.models_trained = 0
        self.predictions_made = 0
        self.last_stats_time = time.time()
        
        # Initialize MLOps tracking
        self.init_mlops()
        
        # Signal handlers
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        
    def init_mlops(self):
        '''Initialize MLOps tracking platforms'''
        try:
            # Initialize MLflow
            if self.config.MLFLOW_TRACKING_URI:
                mlflow.set_tracking_uri(self.config.MLFLOW_TRACKING_URI)
                mlflow.set_experiment("dhan-trading-system")
                mlflow.start_run(run_name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                logger.info("✅ MLflow initialized")
                
            # Initialize Weights & Biases
            if self.config.WANDB_API_KEY:
                wandb.login(key=self.config.WANDB_API_KEY)
                wandb.init(
                    project=self.config.WANDB_PROJECT,
                    name=f"dhan_system_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    config={
                        "model_update_interval": self.config.MODEL_UPDATE_INTERVAL,
                        "sequence_length": self.config.SEQUENCE_LENGTH,
                        "batch_size": self.config.BATCH_SIZE,
                        "learning_rate": self.config.LEARNING_RATE
                    }
                )
                logger.info("✅ Weights & Biases initialized")
                
        except Exception as e:
            logger.warning(f"⚠️ MLOps initialization error: {e}")
            
    def init_csv_files(self):
        '''Initialize CSV files for data storage'''
        today = datetime.now().strftime('%Y%m%d')
        
        # Main data file with features
        self.ohlc_file = os.path.join(self.config.DATA_DIRECTORY, f"ohlc_depth_features_{today}.csv")
        self.predictions_file = os.path.join(self.config.DATA_DIRECTORY, f"predictions_{today}.csv")
        self.metrics_file = os.path.join(self.config.DATA_DIRECTORY, f"model_metrics_{today}.csv")
        
        # Create headers if files don't exist
        if not os.path.exists(self.ohlc_file):
            with open(self.ohlc_file, 'w', newline='') as f:
                headers = [
                    'timestamp', 'symbol', 'security_id', 'open', 'high', 'low', 'close', 
                    'volume', 'total_buy_qty', 'total_sell_qty', 'returns', 'volatility_5',
                    'rsi_14', 'macd', 'bb_position', 'vwap', 'bid_ask_spread', 'order_flow_imbalance',
                    'vix_last_price', 'vix_regime', 'market_fear_level'
                ]
                # Add market depth columns
                for level in range(1, 6):
                    headers.extend([f'bid_price_{level}', f'bid_qty_{level}', f'ask_price_{level}', f'ask_qty_{level}'])
                    
                csv.writer(f).writerow(headers)
                
        if not os.path.exists(self.predictions_file):
            with open(self.predictions_file, 'w', newline='') as f:
                csv.writer(f).writerow([
                    'timestamp', 'symbol', 'security_id', 'lstm_prediction', 'transformer_prediction',
                    'hybrid_prediction', 'actual_return', 'best_model', 'confidence_score'
                ])
                
        if not os.path.exists(self.metrics_file):
            with open(self.metrics_file, 'w', newline='') as f:
                csv.writer(f).writerow([
                    'timestamp', 'model_name', 'mse', 'mae', 'accuracy', 'sharpe_ratio', 'max_drawdown'
                ])
                
        logger.info("✅ CSV files initialized")
        
    def load_stocks(self) -> List[Dict]:
        '''Load stock list from CSV or use defaults'''
        csv_path = './list.csv'
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                stocks = [{'symbol': row['symbol'], 'security_id': str(row['security_id'])} 
                         for _, row in df.iterrows()]
                logger.info(f"✅ Loaded {len(stocks)} stocks from CSV")
                return stocks[:500]  # Limit for testing
            except Exception as e:
                logger.warning(f"⚠️ CSV error: {e}, using default stocks")
        
        # Default stocks for testing
        defaults = [
            {"symbol": "RELIANCE", "security_id": "2885"},
            {"symbol": "TCS", "security_id": "3045"},
            {"symbol": "INFY", "security_id": "1594"},
            {"symbol": "HDFCBANK", "security_id": "1333"},
            {"symbol": "ICICIBANK", "security_id": "4963"},
        ]
        return defaults
        
    def start(self):
        '''Start the enhanced system'''
        logger.info("🚀 STARTING ENHANCED DHAN MARKET COLLECTOR WITH DEEP LEARNING")
        logger.info(f"📊 Monitoring {len(self.stocks)} stocks with ML prediction")
        logger.info(f"🧠 Using device: {self.device}")
        logger.info(f"🔄 Model updates every {self.config.MODEL_UPDATE_INTERVAL} seconds")
        
        self.is_running = True
        
        # Start token manager
        self.token_manager.start_token_manager()
        
        # Load existing models if available
        self.learning_manager.load_models(self.drive_manager)
        
        # Start background threads
        threads = [
            threading.Thread(target=self.data_processor, daemon=True),
            threading.Thread(target=self.vix_data_fetcher, daemon=True),
            threading.Thread(target=self.model_trainer, daemon=True),
            threading.Thread(target=self.prediction_engine, daemon=True),
            threading.Thread(target=self.metrics_logger, daemon=True)
        ]
        
        for thread in threads:
            thread.start()
            
        # Start WebSocket connection
        self.start_websocket()
        
    def start_websocket(self):
        '''Start WebSocket connection with Dhan'''
        try:
            token = self.token_manager.get_valid_token()
            if not token:
                logger.error("❌ No valid token available")
                return
                
            ws_url = f"{self.config.WEBSOCKET_URL}?version=2&token={token}&clientId={self.config.DHAN_CLIENT_ID}&authType=2"
            
            ws = websocket.WebSocketApp(
                ws_url,
                on_message=self.on_message,
                on_error=self.on_error,
                on_close=self.on_close,
                on_open=self.on_open
            )
            
            # Run WebSocket
            ws.run_forever(ping_interval=30, ping_timeout=10)
            
        except Exception as e:
            logger.error(f"❌ WebSocket error: {e}")
            # Restart after delay
            if self.is_running:
                time.sleep(10)
                self.start_websocket()
                
    def on_open(self, ws):
        '''Handle WebSocket connection opening'''
        logger.info("✅ WebSocket connected, subscribing to data...")
        
        # Subscribe to full packet data
        subscription_messages = self.create_subscription_messages()
        for i, message in enumerate(subscription_messages):
            ws.send(message)
            logger.info(f"📤 Sent subscription batch {i+1}/{len(subscription_messages)}")
            time.sleep(0.1)
            
    def create_subscription_messages(self) -> List[str]:
        '''Create subscription messages for stocks'''
        messages = []
        for i in range(0, len(self.stocks), 100):
            batch = self.stocks[i:i + 100]
            message = {
                "RequestCode": 21,  # Full packet
                "InstrumentCount": len(batch),
                "InstrumentList": [
                    {"ExchangeSegment": "NSE_EQ", "SecurityId": stock["security_id"]} 
                    for stock in batch
                ]
            }
            messages.append(json.dumps(message))
        return messages
        
    def on_message(self, ws, message):
        '''Handle incoming WebSocket messages'''
        if isinstance(message, bytes) and len(message) >= 8:
            try:
                parsed_data = self.parse_market_data(message)
                if parsed_data:
                    self.data_queue.put_nowait(parsed_data)
                    self.ticks_processed += 1
            except queue.Full:
                logger.warning("⚠️ Data queue full, dropping packet")
                
    def parse_market_data(self, data: bytes) -> Optional[Dict]:
        '''Parse market data from WebSocket'''
        try:
            if len(data) != 162:  # Full packet size
                return None
                
            feed_code = data[0]
            if feed_code != 8:  # Full packet
                return None
                
            security_id_int = struct.unpack('<I', data[4:8])[0]
            security_id = str(security_id_int)
            
            # Parse OHLCV data
            ohlc_bytes = data[8:62]
            ohlc_format = '<f H I f I I I I I I f f f f'
            ohlc_data = struct.unpack(ohlc_format, ohlc_bytes)
            
            (ltp, ltq, last_trade_time, avg_trade_price, volume,
             total_sell_qty, total_buy_qty, open_interest, 
             highest_oi, lowest_oi, day_open, day_close, day_high, day_low) = ohlc_data
             
            # Parse market depth
            depth_data = []
            for level in range(5):
                level_start = 62 + (level * 20)
                level_bytes = data[level_start:level_start + 20]
                
                try:
                    bid_qty, ask_qty, bid_orders, ask_orders, bid_price, ask_price = \
                        struct.unpack('<I I H H f f', level_bytes)
                    
                    depth_data.append({
                        'bid_price': bid_price, 'bid_qty': bid_qty,
                        'ask_price': ask_price, 'ask_qty': ask_qty,
                        'bid_orders': bid_orders, 'ask_orders': ask_orders
                    })
                except:
                    depth_data.append({
                        'bid_price': 0, 'bid_qty': 0, 'ask_price': 0, 
                        'ask_qty': 0, 'bid_orders': 0, 'ask_orders': 0
                    })
                    
            return {
                'type': 'full_packet',
                'security_id': security_id,
                'ltp': ltp, 'volume': volume,
                'total_buy_qty': total_buy_qty,
                'total_sell_qty': total_sell_qty,
                'avg_trade_price': avg_trade_price,
                'day_open': day_open, 'day_high': day_high, 'day_low': day_low,
                'market_depth': depth_data,
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.debug(f"Parse error: {e}")
            return None
            
    def data_processor(self):
        '''Process incoming data and maintain minute candles'''
        logger.info("🔄 Data processor started")
        
        while self.is_running:
            try:
                packet = self.data_queue.get(timeout=1)
                
                current_minute = packet['timestamp'].replace(second=0, microsecond=0)
                security_id = packet['security_id']
                
                # Handle minute rollover
                if self.last_minute_saved and current_minute > self.last_minute_saved:
                    self.process_minute_data()
                    self.minute_data.clear()
                    
                self.last_minute_saved = current_minute
                
                # Update minute data
                self.update_minute_data(packet, security_id, current_minute)
                
            except queue.Empty:
                # Check for minute rollover
                now = datetime.now()
                current_minute = now.replace(second=0, microsecond=0)
                if self.last_minute_saved and current_minute > self.last_minute_saved:
                    self.process_minute_data()
                    self.minute_data.clear()
                    self.last_minute_saved = current_minute
                    
            except Exception as e:
                logger.error(f"❌ Data processor error: {e}")
                
    def update_minute_data(self, packet: Dict, security_id: str, current_minute: datetime):
        '''Update minute OHLCV data'''
        ltp = packet['ltp']
        
        if security_id not in self.minute_data:
            self.minute_data[security_id] = {
                'symbol': self.get_symbol(security_id),
                'timestamp': current_minute,
                'open': ltp, 'high': ltp, 'low': ltp, 'close': ltp,
                'volume': packet['volume'],
                'total_buy_qty': packet['total_buy_qty'],
                'total_sell_qty': packet['total_sell_qty'],
                'avg_trade_price': packet['avg_trade_price'],
                'day_open': packet['day_open'],
                'day_high': packet['day_high'],
                'day_low': packet['day_low'],
                'market_depth': packet['market_depth']
            }
        else:
            candle = self.minute_data[security_id]
            candle['high'] = max(candle['high'], ltp)
            candle['low'] = min(candle['low'], ltp)
            candle['close'] = ltp
            candle['volume'] = packet['volume']
            candle['total_buy_qty'] = packet['total_buy_qty']
            candle['total_sell_qty'] = packet['total_sell_qty']
            candle['avg_trade_price'] = packet['avg_trade_price']
            candle['market_depth'] = packet['market_depth']
            
    def process_minute_data(self):
        '''Process and save minute data with features'''
        if not self.minute_data:
            return
            
        try:
            # Convert to DataFrame for preprocessing
            rows = []
            for security_id, candle in self.minute_data.items():
                row = {
                    'timestamp': candle['timestamp'],
                    'symbol': candle['symbol'],
                    'security_id': security_id,
                    'open': candle['open'],
                    'high': candle['high'],
                    'low': candle['low'],
                    'close': candle['close'],
                    'volume': candle['volume'],
                    'total_buy_qty': candle['total_buy_qty'],
                    'total_sell_qty': candle['total_sell_qty'],
                    'avg_trade_price': candle['avg_trade_price'],
                    'day_open': candle['day_open'],
                    'day_high': candle['day_high'],
                    'day_low': candle['day_low']
                }
                
                # Add market depth
                for i, depth in enumerate(candle['market_depth'][:5], 1):
                    row[f'bid_price_{i}'] = depth['bid_price']
                    row[f'bid_qty_{i}'] = depth['bid_qty']
                    row[f'ask_price_{i}'] = depth['ask_price']
                    row[f'ask_qty_{i}'] = depth['ask_qty']
                    
                # Add VIX data
                with self.vix_lock:
                    row['vix_open'] = self.vix_data['open']
                    row['vix_high'] = self.vix_data['high']
                    row['vix_low'] = self.vix_data['low']
                    row['vix_close'] = self.vix_data['close']
                    row['vix_last_price'] = self.vix_data['last_price']
                    
                rows.append(row)
                
            if rows:
                df = pd.DataFrame(rows)
                
                # Preprocess data to create features
                try:
                    df_processed = self.preprocessor.preprocess_data(df.copy())
                    
                    # Store processed features for ML training
                    for _, row in df_processed.iterrows():
                        security_id = str(row['security_id'])
                        
                        # Extract features (exclude non-feature columns)
                        feature_cols = [col for col in df_processed.columns 
                                      if col not in ['timestamp', 'symbol', 'security_id', 'vix_regime']]
                        
                        features = row[feature_cols].values
                        
                        if security_id not in self.processed_features:
                            self.processed_features[security_id] = []
                            
                        self.processed_features[security_id].append({
                            'timestamp': row['timestamp'],
                            'features': features,
                            'close_price': row['close'],
                            'returns': row.get('returns', 0)
                        })
                        
                        # Keep only last 1000 records per security
                        if len(self.processed_features[security_id]) > 1000:
                            self.processed_features[security_id].pop(0)
                            
                    logger.info(f"✅ Processed {len(df)} securities with features")
                    
                except Exception as e:
                    logger.error(f"❌ Feature processing error: {e}")
                    
                # Save raw data
                self.save_minute_data_to_csv(df)
                
                # Upload to Google Drive periodically
                if len(self.minute_data) > 0 and datetime.now().minute % 5 == 0:
                    self.upload_data_to_drive()
                    
        except Exception as e:
            logger.error(f"❌ Error processing minute data: {e}")
            
    def vix_data_fetcher(self):
        '''Fetch VIX data periodically'''
        while self.is_running:
            try:
                # Fetch VIX data every 30 seconds
                self.fetch_vix_data()
                time.sleep(30)
            except Exception as e:
                logger.error(f"❌ VIX fetcher error: {e}")
                time.sleep(10)
                
    def fetch_vix_data(self):
        '''Fetch current VIX data'''
        try:
            token = self.token_manager.get_valid_token()
            if not token:
                return
                
            url = "https://api.dhan.co/v2/marketfeed/ohlc"
            headers = {
                "access-token": token,
                "Content-Type": "application/json",
                "client-id": self.config.DHAN_CLIENT_ID
            }
            
            payload = {"IDX_I": [int(self.config.VIX_SECURITY_ID)]}
            
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            if response.status_code == 200:
                data = response.json()
                vix_data = data.get("data", {}).get("IDX_I", {}).get(self.config.VIX_SECURITY_ID, {})
                
                with self.vix_lock:
                    ohlc = vix_data.get('ohlc', {})
                    self.vix_data.update({
                        'open': ohlc.get('open', 0),
                        'high': ohlc.get('high', 0),
                        'low': ohlc.get('low', 0),
                        'close': ohlc.get('close', 0),
                        'last_price': vix_data.get('last_price', 0),
                        'timestamp': datetime.now()
                    })
                    
        except Exception as e:
            logger.error(f"❌ VIX fetch error: {e}")
            
    def model_trainer(self):
        '''Background model trainer'''
        logger.info("🤖 Model trainer started")
        
        while self.is_running:
            try:
                # Train models every configured interval
                time.sleep(self.config.MODEL_UPDATE_INTERVAL)
                
                # Check if we have enough data
                total_sequences = sum(len(data) for data in self.processed_features.values())
                
                if total_sequences > self.config.SEQUENCE_LENGTH * 10:
                    logger.info("🔄 Starting model training...")
                    
                    # Prepare training data for all securities
                    for security_id, feature_data in self.processed_features.items():
                        if len(feature_data) > self.config.SEQUENCE_LENGTH + 1:
                            # Add training examples
                            for i in range(len(feature_data) - self.config.SEQUENCE_LENGTH):
                                target_idx = i + self.config.SEQUENCE_LENGTH
                                if target_idx < len(feature_data):
                                    # Get return as target
                                    target = feature_data[target_idx]['returns']
                                    features = feature_data[i]['features']
                                    
                                    self.learning_manager.add_training_data(
                                        features, target, self.get_symbol(security_id)
                                    )
                                    
                    # Train models
                    self.learning_manager.train_models_incremental()
                    self.models_trained += 1
                    
                    # Save models periodically
                    if self.models_trained % 10 == 0:
                        self.learning_manager.save_models(self.drive_manager)
                        
                    logger.info(f"✅ Model training completed. Total trainings: {self.models_trained}")
                    
                else:
                    logger.info(f"⏳ Waiting for more data. Current sequences: {total_sequences}")
                    
            except Exception as e:
                logger.error(f"❌ Model trainer error: {e}")
                time.sleep(60)  # Wait before retry
                
    def prediction_engine(self):
        '''Generate predictions for all securities'''
        logger.info("🔮 Prediction engine started")
        
        while self.is_running:
            try:
                time.sleep(30)  # Make predictions every 30 seconds
                
                predictions_batch = []
                
                for security_id, feature_data in self.processed_features.items():
                    if len(feature_data) >= self.config.SEQUENCE_LENGTH:
                        # Get latest sequence
                        latest_sequence = np.array([
                            item['features'] for item in feature_data[-self.config.SEQUENCE_LENGTH:]
                        ])
                        
                        # Make predictions with all models
                        lstm_pred = self.learning_manager.predict(latest_sequence, 'lstm')
                        transformer_pred = self.learning_manager.predict(latest_sequence, 'transformer')
                        hybrid_pred = self.learning_manager.predict(latest_sequence, 'hybrid')
                        
                        # Determine best model (simplified)
                        predictions = [lstm_pred, transformer_pred, hybrid_pred]
                        model_names = ['lstm', 'transformer', 'hybrid']
                        
                        # Use hybrid as default best model, or select based on recent performance
                        best_model = 'hybrid'
                        best_prediction = hybrid_pred
                        confidence_score = abs(hybrid_pred)  # Simplified confidence
                        
                        predictions_batch.append({
                            'timestamp': datetime.now(),
                            'symbol': self.get_symbol(security_id),
                            'security_id': security_id,
                            'lstm_prediction': float(lstm_pred),
                            'transformer_prediction': float(transformer_pred),
                            'hybrid_prediction': float(hybrid_pred),
                            'best_model': best_model,
                            'confidence_score': float(confidence_score)
                        })
                        
                        self.predictions_made += 1
                        
                # Save predictions
                if predictions_batch:
                    self.save_predictions(predictions_batch)
                    logger.info(f"🔮 Generated {len(predictions_batch)} predictions")
                    
            except Exception as e:
                logger.error(f"❌ Prediction engine error: {e}")
                
    def save_predictions(self, predictions: List[Dict]):
        '''Save predictions to CSV'''
        try:
            with open(self.predictions_file, 'a', newline='') as f:
                if predictions:
                    writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
                    writer.writerows(predictions)
                    
        except Exception as e:
            logger.error(f"❌ Error saving predictions: {e}")
            
    def metrics_logger(self):
        '''Log system metrics and statistics'''
        while self.is_running:
            try:
                time.sleep(60)  # Log every minute
                
                current_time = time.time()
                
                # Calculate rates
                tick_rate = self.ticks_processed / (current_time - self.last_stats_time) if self.last_stats_time > 0 else 0
                
                # Log to console
                logger.info(f"📊 Ticks/sec: {tick_rate:.1f} | Models Trained: {self.models_trained} | "
                          f"Predictions: {self.predictions_made} | Securities: {len(self.processed_features)}")
                
                # Log VIX
                with self.vix_lock:
                    vix_price = self.vix_data['last_price']
                    
                logger.info(f"📈 VIX: {vix_price:.2f} | Queue: {self.data_queue.qsize()}")
                
                # Reset counters
                self.ticks_processed = 0
                self.last_stats_time = current_time
                
            except Exception as e:
                logger.error(f"❌ Metrics logger error: {e}")
                
    def upload_data_to_drive(self):
        '''Upload data files to Google Drive'''
        try:
            # Upload main data file
            if os.path.exists(self.ohlc_file):
                self.drive_manager.upload_file(
                    self.ohlc_file,
                    f"ohlc_features_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
                )
                
            # Upload predictions
            if os.path.exists(self.predictions_file):
                self.drive_manager.upload_file(
                    self.predictions_file,
                    f"predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
                )
                
            logger.info("☁️ Data uploaded to Google Drive")
            
        except Exception as e:
            logger.error(f"❌ Drive upload error: {e}")
            
    def save_minute_data_to_csv(self, df: pd.DataFrame):
        '''Save minute data to CSV'''
        try:
            # Select relevant columns for CSV
            csv_columns = [
                'timestamp', 'symbol', 'security_id', 'open', 'high', 'low', 'close',
                'volume', 'total_buy_qty', 'total_sell_qty', 'avg_trade_price',
                'day_open', 'day_high', 'day_low'
            ]
            
            # Add market depth columns
            for i in range(1, 6):
                csv_columns.extend([f'bid_price_{i}', f'bid_qty_{i}', f'ask_price_{i}', f'ask_qty_{i}'])
                
            # Add VIX columns
            csv_columns.extend(['vix_open', 'vix_high', 'vix_low', 'vix_close', 'vix_last_price'])
            
            # Select available columns
            available_columns = [col for col in csv_columns if col in df.columns]
            df_to_save = df[available_columns]
            
            # Save to CSV
            df_to_save.to_csv(self.ohlc_file, mode='a', header=False, index=False)
            
        except Exception as e:
            logger.error(f"❌ Error saving to CSV: {e}")
            
    def get_symbol(self, security_id: str) -> str:
        '''Get symbol from security ID'''
        if not hasattr(self, '_symbol_map'):
            self._symbol_map = {s['security_id']: s['symbol'] for s in self.stocks}
        return self._symbol_map.get(str(security_id), f"ID_{security_id}")
        
    def on_error(self, ws, error):
        logger.error(f"❌ WebSocket error: {error}")
        
    def on_close(self, ws, close_code, close_msg):
        logger.warning(f"⚠️ WebSocket closed: {close_code} - {close_msg}")
        if self.is_running:
            time.sleep(5)
            self.start_websocket()
            
    def stop(self, signum=None, frame=None):
        '''Stop the system gracefully'''
        logger.info("🛑 Stopping enhanced system...")
        self.is_running = False
        
        # Save models
        try:
            self.learning_manager.save_models(self.drive_manager)
        except Exception as e:
            logger.error(f"❌ Error saving models on stop: {e}")
            
        # Process remaining data
        if self.minute_data:
            self.process_minute_data()
            
        # Upload final data
        self.upload_data_to_drive()
        
        # Close MLOps tracking
        try:
            if self.config.MLFLOW_TRACKING_URI:
                mlflow.end_run()
            if self.config.WANDB_API_KEY:
                wandb.finish()
        except:
            pass
            
        logger.info("✅ System stopped successfully")
        sys.exit(0)

# =============================================================================
# GOOGLE CLOUD DEPLOYMENT CONFIGURATION
# =============================================================================

# Dockerfile for Google Cloud Run
dockerfile_content = '''
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 8080

# Run the application
CMD ["python", "main.py"]
'''

# Requirements.txt
requirements_content = '''
pandas==2.0.3
numpy==1.24.3
torch==2.0.1
tensorflow==2.13.0
scikit-learn==1.3.0
websocket-client==1.6.1
requests==2.31.0
google-cloud-storage==2.10.0
google-cloud-run==0.9.0
google-api-python-client==2.95.0
google-auth==2.22.0
google-auth-oauthlib==1.0.0
mlflow==2.5.0
wandb==0.15.8
prometheus-client==0.17.1
aiohttp==3.8.5
asyncio-mqtt==0.13.0
'''

# Cloud Run deployment script
deployment_script = '''
#!/bin/bash

# Set variables
PROJECT_ID="your-gcp-project-id"
SERVICE_NAME="dhan-trading-system"
REGION="us-central1"
IMAGE_NAME="gcr.io/$PROJECT_ID/$SERVICE_NAME"

# Build and push Docker image
echo "Building Docker image..."
docker build -t $IMAGE_NAME .
docker push $IMAGE_NAME

# Deploy to Cloud Run
echo "Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \\
    --image $IMAGE_NAME \\
    --platform managed \\
    --region $REGION \\
    --allow-unauthenticated \\
    --memory 4Gi \\
    --cpu 2 \\
    --timeout 3600 \\
    --concurrency 1 \\
    --min-instances 1 \\
    --max-instances 10 \\
    --set-env-vars="DHAN_CLIENT_ID=$DHAN_CLIENT_ID" \\
    --set-env-vars="DHAN_ACCESS_TOKEN=$DHAN_ACCESS_TOKEN" \\
    --set-env-vars="GCP_PROJECT_ID=$PROJECT_ID" \\
    --set-env-vars="GDRIVE_FOLDER_ID=$GDRIVE_FOLDER_ID" \\
    --set-env-vars="MLFLOW_TRACKING_URI=$MLFLOW_TRACKING_URI" \\
    --set-env-vars="WANDB_API_KEY=$WANDB_API_KEY"

echo "Deployment complete!"
'''

if __name__ == "__main__":
    # Create main application
    collector = EnhancedDhanMarketCollector()
    collector.start()

print("✅ Enhanced Dhan System - Part 3 (Main Integration) created successfully!")
"""

# Save part 3
with open('enhanced_dhan_system_part3.py', 'w') as f:
    f.write(part3_code)

# Also create deployment files
with open('Dockerfile', 'w') as f:
    f.write("""FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 8080

# Run the application
CMD ["python", "main.py"]
""")

with open('requirements.txt', 'w') as f:
    f.write("""pandas==2.0.3
numpy==1.24.3
torch==2.0.1
tensorflow==2.13.0
scikit-learn==1.3.0
websocket-client==1.6.1
requests==2.31.0
google-cloud-storage==2.10.0
google-cloud-run==0.9.0
google-api-python-client==2.95.0
google-auth==2.22.0
google-auth-oauthlib==1.0.0
mlflow==2.5.0
wandb==0.15.8
prometheus-client==0.17.1
aiohttp==3.8.5
asyncio-mqtt==0.13.0
""")

with open('deploy.sh', 'w') as f:
    f.write("""#!/bin/bash

# Set variables
PROJECT_ID="your-gcp-project-id"
SERVICE_NAME="dhan-trading-system"
REGION="us-central1"
IMAGE_NAME="gcr.io/$PROJECT_ID/$SERVICE_NAME"

# Build and push Docker image
echo "Building Docker image..."
docker build -t $IMAGE_NAME .
docker push $IMAGE_NAME

# Deploy to Cloud Run
echo "Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \\
    --image $IMAGE_NAME \\
    --platform managed \\
    --region $REGION \\
    --allow-unauthenticated \\
    --memory 4Gi \\
    --cpu 2 \\
    --timeout 3600 \\
    --concurrency 1 \\
    --min-instances 1 \\
    --max-instances 10 \\
    --set-env-vars="DHAN_CLIENT_ID=$DHAN_CLIENT_ID" \\
    --set-env-vars="DHAN_ACCESS_TOKEN=$DHAN_ACCESS_TOKEN" \\
    --set-env-vars="GCP_PROJECT_ID=$PROJECT_ID" \\
    --set-env-vars="GDRIVE_FOLDER_ID=$GDRIVE_FOLDER_ID" \\
    --set-env-vars="MLFLOW_TRACKING_URI=$MLFLOW_TRACKING_URI" \\
    --set-env-vars="WANDB_API_KEY=$WANDB_API_KEY"

echo "Deployment complete!"
""")

print("Enhanced Dhan System - Part 3 Created!")
print("\nSystem Integration Features:")
print("- Complete real-time data collection and processing")
print("- Automatic feature engineering with 60+ features")
print("- Real-time model training every minute")
print("- Multi-model predictions (LSTM, Transformer, Hybrid)")
print("- Google Drive automatic data backup")
print("- MLOps integration with MLflow and Weights & Biases")
print("- Google Cloud Run deployment ready")
print("- Automatic token refresh for 24-hour validity")
print("- VIX-based volatility regime analysis")
print("\nDeployment Files Created:")
print("- Dockerfile for containerization")
print("- requirements.txt with all dependencies")
print("- deploy.sh for Google Cloud deployment")