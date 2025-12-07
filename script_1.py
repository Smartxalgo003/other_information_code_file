# Create Part 2: Deep Learning Models and Training

part2_code = """
# =============================================================================
# DEEP LEARNING MODELS FOR FINANCIAL PREDICTION
# =============================================================================

class FinancialSequenceDataset(Dataset):
    '''PyTorch Dataset for financial time series'''
    def __init__(self, data, features, targets, sequence_length):
        self.data = data
        self.features = features
        self.targets = targets
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.data) - self.sequence_length
        
    def __getitem__(self, idx):
        # Get sequence of features
        feature_sequence = self.data[idx:idx + self.sequence_length][self.features].values
        
        # Get target (next period's return)
        target = self.targets[idx + self.sequence_length]
        
        return torch.FloatTensor(feature_sequence), torch.FloatTensor([target])

class EnhancedLSTMModel(nn.Module):
    '''Enhanced LSTM model with attention mechanism'''
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.2, output_size=1):
        super(EnhancedLSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,  # *2 for bidirectional
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Output layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size // 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size)
        )
        
    def forward(self, x):
        # LSTM processing
        lstm_out, _ = self.lstm(x)
        
        # Apply attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Use the last time step
        last_hidden = attn_out[:, -1, :]
        
        # Feature extraction
        features = self.feature_extractor(last_hidden)
        
        # Final prediction
        output = self.classifier(features)
        
        return output

class TransformerModel(nn.Module):
    '''Transformer model for financial time series prediction'''
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=6, dropout=0.1):
        super(TransformerModel, self).__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Output layers
        self.output_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # Input projection
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer processing
        transformer_out = self.transformer(x)
        
        # Use the last time step
        last_hidden = transformer_out[:, -1, :]
        
        # Final prediction
        output = self.output_projection(last_hidden)
        
        return output

class PositionalEncoding(nn.Module):
    '''Positional encoding for transformer'''
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)

class HybridLSTMTransformer(nn.Module):
    '''Hybrid model combining LSTM and Transformer'''
    def __init__(self, input_size, lstm_hidden=64, transformer_d_model=64, 
                 num_heads=4, num_layers=3, dropout=0.1):
        super(HybridLSTMTransformer, self).__init__()
        
        # LSTM component
        self.lstm = nn.LSTM(
            input_size, 
            lstm_hidden, 
            num_layers=2, 
            batch_first=True, 
            dropout=dropout
        )
        
        # Transformer component
        self.transformer_projection = nn.Linear(input_size, transformer_d_model)
        self.pos_encoder = PositionalEncoding(transformer_d_model, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_d_model,
            nhead=num_heads,
            dim_feedforward=transformer_d_model * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(lstm_hidden + transformer_d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        # LSTM path
        lstm_out, _ = self.lstm(x)
        lstm_last = lstm_out[:, -1, :]  # Last time step
        
        # Transformer path
        transformer_input = self.transformer_projection(x)
        transformer_input = self.pos_encoder(transformer_input)
        transformer_out = self.transformer(transformer_input)
        transformer_last = transformer_out[:, -1, :]  # Last time step
        
        # Fuse outputs
        fused = torch.cat([lstm_last, transformer_last], dim=1)
        output = self.fusion(fused)
        
        return output

# =============================================================================
# ONLINE LEARNING AND MODEL TRAINING
# =============================================================================

class OnlineLearningManager:
    '''Manages online/incremental learning for real-time model updates'''
    def __init__(self, config: DhanConfig, device='cpu'):
        self.config = config
        self.device = device
        self.models = {}
        self.optimizers = {}
        self.schedulers = {}
        self.scaler = GradScaler()
        self.training_data_buffer = []
        self.max_buffer_size = 10000
        
        # Model performance tracking
        self.model_metrics = {
            'lstm': {'mse': [], 'mae': [], 'accuracy': []},
            'transformer': {'mse': [], 'mae': [], 'accuracy': []},
            'hybrid': {'mse': [], 'mae': [], 'accuracy': []}
        }
        
        # Initialize models
        self._initialize_models()
        
    def _initialize_models(self):
        '''Initialize all model architectures'''
        # Assume we have 50+ features after preprocessing
        input_size = 60  # This will be updated based on actual feature count
        
        # Initialize models
        self.models['lstm'] = EnhancedLSTMModel(
            input_size=input_size,
            hidden_size=128,
            num_layers=3,
            dropout=0.2
        ).to(self.device)
        
        self.models['transformer'] = TransformerModel(
            input_size=input_size,
            d_model=128,
            nhead=8,
            num_layers=4,
            dropout=0.1
        ).to(self.device)
        
        self.models['hybrid'] = HybridLSTMTransformer(
            input_size=input_size,
            lstm_hidden=64,
            transformer_d_model=64,
            num_heads=4,
            num_layers=3,
            dropout=0.1
        ).to(self.device)
        
        # Initialize optimizers
        for model_name, model in self.models.items():
            self.optimizers[model_name] = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.LEARNING_RATE,
                weight_decay=1e-5
            )
            
            self.schedulers[model_name] = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizers[model_name],
                T_max=1000,
                eta_min=1e-7
            )
            
        logger.info("✅ Online learning models initialized")
        
    def add_training_data(self, features: np.ndarray, target: float, symbol: str):
        '''Add new training data to the buffer'''
        self.training_data_buffer.append({
            'features': features,
            'target': target,
            'symbol': symbol,
            'timestamp': datetime.now()
        })
        
        # Maintain buffer size
        if len(self.training_data_buffer) > self.max_buffer_size:
            self.training_data_buffer.pop(0)
            
    def train_models_incremental(self):
        '''Perform incremental training on all models'''
        if len(self.training_data_buffer) < self.config.SEQUENCE_LENGTH:
            return
            
        try:
            # Prepare training data
            train_loader = self._prepare_incremental_data()
            
            if train_loader is None:
                return
                
            # Train each model
            for model_name in self.models.keys():
                self._train_single_model(model_name, train_loader)
                
            # Evaluate models
            self._evaluate_models(train_loader)
            
            # Log metrics
            self._log_training_metrics()
            
            logger.info("✅ Incremental training completed for all models")
            
        except Exception as e:
            logger.error(f"❌ Error in incremental training: {e}")
            
    def _prepare_incremental_data(self):
        '''Prepare data for incremental training'''
        try:
            if len(self.training_data_buffer) < self.config.SEQUENCE_LENGTH + 1:
                return None
                
            # Extract features and targets
            features_list = []
            targets_list = []
            
            # Create sequences
            for i in range(len(self.training_data_buffer) - self.config.SEQUENCE_LENGTH):
                sequence_features = []
                
                # Get sequence of features
                for j in range(self.config.SEQUENCE_LENGTH):
                    sequence_features.append(self.training_data_buffer[i + j]['features'])
                    
                features_list.append(np.array(sequence_features))
                targets_list.append(self.training_data_buffer[i + self.config.SEQUENCE_LENGTH]['target'])
                
            # Convert to tensors
            features_tensor = torch.FloatTensor(np.array(features_list)).to(self.device)
            targets_tensor = torch.FloatTensor(targets_list).to(self.device)
            
            # Create dataset and data loader
            dataset = torch.utils.data.TensorDataset(features_tensor, targets_tensor)
            data_loader = DataLoader(
                dataset, 
                batch_size=min(self.config.BATCH_SIZE, len(dataset)), 
                shuffle=True
            )
            
            return data_loader
            
        except Exception as e:
            logger.error(f"❌ Error preparing incremental data: {e}")
            return None
            
    def _train_single_model(self, model_name: str, train_loader: DataLoader):
        '''Train a single model'''
        model = self.models[model_name]
        optimizer = self.optimizers[model_name]
        scheduler = self.schedulers[model_name]
        
        model.train()
        total_loss = 0
        
        for batch_features, batch_targets in train_loader:
            optimizer.zero_grad()
            
            # Forward pass
            with autocast():
                predictions = model(batch_features)
                loss = nn.MSELoss()(predictions.squeeze(), batch_targets)
                
            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            
        # Update learning rate
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        logger.debug(f"Model {model_name} - Average Loss: {avg_loss:.6f}")
        
    def _evaluate_models(self, data_loader: DataLoader):
        '''Evaluate all models and update metrics'''
        for model_name, model in self.models.items():
            model.eval()
            
            predictions = []
            actuals = []
            
            with torch.no_grad():
                for batch_features, batch_targets in data_loader:
                    pred = model(batch_features)
                    predictions.extend(pred.squeeze().cpu().numpy())
                    actuals.extend(batch_targets.cpu().numpy())
                    
            # Calculate metrics
            if len(predictions) > 0:
                mse = mean_squared_error(actuals, predictions)
                mae = mean_absolute_error(actuals, predictions)
                
                # Directional accuracy (for classification)
                pred_direction = np.sign(predictions)
                actual_direction = np.sign(actuals)
                accuracy = np.mean(pred_direction == actual_direction)
                
                # Update metrics
                self.model_metrics[model_name]['mse'].append(mse)
                self.model_metrics[model_name]['mae'].append(mae)
                self.model_metrics[model_name]['accuracy'].append(accuracy)
                
                # Keep only last 100 metrics
                for metric in self.model_metrics[model_name]:
                    if len(self.model_metrics[model_name][metric]) > 100:
                        self.model_metrics[model_name][metric].pop(0)
                        
    def _log_training_metrics(self):
        '''Log training metrics to MLOps platforms'''
        try:
            # Log to MLflow if available
            if self.config.MLFLOW_TRACKING_URI:
                for model_name in self.models.keys():
                    if self.model_metrics[model_name]['mse']:
                        latest_mse = self.model_metrics[model_name]['mse'][-1]
                        latest_mae = self.model_metrics[model_name]['mae'][-1]
                        latest_acc = self.model_metrics[model_name]['accuracy'][-1]
                        
                        mlflow.log_metrics({
                            f"{model_name}_mse": latest_mse,
                            f"{model_name}_mae": latest_mae,
                            f"{model_name}_accuracy": latest_acc
                        })
                        
            # Log to Weights & Biases if available
            if self.config.WANDB_API_KEY:
                wandb_log = {}
                for model_name in self.models.keys():
                    if self.model_metrics[model_name]['mse']:
                        wandb_log[f"{model_name}_mse"] = self.model_metrics[model_name]['mse'][-1]
                        wandb_log[f"{model_name}_mae"] = self.model_metrics[model_name]['mae'][-1]
                        wandb_log[f"{model_name}_accuracy"] = self.model_metrics[model_name]['accuracy'][-1]
                        
                if wandb_log:
                    wandb.log(wandb_log)
                    
        except Exception as e:
            logger.error(f"❌ Error logging metrics: {e}")
            
    def predict(self, features: np.ndarray, model_name: str = 'hybrid') -> float:
        '''Make prediction using specified model'''
        try:
            model = self.models[model_name]
            model.eval()
            
            # Prepare input
            if len(features.shape) == 2:  # Single sequence
                input_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            else:  # Batch
                input_tensor = torch.FloatTensor(features).to(self.device)
                
            with torch.no_grad():
                prediction = model(input_tensor)
                
            return prediction.cpu().numpy().squeeze()
            
        except Exception as e:
            logger.error(f"❌ Error making prediction: {e}")
            return 0.0
            
    def save_models(self, drive_manager: GoogleDriveManager = None):
        '''Save models to local storage and optionally to Google Drive'''
        try:
            os.makedirs(self.config.MODEL_DIRECTORY, exist_ok=True)
            
            for model_name, model in self.models.items():
                # Save model state
                model_path = os.path.join(self.config.MODEL_DIRECTORY, f"{model_name}_model.pth")
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': self.optimizers[model_name].state_dict(),
                    'scheduler_state_dict': self.schedulers[model_name].state_dict(),
                    'metrics': self.model_metrics[model_name],
                    'timestamp': datetime.now().isoformat()
                }, model_path)
                
                # Upload to Google Drive if available
                if drive_manager:
                    drive_manager.upload_file(
                        model_path, 
                        f"{model_name}_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
                    )
                    
            logger.info("✅ Models saved successfully")
            
        except Exception as e:
            logger.error(f"❌ Error saving models: {e}")
            
    def load_models(self, drive_manager: GoogleDriveManager = None):
        '''Load models from local storage or Google Drive'''
        try:
            for model_name in self.models.keys():
                model_path = os.path.join(self.config.MODEL_DIRECTORY, f"{model_name}_model.pth")
                
                if os.path.exists(model_path):
                    checkpoint = torch.load(model_path, map_location=self.device)
                    
                    self.models[model_name].load_state_dict(checkpoint['model_state_dict'])
                    self.optimizers[model_name].load_state_dict(checkpoint['optimizer_state_dict'])
                    self.schedulers[model_name].load_state_dict(checkpoint['scheduler_state_dict'])
                    
                    if 'metrics' in checkpoint:
                        self.model_metrics[model_name] = checkpoint['metrics']
                        
                    logger.info(f"✅ Loaded {model_name} model")
                    
        except Exception as e:
            logger.error(f"❌ Error loading models: {e}")

print("✅ Deep Learning Models and Online Learning Manager created successfully!")
"""

# Save part 2
with open('enhanced_dhan_system_part2.py', 'w') as f:
    f.write(part2_code)

print("Enhanced Dhan System - Part 2 Created!")
print("\nDeep Learning Features:")
print("- Enhanced LSTM with bidirectional layers and attention")
print("- Transformer model with positional encoding")
print("- Hybrid LSTM-Transformer architecture")
print("- Online/Incremental learning for real-time updates")
print("- Advanced model evaluation and metrics tracking")
print("- MLOps integration with MLflow and Weights & Biases")
print("- Automatic model saving to Google Drive")