import numpy as np
import joblib
import os
import sys
from typing import Tuple, Optional, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.svm_classifier import DigitSVMClassifier
from features.mfcc_extractor import MFCCExtractor

class RealTimeDigitPredictor:
    def __init__(self, model_dir: str = "models"):
        """
        Real-time digit prediction using trained SVM model
        
        Args:
            model_dir: Directory containing trained model files
        """
        self.model_dir = model_dir
        self.classifier = None
        self.extractor = None
        self.is_loaded = False
        
        # Load the latest model
        self.load_latest_model()
    
    def load_latest_model(self) -> bool:
        """Load the most recent trained model and feature extractor"""
        try:
            # Find latest model files
            model_files = [f for f in os.listdir(self.model_dir) 
                          if f.startswith("svm_model_") and f.endswith(".joblib")]
            extractor_files = [f for f in os.listdir(self.model_dir) 
                              if f.startswith("mfcc_extractor_") and f.endswith(".joblib")]
            
            if not model_files or not extractor_files:
                print("❌ No trained model found. Run train_model.py first.")
                return False
            
            # Get latest files (assuming timestamp in filename)
            latest_model = sorted(model_files)[-1]
            latest_extractor = sorted(extractor_files)[-1]
            
            # Load classifier
            self.classifier = DigitSVMClassifier()
            self.classifier.load_model(os.path.join(self.model_dir, latest_model))
            
            # Load extractor
            self.extractor = joblib.load(os.path.join(self.model_dir, latest_extractor))
            
            self.is_loaded = True
            print(f"✅ Model loaded: {latest_model}")
            print(f"✅ Extractor loaded: {latest_extractor}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def predict_digit(self, audio: np.ndarray, sr: int = 8000) -> Optional[Dict]:
        """
        Predict digit from audio signal
        
        Args:
            audio: Audio signal as numpy array
            sr: Sample rate (should be 8000 for FSDD compatibility)
            
        Returns:
            Dictionary with prediction results or None if error
        """
        if not self.is_loaded:
            print("❌ Model not loaded")
            return None
        
        try:
            # Validate audio
            if len(audio) == 0:
                print("❌ Empty audio signal")
                return None
            
            # Extract features
            features = self.extractor.extract_single(audio, sr)
            
            # Make prediction
            prediction = self.classifier.predict(features.reshape(1, -1))[0]
            probabilities = self.classifier.predict_proba(features.reshape(1, -1))[0]
            confidence = probabilities.max()
            
            # Get top 3 predictions
            top_indices = np.argsort(probabilities)[::-1][:3]
            top_predictions = [
                {
                    'digit': int(idx),
                    'probability': float(probabilities[idx]),
                    'confidence': float(probabilities[idx])
                }
                for idx in top_indices
            ]
            
            result = {
                'predicted_digit': int(prediction),
                'confidence': float(confidence),
                'probabilities': probabilities.tolist(),
                'top_predictions': top_predictions,
                'audio_length': len(audio),
                'audio_duration': len(audio) / sr
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return None
    
    def predict_with_validation(self, audio: np.ndarray, 
                               min_confidence: float = 0.5,
                               min_duration: float = 0.2,
                               max_duration: float = 2.0) -> Optional[Dict]:
        """
        Predict digit with validation checks
        
        Args:
            audio: Audio signal
            min_confidence: Minimum confidence threshold
            min_duration: Minimum audio duration in seconds
            max_duration: Maximum audio duration in seconds
            
        Returns:
            Validated prediction result or None
        """
        # Duration validation
        duration = len(audio) / 8000  # Assuming 8kHz
        if duration < min_duration:
            return {
                'status': 'rejected',
                'reason': f'Audio too short: {duration:.2f}s < {min_duration}s',
                'predicted_digit': None,
                'confidence': 0.0
            }
        
        if duration > max_duration:
            return {
                'status': 'rejected', 
                'reason': f'Audio too long: {duration:.2f}s > {max_duration}s',
                'predicted_digit': None,
                'confidence': 0.0
            }
        
        # Get prediction
        result = self.predict_digit(audio)
        if result is None:
            return {
                'status': 'error',
                'reason': 'Prediction failed',
                'predicted_digit': None,
                'confidence': 0.0
            }
        
        # Confidence validation
        if result['confidence'] < min_confidence:
            return {
                'status': 'low_confidence',
                'reason': f"Low confidence: {result['confidence']:.2f} < {min_confidence}",
                'predicted_digit': result['predicted_digit'],
                'confidence': result['confidence'],
                'top_predictions': result['top_predictions']
            }
        
        # Valid prediction
        result['status'] = 'success'
        return result
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {'status': 'not_loaded'}
        
        model_info = self.classifier.get_model_info()
        feature_info = {
            'n_mfcc': self.extractor.n_mfcc,
            'feature_count': self.extractor.n_mfcc * 2,  # mean + std
            'feature_names': self.extractor.get_feature_names()
        }
        
        return {
            'status': 'loaded',
            'model_info': model_info,
            'feature_info': feature_info
        }
    
    def benchmark_speed(self, audio: np.ndarray, n_trials: int = 100) -> Dict:
        """Benchmark prediction speed"""
        if not self.is_loaded:
            return {'error': 'Model not loaded'}
        
        import time
        
        times = []
        for _ in range(n_trials):
            start_time = time.time()
            self.predict_digit(audio)
            end_time = time.time()
            times.append(end_time - start_time)
        
        times = np.array(times)
        
        return {
            'mean_time': float(times.mean()),
            'std_time': float(times.std()),
            'min_time': float(times.min()),
            'max_time': float(times.max()),
            'median_time': float(np.median(times)),
            'trials': n_trials,
            'predictions_per_second': float(1.0 / times.mean())
        }