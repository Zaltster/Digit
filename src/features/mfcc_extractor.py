import librosa
import numpy as np
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler

class MFCCExtractor:
    def __init__(self, 
                 n_mfcc: int = 13,
                 n_fft: int = 512,
                 hop_length: int = 160,
                 win_length: int = 400,
                 window: str = 'hann',
                 fmin: float = 0.0,
                 fmax: float = None):
        """
        MFCC Feature Extractor
        
        Args:
            n_mfcc: Number of MFCC coefficients
            n_fft: FFT window size
            hop_length: Hop length (10ms at 8kHz = 80, but using 160 for efficiency)
            win_length: Window length (25ms at 8kHz = 200, but using 400)
            window: Window function
            fmin: Minimum frequency
            fmax: Maximum frequency (None = sr/2)
        """
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.window = window
        self.fmin = fmin
        self.fmax = fmax
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_mfcc(self, audio: np.ndarray, sr: int = 8000) -> np.ndarray:
        """Extract MFCC features from audio signal"""
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            fmin=self.fmin,
            fmax=self.fmax
        )
        return mfcc
    
    def aggregate_temporal_features(self, mfcc: np.ndarray) -> np.ndarray:
        """
        Aggregate MFCC features across time dimension
        Returns: [mean_1, mean_2, ..., mean_n, std_1, std_2, ..., std_n]
        """
        mean_features = np.mean(mfcc, axis=1)
        std_features = np.std(mfcc, axis=1)
        return np.concatenate([mean_features, std_features])
    
    def extract_features_batch(self, audio_list: List[np.ndarray], sr: int = 8000) -> np.ndarray:
        """Extract features from a batch of audio signals"""
        features = []
        
        for i, audio in enumerate(audio_list):
            if i % 100 == 0:
                print(f"Processing audio {i+1}/{len(audio_list)}")
            
            mfcc = self.extract_mfcc(audio, sr)
            aggregated = self.aggregate_temporal_features(mfcc)
            features.append(aggregated)
        
        return np.array(features)
    
    def fit_transform(self, audio_list: List[np.ndarray], sr: int = 8000) -> np.ndarray:
        """Fit scaler and transform features"""
        features = self.extract_features_batch(audio_list, sr)
        scaled_features = self.scaler.fit_transform(features)
        self.is_fitted = True
        return scaled_features
    
    def transform(self, audio_list: List[np.ndarray], sr: int = 8000) -> np.ndarray:
        """Transform features using fitted scaler"""
        if not self.is_fitted:
            raise ValueError("MFCCExtractor must be fitted before transform")
        
        features = self.extract_features_batch(audio_list, sr)
        return self.scaler.transform(features)
    
    def extract_single(self, audio: np.ndarray, sr: int = 8000) -> np.ndarray:
        """Extract features from single audio signal"""
        if not self.is_fitted:
            raise ValueError("MFCCExtractor must be fitted before extracting single features")
        
        mfcc = self.extract_mfcc(audio, sr)
        aggregated = self.aggregate_temporal_features(mfcc)
        return self.scaler.transform(aggregated.reshape(1, -1))[0]
    
    def get_feature_names(self) -> List[str]:
        """Get feature names for interpretability"""
        mean_names = [f"mfcc_{i}_mean" for i in range(self.n_mfcc)]
        std_names = [f"mfcc_{i}_std" for i in range(self.n_mfcc)]
        return mean_names + std_names