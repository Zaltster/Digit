import os
import glob
import librosa
import numpy as np
from typing import List, Tuple, Dict

class FSSDDataLoader:
    def __init__(self, recordings_path: str = "/home/samshv/cloudwalk/fsdd_original/recordings"):
        self.recordings_path = recordings_path
        self.file_info = self._parse_dataset()
    
    def _parse_dataset(self) -> List[Dict]:
        wav_files = glob.glob(os.path.join(self.recordings_path, "*.wav"))
        file_info = []
        
        for file_path in wav_files:
            filename = os.path.basename(file_path)
            parts = filename.replace('.wav', '').split('_')
            
            if len(parts) == 3:
                digit, speaker, recording_num = parts
                file_info.append({
                    'file_path': file_path,
                    'digit': int(digit),
                    'speaker': speaker,
                    'recording_num': int(recording_num)
                })
        
        return file_info
    
    def load_audio(self, file_path: str, sr: int = 8000) -> np.ndarray:
        audio, _ = librosa.load(file_path, sr=sr)
        return audio
    
    def get_train_test_split(self) -> Tuple[List[Dict], List[Dict]]:
        train_files = []
        test_files = []
        
        speakers = set([f['speaker'] for f in self.file_info])
        
        for digit in range(10):
            for speaker in speakers:
                digit_speaker_files = [
                    f for f in self.file_info 
                    if f['digit'] == digit and f['speaker'] == speaker
                ]
                digit_speaker_files.sort(key=lambda x: x['recording_num'])
                
                if len(digit_speaker_files) >= 50:
                    train_files.extend(digit_speaker_files[:45])
                    test_files.extend(digit_speaker_files[45:])
        
        return train_files, test_files
    
    def load_dataset_split(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        train_files, test_files = self.get_train_test_split()
        
        print(f"Loading {len(train_files)} training files...")
        X_train, y_train = self._load_audio_batch(train_files)
        
        print(f"Loading {len(test_files)} test files...")
        X_test, y_test = self._load_audio_batch(test_files)
        
        return X_train, X_test, y_train, y_test
    
    def _load_audio_batch(self, file_list: List[Dict]) -> Tuple[List[np.ndarray], np.ndarray]:
        audio_data = []
        labels = []
        
        for file_info in file_list:
            try:
                audio = self.load_audio(file_info['file_path'])
                audio_data.append(audio)
                labels.append(file_info['digit'])
            except Exception as e:
                print(f"Error loading {file_info['file_path']}: {e}")
        
        return audio_data, np.array(labels)
    
    def get_dataset_info(self) -> Dict:
        digits = [f['digit'] for f in self.file_info]
        speakers = [f['speaker'] for f in self.file_info]
        
        return {
            'total_files': len(self.file_info),
            'digits': list(range(10)),
            'digit_counts': {d: digits.count(d) for d in range(10)},
            'speakers': list(set(speakers)),
            'speaker_counts': {s: speakers.count(s) for s in set(speakers)}
        }