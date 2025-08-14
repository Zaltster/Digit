import sounddevice as sd
import numpy as np
import threading
import queue
import time
from typing import Optional, Callable
from scipy import signal

class MicrophoneCapture:
    def __init__(self, 
                 sample_rate: int = 8000,
                 chunk_size: int = 1024,
                 channels: int = 1):
        """
        Microphone capture for real-time audio processing using sounddevice
        
        Args:
            sample_rate: Audio sample rate (8000 Hz to match FSDD)
            chunk_size: Audio chunk size for processing
            channels: Number of audio channels (1 for mono)
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.recording_thread = None
        
        # Voice Activity Detection parameters
        self.vad_threshold = 0.01  # Minimum energy threshold
        self.silence_duration = 0.5  # Seconds of silence before stopping
        self.min_recording_duration = 0.3  # Minimum recording length
        
        # Set default device and parameters
        sd.default.samplerate = sample_rate
        sd.default.channels = channels
        sd.default.dtype = 'float32'
        
        self.stream = None
    
    def start_stream(self):
        """Start the audio input stream"""
        try:
            # Test if we can access microphone
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]
            
            if not input_devices:
                print("❌ No input devices found")
                return False
            
            print(f"✅ Found {len(input_devices)} input device(s)")
            print(f"Using default input device: {sd.default.device}")
            
            # Start input stream
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                callback=self._audio_callback,
                blocksize=self.chunk_size,
                dtype='float32'
            )
            self.stream.start()
            
            print(f"Audio stream started: {self.sample_rate}Hz, {self.channels} channel(s)")
            return True
            
        except Exception as e:
            print(f"Error starting audio stream: {e}")
            return False
    
    def stop_stream(self):
        """Stop the audio input stream"""
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        print("Audio stream stopped")
    
    def _audio_callback(self, indata, frames, time, status):
        """Callback function for audio stream"""
        if status:
            print(f"Audio callback status: {status}")
        
        # Convert to 1D array and normalize
        audio_data = indata[:, 0] if len(indata.shape) > 1 else indata
        
        # Put audio data in queue
        self.audio_queue.put(audio_data.copy())
    
    def detect_voice_activity(self, audio_chunk: np.ndarray) -> bool:
        """Simple voice activity detection based on energy"""
        energy = np.sqrt(np.mean(audio_chunk ** 2))
        return energy > self.vad_threshold
    
    def record_utterance(self, timeout: float = 5.0) -> Optional[np.ndarray]:
        """
        Record a single utterance with voice activity detection
        
        Args:
            timeout: Maximum recording time in seconds
            
        Returns:
            Recorded audio as numpy array or None if timeout/error
        """
        if not self.stream or not self.stream.active:
            print("Audio stream not active")
            return None
        
        print("Listening... (speak a digit)")
        
        recorded_chunks = []
        silence_chunks = 0
        chunks_per_silence_check = int(self.silence_duration * self.sample_rate / self.chunk_size)
        min_chunks = int(self.min_recording_duration * self.sample_rate / self.chunk_size)
        max_chunks = int(timeout * self.sample_rate / self.chunk_size)
        
        recording_started = False
        total_chunks = 0
        
        start_time = time.time()
        
        while total_chunks < max_chunks:
            try:
                # Get audio chunk with timeout
                audio_chunk = self.audio_queue.get(timeout=0.1)
                total_chunks += 1
                
                # Check for voice activity
                has_voice = self.detect_voice_activity(audio_chunk)
                
                if has_voice:
                    if not recording_started:
                        print("🎤 Recording started...")
                        recording_started = True
                    recorded_chunks.append(audio_chunk)
                    silence_chunks = 0
                elif recording_started:
                    recorded_chunks.append(audio_chunk)
                    silence_chunks += 1
                    
                    # Stop recording after enough silence
                    if (silence_chunks >= chunks_per_silence_check and 
                        len(recorded_chunks) >= min_chunks):
                        print("✅ Recording complete")
                        break
                        
            except queue.Empty:
                continue
            except KeyboardInterrupt:
                print("Recording interrupted")
                break
        
        if not recorded_chunks:
            print("❌ No speech detected")
            return None
        
        if len(recorded_chunks) < min_chunks:
            print("❌ Recording too short")
            return None
        
        # Concatenate chunks and return
        audio_data = np.concatenate(recorded_chunks)
        duration = len(audio_data) / self.sample_rate
        print(f"📊 Recorded {duration:.2f}s of audio")
        
        return audio_data
    
    def continuous_capture(self, callback: Callable[[np.ndarray], None], 
                          capture_interval: float = 2.0):
        """
        Continuously capture audio and call callback function
        
        Args:
            callback: Function to call with captured audio
            capture_interval: Interval between captures in seconds
        """
        def capture_loop():
            while self.is_recording:
                audio = self.record_utterance(timeout=capture_interval)
                if audio is not None:
                    callback(audio)
                time.sleep(0.1)  # Small delay between captures
        
        self.is_recording = True
        self.recording_thread = threading.Thread(target=capture_loop)
        self.recording_thread.daemon = True
        self.recording_thread.start()
        print("Continuous capture started")
    
    def stop_continuous_capture(self):
        """Stop continuous capture"""
        self.is_recording = False
        if self.recording_thread:
            self.recording_thread.join(timeout=1.0)
        print("Continuous capture stopped")
    
    def cleanup(self):
        """Clean up audio resources"""
        self.stop_continuous_capture()
        self.stop_stream()
        print("Audio resources cleaned up")
    
    def test_microphone(self, duration: float = 2.0) -> Optional[np.ndarray]:
        """Test microphone by recording for specified duration"""
        print(f"Testing microphone for {duration} seconds...")
        
        if not self.start_stream():
            return None
        
        chunks = []
        chunks_to_record = int(duration * self.sample_rate / self.chunk_size)
        
        for i in range(chunks_to_record):
            try:
                chunk = self.audio_queue.get(timeout=1.0)
                chunks.append(chunk)
                energy = np.sqrt(np.mean(chunk ** 2))
                print(f"Chunk {i+1}/{chunks_to_record}, Energy: {energy:.4f}")
            except queue.Empty:
                print("No audio data received")
                break
        
        self.stop_stream()
        
        if chunks:
            audio_data = np.concatenate(chunks)
            print(f"Test complete: {len(audio_data)} samples recorded")
            return audio_data
        
        return None

def test_audio_devices():
    """Test and list available audio devices"""
    print("Available audio devices:")
    devices = sd.query_devices()
    
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:
            print(f"  Input Device {i}: {device['name']}")
            print(f"    Channels: {device['max_input_channels']}")
            print(f"    Sample Rate: {device['default_samplerate']}")
    
    print(f"\nDefault input device: {sd.default.device}")
    print(f"Default sample rate: {sd.default.samplerate}")

if __name__ == "__main__":
    test_audio_devices()