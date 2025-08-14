#!/usr/bin/env python3
"""
Test microphone and live prediction functionality
"""

import sys
import os
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from inference.audio_capture_sd import MicrophoneCapture
from inference.predictor import RealTimeDigitPredictor

def test_microphone_basic():
    """Test basic microphone functionality"""
    print("🔧 Testing microphone...")
    
    mic = MicrophoneCapture()
    try:
        audio = mic.test_microphone(duration=2.0)
        if audio is not None:
            print(f"✅ Microphone working: captured {len(audio)} samples")
            return True
        else:
            print("❌ Microphone test failed")
            return False
    except Exception as e:
        print(f"❌ Microphone error: {e}")
        return False
    finally:
        mic.cleanup()

def test_prediction_speed():
    """Test prediction speed with dummy audio"""
    print("⚡ Testing prediction speed...")
    
    predictor = RealTimeDigitPredictor()
    if not predictor.is_loaded:
        print("❌ Model not loaded")
        return False
    
    # Create dummy audio (0.5 seconds at 8kHz)
    import numpy as np
    dummy_audio = np.random.normal(0, 0.1, 4000)
    
    # Benchmark
    results = predictor.benchmark_speed(dummy_audio, n_trials=50)
    
    print(f"✅ Prediction speed test:")
    print(f"   Mean time: {results['mean_time']*1000:.1f}ms")
    print(f"   Predictions/sec: {results['predictions_per_second']:.1f}")
    print(f"   Min time: {results['min_time']*1000:.1f}ms")
    print(f"   Max time: {results['max_time']*1000:.1f}ms")
    
    return True

def test_single_recording():
    """Test single audio recording and prediction"""
    print("🎤 Testing single recording...")
    
    predictor = RealTimeDigitPredictor()
    mic = MicrophoneCapture()
    
    if not predictor.is_loaded:
        print("❌ Model not loaded")
        return False
    
    try:
        # Start microphone
        if not mic.start_stream():
            print("❌ Failed to start microphone")
            return False
        
        print("🗣️  Please speak a digit (0-9)...")
        
        # Record utterance
        audio = mic.record_utterance(timeout=5.0)
        
        if audio is None:
            print("❌ No audio recorded")
            return False
        
        # Make prediction
        result = predictor.predict_with_validation(audio)
        
        if result is None:
            print("❌ Prediction failed")
            return False
        
        print(f"📊 Prediction result:")
        print(f"   Status: {result['status']}")
        print(f"   Predicted digit: {result.get('predicted_digit', 'N/A')}")
        print(f"   Confidence: {result.get('confidence', 0):.2%}")
        
        if 'top_predictions' in result:
            print(f"   Top 3 predictions:")
            for i, pred in enumerate(result['top_predictions'][:3]):
                print(f"     {i+1}. {pred['digit']} ({pred['confidence']:.2%})")
        
        return True
        
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False
    finally:
        mic.cleanup()

def main():
    print("=" * 60)
    print("MICROPHONE AND LIVE PREDICTION TEST")
    print("=" * 60)
    
    # Test 1: Basic microphone
    print("\n1. Basic microphone test:")
    if not test_microphone_basic():
        print("❌ Microphone test failed. Check your audio setup.")
        return
    
    # Test 2: Prediction speed
    print("\n2. Prediction speed test:")
    if not test_prediction_speed():
        print("❌ Prediction speed test failed.")
        return
    
    # Test 3: Single recording
    print("\n3. Single recording test:")
    if not test_single_recording():
        print("❌ Single recording test failed.")
        return
    
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("🚀 Ready to run live_digit_recognition.py")
    print("=" * 60)

if __name__ == "__main__":
    main()