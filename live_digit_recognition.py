#!/usr/bin/env python3
"""
Live Digit Recognition GUI
Real-time spoken digit recognition with microphone input
"""

import tkinter as tk
from tkinter import ttk, font
import threading
import time
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from inference.audio_capture_sd import MicrophoneCapture
from inference.predictor import RealTimeDigitPredictor

class LiveDigitRecognitionGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Live Digit Recognition")
        self.root.geometry("600x500")
        self.root.configure(bg='#2c3e50')
        
        # Initialize components
        self.predictor = RealTimeDigitPredictor()
        self.microphone = MicrophoneCapture()
        
        # GUI state
        self.is_listening = False
        self.current_prediction = None
        
        # Create GUI elements
        self.setup_gui()
        
        # Initialize audio
        self.setup_audio()
    
    def setup_gui(self):
        """Setup the GUI elements"""
        
        # Title
        title_font = font.Font(family="Arial", size=24, weight="bold")
        title_label = tk.Label(
            self.root, 
            text="🎤 Live Digit Recognition", 
            font=title_font,
            fg='white',
            bg='#2c3e50'
        )
        title_label.pack(pady=20)
        
        # Main prediction display
        self.prediction_frame = tk.Frame(self.root, bg='#34495e', relief='raised', bd=3)
        self.prediction_frame.pack(pady=20, padx=40, fill='x')
        
        # Current prediction (large display)
        prediction_font = font.Font(family="Arial", size=72, weight="bold")
        self.prediction_label = tk.Label(
            self.prediction_frame,
            text="?",
            font=prediction_font,
            fg='#3498db',
            bg='#34495e',
            width=3,
            height=1
        )
        self.prediction_label.pack(pady=30)
        
        # Confidence display
        confidence_font = font.Font(family="Arial", size=14)
        self.confidence_label = tk.Label(
            self.prediction_frame,
            text="Confidence: --",
            font=confidence_font,
            fg='#ecf0f1',
            bg='#34495e'
        )
        self.confidence_label.pack(pady=(0, 20))
        
        # Status display
        self.status_frame = tk.Frame(self.root, bg='#2c3e50')
        self.status_frame.pack(pady=10, fill='x')
        
        status_font = font.Font(family="Arial", size=12)
        self.status_label = tk.Label(
            self.status_frame,
            text="🔴 Not listening",
            font=status_font,
            fg='#e74c3c',
            bg='#2c3e50'
        )
        self.status_label.pack()
        
        # Control buttons
        button_frame = tk.Frame(self.root, bg='#2c3e50')
        button_frame.pack(pady=20)
        
        button_font = font.Font(family="Arial", size=12, weight="bold")
        
        self.start_button = tk.Button(
            button_frame,
            text="🎤 Start Listening",
            command=self.toggle_listening,
            font=button_font,
            bg='#27ae60',
            fg='white',
            relief='raised',
            bd=3,
            padx=20,
            pady=10
        )
        self.start_button.pack(side='left', padx=10)
        
        self.test_button = tk.Button(
            button_frame,
            text="🔧 Test Mic",
            command=self.test_microphone,
            font=button_font,
            bg='#f39c12',
            fg='white',
            relief='raised',
            bd=3,
            padx=20,
            pady=10
        )
        self.test_button.pack(side='left', padx=10)
        
        self.quit_button = tk.Button(
            button_frame,
            text="❌ Quit",
            command=self.quit_application,
            font=button_font,
            bg='#e74c3c',
            fg='white',
            relief='raised',
            bd=3,
            padx=20,
            pady=10
        )
        self.quit_button.pack(side='left', padx=10)
        
        # Top predictions display
        self.top_predictions_frame = tk.Frame(self.root, bg='#2c3e50')
        self.top_predictions_frame.pack(pady=10, fill='x')
        
        top_pred_font = font.Font(family="Arial", size=10)
        tk.Label(
            self.top_predictions_frame,
            text="Top 3 Predictions:",
            font=top_pred_font,
            fg='#bdc3c7',
            bg='#2c3e50'
        ).pack()
        
        self.top_predictions_label = tk.Label(
            self.top_predictions_frame,
            text="-- | -- | --",
            font=top_pred_font,
            fg='#95a5a6',
            bg='#2c3e50'
        )
        self.top_predictions_label.pack()
        
        # Instructions
        instructions = (
            "Instructions:\n"
            "1. Click 'Start Listening' to begin\n" 
            "2. Speak a single digit (0-9) clearly\n"
            "3. Wait for the prediction to appear\n"
            "4. Speak another digit to continue"
        )
        
        instruction_font = font.Font(family="Arial", size=10)
        tk.Label(
            self.root,
            text=instructions,
            font=instruction_font,
            fg='#7f8c8d',
            bg='#2c3e50',
            justify='left'
        ).pack(pady=20)
    
    def setup_audio(self):
        """Initialize audio components"""
        if not self.predictor.is_loaded:
            self.update_status("❌ Model not loaded", '#e74c3c')
            return False
        
        # Test microphone availability
        try:
            if self.microphone.start_stream():
                self.microphone.stop_stream()
                self.update_status("✅ Ready", '#27ae60')
                return True
            else:
                self.update_status("❌ Microphone error", '#e74c3c')
                return False
        except Exception as e:
            self.update_status(f"❌ Audio error: {str(e)[:30]}", '#e74c3c')
            return False
    
    def update_status(self, text: str, color: str = '#ecf0f1'):
        """Update status label"""
        self.status_label.config(text=text, fg=color)
        self.root.update()
    
    def update_prediction(self, result: dict):
        """Update prediction display"""
        if result is None:
            return
        
        status = result.get('status', 'unknown')
        
        if status == 'success':
            # Update main prediction
            digit = result['predicted_digit']
            confidence = result['confidence']
            
            self.prediction_label.config(text=str(digit), fg='#2ecc71')
            self.confidence_label.config(text=f"Confidence: {confidence:.1%}")
            
            # Update top predictions
            top_preds = result.get('top_predictions', [])
            if len(top_preds) >= 3:
                top_text = f"{top_preds[0]['digit']} ({top_preds[0]['confidence']:.2f}) | "
                top_text += f"{top_preds[1]['digit']} ({top_preds[1]['confidence']:.2f}) | "
                top_text += f"{top_preds[2]['digit']} ({top_preds[2]['confidence']:.2f})"
                self.top_predictions_label.config(text=top_text)
            
            # Flash effect
            self.root.after(100, lambda: self.prediction_label.config(fg='#3498db'))
            
        elif status == 'low_confidence':
            digit = result['predicted_digit']
            confidence = result['confidence']
            self.prediction_label.config(text=f"{digit}?", fg='#f39c12')
            self.confidence_label.config(text=f"Low confidence: {confidence:.1%}")
            
        elif status == 'rejected':
            self.prediction_label.config(text="❌", fg='#e74c3c')
            self.confidence_label.config(text=result['reason'])
            
        else:
            self.prediction_label.config(text="?", fg='#7f8c8d')
            self.confidence_label.config(text="Processing...")
    
    def audio_callback(self, audio):
        """Callback function for audio processing"""
        if not self.is_listening:
            return
        
        # Update status to show processing
        self.root.after(0, lambda: self.update_status("🔄 Processing...", '#f39c12'))
        
        # Make prediction
        result = self.predictor.predict_with_validation(
            audio, 
            min_confidence=0.3,  # Lower threshold for real-time
            min_duration=0.2,
            max_duration=3.0
        )
        
        # Update GUI on main thread
        self.root.after(0, lambda: self.update_prediction(result))
        self.root.after(0, lambda: self.update_status("🎤 Listening...", '#27ae60'))
    
    def toggle_listening(self):
        """Start/stop listening"""
        if not self.is_listening:
            # Start listening
            if self.microphone.start_stream():
                self.microphone.continuous_capture(
                    self.audio_callback,
                    capture_interval=3.0
                )
                self.is_listening = True
                self.start_button.config(text="🛑 Stop Listening", bg='#e74c3c')
                self.update_status("🎤 Listening...", '#27ae60')
            else:
                self.update_status("❌ Failed to start microphone", '#e74c3c')
        else:
            # Stop listening
            self.microphone.stop_continuous_capture()
            self.microphone.stop_stream()
            self.is_listening = False
            self.start_button.config(text="🎤 Start Listening", bg='#27ae60')
            self.update_status("🔴 Not listening", '#e74c3c')
    
    def test_microphone(self):
        """Test microphone functionality"""
        self.update_status("🔧 Testing microphone...", '#f39c12')
        
        def test_thread():
            try:
                audio = self.microphone.test_microphone(duration=2.0)
                if audio is not None:
                    self.root.after(0, lambda: self.update_status("✅ Microphone working", '#27ae60'))
                else:
                    self.root.after(0, lambda: self.update_status("❌ Microphone test failed", '#e74c3c'))
            except Exception as e:
                self.root.after(0, lambda: self.update_status(f"❌ Test error: {str(e)[:20]}", '#e74c3c'))
        
        threading.Thread(target=test_thread, daemon=True).start()
    
    def quit_application(self):
        """Clean up and quit"""
        self.is_listening = False
        self.microphone.cleanup()
        self.root.quit()
        self.root.destroy()
    
    def run(self):
        """Start the GUI application"""
        try:
            # Set up window close handler
            self.root.protocol("WM_DELETE_WINDOW", self.quit_application)
            
            # Start the GUI
            print("Starting Live Digit Recognition GUI...")
            self.root.mainloop()
            
        except KeyboardInterrupt:
            print("Application interrupted")
            self.quit_application()
        except Exception as e:
            print(f"Application error: {e}")
            self.quit_application()

def main():
    print("=" * 60)
    print("Live Digit Recognition - Real-time Speech Recognition")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists("models"):
        print("❌ No models directory found. Run train_model.py first.")
        return
    
    app = LiveDigitRecognitionGUI()
    app.run()

if __name__ == "__main__":
    main()