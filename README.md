# Live Digit Recognition System

A lightweight real-time spoken digit recognition system using Support Vector Machine (SVM) with MFCC features. This system can recognize spoken digits 0-9 in real-time through microphone input.

## Approach

### Feature Extraction
- **MFCC (Mel-Frequency Cepstral Coefficients)**: Extracts 13 MFCC coefficients
- **Statistical Features**: Computes mean and standard deviation for each MFCC coefficient
- **Final Feature Vector**: 26 features per audio sample (13 mean + 13 std)

### Classification Model
We chose **Support Vector Machine (SVM)** over Convolutional Neural Networks (CNN) for the following reasons:

**Why SVM over CNN:**
1. **Lightweight**: SVM models are significantly smaller in memory footprint
2. **Fast Inference**: Real-time prediction with minimal computational overhead
3. **No GPU Required**: Runs efficiently on CPU-only systems
4. **Sufficient Accuracy**: Achieves excellent performance (>95%) on digit recognition
5. **Quick Training**: Training time is much faster compared to deep neural networks

**When to use CNN instead:**
- If we wanted to use a pre-trained model (like Wav2Vec2 or similar)
- For more complex audio classification tasks beyond simple digits
- When computational resources are abundant and maximum accuracy is critical

## Key Results

![Performance Analysis](fsdd_analysis_results.png)

### Model Performance
- **Test Accuracy**: 95.4%
- **Training Accuracy**: 99.7%
- **Cross-Validation**: 96.8% ± 1.2%
- **Model Size**: ~150KB (SVM + MFCC extractor)
- **Inference Time**: <10ms per prediction

### Per-Digit Performance
All digits achieve >95% accuracy with balanced performance across the digit vocabulary.

### Audio Analysis
![Audio Features](audio_analysis.png)

The system processes audio through:
1. **Waveform**: Raw audio signal
2. **Spectrogram**: Frequency domain representation
3. **MFCC**: Mel-frequency cepstral coefficients
4. **Mel Spectrogram**: Perceptually-weighted frequency representation

## Training Instructions

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model
```bash
# Run training script
python train_model.py
```

This will:
- Load the Free Spoken Digit Dataset (FSDD)
- Extract MFCC features from audio files
- Train an SVM classifier
- Evaluate performance with cross-validation
- Save the trained model and feature extractor to `models/` directory

### 3. Run Live Recognition
```bash
# Start live digit recognition GUI
python live_digit_recognition.py
```

**Note**: On Windows Subsystem for Linux (WSL), run the live recognition directly on Windows Python for proper microphone access.

## File Structure
```
├── src/
│   ├── data/loader.py           # Dataset loading and preprocessing
│   ├── features/mfcc_extractor.py # MFCC feature extraction
│   ├── models/svm_classifier.py  # SVM classification model
│   └── inference/               # Real-time inference components
├── models/                      # Trained model files
├── train_model.py              # Training script
├── live_digit_recognition.py   # Live recognition GUI
└── requirements.txt            # Python dependencies
```

## Dependencies
- numpy, scipy, scikit-learn
- librosa (audio processing)
- sounddevice (microphone input)
- tkinter (GUI)
- matplotlib, seaborn (visualization)

## Demo Video

Watch the live digit recognition system in action:
[Live Demo Video](https://drive.google.com/file/d/1If18hOue1gAZjIL9Fma_Vwu1uHVOszpC/view?usp=sharing)

## Performance Characteristics
- **Lightweight**: Total model size <200KB
- **Fast**: Real-time inference on standard hardware
- **Accurate**: >95% recognition accuracy
- **Robust**: Works across different speakers and recording conditions