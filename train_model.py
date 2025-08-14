#!/usr/bin/env python3
"""
FSDD Digit Classification - Phase 1
Train SVM model with MFCC features for spoken digit recognition
"""

import sys
import os
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data.loader import FSSDDataLoader
from features.mfcc_extractor import MFCCExtractor
from models.svm_classifier import DigitSVMClassifier

def main():
    print("=" * 60)
    print("FSDD Digit Classification - Phase 1 Training")
    print("=" * 60)
    
    # Initialize components
    print("\n1. Initializing components...")
    data_loader = FSSDDataLoader()
    mfcc_extractor = MFCCExtractor(n_mfcc=13)
    svm_classifier = DigitSVMClassifier()
    
    # Show dataset info
    print("\n2. Dataset Information:")
    dataset_info = data_loader.get_dataset_info()
    print(f"   Total files: {dataset_info['total_files']}")
    print(f"   Digits: {dataset_info['digits']}")
    print(f"   Speakers: {dataset_info['speakers']}")
    print(f"   Digit distribution: {dataset_info['digit_counts']}")
    
    # Load and split data
    print("\n3. Loading audio data...")
    X_train_audio, X_test_audio, y_train, y_test = data_loader.load_dataset_split()
    
    print(f"   Train set: {len(X_train_audio)} samples")
    print(f"   Test set: {len(X_test_audio)} samples")
    print(f"   Train labels distribution: {np.bincount(y_train.astype(int))}")
    print(f"   Test labels distribution: {np.bincount(y_test.astype(int))}")
    
    # Extract MFCC features
    print("\n4. Extracting MFCC features...")
    print("   Training set:")
    X_train_features = mfcc_extractor.fit_transform(X_train_audio)
    print(f"   Feature shape: {X_train_features.shape}")
    
    print("   Test set:")
    X_test_features = mfcc_extractor.transform(X_test_audio)
    print(f"   Feature shape: {X_test_features.shape}")
    
    # Feature statistics
    print(f"   Feature range: [{X_train_features.min():.3f}, {X_train_features.max():.3f}]")
    print(f"   Feature mean: {X_train_features.mean():.3f}")
    print(f"   Feature std: {X_train_features.std():.3f}")
    
    # Train SVM model
    print("\n5. Training SVM classifier...")
    train_results = svm_classifier.train(X_train_features, y_train)
    print(f"   Training accuracy: {train_results['train_accuracy']:.4f}")
    print(f"   Support vectors: {train_results['n_support_vectors']}")
    
    # Cross-validation
    print("\n6. Cross-validation on training set...")
    cv_results = svm_classifier.cross_validate(X_train_features, y_train, cv=5)
    print(f"   CV accuracy: {cv_results['cv_mean']:.4f} ± {cv_results['cv_std']:.4f}")
    print(f"   CV scores: {cv_results['cv_scores']}")
    
    # Evaluate on test set
    print("\n7. Evaluating on test set...")
    test_results = svm_classifier.evaluate(X_test_features, y_test)
    print(f"   Test accuracy: {test_results['accuracy']:.4f}")
    
    # Per-class results
    print("\n   Per-class accuracy:")
    for digit, acc in enumerate(test_results['per_class_accuracy']):
        print(f"   Digit {digit}: {acc:.4f}")
    
    # Save model
    print("\n8. Saving model...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, f"svm_model_{timestamp}.joblib")
    svm_classifier.save_model(model_path)
    
    # Save feature extractor
    import joblib
    extractor_path = os.path.join(model_dir, f"mfcc_extractor_{timestamp}.joblib")
    joblib.dump(mfcc_extractor, extractor_path)
    print(f"   MFCC extractor saved to {extractor_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - Phase 1 Summary")
    print("=" * 60)
    print(f"Dataset: {len(X_train_audio)} train, {len(X_test_audio)} test samples")
    print(f"Features: {X_train_features.shape[1]} MFCC features (13 mean + 13 std)")
    print(f"Model: SVM (kernel={svm_classifier.kernel}, C={svm_classifier.C})")
    print(f"Training accuracy: {train_results['train_accuracy']:.4f}")
    print(f"Cross-validation: {cv_results['cv_mean']:.4f} ± {cv_results['cv_std']:.4f}")
    print(f"Test accuracy: {test_results['accuracy']:.4f}")
    print(f"Model saved: {model_path}")
    print(f"Extractor saved: {extractor_path}")
    print("=" * 60)
    
    return {
        'model_path': model_path,
        'extractor_path': extractor_path,
        'test_accuracy': test_results['accuracy'],
        'cv_accuracy': cv_results['cv_mean'],
        'train_accuracy': train_results['train_accuracy']
    }

if __name__ == "__main__":
    results = main()