import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score
from typing import Dict, Tuple, Optional
import os

class DigitSVMClassifier:
    def __init__(self, 
                 kernel: str = 'rbf',
                 C: float = 1.0,
                 gamma: str = 'scale',
                 random_state: int = 42):
        """
        SVM Classifier for digit recognition
        
        Args:
            kernel: SVM kernel type
            C: Regularization parameter
            gamma: Kernel coefficient
            random_state: Random state for reproducibility
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        self.model = None
        self.is_trained = False
        self.feature_names = None
        
    def create_model(self) -> SVC:
        """Create SVM model with current parameters"""
        return SVC(
            kernel=self.kernel,
            C=self.C,
            gamma=self.gamma,
            random_state=self.random_state,
            probability=True  # Enable probability predictions
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Train the SVM model"""
        print(f"Training SVM with {X_train.shape[0]} samples, {X_train.shape[1]} features")
        
        self.model = self.create_model()
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Calculate training accuracy
        train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        
        print(f"Training completed. Training accuracy: {train_accuracy:.4f}")
        
        return {
            'train_accuracy': train_accuracy,
            'n_support_vectors': self.model.n_support_.sum(),
            'support_vectors_per_class': self.model.n_support_
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Make probability predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate model performance"""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Calculate per-class accuracy
        per_class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
        
        print(f"Test accuracy: {accuracy:.4f}")
        print(f"Per-class accuracy: {per_class_accuracy}")
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'per_class_accuracy': per_class_accuracy,
            'predictions': y_pred,
            'probabilities': y_proba
        }
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict:
        """Perform cross-validation"""
        if not hasattr(self, 'model') or self.model is None:
            model = self.create_model()
        else:
            model = self.model
        
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        
        return {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores
        }
    
    def hyperparameter_search(self, X: np.ndarray, y: np.ndarray, 
                            param_grid: Optional[Dict] = None, 
                            cv: int = 3) -> Dict:
        """Perform hyperparameter search using GridSearchCV"""
        if param_grid is None:
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            }
        
        print("Starting hyperparameter search...")
        base_model = SVC(kernel=self.kernel, random_state=self.random_state, probability=True)
        grid_search = GridSearchCV(base_model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X, y)
        
        # Update model with best parameters
        self.C = grid_search.best_params_['C']
        self.gamma = grid_search.best_params_['gamma']
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def save_model(self, filepath: str):
        """Save trained model to file"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'kernel': self.kernel,
            'C': self.C,
            'gamma': self.gamma,
            'random_state': self.random_state,
            'feature_names': self.feature_names
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from file"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.kernel = model_data['kernel']
        self.C = model_data['C']
        self.gamma = model_data['gamma']
        self.random_state = model_data['random_state']
        self.feature_names = model_data.get('feature_names')
        self.is_trained = True
        
        print(f"Model loaded from {filepath}")
    
    def get_model_info(self) -> Dict:
        """Get information about the trained model"""
        if not self.is_trained:
            return {"status": "not_trained"}
        
        return {
            "status": "trained",
            "kernel": self.kernel,
            "C": self.C,
            "gamma": self.gamma,
            "n_support_vectors": self.model.n_support_.sum(),
            "support_vectors_per_class": self.model.n_support_.tolist(),
            "classes": self.model.classes_.tolist()
        }