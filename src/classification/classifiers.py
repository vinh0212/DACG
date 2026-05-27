#!/usr/bin/env python3
# src/classification/classifiers.py

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import RFECV, SelectKBest, f_classif, mutual_info_classif, VarianceThreshold
from xgboost import XGBClassifier
import joblib

logger = logging.getLogger(__name__)

class MalwareClassifier:
    """Malware classifier for APK files based on graph embeddings extracted from DACG"""
    
    def __init__(self, X=None, y=None, test_size=0.2, random_state=42):
        """
        Initialize the classifier
        
        Args:
            X (DataFrame): Features dataframe
            y (Series, optional): Target labels
            test_size (float): Test set proportion
            random_state (int): Random seed
        """
        self.random_state = random_state
        self.test_size = test_size
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.models = {}
        self.selected_features_by_model = {}  # Store selected features for each model
        
        if X is not None and y is not None:
            self.load_data(X, y)
        else:
            self.X = None
            self.y = None
            self.X_train = None
            self.X_test = None
            self.y_train = None
            self.y_test = None
            
        logger.info("Malware classifier initialized")
        
    def load_data(self, X, y):
        """
        Load data for training/testing
        
        Args:
            X (DataFrame): Features dataframe
            y (Series): Target labels
        """
        # Store original X and y
        self.X = X.copy()
        
        # Extract graph_ids if present
        if 'graph_id' in X.columns:
            self.graph_ids = X['graph_id'].values
            X = X.drop('graph_id', axis=1)
        else:
            self.graph_ids = None
            
        # Encode target labels
        self.y = self.label_encoder.fit_transform(y)
        self.classes = self.label_encoder.classes_
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, self.y, test_size=self.test_size, random_state=self.random_state, stratify=self.y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        logger.info(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Classes: {self.label_encoder.classes_}")
        logger.info(f"Class distribution: {np.bincount(self.y)}")
        logger.info(f"Training set: {self.X_train.shape[0]} samples, Test set: {self.X_test.shape[0]} samples")

    def load_from_graph2vec(self, graph2vec_features_path, labels_path):
        """
        Load data from Graph2Vec features extracted from DACG
        
        Args:
            graph2vec_features_path (str): Path to Graph2Vec features CSV
            labels_path (str): Path to labels CSV
            
        Returns:
            self: For method chaining
        """
        try:
            # Load Graph2Vec features
            features_df = pd.read_csv(graph2vec_features_path)
            logger.info(f"Loaded Graph2Vec features: {features_df.shape[0]} samples, {features_df.shape[1]} dimensions")
            
            # Load labels
            labels_df = pd.read_csv(labels_path)
            logger.info(f"Loaded labels: {labels_df.shape[0]} samples")
            
            # Merge data
            if 'graph_id' in features_df.columns and 'graph_id' in labels_df.columns:
                merged_df = pd.merge(features_df, labels_df, on='graph_id')
                logger.info(f"Merged data: {merged_df.shape[0]} samples")
            else:
                # If no graph_id, assume the order is the same
                merged_df = features_df.copy()
                merged_df['label'] = labels_df['label'] if 'label' in labels_df.columns else labels_df.iloc[:, 0]
                logger.info("No graph_id found, assuming features and labels are in same order")
            
            # Extract features and labels
            X = merged_df.drop(['label'], axis=1)
            if 'graph_id' in X.columns:
                # Keep graph_id for reference but don't use for training
                self.graph_ids = X['graph_id'].values
            else:
                self.graph_ids = None
                
            y = merged_df['label']
            
            # Load data
            self.load_data(X, y)
            
            return self
        except Exception as e:
            logger.error(f"Error loading Graph2Vec features: {e}")
            raise
        
    def create_model(self, model_type='random_forest', params=None):
        """
        Create a model instance
        
        Args:
            model_type (str): Type of model ('random_forest', 'svm', 'xgboost', 'gbm', 'knn', 'mlp')
            params (dict, optional): Model parameters
            
        Returns:
            object: Model instance
        """
        if params is None:
            params = {}
            
        if model_type == 'random_forest':
            default_params = {
                'n_estimators': 100,
                'max_depth': None,
                'min_samples_split': 2,
                'random_state': self.random_state
            }
            default_params.update(params)
            model = RandomForestClassifier(**default_params)
            
        elif model_type == 'svm':
            default_params = {
                'C': 1.0,
                'kernel': 'rbf',
                'probability': True,
                'random_state': self.random_state
            }
            default_params.update(params)
            model = SVC(**default_params)
            
        elif model_type == 'xgboost':
            default_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': self.random_state
            }
            default_params.update(params)
            model = XGBClassifier(**default_params)
            
        elif model_type == 'gbm':
            default_params = {
                'n_estimators': 100,
                'max_depth': 3,
                'learning_rate': 0.1,
                'random_state': self.random_state
            }
            default_params.update(params)
            model = GradientBoostingClassifier(**default_params)
            
        elif model_type == 'knn':
            default_params = {
                'n_neighbors': 5,
                'weights': 'uniform'
            }
            default_params.update(params)
            model = KNeighborsClassifier(**default_params)
            
        elif model_type == 'mlp':
            default_params = {
                'hidden_layer_sizes': (100,),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001,
                'max_iter': 200,
                'random_state': self.random_state
            }
            default_params.update(params)
            model = MLPClassifier(**default_params)
            
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        return model
        
    def select_features(self, method='exhaustive', n_features=None, scoring='accuracy', criteria='feature_importance'):
        """
        Perform feature selection
        
        Args:
            method (str): Feature selection method ('exhaustive', 'variance', 'univariate', 'rfe', 'model_based')
            n_features (int, optional): Number of features to select
            scoring (str): Scoring metric for feature selection
            criteria (str): Criteria for model-based selection ('feature_importance', 'weight', 'coefficient')
            
        Returns:
            self: For method chaining
        """
        if self.X is None:
            logger.error("No data loaded for feature selection")
            return self
            
        # Feature names
        if isinstance(self.X, pd.DataFrame):
            feature_names = self.X.columns
        else:
            feature_names = [f"x{i}" for i in range(self.X.shape[1])]
            
        # Store results for different methods
        selection_results = {}
        
        if method == 'exhaustive':
            # For each model, find the optimal features
            for model_type in ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbm']:
                model = self.create_model(model_type)
                
                # Create selector
                selector = RFECV(
                    estimator=model, 
                    step=1, 
                    cv=5, 
                    scoring=scoring,
                    min_features_to_select=min(10, len(feature_names))
                )
                
                # Fit selector
                selector.fit(self.X, self.y)
                
                # Get selected features
                selected_indices = selector.support_
                selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_indices[i]]
                
                logger.info(f"Selected {len(selected_features)} features for {model_type}")
                selection_results[model_type] = {
                    'features': selected_features,
                    'cv_scores': selector.cv_results_
                }
                
        elif method == 'variance':
            # Variance threshold
            selector = VarianceThreshold(threshold=0.0)
            selector.fit(self.X)
            
            # Get selected features
            selected_indices = selector.get_support()
            selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_indices[i]]
            
            logger.info(f"Variance threshold selected {len(selected_features)} features")
            
            # Store for all models
            for model_type in ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbm']:
                selection_results[model_type] = {
                    'features': selected_features
                }
                
        elif method == 'univariate':
            # Determine number of features to select
            if n_features is None:
                n_features = min(len(feature_names) // 2, 50)
                
            # F-score or mutual information
            selector = SelectKBest(score_func=f_classif, k=n_features)
            selector.fit(self.X, self.y)
            
            # Get selected features
            selected_indices = selector.get_support()
            selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_indices[i]]
            
            logger.info(f"Univariate selection selected {len(selected_features)} features")
            
            # Store for all models
            for model_type in ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbm']:
                selection_results[model_type] = {
                    'features': selected_features
                }
                
        elif method == 'rfe':
            # Recursive feature elimination for each model
            for model_type in ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbm']:
                model = self.create_model(model_type)
                
                # Determine number of features to select
                if n_features is None:
                    n_features = min(len(feature_names) // 2, 50)
                
                # Create selector
                selector = RFECV(
                    estimator=model, 
                    step=1, 
                    cv=5, 
                    scoring=scoring,
                    min_features_to_select=min(n_features, len(feature_names))
                )
                
                # Fit selector
                selector.fit(self.X, self.y)
                
                # Get selected features
                selected_indices = selector.support_
                selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_indices[i]]
                
                logger.info(f"RFE selected {len(selected_features)} features for {model_type}")
                selection_results[model_type] = {
                    'features': selected_features,
                    'cv_scores': selector.cv_results_
                }
                
        elif method == 'model_based':
            # Model-based feature selection
            for model_type in ['random_forest', 'gbm', 'xgboost']:
                # These models have feature_importance_ attribute
                model = self.create_model(model_type)
                model.fit(self.X, self.y)
                
                # Get feature importances
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    
                    # Sort features by importance
                    indices = np.argsort(importances)[::-1]
                    
                    # Determine number of features to select
                    if n_features is None:
                        # Select features with importance > mean
                        mean_importance = np.mean(importances)
                        selected_indices = [i for i in range(len(importances)) if importances[i] > mean_importance]
                    else:
                        selected_indices = indices[:n_features]
                    
                    # Get selected features
                    selected_features = [feature_names[i] for i in selected_indices]
                    
                    logger.info(f"Model-based selection selected {len(selected_features)} features for {model_type}")
                    selection_results[model_type] = {
                        'features': selected_features,
                        'importances': importances
                    }
                else:
                    logger.warning(f"Model {model_type} does not have feature_importances_ attribute")
        
        # Store selected features for each model
        for model_type, result in selection_results.items():
            self.selected_features_by_model[model_type] = result['features']
            
        return self
        
    def save_selected_features(self, output_dir='./selected_features'):
        """
        Save selected features for each model
        
        Args:
            output_dir (str): Directory to save selected features
            
        Returns:
            dict: Paths to saved feature files
        """
        os.makedirs(output_dir, exist_ok=True)
        paths = {}
        
        for model_type, features in self.selected_features_by_model.items():
            output_path = os.path.join(output_dir, f"{model_type}_features.csv")
            pd.DataFrame({'feature': features}).to_csv(output_path, index=False)
            paths[model_type] = output_path
            logger.info(f"Saved {len(features)} selected features for {model_type} to {output_path}")
            
        return paths
    
    def load_selected_features(self, model_type=None, features_path=None, features_dir=None):
        """
        Load selected features for models
        
        Args:
            model_type (str, optional): Type of model to load features for
            features_path (str, optional): Path to features CSV for specific model
            features_dir (str, optional): Directory containing feature CSVs for all models
            
        Returns:
            self: For method chaining
        """
        if features_path and model_type:
            # Load features for specific model
            try:
                features_df = pd.read_csv(features_path)
                self.selected_features_by_model[model_type] = features_df['feature'].tolist()
                logger.info(f"Loaded {len(self.selected_features_by_model[model_type])} features for {model_type}")
            except Exception as e:
                logger.error(f"Error loading features for {model_type}: {e}")
        
        elif features_dir:
            # Load features for all models
            for model_type in ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbm', 'xgboost']:
                features_path = os.path.join(features_dir, f"{model_type}_features.csv")
                if os.path.exists(features_path):
                    try:
                        features_df = pd.read_csv(features_path)
                        self.selected_features_by_model[model_type] = features_df['feature'].tolist()
                        logger.info(f"Loaded {len(self.selected_features_by_model[model_type])} features for {model_type}")
                    except Exception as e:
                        logger.error(f"Error loading features for {model_type}: {e}")
        
        return self
        
    def train(self, model_type='random_forest', params=None, tune_hyperparams=False, use_selected_features=True):
        """
        Train a model
        
        Args:
            model_type (str): Type of model
            params (dict, optional): Model parameters
            tune_hyperparams (bool): Whether to tune hyperparameters
            use_selected_features (bool): Whether to use selected features
            
        Returns:
            self: For method chaining
        """
        if self.X_train is None or self.y_train is None:
            logger.error("No training data loaded")
            return self
            
        logger.info(f"Training {model_type} model")
        
        # Use selected features if available
        X_train = self.X_train
        X_test = self.X_test
        
        if use_selected_features and model_type in self.selected_features_by_model:
            selected_features = self.selected_features_by_model[model_type]
            logger.info(f"Using {len(selected_features)} selected features for {model_type}")
            
            # Ensure features exist in the data
            existing_features = [f for f in selected_features if f in self.X_train.columns]
            if len(existing_features) < len(selected_features):
                logger.warning(f"Only {len(existing_features)}/{len(selected_features)} selected features found in data")
                
            if len(existing_features) > 0:
                X_train = self.X_train[existing_features]
                X_test = self.X_test[existing_features]
            else:
                logger.warning("No selected features found in data, using all features")
        
        model = self.create_model(model_type, params)
        
        if tune_hyperparams:
            logger.info("Tuning hyperparameters")
            model = self.tune_hyperparameters(model_type, model, X_train)
            
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store scaled data for later use
        self.X_train_scaled = X_train_scaled
        self.X_test_scaled = X_test_scaled
        
        # Train model
        model.fit(X_train_scaled, self.y_train)
        
        # Store model
        self.models[model_type] = model
        
        # Evaluate model
        train_score = model.score(X_train_scaled, self.y_train)
        test_score = model.score(X_test_scaled, self.y_test)
        
        logger.info(f"Model trained: Train accuracy: {train_score:.4f}, Test accuracy: {test_score:.4f}")
        
        return self
        
    def tune_hyperparameters(self, model_type, model, X=None):
        """
        Tune hyperparameters for a model
        
        Args:
            model_type (str): Type of model
            model: Model instance
            X (DataFrame, optional): Features to use for tuning
            
        Returns:
            object: Tuned model
        """
        # Use provided X or self.X_train
        X_for_tuning = X if X is not None else self.X_train
        
        # Define parameter grid based on model type
        if model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif model_type == 'svm':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.1, 0.01],
                'kernel': ['rbf', 'linear', 'poly']
            }
        elif model_type in ['xgboost', 'gbm']:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2]
            }
        elif model_type == 'knn':
            param_grid = {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'p': [1, 2]
            }
        elif model_type == 'mlp':
            param_grid = {
                'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        else:
            logger.warning(f"No parameter grid defined for model type: {model_type}")
            return model
            
        # Use grid search with cross-validation
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        # Scale features for tuning
        X_scaled = self.scaler.transform(X_for_tuning)
        
        # Fit grid search
        grid_search.fit(X_scaled, self.y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
        
    def evaluate(self, model_type='random_forest'):
        """
        Evaluate a trained model
        
        Args:
            model_type (str): Type of model
            
        Returns:
            dict: Evaluation metrics
        """
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return None
            
        model = self.models[model_type]
        
        # Make predictions
        y_pred = model.predict(self.X_test_scaled)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred, average='weighted'),
            'recall': precision_score(self.y_test, y_pred, average='weighted'),
            'f1': f1_score(self.y_test, y_pred, average='weighted')
        }
        
        # TPR and FPR for binary classification
        if len(self.classes) == 2:
            tn, fp, fn, tp = confusion_matrix(self.y_test, y_pred).ravel()
            metrics['tpr'] = tp / (tp + fn)  # True Positive Rate (Recall)
            metrics['fpr'] = fp / (fp + tn)  # False Positive Rate
        
        # Classification report
        report = classification_report(self.y_test, y_pred, target_names=self.classes)
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        logger.info(f"Evaluation metrics for {model_type}:")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1']:.4f}")
        if 'tpr' in metrics:
            logger.info(f"TPR: {metrics['tpr']:.4f}")
            logger.info(f"FPR: {metrics['fpr']:.4f}")
        logger.info(f"\nClassification Report:\n{report}")
        
        return metrics, report, cm
        
    def cross_validate(self, model_type='random_forest', cv=5, scoring='accuracy', use_selected_features=True):
        """
        Perform cross-validation
        
        Args:
            model_type (str): Type of model
            cv (int): Number of cross-validation folds
            scoring (str): Scoring metric
            use_selected_features (bool): Whether to use selected features
            
        Returns:
            array: Cross-validation scores
        """
        if self.X is None or self.y is None:
            logger.error("No data loaded")
            return None
            
        # Use selected features if available
        X = self.X
        
        if use_selected_features and model_type in self.selected_features_by_model:
            selected_features = self.selected_features_by_model[model_type]
            logger.info(f"Using {len(selected_features)} selected features for cross-validation")
            
            # Ensure features exist in the data
            existing_features = [f for f in selected_features if f in self.X.columns]
            if len(existing_features) < len(selected_features):
                logger.warning(f"Only {len(existing_features)}/{len(selected_features)} selected features found in data")
                
            if len(existing_features) > 0:
                X = self.X[existing_features]
            else:
                logger.warning("No selected features found in data, using all features")
            
        model = self.create_model(model_type)
        
        # Create pipeline with scaling
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        
        # Perform cross-validation
        cv_scores = cross_val_score(pipeline, X, self.y, cv=cv, scoring=scoring)
        
        logger.info(f"Cross-validation scores ({cv} folds): {cv_scores}")
        logger.info(f"Mean CV score: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        return cv_scores
        
    def plot_confusion_matrix(self, model_type='random_forest', output_path=None):
        """
        Plot confusion matrix
        
        Args:
            model_type (str): Type of model
            output_path (str, optional): Path to save plot
            
        Returns:
            None
        """
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return
            
        model = self.models[model_type]
        
        # Make predictions
        y_pred = model.predict(self.X_test_scaled)
        
        # Calculate confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Plot
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {model_type}')
        plt.colorbar()
        
        tick_marks = np.arange(len(self.classes))
        plt.xticks(tick_marks, self.classes, rotation=45)
        plt.yticks(tick_marks, self.classes)
        
        # Add text annotations
        thresh = cm.max() / 2
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path)
            logger.info(f"Confusion matrix saved to {output_path}")
        
        plt.show()
        
    def plot_roc_curve(self, model_type='random_forest', output_path=None):
        """
        Plot ROC curve
        
        Args:
            model_type (str): Type of model
            output_path (str, optional): Path to save plot
            
        Returns:
            None
        """
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return
            
        model = self.models[model_type]
        
        if not hasattr(model, 'predict_proba'):
            logger.error(f"Model '{model_type}' does not support probability predictions")
            return
            
        # Calculate ROC curve
        y_score = model.predict_proba(self.X_test_scaled)
        n_classes = len(self.classes)
        
        # Plot ROC curve for each class
        plt.figure(figsize=(10, 8))
        
        if n_classes == 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(self.y_test, y_score[:, 1])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
        else:
            # Multiclass classification
            for i in range(n_classes):
                # One-vs-rest ROC
                fpr, tpr, _ = roc_curve((self.y_test == i).astype(int), y_score[:, i])
                roc_auc = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, lw=2,
                        label=f'ROC curve for {self.classes[i]} (AUC = {roc_auc:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_type}')
        plt.legend(loc="lower right")
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path)
            logger.info(f"ROC curve saved to {output_path}")
            
        plt.show()
        
    def predict(self, X, model_type=None):
        """
        Make predictions on new data
        
        Args:
            X (DataFrame): Features dataframe
            model_type (str, optional): Type of model
            
        Returns:
            array: Predictions
        """
        # Use provided model_type or the loaded/stored one
        if model_type is None:
            model_type = getattr(self, 'model_type', 'random_forest')
            
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return None
            
        model = self.models[model_type]
        
        # Extract graph_ids if present
        graph_ids = None
        if isinstance(X, pd.DataFrame) and 'graph_id' in X.columns:
            graph_ids = X['graph_id'].values
            X = X.drop('graph_id', axis=1)
        
        # Check if model expects specific number of features
        n_features_model = getattr(model, 'n_features_in_', None)
        
        # Use selected features if available
        selected_features = None
        if model_type in self.selected_features_by_model:
            selected_features = self.selected_features_by_model[model_type]
            logger.info(f"Using {len(selected_features)} selected features for prediction")
            
            # Check if selected features exist in input data
            if isinstance(X, pd.DataFrame) and selected_features:
                existing_features = [f for f in selected_features if f in X.columns]
                if len(existing_features) == len(selected_features):
                    X = X[existing_features]
                    logger.info(f"Selected all {len(existing_features)} features successfully")
                else:
                    logger.warning(f"Only found {len(existing_features)}/{len(selected_features)} selected features in input")
                    # If we can't find all features, use what we have
                    if n_features_model and X.shape[1] != n_features_model:
                        logger.warning(f"Input has {X.shape[1]} features but model expects {n_features_model}")
                        # If there's a mismatch, take first n_features_model columns
                        if X.shape[1] > n_features_model:
                            logger.info(f"Taking first {n_features_model} features")
                            if isinstance(X, pd.DataFrame):
                                X = X.iloc[:, :n_features_model]
                            else:
                                X = X[:, :n_features_model]
        
        # Scale features if scaler is available
        if hasattr(self, 'scaler') and self.scaler is not None:
            try:
                X_scaled = self.scaler.transform(X)
            except Exception as e:
                logger.warning(f"Error scaling features: {e}. Using unscaled features.")
                X_scaled = X
        else:
            X_scaled = X
        
        # Make predictions
        try:
            y_pred = model.predict(X_scaled)
            
            # Convert to original labels if label_encoder is available
            if hasattr(self, 'label_encoder') and self.label_encoder is not None:
                try:
                    y_pred_labels = self.label_encoder.inverse_transform(y_pred)
                except:
                    logger.warning("Error transforming labels. Using raw predictions.")
                    y_pred_labels = ["malicious" if p == 1 else "benign" for p in y_pred]
            else:
                y_pred_labels = ["malicious" if p == 1 else "benign" for p in y_pred]
                
            return y_pred_labels
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            return ["error"] * len(X)
        
    def predict_proba(self, X, model_type=None):
        """
        Make probability predictions on new data
        
        Args:
            X (DataFrame): Features dataframe
            model_type (str, optional): Type of model
            
        Returns:
            array: Prediction probabilities
        """
        # Use provided model_type or the loaded/stored one
        if model_type is None:
            model_type = getattr(self, 'model_type', 'random_forest')
            
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return None
            
        model = self.models[model_type]
        
        if not hasattr(model, 'predict_proba'):
            logger.error(f"Model '{model_type}' does not support probability predictions")
            return None
        
        # Extract graph_ids if present
        if isinstance(X, pd.DataFrame) and 'graph_id' in X.columns:
            X = X.drop('graph_id', axis=1)
            
        # Check if model expects specific number of features
        n_features_model = getattr(model, 'n_features_in_', None)
        
        # Use selected features if available
        if model_type in self.selected_features_by_model:
            selected_features = self.selected_features_by_model[model_type]
            
            # Ensure features exist in the data
            if isinstance(X, pd.DataFrame) and selected_features:
                existing_features = [f for f in selected_features if f in X.columns]
                if len(existing_features) == len(selected_features):
                    X = X[existing_features]
                else:
                    logger.warning(f"Only found {len(existing_features)}/{len(selected_features)} selected features")
                    # If we can't find all features, use what we have
                    if n_features_model and X.shape[1] != n_features_model:
                        logger.warning(f"Input has {X.shape[1]} features but model expects {n_features_model}")
                        # If there's a mismatch, take first n_features_model columns
                        if X.shape[1] > n_features_model:
                            logger.info(f"Taking first {n_features_model} features")
                            if isinstance(X, pd.DataFrame):
                                X = X.iloc[:, :n_features_model]
                            else:
                                X = X[:, :n_features_model]
        
        # Scale features if scaler is available
        if hasattr(self, 'scaler') and self.scaler is not None:
            try:
                X_scaled = self.scaler.transform(X)
            except Exception as e:
                logger.warning(f"Error scaling features: {e}. Using unscaled features.")
                X_scaled = X
        else:
            X_scaled = X
        
        # Make probability predictions
        try:
            y_proba = model.predict_proba(X_scaled)
            return y_proba
        except Exception as e:
            logger.error(f"Error making probability predictions: {e}")
            return None
    
    def get_feature_importance(self, model_type='random_forest'):
        """
        Get feature importance for a trained model
        
        Args:
            model_type (str): Type of model
            
        Returns:
            DataFrame: Feature importance values
        """
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return None
            
        model = self.models[model_type]
        
        # Check if model has feature_importances_ attribute
        if not hasattr(model, 'feature_importances_'):
            logger.error(f"Model '{model_type}' does not support feature importance")
            return None
            
        # Get feature names
        if isinstance(self.X_train, pd.DataFrame):
            feature_names = self.X_train.columns
        else:
            feature_names = [f"x{i}" for i in range(self.X_train.shape[1])]
            
        # Create DataFrame with feature names and importance values
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        })
        
        # Sort by importance (descending)
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df
        
    def save_model(self, model_type='random_forest', output_path=None):
        """
        Save a trained model
        
        Args:
            model_type (str): Type of model
            output_path (str, optional): Path to save model
            
        Returns:
            str: Path to saved model
        """
        if model_type not in self.models:
            logger.error(f"Model '{model_type}' not trained")
            return None
            
        if output_path is None:
            output_path = f"./models/{model_type}_model.pkl"
            
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save model, scaler, and label encoder
        save_dict = {
            'model': self.models[model_type],
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'classes': self.classes,
            'model_type': model_type,
            'selected_features': self.selected_features_by_model.get(model_type, [])
        }
        
        joblib.dump(save_dict, output_path)
        logger.info(f"Model saved to {output_path}")
        
        return output_path
        
    def load_model(self, model_path):
        """
        Load a trained model
        
        Args:
            model_path (str): Path to the model file
        """
        try:
            model_data = joblib.load(model_path)
            
            # Check if model_data is a dictionary (saved with context) or direct model
            if isinstance(model_data, dict):
                model = model_data.get('model')
                self.scaler = model_data.get('scaler', StandardScaler())
                self.label_encoder = model_data.get('label_encoder', LabelEncoder())
                self.classes = model_data.get('classes', ['benign', 'malicious'])
                model_type = model_data.get('model_type', 'unknown')
                self.selected_features_by_model = {
                    model_type: model_data.get('selected_features', [])
                }
            else:
                # Direct model without context
                model = model_data
                self.classes = ['benign', 'malicious']  # Default classes
                model_type = 'unknown'
                
            # Extract model type from filename if not present
            if model_type == 'unknown':
                filename = os.path.basename(model_path)
                for mt in ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbr']:
                    if mt in filename:
                        model_type = mt
                        break
            
            # Initialize models dictionary if it doesn't exist
            if not hasattr(self, 'models'):
                self.models = {}
            
            # Store model in models dictionary
            self.models[model_type] = model
            
            # Store model type
            self.model_type = model_type
            
            logger.info(f"Model loaded: {model_type}")
            
        except Exception as e:
            raise Exception(f"Error loading model: {str(e)}")