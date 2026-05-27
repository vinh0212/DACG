#!/usr/bin/env python3
# src/feature_selection/feature_selector.py

import logging
import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif, RFE, 
    SelectFromModel, VarianceThreshold
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

class FeatureSelector:
    """Feature selection methods for graph embeddings"""
    
    def __init__(self, X, y=None):
        """
        Initialize the feature selector
        
        Args:
            X (DataFrame): Features dataframe with graph_id as first column
            y (Series, optional): Target labels
        """
        self.X_original = X.copy()
        self.graph_ids = X['graph_id'].values if 'graph_id' in X.columns else None
        
        # Remove non-feature columns
        if 'graph_id' in X.columns:
            self.X = X.drop('graph_id', axis=1)
        else:
            self.X = X.copy()
            
        self.feature_names = self.X.columns.tolist()
        self.n_features = len(self.feature_names)
        
        logger.info(f"Feature selector initialized with {self.n_features} features")
        
        if y is not None:
            # Xử lý nhãn
            if isinstance(y[0], str):
                # Ánh xạ cố định: malicious -> 1, benign -> 0
                self.label_map = {'malicious': 1, 'benign': 0}
                self.y = np.array([self.label_map.get(label, i) for i, label in enumerate(np.unique(y)) 
                                for _ in range(np.sum(y == label))])
                
                # Log phân phối nhãn
                unique_classes, counts = np.unique(y, return_counts=True)
                logger.info(f"Target distribution: {dict(zip(unique_classes, counts))}")
                logger.info(f"Label mapping: {self.label_map}")
            else:
                self.y = y
                # Sử dụng bincount cho dữ liệu số
                logger.info(f"Target distribution: {np.bincount(y) if len(np.unique(y)) <= 10 else 'too many classes'}")
            
    def variance_threshold(self, threshold=0.0):
        """
        Remove features with low variance
        
        Args:
            threshold (float): Features with a variance lower than this will be removed
            
        Returns:
            DataFrame: Reduced feature set
        """
        selector = VarianceThreshold(threshold=threshold)
        X_reduced = selector.fit_transform(self.X)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = [self.feature_names[i] for i in selected_indices]
        
        logger.info(f"Variance threshold selection: kept {len(selected_features)}/{self.n_features} features")
        
        # Create new dataframe with selected features
        X_new = pd.DataFrame(X_reduced, columns=selected_features)
        if self.graph_ids is not None:
            X_new.insert(0, 'graph_id', self.graph_ids)
        
        return X_new, selected_features
    
    def univariate_selection(self, method='f_classif', k=None, percentile=None):
        """
        Univariate feature selection
        
        Args:
            method (str): 'f_classif' or 'mutual_info'
            k (int, optional): Number of top features to select
            percentile (int, optional): Percentile of top features to select
            
        Returns:
            DataFrame: Reduced feature set
        """
        if self.y is None:
            logger.error("Target labels (y) are required for univariate selection")
            return self.X_original, self.feature_names
            
        if k is None and percentile is None:
            k = min(self.n_features // 2, 100)  # Default: half of features or 100, whichever is smaller
            
        score_func = f_classif if method == 'f_classif' else mutual_info_classif
        
        if percentile is not None:
            selector = SelectKBest(score_func=score_func, k=int(self.n_features * percentile / 100))
        else:
            selector = SelectKBest(score_func=score_func, k=k)
            
        X_reduced = selector.fit_transform(self.X, self.y)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = [self.feature_names[i] for i in selected_indices]
        
        logger.info(f"Univariate selection ({method}): kept {len(selected_features)}/{self.n_features} features")
        
        # Create new dataframe with selected features
        X_new = pd.DataFrame(X_reduced, columns=selected_features)
        if self.graph_ids is not None:
            X_new.insert(0, 'graph_id', self.graph_ids)
        
        return X_new, selected_features
    
    def recursive_feature_elimination(self, estimator=None, n_features=None):
        """
        Recursive Feature Elimination
        
        Args:
            estimator: Estimator to use (default: RandomForestClassifier)
            n_features (int): Number of features to select
            
        Returns:
            DataFrame: Reduced feature set
        """
        if self.y is None:
            logger.error("Target labels (y) are required for RFE")
            return self.X_original, self.feature_names
            
        if estimator is None:
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            
        if n_features is None:
            n_features = min(self.n_features // 2, 100)  # Default: half of features or 100, whichever is smaller
            
        selector = RFE(estimator=estimator, n_features_to_select=n_features)
        X_reduced = selector.fit_transform(self.X, self.y)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = [self.feature_names[i] for i in selected_indices]
        
        logger.info(f"RFE selection: kept {len(selected_features)}/{self.n_features} features")
        
        # Create new dataframe with selected features
        X_new = pd.DataFrame(X_reduced, columns=selected_features)
        if self.graph_ids is not None:
            X_new.insert(0, 'graph_id', self.graph_ids)
        
        return X_new, selected_features
    
    def model_based_selection(self, estimator=None, threshold='mean'):
        """
        Model-based feature selection
        
        Args:
            estimator: Estimator to use (default: GradientBoostingClassifier)
            threshold (str or float): Threshold for feature importance
            
        Returns:
            DataFrame: Reduced feature set
        """
        if self.y is None:
            logger.error("Target labels (y) are required for model-based selection")
            return self.X_original, self.feature_names
            
        if estimator is None:
            estimator = GradientBoostingClassifier(n_estimators=100, random_state=42)
            
        selector = SelectFromModel(estimator=estimator, threshold=threshold)
        X_reduced = selector.fit_transform(self.X, self.y)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = [self.feature_names[i] for i in selected_indices]
        
        logger.info(f"Model-based selection: kept {len(selected_features)}/{self.n_features} features")
        
        # Create new dataframe with selected features
        X_new = pd.DataFrame(X_reduced, columns=selected_features)
        if self.graph_ids is not None:
            X_new.insert(0, 'graph_id', self.graph_ids)
        
        return X_new, selected_features
    
    def pca_selection(self, n_components=None, variance_threshold=0.95):
        """
        PCA-based dimensionality reduction
        
        Args:
            n_components (int, optional): Number of components
            variance_threshold (float): Target explained variance
            
        Returns:
            DataFrame: Transformed feature set
        """
        if n_components is None:
            n_components = min(self.n_features // 2, 100)  # Default: half of features or 100, whichever is smaller
            
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=n_components if n_components is not None else variance_threshold, 
                        svd_solver='full'))
        ])
        
        X_reduced = pipeline.fit_transform(self.X)
        
        # Get explained variance
        pca = pipeline.named_steps['pca']
        n_components_used = pca.n_components_
        explained_variance = np.sum(pca.explained_variance_ratio_)
        
        logger.info(f"PCA selection: using {n_components_used} components, explained variance: {explained_variance:.4f}")
        
        # Create new dataframe with PCA components
        new_features = [f'pca_{i}' for i in range(n_components_used)]
        X_new = pd.DataFrame(X_reduced, columns=new_features)
        if self.graph_ids is not None:
            X_new.insert(0, 'graph_id', self.graph_ids)
        
        return X_new, new_features

    def get_feature_importance(self, estimator=None):
        """
        Get feature importance from a model
        
        Args:
            estimator: Estimator to use (default: RandomForestClassifier)
            
        Returns:
            DataFrame: Feature importance values
        """
        if self.y is None:
            logger.error("Target labels (y) are required for feature importance")
            return None
            
        if estimator is None:
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            
        estimator.fit(self.X, self.y)
        
        # Get feature importance
        if hasattr(estimator, 'feature_importances_'):
            importance = estimator.feature_importances_
        else:
            logger.warning("Estimator doesn't have feature_importances_ attribute")
            return None
            
        # Create DataFrame with feature names and importance values
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        })
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df