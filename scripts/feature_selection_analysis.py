#!/usr/bin/env python3
# scripts/feature_selection_analysis.py

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_selection.feature_selector import FeatureSelector
from src.utils.logger import setup_logger

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Analyze and select features from graph embeddings',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input options
    parser.add_argument('--vectors',
                      required=True,
                      help='Path to vectors CSV file')
    
    parser.add_argument('--labels',
                      required=True,
                      help='Path to labels CSV file')
    
    # Output options
    parser.add_argument('--output-dir',
                      default='./feature_analysis',
                      help='Directory to save analysis results')
    
    # Analysis options
    parser.add_argument('--feature-importance',
                      action='store_true',
                      help='Calculate feature importance')
    
    parser.add_argument('--correlation',
                      action='store_true',
                      help='Calculate feature correlation')
    
    parser.add_argument('--pca',
                      action='store_true',
                      help='Perform PCA analysis')
    
    parser.add_argument('--tsne',
                      action='store_true',
                      help='Perform t-SNE visualization')
    
    # Feature selection options
    parser.add_argument('--select-method',
                      choices=['none', 'variance', 'univariate', 'rfe', 'model', 'pca'],
                      default='none',
                      help='Feature selection method')
    
    parser.add_argument('--n-features',
                      type=int,
                      default=50,
                      help='Number of features to select')
    
    parser.add_argument('--output-vectors',
                      help='Path to save selected feature vectors')
    
    # Other options
    parser.add_argument('--log-level',
                      choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                      default='INFO',
                      help='Logging level')
    
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Set up output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set up logging
    log_file = os.path.join(args.output_dir, 'feature_analysis.log')
    logger = setup_logger(log_file, level=args.log_level)
    
    logger.info("=== Starting Feature Analysis ===")
    
    # Load data
    try:
        vectors_df = pd.read_csv(args.vectors)
        labels_df = pd.read_csv(args.labels)
        
        logger.info(f"Loaded vectors: {vectors_df.shape[0]} samples, {vectors_df.shape[1]-1 if 'graph_id' in vectors_df.columns else vectors_df.shape[1]} features")
        logger.info(f"Loaded labels: {labels_df.shape[0]} samples")
        
        # Merge data
        data = pd.merge(vectors_df, labels_df, on='graph_id')
        logger.info(f"Merged data: {data.shape[0]} samples")
        
        # Extract features and labels
        X = vectors_df
        y = labels_df['label'].values
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return
    
    # Initialize feature selector
    selector = FeatureSelector(X, y)
    
    # Feature importance analysis
    if args.feature_importance:
        logger.info("\n=== Feature Importance Analysis ===")
        
        importance_df = selector.get_feature_importance()
        
        if importance_df is not None:
            # Save feature importance
            importance_path = os.path.join(args.output_dir, 'feature_importance.csv')
            importance_df.to_csv(importance_path, index=False)
            
            # Plot feature importance
            plt.figure(figsize=(12, 8))
            sns.barplot(x='importance', y='feature', data=importance_df.head(30))
            plt.title('Top 30 Feature Importance')
            plt.tight_layout()
            
            plt.savefig(os.path.join(args.output_dir, 'feature_importance.png'))
            logger.info(f"Feature importance saved to {importance_path}")
    
    # Correlation analysis
    if args.correlation:
        logger.info("\n=== Correlation Analysis ===")
        
        # Calculate correlation matrix
        if 'graph_id' in X.columns:
            X_corr = X.drop('graph_id', axis=1)
        else:
            X_corr = X.copy()
            
        if X_corr.shape[1] > 100:
            logger.info("Too many features for correlation matrix visualization. Selecting top 100 features.")
            if importance_df is not None:
                top_features = importance_df['feature'].values[:100]
                X_corr = X_corr[top_features]
        
        corr_matrix = X_corr.corr()
        
        # Save correlation matrix
        corr_path = os.path.join(args.output_dir, 'correlation_matrix.csv')
        corr_matrix.to_csv(corr_path)
        
        # Plot correlation matrix
        plt.figure(figsize=(16, 14))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0,
                    square=True, linewidths=.5, annot=False, fmt='.2f')
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        
        plt.savefig(os.path.join(args.output_dir, 'correlation_matrix.png'))
        logger.info(f"Correlation matrix saved to {corr_path}")
    
    # PCA analysis
    if args.pca:
        logger.info("\n=== PCA Analysis ===")
        
        # Extract features for PCA
        if 'graph_id' in X.columns:
            X_pca = X.drop('graph_id', axis=1).values
        else:
            X_pca = X.values
        
        # Perform PCA
        pca = PCA()
        X_pca_transformed = pca.fit_transform(X_pca)
        
        # Calculate explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        # Save explained variance
        variance_df = pd.DataFrame({
            'component': np.arange(1, len(explained_variance) + 1),
            'explained_variance': explained_variance,
            'cumulative_variance': cumulative_variance
        })
        
        variance_path = os.path.join(args.output_dir, 'pca_variance.csv')
        variance_df.to_csv(variance_path, index=False)
        
        # Plot explained variance
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.bar(range(1, len(explained_variance) + 1), explained_variance)
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Explained Variance by Component')
        
        plt.subplot(1, 2, 2)
        plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o')
        plt.axhline(y=0.9, color='r', linestyle='-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Explained Variance')
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, 'pca_variance.png'))
        
        # Determine optimal number of components for 90% variance
        optimal_components = np.where(cumulative_variance >= 0.9)[0][0] + 1
        logger.info(f"Number of components for 90% variance: {optimal_components}")
        
        # Plot first two principal components
        plt.figure(figsize=(10, 8))
        
        if len(np.unique(y)) <= 10:  # Only plot if number of classes is reasonable
            scatter = plt.scatter(X_pca_transformed[:, 0], X_pca_transformed[:, 1], c=pd.factorize(y)[0], cmap='viridis', alpha=0.7)
            plt.legend(handles=scatter.legend_elements()[0], labels=np.unique(y))
        else:
            plt.scatter(X_pca_transformed[:, 0], X_pca_transformed[:, 1], alpha=0.7)
            
        plt.xlabel(f'PC1 ({explained_variance[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({explained_variance[1]:.2%} variance)')
        plt.title('First Two Principal Components')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(args.output_dir, 'pca_components.png'))
        logger.info(f"PCA analysis saved to {args.output_dir}")
    
    # t-SNE visualization
    if args.tsne:
        logger.info("\n=== t-SNE Visualization ===")
        
        # Extract features for t-SNE
        if 'graph_id' in X.columns:
            X_tsne = X.drop('graph_id', axis=1).values
        else:
            X_tsne = X.values
            
        # Perform t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        X_tsne_transformed = tsne.fit_transform(X_tsne)
        
        # Save t-SNE coordinates
        tsne_df = pd.DataFrame({
            'x': X_tsne_transformed[:, 0],
            'y': X_tsne_transformed[:, 1],
            'label': y
        })
        
        tsne_path = os.path.join(args.output_dir, 'tsne_coordinates.csv')
        tsne_df.to_csv(tsne_path, index=False)
        
        # Plot t-SNE
        plt.figure(figsize=(10, 8))
        
        if len(np.unique(y)) <= 10:  # Only plot with colors if number of classes is reasonable
            scatter = plt.scatter(X_tsne_transformed[:, 0], X_tsne_transformed[:, 1], c=pd.factorize(y)[0], cmap='viridis', alpha=0.7)
            plt.legend(handles=scatter.legend_elements()[0], labels=np.unique(y))
        else:
            plt.scatter(X_tsne_transformed[:, 0], X_tsne_transformed[:, 1], alpha=0.7)
            
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.title('t-SNE Visualization')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(args.output_dir, 'tsne_visualization.png'))
        logger.info(f"t-SNE visualization saved to {args.output_dir}")
    
    # Feature selection
    if args.select_method != 'none':
        logger.info(f"\n=== Feature Selection: {args.select_method} ===")
        
        if args.select_method == 'variance':
            X_reduced, selected_features = selector.variance_threshold()
        elif args.select_method == 'univariate':
            X_reduced, selected_features = selector.univariate_selection(k=args.n_features)
        elif args.select_method == 'rfe':
            X_reduced, selected_features = selector.recursive_feature_elimination(n_features=args.n_features)
        elif args.select_method == 'model':
            X_reduced, selected_features = selector.model_based_selection()
        elif args.select_method == 'pca':
            X_reduced, selected_features = selector.pca_selection(n_components=args.n_features)
            
        # Save selected features
        feature_path = os.path.join(args.output_dir, 'selected_features.csv')
        pd.DataFrame({'feature': selected_features}).to_csv(feature_path, index=False)
        
        # Save reduced vectors
        if args.output_vectors:
            X_reduced.to_csv(args.output_vectors, index=False)
            logger.info(f"Selected feature vectors saved to {args.output_vectors}")
        else:
            reduced_path = os.path.join(args.output_dir, 'reduced_vectors.csv')
            X_reduced.to_csv(reduced_path, index=False)
            logger.info(f"Selected feature vectors saved to {reduced_path}")
    
    logger.info("\n=== Feature Analysis Complete ===")

if __name__ == "__main__":
    main()