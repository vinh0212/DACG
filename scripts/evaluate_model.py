#!/usr/bin/env python3
# scripts/evaluate_model.py

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.classification.classifiers import MalwareClassifier
from src.utils.logger import setup_logger
from src.utils.config import load_config

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Evaluate and compare malware detection models',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input options
    parser.add_argument('--vectors',
                      required=True,
                      help='Path to feature vectors CSV file')
    
    parser.add_argument('--labels',
                      required=True,
                      help='Path to labels CSV file')
    
    # Model options
    parser.add_argument('--models',
                      nargs='+',
                      choices=['random_forest', 'svm', 'xgboost', 'gbm', 'knn', 'mlp'],
                      default=['random_forest', 'svm', 'xgboost'],
                      help='Models to evaluate')
    
    parser.add_argument('--load-model',
                      help='Path to load a pre-trained model instead of training new ones')
    
    # Evaluation options
    parser.add_argument('--cv',
                      type=int,
                      default=5,
                      help='Number of cross-validation folds')
    
    parser.add_argument('--test-size',
                      type=float,
                      default=0.2,
                      help='Test set size for evaluation')
    
    # Output options
    parser.add_argument('--output-dir',
                      default='./model_evaluation',
                      help='Directory to save evaluation results')
    
    parser.add_argument('--save-best-model',
                      action='store_true',
                      help='Save the best performing model')
    
    # Other options
    parser.add_argument('--log-level',
                      choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                      default='INFO',
                      help='Logging level')
    
    parser.add_argument('--config',
                      help='Path to configuration file')
    
    return parser.parse_args()

def load_data(vectors_path, labels_path, logger):
    """Load feature vectors and labels"""
    try:
        vectors_df = pd.read_csv(vectors_path)
        labels_df = pd.read_csv(labels_path)
        
        logger.info(f"Loaded vectors: {vectors_df.shape[0]} samples, {vectors_df.shape[1]-1 if 'graph_id' in vectors_df.columns else vectors_df.shape[1]} features")
        logger.info(f"Loaded labels: {labels_df.shape[0]} samples")
        
        # Merge data
        data = pd.merge(vectors_df, labels_df, on='graph_id')
        logger.info(f"Merged data: {data.shape[0]} samples")
        
        # Check for class imbalance
        if 'label' in labels_df.columns:
            class_counts = labels_df['label'].value_counts()
            logger.info(f"Class distribution: {class_counts.to_dict()}")
            
        return vectors_df, labels_df['label'].values
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return None, None

def evaluate_and_compare_models(models, X, y, cv=5, output_dir='./evaluation', logger=None):
    """
    Train and evaluate multiple models, then compare their performance
    
    Args:
        models (list): List of model types to evaluate
        X (DataFrame): Feature vectors
        y (array): Labels
        cv (int): Number of cross-validation folds
        output_dir (str): Output directory for results
        logger (Logger): Logger instance
        
    Returns:
        dict: Dictionary of trained models
        DataFrame: Model performance metrics
    """
    results = []
    trained_models = {}
    
    # Train and evaluate each model
    for model_type in models:
        logger.info(f"\n=== Evaluating {model_type} model ===")
        
        classifier = MalwareClassifier(X, y, test_size=args.test_size)
        trained_models[model_type] = classifier
        
        # Cross-validation
        cv_scores = classifier.cross_validate(model_type=model_type, cv=cv)
        
        # Train model
        classifier.train(model_type=model_type)
        
        # Evaluate model
        metrics, report, cm = classifier.evaluate(model_type=model_type)
        
        # Save evaluation results
        model_dir = os.path.join(output_dir, model_type)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save confusion matrix
        classifier.plot_confusion_matrix(model_type=model_type, 
                                       output_path=os.path.join(model_dir, 'confusion_matrix.png'))
        
        # Save ROC curve
        try:
            classifier.plot_roc_curve(model_type=model_type, 
                                    output_path=os.path.join(model_dir, 'roc_curve.png'))
        except:
            logger.warning(f"ROC curve not available for {model_type}")
        
        # Save metrics
        metrics['model'] = model_type
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()
        results.append(metrics)
        
        # Save classification report
        with open(os.path.join(model_dir, 'classification_report.txt'), 'w') as f:
            f.write(report)
    
    # Compare models
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('f1', ascending=False)
    
    # Save comparison results
    results_path = os.path.join(output_dir, 'model_comparison.csv')
    results_df.to_csv(results_path, index=False)
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
    df_plot = results_df[['model'] + metrics_to_plot].melt(
        id_vars=['model'], value_vars=metrics_to_plot, var_name='metric', value_name='value'
    )
    
    sns.barplot(x='model', y='value', hue='metric', data=df_plot)
    plt.title('Model Comparison')
    plt.ylim(0, 1)
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'))
    
    # Plot cross-validation scores
    plt.figure(figsize=(10, 6))
    
    cv_data = {
        'model': results_df['model'],
        'cv_score': results_df['cv_mean'],
        'cv_error': results_df['cv_std']
    }
    
    cv_df = pd.DataFrame(cv_data)
    cv_df = cv_df.sort_values('cv_score', ascending=False)
    
    plt.errorbar(x=cv_df['model'], y=cv_df['cv_score'], yerr=cv_df['cv_error'], 
                fmt='o', capsize=5, capthick=2)
    
    plt.title('Cross-Validation Scores')
    plt.ylim(0, 1)
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, 'cv_scores.png'))
    
    logger.info(f"\n=== Model Comparison ===")
    logger.info(f"\n{results_df[['model', 'accuracy', 'precision', 'recall', 'f1', 'cv_mean', 'cv_std']]}")
    
    # Identify best model
    best_model = results_df.iloc[0]['model']
    logger.info(f"\nBest performing model: {best_model} (F1: {results_df.iloc[0]['f1']:.4f}, CV: {results_df.iloc[0]['cv_mean']:.4f})")
    
    return trained_models, results_df

def main():
    # Parse command line arguments
    global args
    args = parse_arguments()
    
    # Set up output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set up logging
    log_file = os.path.join(args.output_dir, 'model_evaluation.log')
    logger = setup_logger(log_file, level=args.log_level)
    
    # Load configuration
    config = {}
    if args.config:
        config = load_config(args.config)
    
    logger.info("=== Starting Model Evaluation ===")
    
    # Load data
    X, y = load_data(args.vectors, args.labels, logger)
    
    if X is None or y is None:
        logger.error("Failed to load data. Exiting.")
        return
    
    # Evaluate models
    if args.load_model:
        logger.info(f"Loading pre-trained model from {args.load_model}")
        
        classifier = MalwareClassifier()
        classifier.load_model(args.load_model)
        
        # Load vectors for evaluation
        classifier.X = X
        
        # Extract graph_ids if present
        if 'graph_id' in X.columns:
            classifier.graph_ids = X['graph_id'].values
            X_eval = X.drop('graph_id', axis=1)
        else:
            classifier.graph_ids = None
            X_eval = X
            
        # Scale features
        classifier.X_test = X_eval
        classifier.y_test = y
        classifier.X_test_scaled = classifier.scaler.transform(X_eval)
        
        # Evaluate model
        model_type = list(classifier.models.keys())[0]
        metrics, report, cm = classifier.evaluate(model_type=model_type)
        
        logger.info(f"\n=== Evaluation Metrics ===")
        for metric, value in metrics.items():
            logger.info(f"{metric}: {value:.4f}")
            
        logger.info(f"\n=== Classification Report ===")
        logger.info(f"\n{report}")
        
        # Save confusion matrix
        classifier.plot_confusion_matrix(model_type=model_type, 
                                       output_path=os.path.join(args.output_dir, 'confusion_matrix.png'))
        
        # Save ROC curve
        try:
            classifier.plot_roc_curve(model_type=model_type, 
                                    output_path=os.path.join(args.output_dir, 'roc_curve.png'))
        except:
            logger.warning(f"ROC curve not available for {model_type}")
            
    else:
        # Train and evaluate multiple models
        trained_models, results = evaluate_and_compare_models(
            args.models, X, y, cv=args.cv, output_dir=args.output_dir, logger=logger
        )
        
        # Save best model if requested
        if args.save_best_model:
            best_model = results.iloc[0]['model']
            model_path = os.path.join(args.output_dir, f'best_model_{best_model}.pkl')
            
            logger.info(f"Saving best model ({best_model}) to {model_path}")
            trained_models[best_model].save_model(model_type=best_model, output_path=model_path)
    
    logger.info("\n=== Model Evaluation Complete ===")

if __name__ == "__main__":
    main()