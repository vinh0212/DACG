#!/usr/bin/env python3
# scripts/train_model.py

import os
import sys
import logging
import argparse
import pandas as pd
import numpy as np
import glob

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph_extraction.apk_to_graph import process_directory
from src.graph_extraction.graph_converter import process_gml_files
from src.feature_extraction.graph2vec_model import extract_features_from_dir, train_graph2vec, save_embeddings, infer_vectors
from src.feature_selection.feature_selector import FeatureSelector
from src.classification.classifiers import MalwareClassifier
from src.utils.logger import setup_logger
from src.utils.config import load_config

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train a malware detection model from APK files or JSON graphs',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Training data options
    parser.add_argument('--malicious-dir', 
                      help='Directory containing malicious APK files or JSON graphs')
    
    parser.add_argument('--benign-dir',
                      help='Directory containing benign APK files or JSON graphs')

    parser.add_argument('--malware-csv',
                      help='CSV file containing malware graph embeddings with labels')

    parser.add_argument('--benign-csv',
                      help='CSV file containing benign graph embeddings with labels')

    parser.add_argument('--label-column',
                      default='label',
                      help='Label column name when training from labeled CSV files')

    parser.add_argument('--id-column',
                      default='type',
                      help='Graph/sample identifier column name when training from labeled CSV files')
    
    # Output options
    parser.add_argument('--output-dir',
                      default='./output',
                      help='Directory to save all outputs')
    
    parser.add_argument('--graph2vec-model',
                      default=None,
                      help='Path to save the trained Graph2Vec model')
    
    parser.add_argument('--classifier-model',
                      default=None,
                      help='Path to save the trained classifier model')
    
    # Feature extraction options
    parser.add_argument('--dimensions',
                      type=int,
                      default=128,
                      help='Number of dimensions for embeddings')
    
    parser.add_argument('--wl-iterations',
                      type=int,
                      default=2,
                      help='Number of Weisfeiler-Lehman iterations')
    
    parser.add_argument('--epochs',
                      type=int,
                      default=10,
                      help='Number of training epochs for Graph2Vec')
    
    # Feature selection options
    parser.add_argument('--feature-selection',
                      choices=['none', 'variance', 'univariate', 'rfe', 'model', 'pca'],
                      default='none',
                      help='Feature selection method')
    
    parser.add_argument('--n-features',
                      type=int,
                      default=None,
                      help='Number of features to select')
    
    # Classification options
    parser.add_argument('--classifier',
                      choices=['random_forest', 'svm', 'xgboost', 'gbm', 'knn', 'mlp'],
                      default='random_forest',
                      help='Classifier to use')
    
    parser.add_argument('--tune-hyperparams',
                      action='store_true',
                      help='Tune classifier hyperparameters')
    
    # Execution options
    parser.add_argument('--skip-graph-extraction',
                      action='store_true',
                      help='Skip graph extraction step (use existing graphs or JSON files directly)')
    
    parser.add_argument('--skip-graph2vec-training',
                      action='store_true',
                      help='Skip Graph2Vec training (use existing model)')
    
    parser.add_argument('--existing-graph2vec-model',
                      help='Path to existing Graph2Vec model')
    
    parser.add_argument('--existing-vectors',
                      help='Path to existing feature vectors CSV')
    
    # Other options
    parser.add_argument('--log-level',
                      choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                      default='INFO',
                      help='Logging level')
    
    parser.add_argument('--config',
                      help='Path to configuration file')

    parser.add_argument('--batch-size',
                      type=int,
                      default=100,
                      help='Batch size for processing files')
    
    parser.add_argument('--workers',
                      type=int,
                      default=2,
                      help='Number of workers for parallel processing')
    
    return parser.parse_args()

def train_and_save_classifier(vectors_df, labels, args, logger, graph2vec_model_path=None):
    """Train the selected classifier from prepared vectors and labels."""
    os.makedirs(os.path.join(args.output_dir, 'features'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'results'), exist_ok=True)

    labels = np.array(labels)

    labels_df = pd.DataFrame({
        'graph_id': vectors_df['graph_id'].values if 'graph_id' in vectors_df.columns else np.arange(len(labels)),
        'label': labels
    })
    labels_path = os.path.join(args.output_dir, 'features/labels.csv')
    labels_df.to_csv(labels_path, index=False)

    vectors_path = os.path.join(args.output_dir, 'features/graph_vectors.csv')
    vectors_df.to_csv(vectors_path, index=False)

    logger.info(f"Class distribution: {np.unique(labels, return_counts=True)}")

    if args.feature_selection != 'none':
        logger.info("\n=== Feature selection ===")

        selection_labels = labels
        if not np.issubdtype(selection_labels.dtype, np.number):
            selection_labels = pd.factorize(selection_labels)[0]

        selector = FeatureSelector(vectors_df, selection_labels)

        if args.feature_selection == 'variance':
            vectors_df, selected_features = selector.variance_threshold()
        elif args.feature_selection == 'univariate':
            vectors_df, selected_features = selector.univariate_selection(k=args.n_features)
        elif args.feature_selection == 'rfe':
            vectors_df, selected_features = selector.recursive_feature_elimination(n_features=args.n_features)
        elif args.feature_selection == 'model':
            vectors_df, selected_features = selector.model_based_selection()
        elif args.feature_selection == 'pca':
            vectors_df, selected_features = selector.pca_selection(n_components=args.n_features)

        selected_features_path = os.path.join(args.output_dir, 'features/selected_features.csv')
        pd.DataFrame({'feature': selected_features}).to_csv(selected_features_path, index=False)

        reduced_vectors_path = os.path.join(args.output_dir, 'features/reduced_vectors.csv')
        vectors_df.to_csv(reduced_vectors_path, index=False)

    logger.info("\n=== Training classifier ===")

    classifier = MalwareClassifier()
    classifier.load_data(vectors_df, labels)
    classifier.train(model_type=args.classifier, tune_hyperparams=args.tune_hyperparams)

    metrics, report, cm = classifier.evaluate(model_type=args.classifier)

    cm_path = os.path.join(args.output_dir, 'results/confusion_matrix.png')
    classifier.plot_confusion_matrix(model_type=args.classifier, output_path=cm_path)

    try:
        roc_path = os.path.join(args.output_dir, 'results/roc_curve.png')
        classifier.plot_roc_curve(model_type=args.classifier, output_path=roc_path)
    except Exception:
        logger.warning("ROC curve not available for this model")

    classifier_model_path = args.classifier_model
    if classifier_model_path is None:
        classifier_model_path = os.path.join(args.output_dir, f'models/{args.classifier}_classifier.pkl')

    classifier.save_model(model_type=args.classifier, output_path=classifier_model_path)

    metrics_path = os.path.join(args.output_dir, 'results/metrics.csv')
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    with open(os.path.join(args.output_dir, 'results/classification_report.txt'), 'w') as f:
        f.write(report)

    logger.info("\n=== Training complete! ===")
    if graph2vec_model_path:
        logger.info(f"Using existing Graph2Vec model metadata path: {graph2vec_model_path}")
    logger.info(f"Feature vectors saved to: {vectors_path}")
    logger.info(f"Labels saved to: {labels_path}")
    logger.info(f"Classifier model saved to: {classifier_model_path}")
    logger.info(f"Results saved to: {args.output_dir}/results/")

def train_from_labeled_csv(args, logger):
    """Train a classifier from malware and benign embedding CSV files."""
    if not args.malware_csv or not args.benign_csv:
        logger.error("Both --malware-csv and --benign-csv are required for CSV training")
        return

    if not os.path.exists(args.malware_csv):
        logger.error(f"Malware CSV not found: {args.malware_csv}")
        return

    if not os.path.exists(args.benign_csv):
        logger.error(f"Benign CSV not found: {args.benign_csv}")
        return

    logger.info("=== Training from labeled embedding CSV files ===")
    logger.info(f"Loading malware CSV: {args.malware_csv}")
    logger.info(f"Loading benign CSV: {args.benign_csv}")

    malware_df = pd.read_csv(args.malware_csv)
    benign_df = pd.read_csv(args.benign_csv)
    data = pd.concat([malware_df, benign_df], ignore_index=True)

    if args.label_column not in data.columns:
        logger.error(f"Label column '{args.label_column}' not found in CSV files")
        return

    raw_labels = data[args.label_column]
    if set(raw_labels.dropna().unique()).issubset({0, 1, '0', '1'}):
        labels = raw_labels.astype(int).map({0: 'benign', 1: 'malicious'}).values
    else:
        labels = raw_labels.astype(str).values

    vectors_df = data.drop(columns=[args.label_column]).copy()

    if args.id_column in vectors_df.columns:
        vectors_df = vectors_df.rename(columns={args.id_column: 'graph_id'})
    elif 'graph_id' not in vectors_df.columns:
        vectors_df.insert(0, 'graph_id', [f'sample_{i}' for i in range(len(vectors_df))])

    feature_columns = [col for col in vectors_df.columns if col != 'graph_id']
    numeric_features = vectors_df[feature_columns].apply(pd.to_numeric, errors='coerce')
    invalid_columns = numeric_features.columns[numeric_features.isna().any()].tolist()

    if invalid_columns:
        logger.warning(f"Dropping non-numeric feature columns: {invalid_columns}")
        numeric_features = numeric_features.drop(columns=invalid_columns)

    if numeric_features.empty:
        logger.error("No numeric feature columns found in the CSV files")
        return

    vectors_df = pd.concat([vectors_df[['graph_id']].reset_index(drop=True), numeric_features.reset_index(drop=True)], axis=1)

    graph2vec_model_path = args.existing_graph2vec_model or args.graph2vec_model
    if graph2vec_model_path:
        if os.path.exists(graph2vec_model_path):
            logger.info(f"Existing Graph2Vec model found: {graph2vec_model_path}")
        else:
            logger.warning(f"Graph2Vec model path was provided but not found: {graph2vec_model_path}")

    train_and_save_classifier(vectors_df, labels, args, logger, graph2vec_model_path=graph2vec_model_path)

def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Set up output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set up logging
    log_file = os.path.join(args.output_dir, 'training.log')
    logger = setup_logger(log_file, level=args.log_level)
    
    # Load configuration
    config = {}
    if args.config:
        config = load_config(args.config)

    if args.malware_csv or args.benign_csv:
        train_from_labeled_csv(args, logger)
        return

    if not args.malicious_dir or not args.benign_dir:
        logger.error("Either provide --malware-csv and --benign-csv, or provide --malicious-dir and --benign-dir")
        return
    
    # Set up directories
    gml_mal_dir = os.path.join(args.output_dir, 'gml/malicious')
    gml_ben_dir = os.path.join(args.output_dir, 'gml/benign')
    json_dir = os.path.join(args.output_dir, 'json')
    
    # Variables to store JSON file paths
    mal_json = []
    ben_json = []
    
    if not args.skip_graph_extraction:
        # Process APK files to extract graphs
        logger.info("=== Step 1: Generating Call Graphs from APK Files ===")
        os.makedirs(gml_mal_dir, exist_ok=True)
        os.makedirs(gml_ben_dir, exist_ok=True)
        
        logger.info("\nProcessing malicious APK files...")
        mal_graphs = process_directory(args.malicious_dir, gml_mal_dir)
        
        logger.info("\nProcessing benign APK files...")
        ben_graphs = process_directory(args.benign_dir, gml_ben_dir)
        
        if not mal_graphs and not ben_graphs:
            logger.error("No graphs were generated. Exiting.")
            return
            
        logger.info("\n=== Step 2: Converting GML to JSON format ===")
        os.makedirs(json_dir, exist_ok=True)
        
        # Process malicious GML files
        mal_json = process_gml_files(gml_mal_dir, os.path.join(json_dir, 'malicious'))
        
        # Process benign GML files
        ben_json = process_gml_files(gml_ben_dir, os.path.join(json_dir, 'benign'))
        
        if not mal_json and not ben_json:
            logger.error("No JSON files were generated. Exiting.")
            return
    else:
        logger.info("Skipping graph extraction step.")
        
        # Directly use JSON files from specified directories
        logger.info(f"\nDirectly using JSON files from {args.malicious_dir} and {args.benign_dir}")
        
        # Check if directories contain JSON files
        if not os.path.isdir(args.malicious_dir) or not os.path.isdir(args.benign_dir):
            logger.error(f"Input directories do not exist or are not directories")
            return
            
        # Get JSON files from the specified directories
        mal_json = glob.glob(os.path.join(args.malicious_dir, "*.json"))
        ben_json = glob.glob(os.path.join(args.benign_dir, "*.json"))
        
        logger.info(f"Found {len(mal_json)} malicious and {len(ben_json)} benign JSON files")
        
        if not mal_json and not ben_json:
            logger.error("No JSON files found in the specified directories. Exiting.")
            return
            
        # Create json_dir if needed for later processing
        json_dir = os.path.dirname(os.path.dirname(args.malicious_dir))
    
    # Determine paths for model and vectors
    graph2vec_model_path = args.graph2vec_model
    if graph2vec_model_path is None:
        graph2vec_model_path = os.path.join(args.output_dir, 'models/graph2vec.model')
    
    vectors_path = os.path.join(args.output_dir, 'features/graph_vectors.csv')
    
    if not args.skip_graph2vec_training and not args.existing_vectors:
        logger.info("\n=== Step 3: Training Graph2Vec model ===")
        os.makedirs(os.path.dirname(graph2vec_model_path), exist_ok=True)
        os.makedirs(os.path.dirname(vectors_path), exist_ok=True)
        batch_size = args.batch_size if hasattr(args, 'batch_size') else 100
        workers = args.workers if hasattr(args, 'workers') else 2
        # If we're using direct JSON files without extraction
        if args.skip_graph_extraction:
            # Extract documents directly from the supplied JSON directories
            logger.info("Extracting features from supplied JSON directories")
            mal_docs = extract_features_from_dir(args.malicious_dir, args.wl_iterations, batch_size=batch_size)
            ben_docs = extract_features_from_dir(args.benign_dir, args.wl_iterations, batch_size=batch_size)
            documents = mal_docs + ben_docs
        else:
            # Extract documents from the processed JSON files
            documents = extract_features_from_dir(json_dir, args.wl_iterations, pattern="**/*.json")
        
        if not documents:
            logger.error("No features could be extracted from JSON files. Exiting.")
            return
            
        logger.info(f"Extracted features from {len(documents)} graphs")
        
        # Train model
        model = train_graph2vec(
            documents,
            graph2vec_model_path,
            dimensions=args.dimensions,
            epochs=args.epochs,
            workers=workers
        )
        
        # Save embeddings
        all_json_files = mal_json + ben_json
        vectors_df = save_embeddings(vectors_path, model, all_json_files, args.dimensions)
    elif args.existing_vectors:
        logger.info(f"\nLoading existing vectors from {args.existing_vectors}")
        vectors_df = pd.read_csv(args.existing_vectors)
    else:
        logger.info(f"\nLoading existing Graph2Vec model from {args.existing_graph2vec_model}")
        
        from gensim.models.doc2vec import Doc2Vec
        model = Doc2Vec.load(args.existing_graph2vec_model)
        batch_size = args.batch_size if hasattr(args, 'batch_size') else 100
        
        # If we're using direct JSON files without extraction
        if args.skip_graph_extraction:
            # Extract documents directly from the supplied JSON directories
            logger.info("Extracting features from supplied JSON directories")
            mal_docs = extract_features_from_dir(args.malicious_dir, args.wl_iterations, batch_size=batch_size)
            ben_docs = extract_features_from_dir(args.benign_dir, args.wl_iterations, batch_size=batch_size)
            documents = mal_docs + ben_docs
        else:
            # Extract documents from the processed JSON files
            documents = extract_features_from_dir(json_dir, args.wl_iterations, pattern="**/*.json")
        
        if not documents:
            logger.error("No features could be extracted from JSON files. Exiting.")
            return
            
        # Infer vectors using existing model
        all_json_files = mal_json + ben_json
        vectors_df = infer_vectors(model, documents, all_json_files, args.dimensions)
        vectors_df.to_csv(vectors_path, index=False)
    
    logger.info("\n=== Step 4: Preparing data for classification ===")
    
    # Create labels for graphs
    graph_ids = vectors_df['graph_id'].values
    labels = []
    
    for graph_id in graph_ids:
        # Check if graph is from malicious directory
        if any(graph_id == os.path.splitext(os.path.basename(f))[0] for f in mal_json):
            labels.append('malicious')
        else:
            labels.append('benign')
    
    # Convert labels to numpy array
    labels = np.array(labels)
    
    # Save labels
    labels_df = pd.DataFrame({'graph_id': graph_ids, 'label': labels})
    labels_path = os.path.join(args.output_dir, 'features/labels.csv')
    labels_df.to_csv(labels_path, index=False)
    
    logger.info(f"Class distribution: {np.unique(labels, return_counts=True)}")
    
    # Rest of the code remains the same...
    # Feature selection
    if args.feature_selection != 'none':
        logger.info("\n=== Step 5: Feature selection ===")
        
        selector = FeatureSelector(vectors_df, labels)
        
        if args.feature_selection == 'variance':
            vectors_df, selected_features = selector.variance_threshold()
        elif args.feature_selection == 'univariate':
            vectors_df, selected_features = selector.univariate_selection(k=args.n_features)
        elif args.feature_selection == 'rfe':
            vectors_df, selected_features = selector.recursive_feature_elimination(n_features=args.n_features)
        elif args.feature_selection == 'model':
            vectors_df, selected_features = selector.model_based_selection()
        elif args.feature_selection == 'pca':
            vectors_df, selected_features = selector.pca_selection(n_components=args.n_features)
        
        # Save selected features
        selected_features_path = os.path.join(args.output_dir, 'features/selected_features.csv')
        pd.DataFrame({'feature': selected_features}).to_csv(selected_features_path, index=False)
        
        # Save reduced vectors
        reduced_vectors_path = os.path.join(args.output_dir, 'features/reduced_vectors.csv')
        vectors_df.to_csv(reduced_vectors_path, index=False)
    
    logger.info("\n=== Step 6: Training classifier ===")
    
    # Train classifier
    classifier = MalwareClassifier()
    classifier.load_data(vectors_df, labels)
    
    # Train model with or without hyperparameter tuning
    classifier.train(model_type=args.classifier, tune_hyperparams=args.tune_hyperparams)
    
    # Evaluate model
    metrics, report, cm = classifier.evaluate(model_type=args.classifier)
    
    # Save confusion matrix plot
    cm_path = os.path.join(args.output_dir, 'results/confusion_matrix.png')
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    classifier.plot_confusion_matrix(model_type=args.classifier, output_path=cm_path)
    
    # Save ROC curve plot if supported
    try:
        roc_path = os.path.join(args.output_dir, 'results/roc_curve.png')
        classifier.plot_roc_curve(model_type=args.classifier, output_path=roc_path)
    except:
        logger.warning("ROC curve not available for this model")
    
    # Save classifier model
    classifier_model_path = args.classifier_model
    if classifier_model_path is None:
        classifier_model_path = os.path.join(args.output_dir, f'models/{args.classifier}_classifier.pkl')
    
    classifier.save_model(model_type=args.classifier, output_path=classifier_model_path)
    
    # Save evaluation metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(args.output_dir, 'results/metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    
    # Save classification report
    with open(os.path.join(args.output_dir, 'results/classification_report.txt'), 'w') as f:
        f.write(report)
    
    logger.info("\n=== Training complete! ===")
    logger.info(f"Graph2Vec model saved to: {graph2vec_model_path}")
    logger.info(f"Classifier model saved to: {classifier_model_path}")
    logger.info(f"Results saved to: {args.output_dir}/results/")

if __name__ == "__main__":
    main()
