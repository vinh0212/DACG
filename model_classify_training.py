#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def load_graph_vectors(vectors_path, labels_path=None):
    """
    Load graph vectors from CSV file
    """
    # Load vectors
    vectors_df = pd.read_csv(vectors_path)
    
    # Load labels if path is provided
    if labels_path:
        labels_df = pd.read_csv(labels_path)
        # Map 'malicious' to 1, 'benign' to 0
        labels = np.array([1 if label == 'malicious' else 0 for label in labels_df['label']])
        return vectors_df, labels
    
    return vectors_df

def feature_selection(X, y, model_type, n_features=None):
    """
    Select features based on model type according to paper recommendations
    """
    if 'graph_id' in X.columns:
        X = X.drop('graph_id', axis=1)
    
    feature_names = X.columns
    
    if model_type == 'random_forest':
        # Use 29 features for Random Forest
        selector = SelectKBest(f_classif, k=29 if n_features is None else n_features)
        X_new = selector.fit_transform(X, y)
        selected_features = feature_names[selector.get_support()]
        
    elif model_type == 'svm':
        # Use 64 features for SVM
        selector = SelectKBest(f_classif, k=64 if n_features is None else n_features)
        X_new = selector.fit_transform(X, y)
        selected_features = feature_names[selector.get_support()]
        
    elif model_type == 'knn':
        # Use 10 features for KNN
        selector = SelectKBest(f_classif, k=10 if n_features is None else n_features)
        X_new = selector.fit_transform(X, y)
        selected_features = feature_names[selector.get_support()]
        
    elif model_type == 'logistic_regression':
        # Use 58 features for LR
        selector = SelectKBest(f_classif, k=58 if n_features is None else n_features)
        X_new = selector.fit_transform(X, y)
        selected_features = feature_names[selector.get_support()]
        
    elif model_type == 'gbr':
        # Only use 2 features (x8 and x82) for GBR as mentioned in the paper
        if n_features is None and 'dim_8' in feature_names and 'dim_82' in feature_names:
            selected_features = ['dim_8', 'dim_82']
            X_new = X[selected_features].values
        else:
            selector = SelectKBest(f_classif, k=2 if n_features is None else n_features)
            X_new = selector.fit_transform(X, y)
            selected_features = feature_names[selector.get_support()]
    
    return X_new, selected_features

def train_and_evaluate_model(X, y, model_type, selected_features):
    """
    Train and evaluate a model based on the specified type
    """
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create model based on type
    if model_type == 'random_forest':
        # Changed 'auto' to 'sqrt' for newer scikit-learn versions
        model = RandomForestClassifier(n_estimators=100, max_depth=None, max_features='sqrt', random_state=42)
    elif model_type == 'svm':
        model = SVC(C=10, kernel='linear', probability=True, random_state=42)
    elif model_type == 'knn':
        model = KNeighborsClassifier(n_neighbors=5, weights='distance')
    elif model_type == 'logistic_regression':
        # Using saga solver for elasticnet penalty but checking if l1_ratio is supported
        try:
            model = LogisticRegression(C=10, penalty='elasticnet', solver='saga', l1_ratio=0.5, random_state=42)
        except TypeError:
            # Fallback to 'l1' penalty if elasticnet not supported
            print("  Warning: elasticnet penalty not supported in this scikit-learn version. Using 'l1' instead.")
            model = LogisticRegression(C=10, penalty='l1', solver='saga', random_state=42)
    elif model_type == 'gbr':
        model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # For ROC curve and AUC
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred_proba = model.decision_function(X_test)
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    # TPR (True Positive Rate) = TP / (TP + FN)
    tpr = tp / (tp + fn)
    
    # FPR (False Positive Rate) = FP / (FP + TN)
    fpr = fp / (fp + tn)
    
    # AUC
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # ROC curve
    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_pred_proba)
    
    metrics = {
        'accuracy': acc,
        'tpr': tpr,
        'fpr': fpr,
        'auc': auc,
        'fpr_curve': fpr_curve,
        'tpr_curve': tpr_curve
    }
    
    return model, metrics

def main():
    # Create output directories if they don't exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("features", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Load graph vectors and labels
    vectors_path = "output/features/graph_vectors.csv"
    labels_path = "output/features/labels.csv"
    
    print(f"Loading data from {vectors_path} and {labels_path}...")
    vectors_df, labels = load_graph_vectors(vectors_path, labels_path)
    print(f"Loaded {len(vectors_df)} samples with {vectors_df.shape[1]-1 if 'graph_id' in vectors_df.columns else vectors_df.shape[1]} features")
    
    # Store graph_id if present
    graph_ids = None
    if 'graph_id' in vectors_df.columns:
        graph_ids = vectors_df['graph_id']
        vectors_df = vectors_df.drop('graph_id', axis=1)
    
    # Models to train
    model_types = ['random_forest', 'svm', 'knn', 'logistic_regression', 'gbr']
    
    all_metrics = {}
    
    for model_type in model_types:
        print(f"Processing {model_type} model...")
        
        # Select features
        X_selected, selected_features = feature_selection(vectors_df, labels, model_type)
        print(f"  Selected {len(selected_features)} features for {model_type}")
        
        # Train and evaluate model
        model, metrics = train_and_evaluate_model(X_selected, labels, model_type, selected_features)
        
        # Save model
        joblib.dump(model, f"models/{model_type}_model.pkl")
        
        # Save selected features
        pd.DataFrame({'feature': selected_features}).to_csv(f"features/{model_type}_selected_features.csv", index=False)
        
        # If graph_ids exist, save predictions with graph_ids
        if graph_ids is not None:
            # Create a new dataframe with graph_ids and selected features for future use
            # Convert X_selected to DataFrame if it's not already
            if isinstance(X_selected, np.ndarray):
                selected_df = pd.DataFrame(X_selected, columns=[f"feature_{i}" for i in range(X_selected.shape[1])])
            else:
                selected_df = X_selected.copy()
            
            selected_df.insert(0, 'graph_id', graph_ids.values)
            selected_df.to_csv(f"features/{model_type}_feature_vectors.csv", index=False)
        
        # Store metrics
        all_metrics[model_type] = metrics
        
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  TPR: {metrics['tpr']:.4f}")
        print(f"  FPR: {metrics['fpr']:.4f}")
        print(f"  AUC: {metrics['auc']:.4f}")
        print()
    
    # Plot ROC curves for all models
    plt.figure(figsize=(10, 8))
    for model_type, metrics in all_metrics.items():
        plt.plot(metrics['fpr_curve'], metrics['tpr_curve'], label=f"{model_type.upper()} (AUC = {metrics['auc']:.4f})")
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig("results/roc_curves.png")
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'model': list(all_metrics.keys()),
        'accuracy': [metrics['accuracy'] for metrics in all_metrics.values()],
        'tpr': [metrics['tpr'] for metrics in all_metrics.values()],
        'fpr': [metrics['fpr'] for metrics in all_metrics.values()],
        'auc': [metrics['auc'] for metrics in all_metrics.values()]
    })
    metrics_df.to_csv("results/model_metrics.csv", index=False)
    
    print("All models processed and saved successfully!")

if __name__ == "__main__":
    main()