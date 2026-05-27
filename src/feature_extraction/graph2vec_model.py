#!/usr/bin/env python3
# src/feature_extraction/graph2vec_model.py

import os
import json
import glob
import logging
import pandas as pd
import networkx as nx
from tqdm import tqdm
from gensim.models.doc2vec import Doc2Vec
from src.feature_extraction.wl_extractor import extract_graph_features
import gc  # 
from joblib import Parallel, delayed
logger = logging.getLogger(__name__)

def path2name(path):
    """Extract the base name from a file path without extension"""
    base = os.path.basename(path)
    return os.path.splitext(base)[0]

def read_graph(path):
    """
    Read a graph from a JSON file.
    
    Args:
        path (str): Path to the JSON file
        
    Returns:
        tuple: (graph, features, name)
    """
    try:
        name = path2name(path)
        with open(path, 'r') as f:
            data = json.load(f)
            
        graph = nx.DiGraph()
        
        # Add edges from the JSON data
        if "edges" in data:
            graph.add_edges_from(data["edges"])
            
        # Ensure the graph is directed
        graph = graph.to_directed()

        # Extract features from JSON or use degree as features
        if "features" in data:
            features = data["features"]
            features = {int(k) if k.isdigit() else k: v for k, v in features.items()}
        else:
            features = dict(graph.degree())
            features = {int(k) if isinstance(k, str) and k.isdigit() else k: v for k, v in features.items()}
           
        return graph, features, name
        
    except Exception as e:
        logger.error(f"Error reading graph from {path}: {e}")
        # Return a minimal graph to avoid breaking the pipeline
        G = nx.DiGraph()
        G.add_node(0)
        return G, {0: "0"}, path2name(path)

def load_graphs(json_dir, pattern="*.json"):
    """
    Load all graphs from a directory.
    
    Args:
        json_dir (str): Directory containing JSON graph files
        pattern (str): Glob pattern for matching files
        
    Returns:
        list: List of (graph, features, name) tuples
    """
    json_paths = glob.glob(os.path.join(json_dir, pattern))
    
    if not json_paths:
        logger.warning(f"No JSON files found in {json_dir} matching pattern {pattern}")
        return []
        
    logger.info(f"Loading {len(json_paths)} graphs from {json_dir}")
    graphs_data = []
    
    for path in tqdm(json_paths, desc="Loading graphs"):
        graph_data = read_graph(path)
        graphs_data.append(graph_data)
        
    return graphs_data
def read_and_extract_features(path, wl_iterations):
    """
    Đọc đồ thị từ file và trích xuất đặc trưng trong cùng một hàm
    - Tiết kiệm bộ nhớ vì không lưu trữ trung gian
    """
    try:
        # Đọc đồ thị
        name = path2name(path)
        with open(path, 'r') as f:
            data = json.load(f)
            
        graph = nx.DiGraph()
        
        # Add edges
        if "edges" in data:
            graph.add_edges_from(data["edges"])
            
        # Get features
        if "features" in data:
            raw_features = data["features"]
            # Map string ID to actual graph node to prevent data type mismatch (KeyError in WL recursion)
            node_map = {str(n): n for n in graph.nodes()}
            features = {}
            for k, v in raw_features.items():
                str_k = str(k)
                if str_k in node_map:
                    features[node_map[str_k]] = str(v)
                else:
                    features[int(k) if isinstance(k, str) and k.isdigit() else k] = str(v)
        else:
            features = {node: str(degree) for node, degree in graph.degree()}
        
        # Trích xuất đặc trưng và trả về ngay
        doc = extract_graph_features(graph, features, name, wl_iterations)
        
        # Giải phóng bộ nhớ
        graph = None
        features = None
        data = None
        
        return doc
    except Exception as e:
        logger.error(f"Error processing {path}: {e}")
        return TaggedDocument(words=["error_processing"], tags=["g_" + path2name(path)])

def extract_features_from_dir(json_dir, wl_iterations, pattern="*.json", batch_size=50, n_jobs=-1):
    """
    Trích xuất đặc trưng sử dụng song song hóa như mã gốc
    """
    json_paths = glob.glob(os.path.join(json_dir, pattern))
    
    if not json_paths:
        logger.warning(f"No JSON files found in {json_dir} matching pattern {pattern}")
        return []
        
    logger.info(f"Processing {len(json_paths)} graphs from {json_dir} using parallel processing")
    
    # Sử dụng Parallel để xử lý đồng thời nhiều file
    documents = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(read_and_extract_features)(path, wl_iterations) 
        for path in json_paths
    )
    
    # Giải phóng bộ nhớ
    gc.collect()
    
    return documents

# Sửa lại hàm train_graph2vec để kiểm soát bộ nhớ tốt hơn
def train_graph2vec(documents, output_path, dimensions=128, min_count=5, 
                   down_sampling=0.0001, workers=1, epochs=10, learning_rate=0.025):
    """
    Train a Graph2Vec model with memory optimization.
    """
    logger.info(f"Training Graph2Vec model with {len(documents)} documents")
    logger.info(f"Parameters: dim={dimensions}, min_count={min_count}, workers={workers}, epochs={epochs}")
    
    model = Doc2Vec(
        documents,
        vector_size=dimensions,
        window=0,
        min_count=min_count,
        dm=0,
        sample=down_sampling,
        workers=workers,
        epochs=epochs,
        alpha=learning_rate
    )
    
    # Lưu mô hình
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.save(output_path)
    logger.info(f"Model saved to {output_path}")
    
    # Giải phóng bộ nhớ
    gc.collect()
    
    return model


# Sửa lại hàm save_embeddings để xử lý theo lô
def save_embeddings(output_path, model, graph_paths, dimensions, batch_size=100):
    """
    Save embeddings in batches to reduce memory usage
    """
    columns = ["graph_id"] + [f"dim_{i}" for i in range(dimensions)]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create file with headers
    pd.DataFrame(columns=columns).to_csv(output_path, index=False)
    
    with open(output_path, 'a') as f:
        for i in range(0, len(graph_paths), batch_size):
            batch = graph_paths[i:min(i+batch_size, len(graph_paths))]
            vectors = []
            
            for path in batch:
                name = path2name(path)
                try:
                    vector = model.dv["g_" + name]
                    vectors.append([name] + list(vector))
                except KeyError:
                    logger.warning(f"No embedding for graph {name}")
                    vectors.append([name] + [0.0] * dimensions)
            
            # Save batch to file
            batch_df = pd.DataFrame(vectors, columns=columns)
            batch_df.to_csv(f, header=False, index=False)
            
            # Cleanup
            vectors = None
            batch_df = None
            gc.collect()
    
    # Return loaded dataframe
    return pd.read_csv(output_path)

def infer_vectors(model, documents, graph_paths, dimensions):
    """
    Infer vectors for new graphs using a pre-trained model.
    
    Args:
        model (Doc2Vec): Pre-trained Doc2Vec model
        documents (list): List of TaggedDocument objects
        graph_paths (list): List of graph file paths
        dimensions (int): Embedding dimensions
        
    Returns:
        DataFrame: DataFrame with inferred vectors
    """
    vectors = []
    
    for doc, path in zip(documents, graph_paths):
        name = path2name(path)
        try:
            # Infer vector for the document
            vector = model.infer_vector(doc.words)
            vectors.append([name] + list(vector))
        except Exception as e:
            logger.error(f"Error inferring vector for {name}: {e}")
            # Add a zero vector to maintain consistency
            vectors.append([name] + [0.0] * dimensions)
    
    # Create column names
    column_names = ["graph_id"] + [f"dim_{i}" for i in range(dimensions)]
    
    # Create DataFrame and sort by graph_id
    df = pd.DataFrame(vectors, columns=column_names)
    df = df.sort_values(["graph_id"])
    
    return df