#!/usr/bin/env python3
# src/feature_extraction/wl_extractor.py

import hashlib
import logging
from tqdm import tqdm
from gensim.models.doc2vec import TaggedDocument

logger = logging.getLogger(__name__)

class WeisfeilerLehmanMachine:
    """
    Weisfeiler Lehman feature extractor class.
    """
    def __init__(self, graph, features, iterations):
        """
        Initialization method which also executes feature extraction.
        
        Args:
            graph: The NetworkX graph object.
            features: Feature hash table.
            iterations: Number of WL iterations.
        """
        self.iterations = iterations
        self.graph = graph
        self.features = features
        self.nodes = list(self.graph.nodes())
        self.extracted_features = [str(v) for k, v in features.items()]
        self.do_recursions()

    def do_a_recursion(self):
        """
        The method does a single WL recursion.
        
        Returns:
            dict: The hash table with extracted WL features.
        """
        new_features = {}
        for node in self.nodes:
            try:
                nebs = list(self.graph.neighbors(node))
                degs = [self.features[neb] for neb in nebs]
                features = [str(self.features[node])] + sorted([str(deg) for deg in degs])
                features = "_".join(features)
                hash_object = hashlib.md5(features.encode())
                hashing = hash_object.hexdigest()
                new_features[node] = hashing
            except Exception as e:
                logger.warning(f"Error in WL recursion for node {node}: {e}")
                new_features[node] = "error_node"
                
        self.extracted_features = self.extracted_features + list(new_features.values())
        return new_features

    def do_recursions(self):
        """
        The method does a series of WL recursions.
        """
        for i in range(self.iterations):
            logger.debug(f"WL iteration {i+1}/{self.iterations}")
            self.features = self.do_a_recursion()


def extract_graph_features(graph, features, name, wl_iterations):
    """
    Extract Weisfeiler-Lehman features from a graph.
    
    Args:
        graph: NetworkX graph object
        features: Node features dictionary
        name: Name of the graph
        wl_iterations: Number of WL iterations
        
    Returns:
        TaggedDocument: Document with extracted features
    """
    try:
        machine = WeisfeilerLehmanMachine(graph, features, wl_iterations)
        doc = TaggedDocument(words=machine.extracted_features, tags=["g_" + name])
        return doc
    except Exception as e:
        logger.error(f"Error extracting features from graph {name}: {e}")
        # Return a minimal document to avoid breaking the pipeline
        return TaggedDocument(words=["error_extracting_features"], tags=["g_" + name])


def extract_batch_features(graphs, features_list, names, wl_iterations, progress=True):
    """
    Extract features from a batch of graphs.
    
    Args:
        graphs: List of NetworkX graph objects
        features_list: List of node features dictionaries
        names: List of graph names
        wl_iterations: Number of WL iterations
        progress: Whether to show progress bar
        
    Returns:
        list: List of TaggedDocument objects
    """
    documents = []
    
    iterator = zip(graphs, features_list, names)
    if progress:
        iterator = tqdm(iterator, total=len(graphs), desc="Extracting graph features")
        
    for graph, features, name in iterator:
        doc = extract_graph_features(graph, features, name, wl_iterations)
        documents.append(doc)
        
    return documents