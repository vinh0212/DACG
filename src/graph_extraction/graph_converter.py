#!/usr/bin/env python3
# src/graph_extraction/graph_converter.py

import os
import json
import logging
import networkx as nx

logger = logging.getLogger(__name__)

def gml_to_json(gml_path, output_path):
    """
    Convert a GML file to JSON format suitable for graph2vec
    
    Args:
        gml_path (str): Path to the GML file
        output_path (str): Path to the output JSON file
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Read graph from GML file
        G = nx.read_gml(gml_path, label='id')

        # Create dictionary with graph info for JSON file
        json_data = {
            "edges": [[str(node1), str(node2)] for node1, node2 in G.edges()],
            "features": {str(node): str(G.in_degree(node)) for node in G.nodes()}
        }

        # Convert dictionary to JSON format and write to file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        json_content = json.dumps(json_data, indent=2)
        with open(output_path, "w") as json_file:
            json_file.write(json_content)
            
        logger.info(f"✅ Processed file: {gml_path}")
        return True
    except Exception as e:
        logger.error(f"❌ Error processing file {gml_path}: {e}")
        return False

def process_gml_files(input_dir, output_dir="./data/json_graphs"):
    """
    Process all GML files in a directory and convert them to JSON
    
    Args:
        input_dir (str): Directory containing GML files
        output_dir (str): Output directory for JSON files
        
    Returns:
        list: List of successfully converted files
    """
    if not os.path.isdir(input_dir):
        logger.warning(f"⚠️ Input directory does not exist: {input_dir}")
        return []
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get list of GML files
    gml_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.endswith(".gml")
    ]
    
    if not gml_files:
        logger.warning(f"⚠️ No GML files found in {input_dir}")
        return []
    
    converted_files = []
    
    # Process each file
    logger.info(f"🔍 Converting {len(gml_files)} GML files to JSON...")
    
    for i, gml_file in enumerate(gml_files, 1):
        base_name = os.path.splitext(os.path.basename(gml_file))[0]
        output_path = os.path.join(output_dir, f"{base_name}.json")
        
        logger.debug(f"[{i}/{len(gml_files)}] Converting {os.path.basename(gml_file)}...")
        if gml_to_json(gml_file, output_path):
            converted_files.append(output_path)
    
    logger.info(f"📊 Converted {len(converted_files)}/{len(gml_files)} files successfully.")
    return converted_files