#!/usr/bin/env python3
# src/graph_extraction/apk_to_graph.py

import os
import logging
import networkx as nx
from androguard.misc import AnalyzeAPK

logger = logging.getLogger(__name__)

def analyze_apk(apk_file, output_dir=None):
    """
    Analyze an APK file and generate a call graph in GML format
    
    Args:
        apk_file (str): Path to the APK file
        output_dir (str): Output directory for GML file. If None, use same directory as APK
        
    Returns:
        str: Path to the generated GML file or None if an error occurred
    """
    # Determine output directory
    if output_dir is None:
        output_dir = os.path.dirname(apk_file)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Build output file path
    base_name = os.path.splitext(os.path.basename(apk_file))[0]
    output_file = os.path.join(output_dir, f"{base_name}.gml")
    
    try:
        # Analyze APK
        logger.info(f"Analyzing APK: {apk_file}")
        a, d, dx = AnalyzeAPK(apk_file)
        
        # Get call graph from analysis
        original_call_graph = dx.get_call_graph()
        
        # Create a new graph with the same structure but with serializable data
        clean_graph = nx.DiGraph()
        
        # Add nodes with converted attributes
        for node in original_call_graph.nodes:
            # Convert node to string if needed
            node_id = str(node)
            
            # Add node to new graph with converted attributes
            node_attrs = {}
            if original_call_graph.nodes[node]:
                for key, value in original_call_graph.nodes[node].items():
                    # Convert value to basic data type if needed
                    if hasattr(value, '__dict__'):
                        # For complex objects, only store class name and str
                        node_attrs[key] = f"{value.__class__.__name__}:{str(value)}"
                    else:
                        try:
                            # Try to convert to string
                            node_attrs[key] = str(value)
                        except:
                            # If cannot convert, use a default value
                            node_attrs[key] = "complex_object"
            
            clean_graph.add_node(node_id, **node_attrs)
        
        # Add edges with converted attributes
        for u, v, data in original_call_graph.edges(data=True):
            # Convert nodes to string
            u_id = str(u)
            v_id = str(v)
            
            # Convert edge attributes
            edge_attrs = {}
            for key, value in data.items():
                if hasattr(value, '__dict__'):
                    edge_attrs[key] = f"{value.__class__.__name__}:{str(value)}"
                else:
                    try:
                        edge_attrs[key] = str(value)
                    except:
                        edge_attrs[key] = "complex_object"
            
            clean_graph.add_edge(u_id, v_id, **edge_attrs)
            
        # Save clean_graph as GML
        nx.write_gml(clean_graph, output_file)
        
        logger.info(f"✅ Successfully processed: {os.path.basename(apk_file)}")
        logger.info(f"   Number of nodes: {clean_graph.number_of_nodes()}")
        logger.info(f"   Number of edges: {clean_graph.number_of_edges()}")
        return output_file
    
    except Exception as e:
        logger.error(f"❌ Error processing {os.path.basename(apk_file)}: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None


def process_directory(input_dir, output_dir=None, file_extension='.apk'):
    """
    Process all files in a directory with the specified extension
    
    Args:
        input_dir (str): Directory containing files to process
        output_dir (str): Output directory for result files
        file_extension (str): Extension of files to process (default: '.apk')
    
    Returns:
        list: List of successfully processed files
    """
    if not os.path.isdir(input_dir):
        logger.warning(f"⚠️ Input directory does not exist: {input_dir}")
        return []
    
    # Create output directory if it doesn't exist
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Get list of files to process
    files_to_process = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if f.endswith(file_extension)
    ]
    
    if not files_to_process:
        logger.warning(f"⚠️ No {file_extension} files found in {input_dir}")
        return []
    
    processed_files = []
    
    # Process each file
    logger.info(f"🔍 Starting to process {len(files_to_process)} files in {input_dir}...")
    
    for i, apk_file in enumerate(files_to_process, 1):
        logger.info(f"[{i}/{len(files_to_process)}] Processing {os.path.basename(apk_file)}...")
        result = analyze_apk(apk_file, output_dir)
        if result:
            processed_files.append(result)
    
    logger.info(f"📊 Processed {len(processed_files)}/{len(files_to_process)} files successfully.")
    return processed_files