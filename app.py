#!/usr/bin/env python3
# app.py

import os
import sys
import json
import uuid
import shutil
import tempfile
import logging
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.graph_extraction.apk_to_graph import analyze_apk
from src.graph_extraction.graph_converter import gml_to_json
from src.feature_extraction.graph2vec_model import extract_features_from_dir, infer_vectors
from src.classification.classifiers import MalwareClassifier
from src.utils.logger import setup_logger
from src.utils.config import load_config

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB max upload size
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Configure logging
logger = setup_logger('./logs/app.log', name='app', level='INFO')

# Load configuration
config = load_config('./config/config.yaml')

# Load pre-trained models
try:
    from gensim.models.doc2vec import Doc2Vec
    graph2vec_model = Doc2Vec.load(config['paths']['models']['graph2vec'])
    classifier = MalwareClassifier()
    classifier.load_model(config['paths']['models']['classifier'])
    logger.info("Successfully loaded pre-trained models")
except Exception as e:
    logger.error(f"Error loading pre-trained models: {e}")
    graph2vec_model = None
    classifier = None

# List of allowed file extensions
ALLOWED_EXTENSIONS = {'apk'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_malware():
    # Check if models are loaded
    if graph2vec_model is None or classifier is None:
        return jsonify({'error': 'Models not loaded. Please check server logs.'}), 500
    
    # Check if the post request has the file part
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # If user does not select file, browser also submits an empty part without filename
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        # Create a unique ID for this detection
        detection_id = str(uuid.uuid4())
        
        # Create temporary directories
        temp_dir = tempfile.mkdtemp(prefix='maldetect_')
        gml_dir = os.path.join(temp_dir, 'gml')
        json_dir = os.path.join(temp_dir, 'json')
        os.makedirs(gml_dir, exist_ok=True)
        os.makedirs(json_dir, exist_ok=True)
        
        # Save the uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(temp_dir, filename)
        file.save(file_path)
        
        try:
            # Step 1: Generate call graph
            logger.info(f"[{detection_id}] Analyzing APK: {filename}")
            gml_file = analyze_apk(file_path, gml_dir)
            
            if not gml_file:
                return jsonify({'error': 'Failed to analyze APK file'}), 500
            
            # Step 2: Convert GML to JSON
            json_file = os.path.join(json_dir, os.path.splitext(os.path.basename(gml_file))[0] + '.json')
            if not gml_to_json(gml_file, json_file):
                return jsonify({'error': 'Failed to convert graph format'}), 500
            
            # Step 3: Extract features and generate vector
            logger.info(f"[{detection_id}] Extracting features")
            documents = extract_features_from_dir(
                json_dir, 
                config['graph2vec']['wl_iterations']
            )
            
            # Step 4: Infer vector using pre-trained model
            vectors_df = infer_vectors(
                graph2vec_model,
                documents,
                [json_file],
                config['graph2vec']['dimensions']
            )
            
            # Step 5: Make prediction
            logger.info(f"[{detection_id}] Making prediction")
            prediction = classifier.predict(vectors_df)[0]
            confidence = None
            
            # Get prediction probability if available
            try:
                proba = classifier.predict_proba(vectors_df)[0]
                proba_dict = {classifier.classes[i]: float(proba[i]) for i in range(len(classifier.classes))}
                confidence = float(proba[int(classifier.label_encoder.transform([prediction])[0])])
            except:
                proba_dict = None
            
            # Prepare result
            result = {
                'detection_id': detection_id,
                'filename': filename,
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': proba_dict
            }
            
            # Clean up temporary files
            shutil.rmtree(temp_dir)
            
            # Store result for later retrieval
            result_dir = os.path.join(app.config['UPLOAD_FOLDER'], detection_id)
            os.makedirs(result_dir, exist_ok=True)
            with open(os.path.join(result_dir, 'result.json'), 'w') as f:
                json.dump(result, f)
            
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"[{detection_id}] Error in detection process: {e}", exc_info=True)
            # Clean up temporary files
            shutil.rmtree(temp_dir)
            return jsonify({'error': f'Error during analysis: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file format. Only APK files are allowed.'}), 400

@app.route('/results/<detection_id>', methods=['GET'])
def get_result(detection_id):
    result_path = os.path.join(app.config['UPLOAD_FOLDER'], detection_id, 'result.json')
    
    if os.path.exists(result_path):
        with open(result_path, 'r') as f:
            result = json.load(f)
        return jsonify(result)
    else:
        return jsonify({'error': 'Result not found'}), 404

@app.route('/batch', methods=['POST'])
def batch_analyze():
    # Check if models are loaded
    if graph2vec_model is None or classifier is None:
        return jsonify({'error': 'Models not loaded. Please check server logs.'}), 500
    
    # Check if the post request has the file part
    if 'files[]' not in request.files:
        return jsonify({'error': 'No files part'}), 400
    
    files = request.files.getlist('files[]')
    
    # Create batch ID
    batch_id = str(uuid.uuid4())
    batch_results = []
    
    # Create temporary directories
    temp_dir = tempfile.mkdtemp(prefix=f'maldetect_batch_{batch_id}_')
    gml_dir = os.path.join(temp_dir, 'gml')
    json_dir = os.path.join(temp_dir, 'json')
    os.makedirs(gml_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)
    
    try:
        # Process each file
        for file in files:
            if file.filename == '' or not allowed_file(file.filename):
                continue
                
            filename = secure_filename(file.filename)
            file_path = os.path.join(temp_dir, filename)
            file.save(file_path)
            
            # Generate call graph
            gml_file = analyze_apk(file_path, gml_dir)
            
            if not gml_file:
                batch_results.append({
                    'filename': filename,
                    'status': 'error',
                    'message': 'Failed to analyze APK file'
                })
                continue
            
            # Convert GML to JSON
            json_file = os.path.join(json_dir, os.path.splitext(os.path.basename(gml_file))[0] + '.json')
            if not gml_to_json(gml_file, json_file):
                batch_results.append({
                    'filename': filename,
                    'status': 'error',
                    'message': 'Failed to convert graph format'
                })
                continue
        
        # Extract features for all converted files
        documents = extract_features_from_dir(json_dir, config['graph2vec']['wl_iterations'])
        
        if not documents:
            return jsonify({
                'batch_id': batch_id,
                'status': 'error',
                'message': 'No valid graphs to analyze',
                'results': batch_results
            }), 400
            
        # Get list of JSON files
        json_files = [os.path.join(json_dir, f) for f in os.listdir(json_dir) if f.endswith('.json')]
        
        # Infer vectors using pre-trained model
        vectors_df = infer_vectors(
            graph2vec_model,
            documents,
            json_files,
            config['graph2vec']['dimensions']
        )
        
        # Make predictions
        predictions = classifier.predict(vectors_df)
        
        # Get prediction probabilities if available
        try:
            probas = classifier.predict_proba(vectors_df)
        except:
            probas = None
        
        # Prepare results
        for i, json_file in enumerate(json_files):
            file_id = os.path.splitext(os.path.basename(json_file))[0]
            
            result = {
                'filename': f"{file_id}.apk",
                'status': 'success',
                'prediction': predictions[i]
            }
            
            if probas is not None:
                proba = probas[i]
                result['probabilities'] = {
                    classifier.classes[j]: float(proba[j]) for j in range(len(classifier.classes))
                }
                result['confidence'] = float(proba[int(classifier.label_encoder.transform([predictions[i]])[0])])
                
            batch_results.append(result)
        
        # Clean up temporary files
        shutil.rmtree(temp_dir)
        
        # Store results for later retrieval
        result_dir = os.path.join(app.config['UPLOAD_FOLDER'], batch_id)
        os.makedirs(result_dir, exist_ok=True)
        
        batch_data = {
            'batch_id': batch_id,
            'status': 'success',
            'results': batch_results
        }
        
        with open(os.path.join(result_dir, 'results.json'), 'w') as f:
            json.dump(batch_data, f)
        
        return jsonify(batch_data)
        
    except Exception as e:
        logger.error(f"[{batch_id}] Error in batch processing: {e}", exc_info=True)
        # Clean up temporary files
        shutil.rmtree(temp_dir)
        return jsonify({
            'batch_id': batch_id,
            'status': 'error',
            'message': f'Error during analysis: {str(e)}',
            'results': batch_results
        }), 500

@app.route('/batch/<batch_id>', methods=['GET'])
def get_batch_results(batch_id):
    result_path = os.path.join(app.config['UPLOAD_FOLDER'], batch_id, 'results.json')
    
    if os.path.exists(result_path):
        with open(result_path, 'r') as f:
            results = json.load(f)
        return jsonify(results)
    else:
        return jsonify({'error': 'Batch results not found'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)