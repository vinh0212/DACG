#!/usr/bin/env python3
# apk_malware_swagger_api.py

import os
import sys
import tempfile
import logging
import json
import glob
import time
import joblib
import numpy as np
import pandas as pd
import hashlib  # Added for file hash calculation
from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
from gensim.models.doc2vec import Doc2Vec
import matplotlib.pyplot as plt
import networkx as nx
import base64
from io import BytesIO
import threading
from flask_restx import Api, Resource, fields, reqparse
from werkzeug.datastructures import FileStorage

# Thêm thư mục gốc vào path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import các module cần thiết từ dự án
try:
    from src.graph_extraction.apk_to_graph import analyze_apk
    from src.graph_extraction.graph_converter import process_gml_files
    from src.feature_extraction.graph2vec_model import extract_features_from_dir, infer_vectors
except ImportError as e:
    print(f"Error importing project modules: {e}")
    print("Please ensure you're running this script from the project root or correct paths are set.")
    sys.exit(1)

# Khởi tạo Flask app
app = Flask(__name__)

# Thiết lập API với Swagger UI
api = Api(
    app, 
    version='1.0', 
    title='Android Malware Detection API',
    description='API for detecting malware in Android APK files',
    doc='/swagger'  # Removed trailing slash for better compatibility
)

# Định nghĩa namespaces
ns_malware = api.namespace('api', description='Malware detection operations')

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('apk_malware_api.log')
    ]
)
logger = logging.getLogger(__name__)

# Cấu hình
GRAPH2VEC_MODEL_PATH = 'output/models/graph2vec.model'
MODELS_DIR = 'output/models'
FEATURES_DIR = 'output/features'
TEMP_DIR = 'temp_api'
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'apk'}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB max upload size

# Đường dẫn file vector
VECTORS_FILE = 'output/features/graph_vectors.csv'

# Biến toàn cục lưu trữ mô hình Graph2Vec
graph2vec_model = None
# Từ điển lưu trữ các mô hình phân loại đã tải
classifier_models = {}
# Từ điển lưu trữ các đặc trưng đã chọn cho mỗi mô hình
selected_features = {}
# Biến đếm số lượng file đã xử lý
processed_files_count = 0
# Lock cho việc xử lý file
file_processing_lock = threading.Lock()
# Bộ nhớ đệm cho file vectors
vectors_cache = None

# Tạo các thư mục cần thiết
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(os.path.join(TEMP_DIR, 'gml'), exist_ok=True)
os.makedirs(os.path.join(TEMP_DIR, 'json'), exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Định nghĩa models cho Swagger
url_model = api.model('URL', {
    'url': fields.String(required=True, description='URL to APK file')
})

model_response = api.model('ModelInfo', {
    'model_type': fields.String(description='Type of machine learning model'),
    'selected_features_count': fields.Integer(description='Number of selected features'),
    'file_path': fields.String(description='Path to model file')
})

models_response = api.model('ModelsResponse', {
    'available_models': fields.Raw(description='Information about available models'),
    'total_models': fields.Integer(description='Total number of models')
})

probability_model = api.model('Probability', {
    'benign': fields.Float(description='Probability of being benign'),
    'malicious': fields.Float(description='Probability of being malicious')
})

prediction_model = api.model('Prediction', {
    'predictions': fields.List(fields.String, description='Prediction labels (benign/malicious)'),
    'probabilities': fields.List(fields.Nested(probability_model), description='Prediction probabilities')
})

analysis_response = api.model('AnalysisResponse', {
    'file_id': fields.String(description='Unique file ID'),
    'filename': fields.String(description='Name of analyzed file'),
    'hash': fields.String(description='SHA-256 hash of file'),
    'graph_visualization': fields.String(description='Base64 encoded graph visualization'),
    'vectors': fields.Raw(description='Feature vectors extracted from APK'),
    'predictions': fields.Raw(description='Predictions from each model'),
    'vector_source': fields.String(description='Source of the feature vector (cached/generated)')
})

# Hàm tính toán hash của file
def calculate_file_hash(file_path):
    """Calculate SHA-256 hash of a file"""
    try:
        with open(file_path, 'rb') as f:
            file_hash = hashlib.sha256()
            chunk = f.read(8192)
            while chunk:
                file_hash.update(chunk)
                chunk = f.read(8192)
        return file_hash.hexdigest().upper()
    except Exception as e:
        logger.error(f"Error calculating file hash: {e}")
        return None

# Hàm tải bộ nhớ đệm vectors
def load_vectors_cache():
    """Load the vectors CSV file into memory cache"""
    global vectors_cache
    if os.path.exists(VECTORS_FILE):
        logger.info(f"Loading vectors cache from {VECTORS_FILE}")
        try:
            vectors_cache = pd.read_csv(VECTORS_FILE)
            logger.info(f"Loaded vectors for {len(vectors_cache)} samples")
        except Exception as e:
            logger.error(f"Error loading vectors cache: {e}")
            vectors_cache = None
    else:
        logger.warning(f"Vectors file not found: {VECTORS_FILE}")
        vectors_cache = None

# Hàm kiểm tra phần mở rộng của file
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Hàm tải mô hình Graph2Vec
def load_graph2vec_model():
    global graph2vec_model
    try:
        logger.info(f"Loading Graph2Vec model from {GRAPH2VEC_MODEL_PATH}")
        graph2vec_model = Doc2Vec.load(GRAPH2VEC_MODEL_PATH)
        logger.info("Graph2Vec model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load Graph2Vec model: {e}")
        sys.exit(1)

# Hàm tải mô hình phân loại và các đặc trưng đã chọn
def load_classifier_models():
    global classifier_models, selected_features
    
    # Tìm tất cả các file mô hình
    model_files = glob.glob(os.path.join(MODELS_DIR, '*.pkl'))
    
    for model_file in model_files:
        model_name = os.path.basename(model_file).split('_model.pkl')[0]
        features_file = os.path.join(FEATURES_DIR, f"{model_name}_selected_features.csv")
        
        try:
            # Tải mô hình
            logger.info(f"Loading classifier model: {model_file}")
            model = joblib.load(model_file)
            classifier_models[model_name] = model
            
            # Tải đặc trưng đã chọn
            if os.path.exists(features_file):
                logger.info(f"Loading selected features: {features_file}")
                features_df = pd.read_csv(features_file)
                selected_features[model_name] = features_df['feature'].tolist()
                logger.info(f"Loaded {len(selected_features[model_name])} features for {model_name}")
            else:
                logger.warning(f"Selected features file not found: {features_file}")
                selected_features[model_name] = []
                
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
    
    logger.info(f"Loaded {len(classifier_models)} classifier models")

# Hàm tạo ID duy nhất cho file
def generate_file_id():
    global processed_files_count
    with file_processing_lock:
        processed_files_count += 1
        return f"file_{time.strftime('%Y%m%d%H%M%S')}_{processed_files_count}"

# Hàm tạo đồ thị từ file gml
def create_graph_image(gml_file):
    try:
        # Đọc đồ thị từ file GML
        G = nx.read_gml(gml_file)
        
        # Tạo hình ảnh đồ thị
        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=False, node_size=30, 
                node_color='blue', edge_color='gray', alpha=0.7)
        
        # Lưu hình ảnh vào buffer
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close()
        buf.seek(0)
        
        # Mã hóa base64
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        return img_str
    except Exception as e:
        logger.error(f"Error creating graph image: {e}")
        return None

# Hàm dự đoán với một mô hình cụ thể
def predict_with_model(model_name, vectors_df):
    if model_name not in classifier_models:
        return {"error": f"Model {model_name} not found"}
    
    # Lấy mô hình và đặc trưng đã chọn
    model = classifier_models[model_name]
    features = selected_features.get(model_name, [])
    
    # Trích xuất đặc trưng đã chọn nếu có
    if 'graph_id' in vectors_df.columns:
        graph_ids = vectors_df['graph_id'].values
        X = vectors_df.drop('graph_id', axis=1)
    else:
        graph_ids = None
        X = vectors_df
    
    # Kiểm tra và lọc đặc trưng
    if features and all(f in X.columns for f in features):
        logger.info(f"Using {len(features)} selected features for {model_name}")
        X_filtered = X[features]
    else:
        logger.warning(f"No selected features found for {model_name}, using raw vectors")
        X_filtered = X
    
    # Kiểm tra số lượng đặc trưng
    if hasattr(model, 'n_features_in_'):
        n_expected = model.n_features_in_
        n_actual = X_filtered.shape[1]
        
        if n_expected != n_actual:
            return {"error": f"Feature count mismatch: model expects {n_expected}, got {n_actual}"}
    
    try:
        # Xử lý trường hợp model là dictionary hoặc trực tiếp
        classifier = model.get('model', model) if isinstance(model, dict) else model
        
        # Dự đoán
        predictions = classifier.predict(X_filtered.values)
        
        # Chuyển đổi kết quả dự đoán
        prediction_labels = ['malicious' if p == 1 else 'benign' for p in predictions]
        
        # Tạo xác suất dự đoán nếu có thể
        probabilities = None
        if hasattr(classifier, 'predict_proba'):
            try:
                proba = classifier.predict_proba(X_filtered.values)
                probabilities = [{
                    'benign': float(p[0]),
                    'malicious': float(p[1])
                } for p in proba]
            except Exception as e:
                logger.warning(f"Error getting probabilities: {e}")
        
        return {
            "predictions": prediction_labels,
            "probabilities": probabilities
        }
    except Exception as e:
        logger.error(f"Error making predictions with {model_name}: {e}")
        return {"error": str(e)}

# Hàm xử lý file APK
def process_apk_file(file_path, file_id):
    try:
        # Tạo thư mục tạm thời
        temp_gml_dir = os.path.join(TEMP_DIR, 'gml', file_id)
        temp_json_dir = os.path.join(TEMP_DIR, 'json', file_id)
        os.makedirs(temp_gml_dir, exist_ok=True)
        os.makedirs(temp_json_dir, exist_ok=True)
        
        # Tính toán hash của file
        file_hash = calculate_file_hash(file_path)
        logger.info(f"File hash: {file_hash}")
        
        # Kiểm tra xem hash có tồn tại trong bộ nhớ đệm vector không
        vector_source = "generated"
        graph_image = None
        vectors_df = None
        
        if vectors_cache is not None and file_hash in vectors_cache['graph_id'].values:
            # Nếu tìm thấy hash, sử dụng vector đã có
            logger.info(f"Found existing vector for hash: {file_hash}")
            vectors_df = vectors_cache[vectors_cache['graph_id'] == file_hash].copy()
            vector_source = "cached"
        else:
            # Nếu không tìm thấy, tiến hành phân tích
            logger.info(f"No existing vector found for hash: {file_hash}, generating new vectors")
            
            # Bước 1: Tạo đồ thị gọi từ file APK
            logger.info(f"Analyzing APK file: {file_path}")
            gml_file = analyze_apk(file_path, temp_gml_dir)
            
            if not gml_file:
                return {"error": "Failed to generate graph from APK file"}
            
            # Bước 2: Chuyển đổi GML sang JSON
            logger.info("Converting GML to JSON")
            json_files = process_gml_files(temp_gml_dir, temp_json_dir)
            
            if not json_files:
                return {"error": "Failed to convert GML to JSON"}
            
            # Bước 3: Trích xuất đặc trưng và tạo vector
            logger.info("Extracting features and generating vectors")
            documents = extract_features_from_dir(temp_json_dir, wl_iterations=2)
            
            if not documents:
                return {"error": "Failed to extract features from graphs"}
            
            # Sử dụng mô hình Graph2Vec để tạo vector
            vectors_df = infer_vectors(graph2vec_model, documents, json_files, graph2vec_model.vector_size)
            
            # Bước 4: Tạo hình ảnh đồ thị
            logger.info("Creating graph visualization")
            graph_image = create_graph_image(gml_file)
        
        # Bước 5: Dự đoán với tất cả các mô hình đã tải
        logger.info("Making predictions with all models")
        predictions = {}
        for model_name in classifier_models.keys():
            predictions[model_name] = predict_with_model(model_name, vectors_df)
        
        # Chuẩn bị kết quả
        result = {
            "file_id": file_id,
            "filename": os.path.basename(file_path),
            "hash": file_hash,
            "graph_visualization": graph_image,
            "vectors": vectors_df.to_dict(orient='records'),
            "predictions": predictions,
            "vector_source": vector_source
        }
        
        return result
    except Exception as e:
        logger.error(f"Error processing APK file: {e}")
        return {"error": str(e)}
    finally:
        # Dọn dẹp thư mục tạm nếu cần
        try:
            import shutil
            if os.path.exists(temp_gml_dir):
                shutil.rmtree(temp_gml_dir)
            if os.path.exists(temp_json_dir):
                shutil.rmtree(temp_json_dir)
        except Exception as e:
            logger.warning(f"Error cleaning up temporary directories: {e}")

# Đăng ký upload parser cho Swagger
upload_parser = api.parser()
upload_parser.add_argument('file', location='files', type=FileStorage, required=True, help='APK file to analyze')

# API endpoint cho upload file
@ns_malware.route('/analyze')
class AnalyzeAPI(Resource):
    @api.expect(upload_parser)
    @api.response(200, 'Success', analysis_response)
    @api.response(400, 'Bad Request')
    @api.response(500, 'Internal Server Error')
    def post(self):
        """Upload and analyze an APK file"""
        args = upload_parser.parse_args()
        file = args['file']
        
        # Kiểm tra xem file có tên không
        if file.filename == '':
            return {"error": "No selected file"}, 400
        
        # Kiểm tra xem file có phải là APK không
        if not allowed_file(file.filename):
            return {"error": "File type not allowed. Only APK files are accepted."}, 400
        
        try:
            # Tạo ID cho file
            file_id = generate_file_id()
            filename = secure_filename(file.filename)
            file_path = os.path.join(UPLOAD_FOLDER, f"{file_id}_{filename}")
            
            # Lưu file
            file.save(file_path)
            logger.info(f"File uploaded: {file_path}")
            
            # Xử lý file
            result = process_apk_file(file_path, file_id)
            
            # Xóa file sau khi xử lý
            if os.path.exists(file_path):
                os.remove(file_path)
            
            # Trả về kết quả
            return result
        except Exception as e:
            logger.error(f"Error processing request: {e}")
            return {"error": str(e)}, 500

# API endpoint cho phân tích qua URL
@ns_malware.route('/analyze_url')
class AnalyzeUrlAPI(Resource):
    @api.expect(url_model)
    @api.response(200, 'Success', analysis_response)
    @api.response(400, 'Bad Request')
    @api.response(500, 'Internal Server Error')
    def post(self):
        """Download and analyze an APK file from a URL"""
        data = request.json
        
        if not data or 'url' not in data:
            return {"error": "URL is required"}, 400
        
        url = data['url']
        
        try:
            # Tạo thư mục tạm
            with tempfile.TemporaryDirectory() as tmp_dir:
                # Tải file từ URL
                import requests
                file_id = generate_file_id()
                filename = f"downloaded_apk_{file_id}.apk"
                file_path = os.path.join(tmp_dir, filename)
                
                response = requests.get(url, stream=True)
                if response.status_code != 200:
                    return {"error": f"Failed to download file: HTTP {response.status_code}"}, 400
                
                with open(file_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                logger.info(f"File downloaded from URL: {url}")
                
                # Xử lý file
                result = process_apk_file(file_path, file_id)
                
                # Trả về kết quả
                return result
        except Exception as e:
            logger.error(f"Error processing URL: {e}")
            return {"error": str(e)}, 500

# API endpoint để liệt kê các mô hình có sẵn
@ns_malware.route('/models')
class ModelsAPI(Resource):
    @api.response(200, 'Success', models_response)
    def get(self):
        """List all available classification models"""
        models_info = {}
        
        for model_name, model in classifier_models.items():
            # Xác định classifier từ model (có thể là dictionary hoặc trực tiếp)
            classifier = model.get('model', model) if isinstance(model, dict) else model
            
            # Lấy thông tin về mô hình
            model_type = type(classifier).__name__
            features_count = len(selected_features.get(model_name, []))
            
            models_info[model_name] = {
                "model_type": model_type,
                "selected_features_count": features_count,
                "file_path": os.path.join(MODELS_DIR, f"{model_name}_model.pkl")
            }
        
        return {
            "available_models": models_info,
            "total_models": len(models_info)
        }

# API endpoint về thông tin hệ thống
@ns_malware.route('/info')
class InfoAPI(Resource):
    def get(self):
        """Get system and API information"""
        return {
            "system": {
                "graph2vec_model": GRAPH2VEC_MODEL_PATH,
                "models_directory": MODELS_DIR,
                "features_directory": FEATURES_DIR,
                "vectors_file": VECTORS_FILE,
                "vectors_cached": vectors_cache is not None and len(vectors_cache) > 0,
                "vectors_count": len(vectors_cache) if vectors_cache is not None else 0,
                "processed_files": processed_files_count,
                "available_models": list(classifier_models.keys())
            },
            "api_version": "1.0",
            "documentation": "/swagger"
        }

# Thêm trang chủ chuyển hướng
@app.route('/')
def home():
    return """
    <html>
    <head>
        <title>Android Malware Detection API</title>
        <style>
            body { font-family: Arial, sans-serif; line-height: 1.6; margin: 0; padding: 20px; }
            .container { max-width: 800px; margin: 0 auto; }
            h1 { color: #333; }
            .links { margin-top: 20px; }
            .links a { display: inline-block; margin-right: 20px; text-decoration: none; 
                    background-color: #4CAF50; color: white; padding: 10px 15px; border-radius: 4px; }
            .links a:hover { background-color: #45a049; }
        </style>
        <script>
            // Automatically redirect to Swagger UI
            window.onload = function() {
                window.location.href = '/swagger';
            }
        </script>
    </head>
    <body>
        <div class="container">
            <h1>Android Malware Detection API</h1>
            <p>Welcome to the Android Malware Detection API. This service provides API endpoints for analyzing Android APK files for potential malware.</p>
            <div class="links">
                <a href="/swagger">API Documentation</a>
                <a href="/api/info">System Information</a>
            </div>
        </div>
    </body>
    </html>
    """

# Khởi động server
if __name__ == '__main__':
    # Tải mô hình Graph2Vec
    load_graph2vec_model()
    
    # Tải các mô hình phân loại
    load_classifier_models()
    
    # Tải bộ nhớ đệm vectors
    load_vectors_cache()
    
    # Điều chỉnh cấu hình Flask
    app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH
    
    # Khởi động server với port an toàn
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 8080))  # Changed to port 8080 which is safer
    
    logger.info(f"Starting server on {host}:{port}")
    logger.info(f"Swagger UI available at http://{host}:{port}/swagger")
    app.run(host=host, port=port, debug=False)