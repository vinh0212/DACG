# Phát hiện phần mềm độc hại Android bằng Graph Embeddings

Một hệ thống dựa trên học máy để phát hiện phần mềm độc hại trong các tệp APK Android bằng cách sử dụng biểu diễn đồ thị và vector nhúng Graph2Vec.

## Thông tin về đề tài

**Họ và tên**: Đặng Quang Vinh  
**Mã học viên**: D54.B10.AT.024  
**Đề tài thuộc môn**: An toàn trên thiết bị di động

Trong quá trình phát triển và hoàn thiện dự án này, tôi đảm nhiệm các công việc sau:

- Dịch lại nội dung bài báo nghiên cứu làm cơ sở cho việc triển khai hệ thống.
- Bổ sung REST API để phục vụ việc phân tích và phát hiện mã độc qua giao diện dịch vụ web.
- Tích hợp Swagger UI để tài liệu hóa API và hỗ trợ kiểm thử endpoint thuận tiện.

## Tổng quan

Dự án này triển khai một cách tiếp cận toàn diện để phát hiện các ứng dụng Android độc hại bằng cách biểu diễn APK dưới dạng đồ thị và sử dụng vector nhúng đồ thị để phân loại. Hệ thống hoạt động qua các bước chính sau:

1. **Trích xuất đồ thị**: Chuyển đổi tệp APK thành đồ thị lời gọi bằng phân tích tĩnh
2. **Chuyển đổi đồ thị**: Biến đổi đồ thị thô sang định dạng JSON chuẩn hóa
3. **Trích xuất đặc trưng**: Sử dụng Graph2Vec để tạo vector nhúng cho các đồ thị
4. **Chọn lọc đặc trưng**: Áp dụng nhiều kỹ thuật khác nhau để chọn các đặc trưng tối ưu
5. **Phân loại**: Huấn luyện các mô hình để phân biệt giữa ứng dụng lành tính và ứng dụng độc hại

## Bài báo nghiên cứu

Dự án này dựa trên bài báo nghiên cứu:

**Tiêu đề**: A static method for detecting android malware based on directed API call  
**Tác giả**: Tri Duc Nguyen, Manh Vu Minh, Huy-Trung Nguyen, H. Viet Le, Xuan Cho Do  
**Tạp chí**: International Journal of Web Information Systems  
**DOI**: [10.1108/IJWIS-03-2024-0095](https://doi.org/10.1108/IJWIS-03-2024-0095)  
**Liên kết**: [Emerald Insight](https://www.emerald.com/insight/1744-0084.htm)

Bài báo cho thấy hiệu quả của Directed API Call Graphs (DACGs) trong phát hiện mã độc Android, đạt được:
- True Positive Rate (TPR) > 97%
- False Positive Rate (FPR) < 1% 
- Điểm AUC khoảng 0.98

## Cấu trúc thư mục

```
malware-detection/
├── src/
│   ├── graph_extraction/  - Các mô-đun chuyển APK thành đồ thị
│   ├── feature_extraction/ - Cài đặt Graph2Vec
│   ├── feature_selection/ - Các kỹ thuật chọn lọc đặc trưng
│   ├── classification/ - Các bộ phân loại học máy
│   └── utils/ - Hàm hỗ trợ và tiện ích
├── scripts/
│   ├── train_model.py - Huấn luyện các mô hình phát hiện mã độc
│   └── detect_malware.py - Chạy phát hiện trên các tệp APK
├── apk_malware_api.py - REST API với giao diện Swagger UI
├── models/ - Các mô hình phân loại đã lưu
│   ├── random_forest_model.pkl
│   ├── svm_model.pkl
│   ├── xgboost_model.pkl
│   ├── gbm_model.pkl
│   └── knn_model.pkl
├── features/ - Các đặc trưng đã chọn cho từng mô hình
│   ├── random_forest_selected_features.csv
│   ├── svm_selected_features.csv
│   ├── xgboost_selected_features.csv
│   ├── gbm_selected_features.csv
│   └── knn_selected_features.csv
├── output/ - Kết quả và đầu ra của quá trình huấn luyện
│   ├── models/
│   │   └── graph2vec.model - Mô hình Graph2Vec đã huấn luyện
│   ├── gml/ - Các tệp đồ thị đã trích xuất
│   ├── json/ - Các đồ thị JSON đã chuyển đổi
│   ├── features/ - Các vector đặc trưng đã trích xuất
│   └── results/ - Các chỉ số đánh giá và trực quan hóa
└── README.md
```

## Cài đặt

### Điều kiện tiên quyết

- Python 3.7+
- Androguard (để phân tích APK)
- NetworkX (để xử lý đồ thị)
- Scikit-learn, XGBoost (cho học máy)
- Flask, Flask-RESTx (cho API)

### Thiết lập

1. Clone repository
2. Cài đặt các gói cần thiết:
   ```
   pip install -r requirements.txt
   ```

## Ví dụ sử dụng

### Huấn luyện mô hình

Script `train_model.py` cho phép huấn luyện các mô hình phát hiện mã độc mới:

```bash
# Cách dùng cơ bản với tham số mặc định
python scripts/train_model.py --malicious-dir /path/to/malicious/apks \
                          --benign-dir /path/to/benign/apks \
                          --output-dir ./output

# Huấn luyện một bộ phân loại cụ thể với tinh chỉnh siêu tham số
python scripts/train_model.py --malicious-dir /path/to/malicious/apks \
                          --benign-dir /path/to/benign/apks \
                          --classifier xgboost \
                          --tune-hyperparams \
                          --output-dir ./output

# Ví dụ đầy đủ có chọn lọc đặc trưng
python scripts/train_model.py --malicious-dir /path/to/malicious/apks \
                          --benign-dir /path/to/benign/apks \
                          --dimensions 256 \
                          --wl-iterations 3 \
                          --epochs 15 \
                          --feature-selection univariate \
                          --n-features 100 \
                          --classifier random_forest \
                          --output-dir ./output
```

### Huấn luyện classifier từ CSV embedding có sẵn

Nếu đã có sẵn các file embedding sinh từ Graph2Vec, ví dụ:

- `malwarewithlabel.csv`: chứa mẫu mã độc
- `normalwithlabel.csv` hoặc `benignwithlabel.csv`: chứa mẫu lành tính
- `graph2vec.model`: mô hình Graph2Vec đã dùng để sinh embedding

thì có thể huấn luyện trực tiếp classifier `.pkl` mà không cần chạy lại bước trích xuất đồ thị hoặc train Graph2Vec. Các file CSV cần có dạng:

```csv
type,x_0,x_1,...,x_127,label
sample_id,0.12,-0.45,...,0.31,1
```

Trong đó:
- `type`: định danh mẫu hoặc graph
- `x_0` đến `x_127`: vector embedding
- `label`: nhãn phân loại, thường là `1` cho mã độc và `0` cho lành tính

Ví dụ huấn luyện KNN và lưu ra file `.pkl`:

```bash
python scripts/train_model.py \
  --malware-csv apk-classifi-base-on-graphapi-main/Refactor/Data/features/malwarewithlabel.csv \
  --benign-csv apk-classifi-base-on-graphapi-main/Refactor/Data/features/normalwithlabel.csv \
  --existing-graph2vec-model apk-classifi-base-on-graphapi-main/Refactor/model/graph2vec.model \
  --classifier knn \
  --output-dir ./output/csv_knn
```

Kết quả chính:

```text
output/csv_knn/models/knn_classifier.pkl
output/csv_knn/features/graph_vectors.csv
output/csv_knn/features/labels.csv
output/csv_knn/results/metrics.csv
output/csv_knn/results/classification_report.txt
```

Có thể thay `--classifier knn` bằng các mô hình khác:

```bash
--classifier random_forest
--classifier svm
--classifier xgboost
--classifier gbm
--classifier mlp
```

Nếu tên cột khác mặc định, có thể chỉ định lại:

```bash
python scripts/train_model.py \
  --malware-csv /path/to/malwarewithlabel.csv \
  --benign-csv /path/to/benignwithlabel.csv \
  --label-column label \
  --id-column type \
  --classifier knn \
  --output-dir ./output/csv_knn
```

Lưu ý: trong luồng CSV, `graph2vec.model` được dùng như mô hình đã sinh ra embedding. Classifier `.pkl` được huấn luyện trực tiếp từ các cột vector `x_*` và nhãn `label`.

### Phát hiện mã độc

Sử dụng `detect_malware.py` để phân tích các tệp APK mới:

```bash
# Phân tích một tệp APK đơn lẻ
python scripts/detect_malware.py -f /path/to/suspicious.apk \
                                        --graph2vec-model output/models/graph2vec.model \
                                        --classifier-model models/random_forest_model.pkl \
                                        --output-dir ./detection_results

# Phân tích tất cả APK trong một thư mục
python scripts/detect_malware.py -d /path/to/apk/directory \
                                        --graph2vec-model output/models/graph2vec.model \
                                        --classifier-model models/xgboost_model.pkl \
                                        --output-dir ./detection_results
```

### Chạy máy chủ API

API cung cấp giao diện phát hiện mã độc thông qua dịch vụ web:

```bash
# Khởi động máy chủ API
python api/apk_malware_api.py

# Truy cập Swagger UI tại http://localhost:5000/swagger/
```

## Tích hợp API

Hệ thống bao gồm một RESTful API có tài liệu Swagger, có thể được tích hợp vào các ứng dụng khác để phát hiện mã độc. API được xây dựng bằng Flask và Flask-RESTx.

### Các endpoint API

- **POST /api/analyze**: Tải lên và phân tích một tệp APK
  ```bash
  curl -X POST -F "file=@/path/to/suspicious.apk" http://localhost:5000/api/analyze
  ```

- **POST /api/analyze_url**: Phân tích một APK từ URL
  ```bash
  curl -X POST -H "Content-Type: application/json" \
       -d '{"url":"https://example.com/sample.apk"}' \
       http://localhost:5000/api/analyze_url
  ```

- **GET /api/models**: Liệt kê tất cả các mô hình phân loại khả dụng
  ```bash
  curl -X GET http://localhost:5000/api/models
  ```

- **GET /api/info**: Lấy thông tin hệ thống và API
  ```bash
  curl -X GET http://localhost:5000/api/info
  ```

### Ví dụ: Tích hợp với ứng dụng Python

```python
import requests
import json

# Phân tích một tệp APK
def analyze_apk(api_url, apk_path):
    files = {'file': open(apk_path, 'rb')}
    response = requests.post(f"{api_url}/api/analyze", files=files)
    return response.json()

# Phân tích một APK từ URL
def analyze_apk_url(api_url, apk_url):
    data = {"url": apk_url}
    response = requests.post(
        f"{api_url}/api/analyze_url", 
        json=data
    )
    return response.json()

# Lấy danh sách mô hình khả dụng
def get_models(api_url):
    response = requests.get(f"{api_url}/api/models")
    return response.json()

# Ví dụ sử dụng
api_url = "http://localhost:5000"
result = analyze_apk(api_url, "path/to/sample.apk")
print(json.dumps(result, indent=2))

# Xử lý kết quả
if "predictions" in result:
    for model_name, prediction in result["predictions"].items():
        print(f"Model {model_name}: {prediction['predictions'][0]}")
        if "probabilities" in prediction and prediction["probabilities"]:
            prob = prediction["probabilities"][0]
            print(f"  Confidence: Malicious {prob['malicious']:.2f}, Benign {prob['benign']:.2f}")
```

## Mô hình và đặc trưng

Hệ thống bao gồm nhiều mô hình học máy, mỗi mô hình có một tập đặc trưng được chọn riêng:

| Model | Mô tả | Đường dẫn mô hình | Đường dẫn đặc trưng |
|-------|-------------|------|--------------|
| Random Forest | Mô hình tổ hợp dựa trên cây | models/random_forest_model.pkl | features/random_forest_selected_features.csv |
| SVM | Máy vector hỗ trợ | models/svm_model.pkl | features/svm_selected_features.csv |
| XGBoost | Gradient Boosting | models/xgboost_model.pkl | features/xgboost_selected_features.csv |
| GBM | Máy tăng cường gradient | models/gbm_model.pkl | features/gbm_selected_features.csv |
| KNN | K láng giềng gần nhất | models/knn_model.pkl | features/knn_selected_features.csv |
| MLP | Perceptron đa lớp | models/mlp_model.pkl | features/mlp_selected_features.csv |

Mô hình Graph2Vec dùng để sinh vector nhúng đồ thị được lưu tại `output/models/graph2vec.model`.

## Các phương pháp chọn lọc đặc trưng

Hệ thống hỗ trợ một số phương pháp chọn lọc đặc trưng:

- **variance**: Loại bỏ các đặc trưng có phương sai thấp
- **univariate**: Chọn đặc trưng dựa trên các phép kiểm định thống kê đơn biến
- **rfe**: Recursive Feature Elimination
- **model**: Chọn đặc trưng dựa trên mô hình
- **pca**: Phân tích thành phần chính

## Quy trình mẫu

1. **Huấn luyện mô hình** với bộ dữ liệu gồm các APK độc hại và lành tính đã biết:
   ```bash
   python scripts/train_model.py --malicious-dir dataset/malicious \
                             --benign-dir dataset/benign \
                             --classifier random_forest \
                             --feature-selection univariate
   ```

2. **Phân tích các APK đáng ngờ** bằng các mô hình đã huấn luyện:
   ```bash
   python scripts/detect_malware_integrated.py -f suspicious.apk \
                                          --graph2vec-model output/models/graph2vec.model \
                                          --classifier-model models/random_forest_model.pkl
   ```

3. **Triển khai API** để tích hợp với các hệ thống khác:
   ```bash
   python api/apk_malware_swagger_api.py
   ```

4. **Tích hợp với các ứng dụng bảo mật di động**:
   - Sử dụng các endpoint API để xây dựng dịch vụ quét bảo mật
   - Cài đặt mã phía client để giao tiếp với API
   - Xử lý kết quả phân tích để cung cấp báo cáo bảo mật thân thiện với người dùng

## Định dạng đầu ra

Kết quả phát hiện được lưu ở định dạng CSV với các cột sau:
- **graph_id**: Định danh cho APK được phân tích
- **prediction**: Kết quả phân loại (benign/malicious)
- **prob_benign**: Xác suất là lành tính
- **prob_malicious**: Xác suất là độc hại

## Ghi chú

- Máy chủ API yêu cầu mô hình Graph2Vec và các mô hình phân loại phải có sẵn tại các đường dẫn đã cấu hình
- Để có kết quả tối ưu, cần đảm bảo các mô hình phân loại và các đặc trưng đã chọn tương ứng được ghép đúng với nhau
- Việc xử lý các tệp APK lớn có thể yêu cầu đáng kể về bộ nhớ và tài nguyên CPU
