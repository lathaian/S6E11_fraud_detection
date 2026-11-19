# Hướng dẫn tự triển khai pipeline

## Các khái niệm cần hiểu

- `X`: mỗi dòng là giao dịch, mỗi cột là thông tin có thể biết lúc dự đoán.
  `y`: nhãn 0/1 từ train. Loader đã loại ID và target khỏi X.
- `fit(X_train, y_train)`: học từ training. Encoder, imputer, scaler và phép FE
  có thống kê cũng học khi fit; vì vậy không được fit chúng trước khi chia holdout.
- `predict_proba(X_val)`: trả ma trận xác suất theo `classes_`. Với `[0,1]`, cột
  thứ hai là xác suất fraud. `predict()` áp ngưỡng và không phù hợp để chấm ROC-AUC.
- `Pipeline`: chuỗi transformer rồi classifier. Khi pipeline.fit trên training,
  các bước chỉ nhìn training; khi dự đoán, dùng lại đúng bước đã học.
- `ColumnTransformer`: cho phép xử lý numeric/category/bool theo các nhánh khác nhau.
  Mỗi người tự quyết định cấu trúc; không có preprocessing chung bắt buộc.
- Holdout: một phần labeled train giữ lại để ước lượng chất lượng trên dữ liệu
  chưa fit. Kaggle test không có nhãn, không thể thay holdout.

Ví dụ scaler học trung bình: nếu lấy trung bình cả validation, thông tin validation
đã ảnh hưởng mô hình. Đặt scaler trong pipeline giải quyết đường fit thông thường;
nếu tự tạo feature từ bảng toàn bộ dữ liệu trước pipeline, vẫn có thể leakage.

## Giao diện cần thực hiện

Chỉnh **một** trong [logistic.py](../src/models/logistic.py),
[random_forest.py](../src/models/random_forest.py), [boosting.py](../src/models/boosting.py).
Thay `NotImplementedError` bằng pipeline do chính bạn thiết kế. Không fit, đọc CSV
hoặc chạy experiment ngay khi import module.

Đây là khung kiến trúc minh họa, **chưa chạy được** cho tới khi bạn định nghĩa
`preprocessor` và `classifier`; không phải lời giải model:

```python
from sklearn.pipeline import Pipeline

def build_pipeline():
    # TODO: tự tạo preprocessor; không gọi fit tại đây.
    # TODO: tự tạo classifier với cấu hình được ghi rõ.
    return Pipeline([
        ("preprocess", preprocessor),
        ("classifier", classifier),
    ])
```

A cân nhắc scaling và encoding cho quan hệ tuyến tính. B cân nhắc encoding và
độ lớn ma trận cho cây. C nghiên cứu categorical dtype/encoding, giới hạn số mức,
unknown category và dữ liệu sparse/dense của HistGradientBoosting. Không copy
mù quáng pipeline của người khác; cùng feature gốc không có nghĩa cùng representation.

## Kịch bản experiment khi model đã được viết

Chạy từ root repository. Đổi import và model_name theo người thực hiện.

```python
from pathlib import Path
import pandas as pd
from src.data_loader import load_data
from src.split import get_or_create_split
from src.experiment import run_experiment
from src.models.logistic import build_pipeline  # A; B/C đổi module

X, y, X_test, test_ids = load_data("data")
train_ids = pd.read_csv("data/train.csv", usecols=["id"])["id"]
train_idx, val_idx = get_or_create_split(X, y, train_ids)

# Chỉ để hiểu indices; run_experiment tự chia các phần này.
X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

report = run_experiment(
    build_pipeline(), X, y, train_idx, val_idx,
    model_name="A_logistic_baseline", seed=42,
    output_path=Path("results/A_logistic_baseline_001.json"),
    notes="Feature gốc; mô tả preprocessing/cấu hình do A chọn.",
)
print(report["roc_auc"])
```

Helper clone estimator trước fit, vì vậy pipeline bạn truyền không bị fit tại chỗ.
Log gồm ROC-AUC, seed split, class fractions, fingerprint indices, params, thời gian
và phiên bản. Params là bản mô tả JSON (`repr` cho transformer), không phải file
khôi phục estimator. Muốn tái lập phải giữ mã pipeline và dữ liệu/split giống nhau.
Helper không tự xác minh fingerprint dataset; hãy gọi `get_or_create_split` trước.

Nếu muốn hiểu thao tác thủ công, dùng **thay cho** helper trong một lần thử:

```python
from src.evaluate import evaluate
from src.validation import positive_probabilities

pipeline = build_pipeline()
pipeline.fit(X_train, y_train)
prob = positive_probabilities(pipeline, X_val)  # tự tìm đúng cột lớp 1
print(evaluate(y_val, prob))
# Nếu pipeline.classes_ là [0, 1], tương đương predict_proba(X_val)[:, 1].
```

## Thử FE và tuning có kiểm soát

1. Baseline với feature gốc, preprocessing bắt buộc của model và cấu hình cố định.
2. Đọc notebook chung, chọn một giả thuyết; mô tả nguồn dữ liệu và tính sẵn có lúc dự đoán.
3. Feature thuần từng dòng có thể viết transformer; feature học trung bình/tần suất/
   từ điển phải có `fit`/`transform` và đặt trong pipeline.
4. Chạy lại cùng indices, ghi tên run mới và so sánh AUC với baseline của chính model.
5. Sau FE, thử một số cấu hình hyperparameter có lý do; ghi params và seed model.
   Đừng thay cả FE, split và model params rồi quy kết cải thiện cho một feature.
6. Feature có ích cho nhiều model mới cân nhắc đưa vào module dùng chung với tests.

Không tự thêm SMOTE, CV hay feature selection. Không chọn feature qua nhãn holdout.
Tuning nhiều lần theo cùng holdout có thể overfit quy trình lựa chọn; cần thống nhất
đánh giá vững hơn sau giai đoạn baseline. `is_ai_generated_scam_attempt` được giữ
nguyên; điều tra xem có biết trước quyết định fraud hay được tạo sau nhãn.

## Refit cuối cùng và submission

Chỉ thực hiện sau khi chọn cấu hình cố định. Dùng factory đúng model đã chọn,
khởi tạo pipeline **mới**, giữ preprocessing của nó, fit tất cả labeled rows:

```python
from src.submission import create_submission
from src.validation import positive_probabilities

final_pipeline = build_pipeline()
final_pipeline.fit(X, y)
test_prob = positive_probabilities(final_pipeline, X_test)
path = create_submission(test_ids, test_prob, "results/submission_selected_001.csv")
print(path.resolve())
```

Không báo training score của final refit như holdout score. Loader và exporter đã
kiểm tra schema/ID/thứ tự; nhóm vẫn mở CSV kiểm tra hai cột `id,is_fraud`, số dòng,
xác suất hữu hạn [0,1]. Upload thủ công trên Kaggle; code không upload.

Demo có thể chạy ngay: `python -m scripts.smoke_test`. Nó dùng DummyClassifier
và CSV tổng hợp trong thư mục tạm, không phải một trong ba baseline thi đấu.
