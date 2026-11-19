# S6E11 — Nền tảng chung cho nhóm phát hiện gian lận

Dự án Python 3.11 cho ba thành viên tham gia Kaggle Playground Series S6E11,
phân loại giao dịch thẻ tín dụng với target `is_fraud` và metric **ROC-AUC**.
Đây là hạ tầng dùng chung đã triển khai; ba model thi đấu **chưa được triển khai**.
Không có điểm benchmark hoặc kết quả leaderboard được điền sẵn.

Repository là thư mục hiện có chứa README này: `S6E11_base_code`. Mở terminal
ngay tại đây; không tạo thêm một project con. Nếu VS Code đang mở thư mục cha
`S6E11_base_code_starter`, chạy `cd .\S6E11_base_code` trước các lệnh bên dưới.

**Trạng thái GitHub:** chỉ chuẩn bị project local. Chưa khởi tạo remote, tạo
repository GitHub, commit, push hay thay đổi Git remote. Các lệnh cộng tác trong
phần I là hướng dẫn cho giai đoạn sau khi nhóm review và thiết lập GitHub riêng.

## A. Hiểu bài toán trước khi chạy

Gian lận thẻ tín dụng là giao dịch có dấu hiệu sử dụng thẻ trái phép/lừa đảo.
Mỗi dòng CSV là một giao dịch. **X** là bảng feature như số tiền, loại thiết bị,
kênh thanh toán; **y** là nhãn `0` (không gian lận) hoặc `1` (gian lận). Đây là
supervised binary classification: học từ giao dịch đã có nhãn để chấm xác suất
cho giao dịch mới. Ví dụ xác suất 0.8 nghĩa là model đánh giá rủi ro cao, không
có nghĩa ta đã xác nhận giao dịch đó gian lận.

| File dữ liệu | Vai trò |
|---|---|
| `data/train.csv` | Có `id`, feature và `is_fraud`; dùng phát triển, holdout và final refit |
| `data/test.csv` | Có `id` và feature, không có target; chỉ dùng dự đoán submission |
| `data/sample_submission.csv` | Quy định cột `id,is_fraud` và thứ tự ID; giá trị mẫu không phải dự đoán của nhóm |

Các đường dẫn trên tính từ root repository và chỉ tồn tại trên máy đã tải dữ liệu.
CSV được Git ignore nên không có liên kết tải từ repository GitHub. Sau khi clone,
tự tải ba file từ cuộc thi Kaggle, giải nén vào `data/` như hướng dẫn phần C.3;
không stage hoặc commit CSV lên Git.

Fraud thường hiếm hơn giao dịch thường. Vì vậy accuracy cao có thể chỉ do luôn
đoán lớp 0. **ROC-AUC** đo khả năng xếp giao dịch fraud cao hơn non-fraud trên
nhiều ngưỡng: 0.5 là mức xếp hạng ngẫu nhiên, 1 là thứ tự hoàn hảo trên tập đang
đo. Dùng xác suất lớp 1 từ `predict_proba`, không dùng nhãn từ `predict()`.
AUC tốt không tự quyết định ngưỡng cảnh báo hoặc bảo đảm precision tốt khi fraud hiếm.

Audit phải chạy lại trên CSV thật; code không hardcode số dòng hay số feature.
Các feature dự kiến gồm numeric, categorical string và boolean. Không giả định
không có missing/outlier chỉ vì một bản audit cũ không có. Mục tiêu nhóm là so
sánh công bằng ba pipeline trên cùng holdout, tìm FE hữu ích, rồi nộp một pipeline
đã chốt. [Notebook EDA](notebooks/01_eda.ipynb) là tài nguyên chung cho cả A/B/C.

## B. Cấu trúc và hợp đồng của project

```text
S6E11_base_code/
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
├── data/
│   ├── .gitkeep
│   ├── train.csv                 # local, không đưa lên Git
│   ├── test.csv                  # local
│   └── sample_submission.csv     # local
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── split.py
│   ├── evaluate.py
│   ├── submission.py
│   ├── experiment.py
│   ├── validation.py
│   └── models/
│       ├── __init__.py
│       ├── logistic.py
│       ├── random_forest.py
│       └── boosting.py
├── scripts/
│   ├── __init__.py
│   ├── inspect_data.py
│   ├── prepare_split.py
│   ├── smoke_test.py
│   ├── run_eda.py
│   ├── demo_base.py              # alias smoke_test của starter cũ
│   └── check_data_quality.py     # alias inspect_data của starter cũ
├── notebooks/
│   └── 01_eda.ipynb
├── splits/
│   ├── .gitkeep
│   ├── holdout.npz
│   └── holdout.meta.json
├── results/
│   └── .gitkeep                  # log/submission/bản notebook đã chạy là local
├── docs/
│   ├── TEAM_WORKFLOW.md
│   ├── MODEL_GUIDE.md
│   └── VERIFICATION.md
└── tests/
    ├── conftest.py
    ├── test_base.py
    ├── test_data_loader.py
    ├── test_split.py
    ├── test_evaluate.py
    ├── test_submission.py
    ├── test_experiment.py
    └── test_notebook.py
```

Môi trường `.venv/`, runtime local và cache không nằm trong cây source để chia sẻ.
Các CSV thật và split hiện có được bảo toàn. Không cần cài package project: các
lệnh `python -m ...` chạy từ root để Python tìm đúng [src/](src/) và [scripts/](scripts/).

| Thành phần chung | Hành vi thực tế |
|---|---|
| [data_loader.py](src/data_loader.py) | `load_data(data_dir="data")` → `X, y, X_test, test_ids` (DataFrame, Series, DataFrame, Series). Kiểm tra CSV/header, schema/ID/target, tên và thứ tự feature, họ dtype tương thích; không encode/scale/FE |
| [split.py](src/split.py) | `get_or_create_split(X, y, train_ids)` → hai mảng vị trí dùng với `.iloc`. Kiểm tra config, partition, ordered IDs, toàn bộ feature/target và checksum artifact |
| [evaluate.py](src/evaluate.py) | `evaluate(y_true, y_prob)` → float ROC-AUC; yêu cầu 2 lớp, vector đúng độ dài, hữu hạn trong [0,1] |
| [submission.py](src/submission.py) | `create_submission(test_ids, y_prob, output_path, sample_path)` → Path; giữ thứ tự sample, đúng 2 cột, không upload, mặc định không ghi đè |
| [experiment.py](src/experiment.py) | `run_experiment(...)` clone estimator, fit training, dự đoán holdout, chấm AUC và tùy chọn lưu JSON |
| [validation.py](src/validation.py) | Các kiểm tra nhãn/xác suất và `positive_probabilities(estimator, X)` tìm cột lớp 1 theo `classes_` |
| [models/](src/models/) | Ba extension points `build_pipeline()`, mỗi người tự xây preprocessing/model; hiện gọi sẽ báo `NotImplementedError` rõ ràng |
| [holdout.npz](splits/holdout.npz) | **Chỉ chứa indices**, không lưu hai bản CSV training/validation |
| [holdout.meta.json](splits/holdout.meta.json) | Seed, ratio, row count, class distributions, fingerprints và checksum npz; chia sẻ cùng npz |
| [results/](results/) | JSON thí nghiệm, CSV submission, notebook đã chạy; nội dung bị Git ignore |
| [tests/](tests/) | Kiểm tra đúng/sai schema, split, metric, export, leakage-safe fit, notebook và starter compatibility |
| [TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) | Phân công, mốc bàn giao và PR requirements |
| [MODEL_GUIDE.md](docs/MODEL_GUIDE.md) | Cách tự viết pipeline và dùng shared API |
| [VERIFICATION.md](docs/VERIFICATION.md) | Kết quả kiểm chứng local, hash bảo toàn và giới hạn đã biết |

## C. Cài đặt từ đầu — Windows 11, PowerShell, VS Code

### 1. Mở đúng root và Python 3.11

Cài Python 3.11 64-bit từ python.org, VS Code và extension Python/Jupyter của
Microsoft. Kiểm tra các interpreter bằng `py -0p`. Với project đang có sẵn, mở
thư mục chứa README và các thư mục [src/](src/), [data/](data/) trong VS Code:

```powershell
# Nếu terminal đang ở thư mục cha của project hiện tại:
cd .\S6E11_base_code
code .
```

Sau khi nhóm thiết lập GitHub ở tác vụ riêng, người mới có thể clone **vào một
thư mục trống** rồi mở nó. Không chạy bước clone trong workspace hiện tại:

```powershell
$repoUrl = Read-Host 'Nhập URL GitHub thật do nhóm cung cấp'
git clone $repoUrl .
code .
```

Không có URL GitHub giả trong tài liệu này. Quyền truy cập repository cần được
nhóm cấp trước. Thư mục đã có source thì bỏ qua clone.

### 2. Tạo environment và cài dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Có thể chạy trực tiếp executable như trên, không cần đổi ExecutionPolicy. Nếu
muốn activate và policy cho phép:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu activation bị chặn, dùng đầy đủ `.\.venv\Scripts\python.exe` thay `python`
trong mọi lệnh. Trong VS Code: **Python: Select Interpreter** → interpreter
trong `.venv`; khi mở notebook chọn cùng environment ở **Select Kernel**.
Environment không được chia sẻ qua Git. Nếu chuyển máy/ổ đĩa làm environment
hỏng, tạo environment mới bằng Python 3.11 đã cài; giữ nguyên CSV/split.

[requirements.txt](requirements.txt) cố định NumPy 2.3.5, pandas 2.2.3,
scikit-learn 1.8.0 để nhất quán core. Pytest, Matplotlib, Seaborn, JupyterLab,
ipykernel, nbformat và nbclient có khoảng version tương thích để chạy tests/EDA.
Cài cả requirements trước khi mở notebook. Chưa dùng XGBoost, LightGBM, Optuna,
PyTorch hoặc TensorFlow. Nếu cập nhật core versions, cả nhóm kiểm tra lại fingerprints
và tests, không tự cập nhật riêng một người rồi so sánh như cùng môi trường.

### 3. Đặt dữ liệu và chạy kiểm tra nền tảng

Truy cập cuộc thi S6E11 trên Kaggle, đăng nhập/chấp nhận rules, tải và giải nén
ba CSV nguyên gốc vào [data/](data/). Không đổi tên cột hoặc sort file CSV.
Các CSV hiện có trong workspace này đã được giữ lại, không cần tải đè.

```powershell
python -m scripts.inspect_data
python -m scripts.prepare_split
python -m pytest -q
python -m scripts.smoke_test
```

Lệnh audit in shape, kiểu feature, missing, phân phối nhãn, duplicate feature
rows và kiểm tra schema/ID. Split mặc định 80/20, seed 42, stratify theo y.
Nếu split đã có và khớp, lệnh xác minh/tái dùng. Nếu không khớp, lệnh dừng;
không xóa file để né lỗi. Tests/smoke dùng dữ liệu tổng hợp, không cần CSV Kaggle.
Smoke dùng DummyClassifier chỉ để kiểm tra đường đi chung, AUC demo 0.5 không
phải baseline cuộc thi. Tất cả artifact demo nằm trong thư mục tạm.

Ở giai đoạn template, ba kiểm tra factory model được báo `skipped` vì
`build_pipeline()` chưa được triển khai. Khi thành viên hoàn thiện factory,
chính các kiểm tra này sẽ xác minh estimator mới, chưa fit, clone được và có
`fit()`/`predict_proba()`; không yêu cầu model tiếp tục báo `NotImplementedError`.

Có thể đổi nguồn dữ liệu hoặc đường dẫn split rõ ràng:

```powershell
python -m scripts.inspect_data --data-dir data
python -m scripts.prepare_split --data-dir data --output splits/holdout.npz
```

**Không dùng `--overwrite` trong công việc hằng ngày.** Tùy chọn này chỉ dành cho
lần cả nhóm chủ động thống nhất thay chiến lược/configuration; mọi kết quả so sánh
cũ phải được đánh giá lại. Project này không dùng overwrite với split gốc.

### 4. macOS/Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.smoke_test
```

Những lệnh `python -m scripts...` còn lại giống Windows; vẫn chạy từ root.

### 5. Chạy EDA dùng chung bằng Jupyter

[01_eda.ipynb](notebooks/01_eda.ipynb) giải thích bằng tiếng Việt và có biểu đồ:
overview/type/missing/duplicates; imbalance; numeric/category/bool; so sánh
fraud/non-fraud; Spearman; feature candidates; leakage; kết luận và giả thuyết FE.

```powershell
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/01_eda.ipynb
```

Chọn kernel `.venv`, rồi **Kernel → Restart Kernel and Run All Cells**. Trong VS
Code mở notebook, chọn kernel Python 3.11 đúng environment, bấm **Restart/Run All**.
Không chạy các cell tùy tiện dựa trên biến từ phiên cũ.

Notebook tự tìm root từ repository hoặc [notebooks/](notebooks/). Nếu thiếu CSV,
nó in hướng dẫn và bỏ qua các cell phân tích; không tạo dữ liệu/điểm số Kaggle giả.
Nếu CSV có lỗi schema, sửa nguồn dữ liệu theo thông báo, không che lỗi audit.
Notebook gốc không có output; bảng và nhận xét động chỉ xuất hiện sau khi chạy.

Audit dữ liệu/imbalance dùng toàn bộ train; các phân tích feature–target chỉ dùng
**training subset** của split chung, không khám phá nhãn holdout để chọn FE.
Histogram chung dùng tối đa 30.000 dòng ngẫu nhiên, histogram so sánh dùng tối đa
15.000 dòng mỗi lớp và density riêng từng lớp. Bảng thống kê/correlation dùng
training subset đầy đủ. Mỗi biểu đồ ghi phạm vi; các phép lấy mẫu chỉ để vẽ,
không resampling dữ liệu model. Tất cả thành viên được dùng và bổ sung phát hiện.

Có thể chạy không mở UI bằng runner dùng đúng Python hiện tại:

```powershell
python -m scripts.run_eda
# Lần chạy khác dùng output mới; không ghi đè bản đã có:
python -m scripts.run_eda --output results/01_eda_run_002.ipynb
```

Runner tạo bản đã thực thi trong [results/](results/), giữ notebook source sạch.
Nếu tự chạy trong UI, dùng **Clear All Outputs** trước khi chia sẻ/commit source
để giảm xung đột. Ghi kết luận có số liệu hỗ trợ và giới hạn trong phần cuối;
không khẳng định feature tốt chỉ vì tương quan đơn biến. FE phải được kiểm chứng
bằng experiment thật trên cùng holdout.

## D. Luồng Machine Learning và phòng leakage

```text
train.csv → load_data → shared train/validation indices
  → optional FE trong pipeline → preprocessing riêng → fit training subset
  → xác suất validation → ROC-AUC holdout → so sánh ba model
  → FE / tuning có ghi log → chốt pipeline/configuration
  → tạo pipeline mới → fit toàn bộ labeled train
  → xác suất toàn bộ Kaggle test → submission.csv → upload Kaggle thủ công
```

Loader giữ dữ liệu gốc để mọi người khởi đầu cùng thông tin. Split giữ tập đo
cố định. Preprocessing biến feature thành dạng estimator hiểu; FE tùy chọn thử
thông tin mới. Fit chỉ training rồi đo holdout để ước lượng chất lượng ngoài fit.
Sau khi chốt, final refit có thể dùng toàn bộ nhãn để tận dụng dữ liệu; khi đó
không còn báo điểm training như điểm holdout.

Các quy tắc bắt buộc:

1. Không đưa `id` hay `is_fraud` vào feature. Không dùng thứ tự ID như lời giải.
2. Encoder/scaler/imputer/learned FE phải fit trong training subset; giữ trong Pipeline.
3. Không dùng Kaggle test làm validation hoặc fit preprocessing vào test rồi so baseline.
4. Ba model dùng cùng cặp indices; không tự gọi split với seed thuận lợi hơn.
5. Chấm xác suất lớp 1; kiểm tra `classes_` thay vì đoán cột khi dùng estimator lạ.
6. Không tự bỏ `is_ai_generated_scam_attempt`. Phải điều tra nó có sẵn **trước**
   thời điểm dự đoán hay chỉ sau điều tra gian lận; tương tự với các risk score.
7. Random stratified là baseline, không chứng minh không có group/time leakage.
   Xem khả năng nhiều giao dịch cùng khách hàng/thẻ/thiết bị, các biến tổng hợp
   chứa tương lai, và dịch chuyển thời gian. Nếu thiếu group/timestamp, ghi rõ giới hạn.
8. Chưa thêm SMOTE/resampling/feature selection/CV vào baseline. Thay đổi phương
   pháp đánh giá cần lý do được ghi lại và thống nhất nhóm.

### Cơ chế bảo toàn split

[get_or_create_split](src/split.py) kiểm tra indices nguyên, bounds, không trùng,
không giao, phủ đủ dòng; đối chiếu phép chia deterministic với seed/ratio, đồng
thời so fingerprint ordered IDs, X, y, dtype/schema và checksum npz. Các fingerprint
được tính trên dữ liệu pandas có thứ tự, không chỉ kích thước hoặc tên file.

Split legacy chỉ có indices được đối chiếu **chính xác cả mảng** với seed/ratio
đã thống nhất; nếu hợp lệ, tạo sidecar metadata lần đầu và giữ nguyên byte npz.
Không thể chứng minh lại CSV lịch sử khi file cũ chưa từng có fingerprint;
metadata ràng buộc dữ liệu hiện tại kể từ lần tiếp nhận này. Không xóa/đổi sidecar
để hợp thức hóa dataset mới. Chia sẻ cả hai file và CSV nguyên gốc tương ứng.

`get_split/save_split/load_split` vẫn là API thấp để tạo/đọc indices, tương thích
starter và tests. Chúng riêng lẻ **không đủ xác minh dataset**; experiment thật
phải gọi `get_or_create_split` trước, như ví dụ bên dưới.

## E. Công việc riêng của từng thành viên

### Khung dùng chung cho baseline

Đoạn này chạy sau khi thành viên triển khai `build_pipeline()`; hiện tại gọi model
sẽ báo TODO có chủ đích. Không có model thi đấu ẩn trong helper.

```python
import pandas as pd
from src.data_loader import load_data
from src.split import get_or_create_split
from src.experiment import run_experiment
from src.models.logistic import build_pipeline  # A; B/C đổi dòng import này

X, y, X_test, test_ids = load_data("data")
train_ids = pd.read_csv("data/train.csv", usecols=["id"])["id"]
train_idx, val_idx = get_or_create_split(X, y, train_ids)

# Các dòng tương ứng khi muốn tự xem training/validation:
X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

report = run_experiment(
    build_pipeline(), X, y, train_idx, val_idx,
    model_name="A_logistic_baseline", seed=42,
    output_path="results/A_logistic_baseline_001.json",
    notes="Baseline feature gốc; ghi preprocessing cụ thể ở mã model.",
)
print(report["roc_auc"])
```

Helper clone pipeline trước fit, không thay đổi pipeline người gọi. Nó trả report,
không trả model đã fit. `seed` trong report mô tả split; model random_state phải
được đặt riêng và xuất hiện trong params. Muốn kiểm tra thủ công thay helper:

```python
from src.evaluate import evaluate
from src.validation import positive_probabilities

pipeline = build_pipeline()
pipeline.fit(X_train, y_train)
y_prob = positive_probabilities(pipeline, X_val)
print(evaluate(y_val, y_prob))
# Với classes_ == [0,1], y_prob tương đương predict_proba(X_val)[:, 1].
```

### Thành viên A — Logistic Regression

Sở hữu [logistic.py](src/models/logistic.py). Trước hết đọc EDA, kiểm tra nhóm
numeric/category/bool; tự chọn encoding và numeric scaling phù hợp. Logistic
Regression nhạy với đơn vị đo; categorical string cần cách biểu diễn estimator
hiểu. Đặt mọi bước vào pipeline được `build_pipeline()` trả về, không fit tại hàm
factory. Không có hyperparameter/scaler được chọn sẵn thay A.

Dùng khung baseline phía trên, ghi model name A và JSON A. Giữ feature gốc cho
lần đầu. Sau đó thử từng FE, so với baseline cùng indices; tuning theo cấu hình
được ghi rõ, không chọn cấu hình dựa trên test. Commit mã pipeline và tài liệu
kết quả thật; PR nêu encoding/scaling, params, seed, AUC holdout, thời gian fit,
log và hạn chế. Báo nhóm cả kết quả không cải thiện để tránh thử trùng.

### Thành viên B — Random Forest

Sở hữu [random_forest.py](src/models/random_forest.py). Trong khung baseline đổi
import thành `from src.models.random_forest import build_pipeline`, model name
thành `B_random_forest_baseline`, log `results/B_random_forest_baseline_001.json`.
Loader/split/`.iloc`/evaluate không thay đổi.

Tự quyết định categorical handling và preprocessing; cây thường không cần numeric
scaling như Logistic Regression, nhưng vẫn cần dữ liệu đầu vào hợp lệ. Xây pipeline
và chạy baseline trước FE. Sau đó thử số cây, depth, leaf sizes và tương tác FE,
đổi từng yếu tố; theo dõi bộ nhớ/thời gian khi one-hot hoặc tăng cây. Commit mã
model + ghi chép experiment; PR báo config, cùng split, AUC thật, tài nguyên,
unknown-category handling và lệnh tái lập. Không chọn params thay B ở hạ tầng.

### Thành viên C — HistGradientBoosting

Sở hữu [boosting.py](src/models/boosting.py). Đổi import thành
`from src.models.boosting import build_pipeline`, model name
`C_boosting_baseline`, log `results/C_boosting_baseline_001.json`; dùng chung đúng
loader/split và quy trình xác suất/evaluate như trên.

Tự nghiên cứu categorical support, số mức category, unknown/missing và khả năng
nhận sparse/dense của estimator trước khi chọn encoding. Không sao chép one-hot
của A một cách máy móc. Đặt learned steps trong Pipeline. Chạy baseline rồi thử
learning rate/iterations/FE từng yếu tố, ghi AUC/thời gian thật. Commit pipeline,
giải thích xử lý category, báo cáo so sánh cùng split trong PR. C hỗ trợ tích hợp
final submission nhưng pipeline cuối có thể là của bất kỳ thành viên nào.

Cả ba dùng [MODEL_GUIDE](docs/MODEL_GUIDE.md) để hiểu `fit`, `predict_proba`,
Pipeline và cách thêm FE. Không commit binary model/CSV; kết quả JSON local được
tóm tắt vào PR hoặc một Markdown nhỏ trong [docs/](docs/).

## F. Feature Engineering

Preprocessing là đổi cách biểu diễn: scale số, encode category, impute missing.
FE tạo thông tin mới: tỷ lệ amount/balance, log số tiền, biểu diễn giờ theo chu kỳ,
hoặc tương tác các cờ rủi ro. Đây là **giả thuyết**, chưa có bằng chứng cải thiện.
Baseline đầu giữ feature gốc để biết thay đổi có ích hay không.

Mỗi thành viên đều có thể thử FE từ notebook chung. Đặt tên experiment, ghi công
thức, xử lý số âm/mẫu số 0/missing, giữ seed/split/metric, so ROC-AUC với baseline
của chính model. Không tự động loại outlier hoặc feature tương quan thấp. FE tốt
cho model tuyến tính có thể thừa đối với cây vì cây đã học một phần tương tác.

Phép biến đổi thuần theo từng dòng có thể nằm trong transformer pipeline; phép
học thống kê (mean/frequency/encoding/chọn feature) phải fit training thôi.
Không tính fraud rate trên toàn train rồi map vào cả training/validation.
Khi một FE cho cải thiện có thể tái lập, cả nhóm review và mới tách vào module
chung với tests phù hợp; hiện chưa có FE chung được áp đặt.

## G. Thí nghiệm và so sánh

Trình tự: baseline ba model với feature gốc → ghi ba AUC thật → thử FE → so với
baseline cùng điều kiện → tuning có ghi config → chọn pipeline triển vọng.
Nếu cần đánh giá vững hơn, cả nhóm thảo luận CV/group/time split sau baseline;
không trộn điểm từ hai chiến lược như cùng một phép đo. Thử quá nhiều lần trên
một holdout cũng có thể overfit việc chọn model; ghi số lần thử và giới hạn này.

| Run | Người/model | FE | Params / random_state | Split fingerprint | Holdout AUC | Fit giây | Kết luận |
|---|---|---|---|---|---|---|---|
| Chưa chạy | A/Logistic | Gốc | Điền sau | Điền sau | Chưa đo | Chưa đo | Chờ baseline |
| Chưa chạy | B/Forest | Gốc | Điền sau | Điền sau | Chưa đo | Chưa đo | Chờ baseline |
| Chưa chạy | C/Boosting | Gốc | Điền sau | Điền sau | Chưa đo | Chưa đo | Chờ baseline |

Report JSON gồm model name, metric/ROC-AUC, evaluation_set=holdout, split seed,
số dòng/tỷ lệ lớp, hash indices có thứ tự, fit/elapsed seconds, thời gian UTC,
params, notes và versions. Transformer trong params có thể được ghi bằng `repr`;
JSON là log, không phải định dạng khôi phục model. Muốn tái lập cần cả mã pipeline
và dependencies. Output đã có sẽ báo lỗi; đặt tên run mới để giữ lịch sử.

## H. Tạo submission cuối cùng

Chọn pipeline/configuration cố định theo holdout và kiểm tra leakage, độ ổn định,
chi phí tài nguyên. Một single-model submission chỉ cần **một** pipeline được chọn;
không bắt buộc ghép ba model. Giữ nguyên preprocessing riêng của pipeline đó.
Ensemble xác suất là cải tiến tùy chọn sau này, chưa được triển khai.

Tạo pipeline mới, fit tất cả labeled train. Không dùng indices holdout để giới
hạn final refit vì giai đoạn chọn cấu hình đã hoàn tất; giữ log holdout cũ làm
bằng chứng đánh giá. Không chấm training AUC của final model rồi gọi đó là validation.

```python
# Chạy sau khi build_pipeline của model được chọn đã được triển khai.
from src.data_loader import load_data
from src.models.logistic import build_pipeline  # Đổi sang model thật được chọn.
from src.validation import positive_probabilities
from src.submission import create_submission
import pandas as pd

X, y, X_test, test_ids = load_data("data")
final_pipeline = build_pipeline()  # Instance mới, không tái dùng model holdout.
final_pipeline.fit(X, y)
test_prob = positive_probabilities(final_pipeline, X_test)
output = create_submission(
    test_ids, test_prob, "results/submission_selected_001.csv",
    "data/sample_submission.csv",
)
submission = pd.read_csv(output)
assert list(submission.columns) == ["id", "is_fraud"]
assert len(submission) == len(X_test)
assert submission["id"].equals(test_ids.reset_index(drop=True))
print(output.resolve())
```

Exporter kiểm tra độ dài, finite [0,1], ID duy nhất/không thiếu và **đúng thứ tự**
file mẫu; không tự sort để che lỗi alignment và không copy giá trị dự đoán mẫu.
Mặc định không ghi đè output; chọn tên mới. Không ghi vào CSV gốc.

Mở trang cuộc thi Kaggle → Submit Predictions → chọn CSV → đặt mô tả rõ config
và submit thủ công. Kiểm tra trạng thái accepted và metric thật trên Kaggle.
Public leaderboard chỉ dùng một phần nhãn test ẩn; private leaderboard dùng phần
ẩn còn lại theo rules cuộc thi. Không tối ưu liên tục chỉ theo public score hoặc
khẳng định thứ hạng cuối từ public score. Project không tự upload, không có API token.

## I. Cộng tác GitHub — dùng ở giai đoạn sau review local

Các lệnh dưới đây là tài liệu, **chưa được thực thi trong tác vụ chuẩn bị local**.
Nhóm sẽ thiết lập GitHub riêng; hiện không có remote/commit/push được tạo bởi tác vụ này.
Sau khi có repository thật và main branch đã xuất bản:

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/logistic
# B dùng feature/random-forest; C dùng feature/boosting.
```

Sau khi làm việc, chỉ stage file chủ động chọn và đọc diff:

```powershell
python -m pytest -q
python -m scripts.smoke_test
git status --short
git add src/models/logistic.py docs/MODEL_GUIDE.md
git diff --cached
git commit -m "Add logistic baseline pipeline and validation notes"
git push -u origin feature/logistic
```

Đây là ví dụ cho A; thay đúng file/nhánh của B/C. Không stage tài liệu không sửa.
Không commit [data/](data/), environment, model binary hoặc output notebook chứa
bảng dữ liệu. [.gitignore](.gitignore) bỏ toàn bộ dữ liệu local và [results/](results/),
nhưng **không bỏ split và metadata**. Trước initial publication ở tác vụ khác,
review và stage hai artifact split cùng source; không tự tái tạo split trên mỗi máy.

Mở Pull Request trên GitHub: mô tả vấn đề/hành vi mới, preprocessing/FE/params,
AUC holdout thật và baseline, fingerprint, tests, thời gian và giới hạn. Chọn một
thành viên khác review. Reviewer chạy tests, kiểm tra pipeline fit training-only,
unknown categories, probability column và dữ liệu bị loại khỏi Git. Merge sau khi
review xong; mọi người cập nhật main và nhánh cá nhân:

```powershell
git switch main
git pull --ff-only origin main
git switch feature/logistic
git merge main
```

Nếu có conflict: xem `git status`, mở file, hiểu hai thay đổi, sửa marker
`<<<<<<<`, `=======`, `>>>>>>>`, giữ nội dung đúng, chạy tests rồi `git add` file
và hoàn tất merge commit. Có thể `git merge --abort` nếu chưa biết cách giải.
Không dùng reset/hard hoặc force-push để né xung đột. Split binary có conflict:
không ghép thủ công hay chọn ngẫu nhiên; cả nhóm xác định artifact chuẩn theo hash.
Notebook conflict: trao đổi người sửa, giữ source sạch output, chạy lại Run All.

Thói quen mỗi ngày: pull main → xác minh split → làm trên nhánh cá nhân → experiment
với log mới → ghi kết quả → tests/smoke → xem diff → commit/push nhánh → PR/review.
Xem [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md) để biết mốc và checklist bàn giao.

## J. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Thiếu CSV | Tải/giải nén đúng ba file vào data; không chạy model trên sample_submission |
| `No module named src/scripts` | Chuyển terminal về root có README; dùng `python -m scripts...`, không chạy file từ thư mục con |
| Sai Python / `No Python at ...` | Chọn đúng Python 3.11, tạo environment mới khi environment cũ đã chuyển đường dẫn; chọn lại kernel/interpreter |
| Activate.ps1 bị chặn | Dùng trực tiếp `.\.venv\Scripts\python.exe`, không cần thay policy máy |
| Thiếu package | `python -m pip install -r requirements.txt` bằng đúng interpreter, restart kernel |
| Category mới khi predict | Thành viên thiết kế encoder có cơ chế unknown phù hợp; chỉ fit vocab trên training |
| sklearn không nhận string | Thêm categorical preprocessing riêng trong Pipeline; không sửa CSV gốc |
| Mismatch tên/thứ tự/kiểu train/test | Kiểm tra tải đúng bộ CSV; loader cố ý báo lỗi thay vì tự đổi cột |
| Submission sai shape/ID | Dùng test_ids từ loader, không sort/shuffle; so file mẫu; không lưu pandas index |
| ROC-AUC lỗi | Kiểm tra cả hai lớp 0/1, vector 1D đúng độ dài, finite [0,1], dùng positive probabilities |
| Điểm quá cao bất thường | Kiểm tra target/ID, scaler/encoder/FE fit ngoài pipeline, feature chỉ có sau gian lận, trùng nhóm/thời gian |
| Split mismatch | Không xóa/ghi đè để né; so CSV/thứ tự, seed/ratio, versions và metadata với nhóm; khôi phục đúng cặp artifact |
| Output đã tồn tại | Dùng tên log/submission/notebook mới; mặc định không ghi đè |
| Notebook thiếu biến | Restart Kernel + Run All, chọn đúng `.venv`; notebook không dựa vào biến ngoài phiên |
| Windows block DLL ZeroMQ | Cài đúng requirements với wheel tương thích; nếu chính sách máy vẫn chặn, nhờ quản trị viên kiểm tra, không vô hiệu hóa bảo vệ |
| Notebook/kernel không mở do policy/socket | Kiểm tra quyền Jupyter local với quản trị viên; tests/smoke vẫn chạy độc lập |
| Git conflict | Review hai nhánh, sửa source, chạy tests; với split binary thống nhất hash chuẩn, không tự regen |
| Train lâu/thiếu RAM | Theo dõi encoding sparse/dense và cardinality, giảm thử nghiệm có ghi rõ; không thay shared split âm thầm |

## K. Checklist hoàn thành dự án nhóm

- [ ] Python 3.11 và đúng interpreter/kernel; dependencies cài xong.
- [ ] CSV nguyên gốc đúng vị trí, audit runtime hợp lệ.
- [ ] Tests shared infrastructure và smoke test pass.
- [ ] Holdout và metadata chung được xác minh; không thay split giữa experiments.
- [ ] Cả ba chạy EDA, ghi giả thuyết có bằng chứng và leakage cần điều tra.
- [ ] A triển khai baseline Logistic Regression với preprocessing riêng.
- [ ] B triển khai baseline Random Forest với preprocessing riêng.
- [ ] C triển khai baseline HistGradientBoosting với preprocessing riêng.
- [ ] Lưu logs thật; so baseline/FE cùng điều kiện; ghi kết quả cả khi không cải thiện.
- [ ] Tuning hoàn tất, review leakage và giới hạn chọn model theo holdout.
- [ ] Chốt một pipeline/config; tạo instance mới, refit toàn bộ labeled data.
- [ ] Export và kiểm tra submission, upload Kaggle thủ công, xác minh accepted.
- [ ] Cập nhật tài liệu đúng mã và kết quả thật; review local trước tác vụ GitHub riêng.

Checklist này mô tả toàn bộ dự án, không ngụ ý ba model đã hoàn thành.
Kết quả kiểm tra nền tảng cụ thể có trong [VERIFICATION](docs/VERIFICATION.md).
