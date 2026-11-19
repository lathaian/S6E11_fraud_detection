# Kiểm chứng local

Ngày kiểm chứng: **18/11/2026**. Các số liệu bên dưới được tính từ CSV có sẵn
trong workspace; không phải kết quả tham khảo hay leaderboard Kaggle.

## Môi trường

Python **3.11.9**, NumPy **2.3.5**, pandas **2.2.3**, scikit-learn **1.8.0**.
JupyterLab **4.6.6**, Pytest **9.2.0**, Matplotlib **3.11.2**, Seaborn **0.13.2**.
Danh sách cài đặt chính nằm trong [requirements.txt](../requirements.txt).

Environment có sẵn trỏ vào một Python đã không còn trên máy. Để kiểm chứng,
đã dùng runtime Python 3.11.9 local trong thư mục `.runtime/` bị Git ignore và
cập nhật environment `.venv/` để dùng runtime đó. Không cài Python toàn hệ thống.
Giữ runtime này nếu tiếp tục dùng environment local hiện tại; trên máy khác,
cài Python 3.11 rồi tạo environment mới theo [README](../README.md).

Wheel ZeroMQ 27.3.0 bị Windows Application Control chặn DLL khi import. Đã kiểm
chứng thành công bằng `pyzmq==26.4.0`, ghi version tương thích vào requirements.
Không thay chính sách bảo vệ của hệ điều hành. Kernel Jupyter thực tế đã chạy được.

## Kết quả lệnh thực tế

Chạy từ repository root, bằng interpreter Python 3.11 trong environment:

| Lệnh | Kết quả |
|---|---|
| `python -m pytest -q -rs` | **71 passed, 3 skipped**; gồm starter compatibility, shared APIs, syntax/schema notebook, thiếu CSV và hợp đồng factory model |
| `python -m scripts.smoke_test` | **SMOKE TEST OK**; loader → split/reuse → clone/fit holdout → JSON → final refit → CSV, dùng dữ liệu tổng hợp và DummyClassifier |
| `python -m scripts.inspect_data` | Pass trên CSV thật; schema, target, ID, thứ tự submission và dtype tương thích |
| `python -m scripts.prepare_split` | Tái dùng split gốc, sau đó chạy lại xác minh metadata thành công |
| `python -m scripts.run_eda` | Chạy trọn notebook bằng kernel Jupyter trên dữ liệu thật; không có cell error |
| `python -m scripts.run_eda --output results/01_eda_verified.ipynb` | Bản chạy sau kiểm tra bố cục chart, **12 code cells**, **6 figures**, không có cell error |
| `python -m scripts.run_eda --data-dir results/no_csv_here --output results/01_eda_missing_data.ipynb` | Pass; in hướng dẫn thiếu CSV, bỏ qua phân tích, không sinh dữ liệu giả |
| `python -m pip check` | **No broken requirements found** |
| `python -m jupyterlab --version` | **4.6.6** |

Kết quả pytest và smoke test được chạy lại sau đợt sửa cuối trước xuất bản.
Ba kiểm tra model hiện được skip vì factory vẫn là template. Khi thành viên
triển khai `build_pipeline()`, các kiểm tra đó sẽ chạy và yêu cầu instance mới,
chưa fit, clone được, có `fit()` và `predict_proba()`. Hai kiểm tra bằng dummy
xác nhận hợp đồng chấp nhận cả estimator lẫn Pipeline đã được định nghĩa đầy đủ;
không huấn luyện hoặc triển khai ba model thi đấu.

Notebook source [01_eda.ipynb](../notebooks/01_eda.ipynb) không nhúng output hoặc
execution count. Các bản đã chạy ở [results/](../results/) bị Git ignore.
Đã kiểm tra trực quan biểu đồ imbalance, numeric, category, fraud rate và
correlation; nhãn tiếng Việt hiển thị được, trục đếm category dùng đơn vị nghìn
để tránh chồng chữ. Thống kê và biểu đồ không phải kết quả model thi đấu.

## Audit CSV và split

| Thuộc tính | Giá trị đo được |
|---|---|
| Train CSV | 699.960 dòng, 26 cột gồm ID và target |
| Test CSV | 299.984 dòng, 25 cột gồm ID |
| Feature | 24: 13 numeric, 5 categorical string, 6 boolean |
| Nhãn 0 | 688.271 |
| Nhãn 1 | 11.689, khoảng 1,6700% |
| Missing feature train/test | 0 / 0 |
| Duplicate feature rows train/test | 0 / 0 |
| ID trùng/thiếu hoặc lệch thứ tự sample | Không phát hiện qua loader |
| Holdout | 559.968 training / 139.992 validation, stratified 80/20, seed 42 |
| Fraud training / validation | 9.351 / 2.338 |

Không hardcode các giá trị trên vào loader, splitter hay notebook. Chạy lại audit
khi đổi dữ liệu. Không suy ra không có leakage chỉ từ những kiểm tra này.

## Bảo toàn file gốc

Đối chiếu SHA-256 trước và sau triển khai: cả ba CSV và npz gốc **không đổi**.

| File | SHA-256 |
|---|---|
| `data/train.csv` | `87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5` |
| `data/test.csv` | `10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0` |
| `data/sample_submission.csv` | `13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa` |
| [holdout.npz](../splits/holdout.npz) | `1b6c23abafc97c491f7e6500c0928bde003440ee0f5cec3531983c675f65aa5a` |

Đường dẫn CSV trong bảng tính từ root repository, không phải từ thư mục `docs/`.
Các file này chỉ có trên máy local và được Git ignore. Sau khi clone, tải ba CSV
từ cuộc thi Kaggle rồi giải nén vào `data/` theo phần C.3 trong [README](../README.md).
Không tải CSV từ repository và không commit dữ liệu cuộc thi lên Git.

Chỉ thêm [holdout.meta.json](../splits/holdout.meta.json) sau khi đối chiếu chính
xác hai mảng legacy với split deterministic trên dataset hiện tại. Metadata ràng
buộc ordered IDs, X/y/schema, config, class counts và checksum artifact. Do split
legacy chưa có fingerprint từ trước, không thể chứng minh danh tính dataset lịch
sử ngoài việc đối chiếu trên dữ liệu hiện tại; giới hạn này được nêu trong README.

## Git và việc tiếp theo

Workspace project chưa có `.git` ban đầu; không tạo `.git` cho project trong tác
vụ này. Kiểm tra ignore dùng một Git directory tạm bên ngoài project, không có
commit/remote. Git đã xác nhận CSV, environments, runtime, output và checkpoint
được ignore; source, notebook, npz và metadata không bị ignore. Chưa tạo remote
repository, chưa commit/push và không thêm/sửa remote nào.

Ba model thi đấu vẫn là extension points có `NotImplementedError`. A triển khai
Logistic Regression; B triển khai Random Forest; C triển khai HistGradientBoosting.
Cả ba dùng EDA chung, cùng split và metric, tự thiết kế preprocessing/pipeline,
ghi baseline thật trước FE/tuning. Chưa có benchmark, final model hoặc submission
thi đấu; đây là phần công việc học tập tiếp theo theo yêu cầu, không phải lỗi hạ tầng.

Rủi ro cần điều tra tiếp: feature có sẵn trước thời điểm dự đoán hay không
(đặc biệt `is_ai_generated_scam_attempt`, risk scores và biến lịch sử), khả năng
group/time leakage, và overfit khi chọn quá nhiều cấu hình theo một holdout.
