# Hướng dẫn vận hành nhóm

## Phân công và phạm vi

| Thành viên | File sở hữu | Trách nhiệm |
|---|---|---|
| A | [logistic.py](../src/models/logistic.py) | Preprocessing riêng, baseline Logistic Regression, FE, tuning, báo cáo |
| B | [random_forest.py](../src/models/random_forest.py) | Preprocessing riêng, baseline Random Forest, FE, tuning, thời gian/bộ nhớ |
| C | [boosting.py](../src/models/boosting.py) | Categorical handling riêng, baseline HistGradientBoosting, FE, tuning, tích hợp submission |
| Cả ba | [01_eda.ipynb](../notebooks/01_eda.ipynb), shared modules, tests | Cùng dùng EDA, split, metric, review và kiểm tra leakage |

Hiện tại ba model chỉ có `build_pipeline()` và `NotImplementedError`. Chưa có
baseline thi đấu hoặc điểm benchmark. Mỗi người trả một pipeline mới, chưa fit,
có `fit()` và `predict_proba()`. Không buộc ba model dùng cùng encoding/scaler.

## Hợp đồng chung

1. `load_data()` trả `X, y, X_test, test_ids`, giữ thứ tự CSV; không fit preprocessing.
2. Đọc train IDs từ CSV nguyên gốc, gọi `get_or_create_split(X, y, train_ids)`.
   Dùng cùng [holdout.npz](../splits/holdout.npz) và
   [holdout.meta.json](../splits/holdout.meta.json). Không sort/shuffle/reset CSV rồi dùng lại indices cũ.
3. `run_experiment()` clone pipeline, chia `.iloc`, fit chỉ trên training, tính
   ROC-AUC holdout từ xác suất lớp 1; không fit trên `X_test`.
4. Learned FE/encoder/scaler/imputer nằm trong pipeline. Không đưa `id`/target vào X.
5. Log JSON đặt tên rõ, ví dụ `results/A_logistic_baseline_001.json`; không ghi đè log.
   Log ghi seed split; random_state estimator do người xây model đặt và ghi trong params.
6. Chạy tests và smoke test trước review. Nếu thay shared API phải kiểm tra cả ba caller.

## Mốc công việc

- M0: môi trường Python 3.11, CSV riêng trên máy, tests/smoke/audit pass, split được xác minh.
- M1: cả ba chạy notebook EDA, ghi giả thuyết có số liệu hỗ trợ từ training subset.
- M2: mỗi model có baseline với feature gốc, một JSON thật, pipeline tái lập được.
- M3: thử FE rồi tuning có kiểm soát; mỗi lần chỉ thay yếu tố được ghi rõ.
- M4: review leakage và khả năng tái lập; chọn cấu hình cố định trên holdout chung.
- M5: pipeline mới fit toàn bộ labeled train, xuất submission, kiểm tra và upload thủ công.

Không tự thay split, resampling, CV hay tiêu chí chọn model giữa các baseline.
Random split chưa giải quyết group/time leakage; nếu cần chiến lược mới, ghi quyết
định nhóm và đánh giá lại tất cả baseline cùng điều kiện.

## Nhánh và routine hằng ngày — dùng sau khi thiết lập GitHub riêng

**Tác vụ hiện tại chỉ chuẩn bị local; chưa init/commit/push hoặc tạo remote.**
Sau khi nhóm hoàn thành thiết lập ở tác vụ khác, A dùng `feature/logistic`, B dùng
`feature/random-forest`, C dùng `feature/boosting`. Đầu ngày cập nhật `main`, merge
vào nhánh cá nhân, chạy tests. Cuối phiên ghi kết quả thật, commit file sở hữu,
push nhánh và mở PR. Chi tiết lệnh có trong [README](../README.md).

Không commit CSV, môi trường, checkpoint hoặc model binary. Split và metadata cần
được chia sẻ như một cặp. `results/` bị ignore; đưa bảng kết quả nhỏ và cấu hình
đã chọn vào PR hoặc một báo cáo Markdown trong [docs/](.). Không `git add .`
theo thói quen; luôn đọc `git diff --cached` trước commit.

## Nội dung bắt buộc trong PR

- Vấn đề, file thay đổi, model/preprocessing/FE cụ thể và lý do.
- Split seed/ratio + fingerprint (hoặc SHA-256 indices trong log), phiên bản thư viện.
- ROC-AUC **holdout** thật, baseline so sánh cùng split, thời gian fit; không bịa số.
- Tên log local, params/random_state và cách chạy lại; không chỉ gửi ảnh điểm số.
- Cách xử lý category mới/missing, và xác nhận learned steps chỉ fit training.
- Kết quả tests/smoke; rủi ro và việc chưa làm.

Reviewer khác thành viên kiểm tra dữ liệu không bị đưa lên Git, ID/target không lọt
vào X, preprocessing không nhìn validation, metric dùng xác suất, model trả pipeline
mới. Chỉ merge khi tests pass và thảo luận đã được giải quyết. Notebook dùng chung:
tránh sửa đồng thời, xóa output trước commit, chạy lại từ kernel mới để kiểm chứng.
