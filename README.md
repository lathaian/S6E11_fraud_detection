# S6E11 — Phát hiện giao dịch thẻ gian lận

Bài làm cho cuộc thi [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): dự đoán xác suất `is_fraud` = 1 cho mỗi giao dịch, chấm bằng ROC-AUC. Tập train có 699 960 giao dịch, tỷ lệ gian lận 1.67%.

| Kết quả bản cuối | ROC-AUC |
|---|---|
| CV (stratified 5-fold, OOF) | 0.94882 |
| Kaggle public | 0.94904 |
| Kaggle private | 0.94561 |

Bản cuối là ensemble 5 model trộn trên thang log-odds: Logistic v2, XGBoost và HGB có target encoding, XGBoost và HGB với feature gốc. Phương pháp và kết quả chi tiết nằm trong báo cáo [reports/bao_cao/bao_cao.pdf](reports/bao_cao/bao_cao.pdf).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/` | Code dùng chung: đọc dữ liệu, CV (`cv.py`), feature (`features.py`, `features_encoding.py`), registry các model (`registry.py`) |
| `src/models/` | Pipeline từng model: `logistic`, `logistic_spline`, `logistic_v2`, `random_forest`, `boosting` (HGB), `xgboost_model` |
| `scripts/` | Lệnh chạy: `train`, `tune`, `ensemble`, `run_v2_logit_ensemble` (bản cuối), `export_report` |
| `scripts/experiments/` | Thí nghiệm kiểm chứng của báo cáo: độ sâu, ablation, label permutation, DeLong |
| `notebooks/` | `01_eda.ipynb` (khám phá dữ liệu), `02_bao_cao.ipynb` (bảng và hình của báo cáo) |
| `reports/` | Các bảng tóm tắt `*.csv` cho notebook; `bao_cao/` chứa báo cáo (HTML, Word, PDF) và `make_figures.py` |
| `tests/` | Kiểm thử bằng pytest |
| `data/`, `results/` | Dữ liệu Kaggle và kết quả train; không đưa lên Git |

## Cài đặt

Python 3.11, chạy mọi lệnh từ thư mục gốc của repo.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

Tải `train.csv`, `test.csv`, `sample_submission.csv` từ trang cuộc thi vào `data/`. Kiểm tra cài đặt:

```powershell
python -m pytest -q
```

## Xem kết quả mà không cần train

`notebooks/02_bao_cao.ipynb` đọc các bảng trong `reports/*.csv`, nên chạy được ngay (Run All) mà không cần train. Chỉ phần khám phá dữ liệu trong notebook cần `data/`.

## Chạy lại các kết quả chính

Mọi lệnh dùng cùng stratified 5-fold, seed 42. Kết quả của mỗi run (dự đoán OOF, dự đoán test, AUC từng fold) được lưu trong `results/cv/`; thêm `--submit` để xuất file nộp vào `results/submissions/`.

```powershell
# Baseline 4 model và ensemble baseline (Bảng II)
python -m scripts.train --models all --config baseline

# Bộ 10 cột FE chung (Bảng III)
python -m scripts.train --models logistic boosting xgboost random_forest --use-fe --tag _fe

# Tuning: tune tìm trên 30% dữ liệu với 3 fold và in ra TUNED_PARAMS;
# cấu hình tốt nhất đã được ghi sẵn trong file model, train chạy lại nó với 5 fold
python -m scripts.tune --model boosting --n-iter 20
python -m scripts.train --models boosting --config tuned --no-ensemble

# Logistic chỉ chỉnh C, XGBoost và Random Forest đã tune, đều không FE (Bảng III)
python -m scripts.train --models logistic xgboost random_forest --config tuned --no-fe --tag _nofe --no-ensemble

# XGBoost đã tune có FE, và XGBoost cây 1 tầng (Bảng III, Hình 5)
python -m scripts.train --models xgboost --config tuned --tag _fe --no-ensemble
python -m scripts.train --models xgboost --config depth1 --no-ensemble
python -m scripts.train --models xgboost --config depth1 --no-fe --tag _nofe --no-ensemble

# Logistic spline
python -m scripts.tune --model logistic_spline --n-iter 30
python -m scripts.train --models logistic_spline --config tuned --no-ensemble

# XGBoost bật/tắt từng nhóm encoding (frequency, target encoding, feature pair)
python -m scripts.train --models xgboost --config enc --no-ensemble
foreach ($g in "none", "freq", "te", "pairs", "freq te", "freq pairs", "te pairs") {
    python -m scripts.train --models xgboost --config enc --encoding ($g -split " ") --tag "_ab_$($g -replace ' ', '_')" --no-ensemble
}

# Ensemble 3 XGBoost (bước trung gian)
python -m scripts.ensemble --runs xgboost_baseline xgboost_tuned_fe xgboost_depth1 --name ensemble_xgb3

# Bản cuối: 5 model và ensemble log-odds (lưu riêng vào results/cv_a_ens)
python -m scripts.run_v2_logit_ensemble --cv-dir results/cv_a_ens --submit
```

Một số run trong `results/cv/` được tạo trên các nhánh cũ, code không còn ở nhánh này nên không chạy lại được bằng lệnh trên: `logistic_a_fe` (FE riêng của Logistic), `boosting_c_features` (HGB thêm 2 cột), `boosting_shallow`, `xgboost_tuned_d1` và hai ensemble `ensemble_xgb_logcv`, `ensemble_xgb_d1d2`. Riêng `logistic_cv_a` có OOF trùng hoàn toàn với `results/cv_a_ens/logistic_tuned_v2`. Kết quả của các run này đã có trong `reports/*.csv`, nên `export_report` và `make_figures.py` chỉ chạy lại được trên máy còn giữ chúng; trên máy mới, notebook vẫn dùng các bảng có sẵn.

### Thí nghiệm kiểm chứng

Các script trong `scripts/experiments/` cho ra số liệu kiểm chứng của báo cáo. Chúng cần các run ở trên, nhất là `results/cv_a_ens`. Mỗi script có chế độ chạy thử trên 1% dữ liệu (`--smoke`, riêng `gap_checks` là `smoke`).

```powershell
# Độ sâu XGBoost, chỉ đổi max_depth (IV-D)  -> results/cv_depth
python -m scripts.experiments.depth_control

# Ablation: mỗi biến thể bỏ một bước (IV-G)  -> results/cv_ablation
python -m scripts.experiments.step_ablation --group logistic
python -m scripts.experiments.step_ablation --group tree
python -m scripts.experiments.extra_ablation

# Label permutation (IV-H), trọng số ensemble chọn ngoài fold, TE cột chữ/cột số
python -m scripts.experiments.gap_checks permute
python -m scripts.experiments.gap_checks weights
python -m scripts.experiments.gap_checks te_split

# Ensemble khi bỏ FE, kiểm định DeLong cho mọi cặp so sánh (chỉ đọc OOF đã lưu)
python -m scripts.experiments.ensemble_no_fe
python -m scripts.experiments.delong
```

Sau khi train và chạy các thí nghiệm, xuất lại các bảng cho notebook và vẽ lại hình cho báo cáo:

```powershell
python -m scripts.export_report
python reports/bao_cao/make_figures.py
```

Trên Windows, nếu gặp lỗi `UnicodeEncodeError` khi chuyển hướng output ra file, đặt trước `$env:PYTHONIOENCODING = "utf-8"`.

## Cách đánh giá

- Mọi model dùng cùng một cách chia stratified 5-fold (seed 42). Điểm chính là OOF AUC, tính trên dự đoán out-of-fold của toàn bộ tập train.
- Mọi bước học từ dữ liệu (scaler, spline, encoding) nằm trong `Pipeline` và chỉ fit trên phần train của từng fold. Target encoding dùng thêm cross-fitting bên trong phần train.
- Hai phương án được so theo cặp trên cùng 5 fold: số fold tăng và p-value DeLong. Định nghĩa các mức kết luận nằm ở mục III-A của báo cáo.
