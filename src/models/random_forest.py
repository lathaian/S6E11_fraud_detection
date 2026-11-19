"""Thành viên B — Random Forest.

TODO: tự chọn encoding/category handling phù hợp; không dùng chung scaler bắt buộc.
TODO: xây Pipeline gồm preprocessing và model; quyết định hyperparameters sau baseline.
TODO: thử số cây/depth/leaf sizes, FE; ghi thời gian, bộ nhớ và ROC-AUC holdout thật.
Không fit hay đọc CSV ở cấp module. Learned FE chỉ fit trên training subset.
"""


def build_pipeline():
    """Trả estimator/Pipeline mới, chưa fit, có fit() và predict_proba()."""
    raise NotImplementedError("Thành viên B triển khai preprocessing và Random Forest tại đây.")
