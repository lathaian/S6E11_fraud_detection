"""Thành viên A — Logistic Regression.

TODO: xác định cột numeric/category/bool từ schema; tự chọn encoding và scaling.
TODO: đưa preprocessing và learned FE vào sklearn Pipeline; fit sau khi chia holdout.
TODO: baseline feature gốc trước, rồi thử FE/tuning và ghi kết quả có thật.
Không fit hay đọc CSV ở cấp module. Không đưa id/target vào feature.
"""


def build_pipeline():
    """Trả estimator/Pipeline mới, chưa fit, có fit() và predict_proba()."""
    raise NotImplementedError("Thành viên A triển khai preprocessing và Logistic Regression tại đây.")
