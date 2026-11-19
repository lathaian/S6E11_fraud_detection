"""Thành viên C — HistGradientBoostingClassifier.

TODO: nghiên cứu categorical handling, unknown values, cardinality và sparse/dense.
TODO: tự xây preprocessing + model trong Pipeline; không fit trước khi chia holdout.
TODO: baseline rồi thử learning rate/iterations/FE và hỗ trợ tích hợp submission.
Không fit hay đọc CSV ở cấp module. Không tự bỏ is_ai_generated_scam_attempt.
"""


def build_pipeline():
    """Trả estimator/Pipeline mới, chưa fit, có fit() và predict_proba()."""
    raise NotImplementedError("Thành viên C triển khai preprocessing và HistGradientBoosting tại đây.")
