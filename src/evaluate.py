"""ROC-AUC của xác suất is_fraud=1 trên holdout, không phải training score."""

from sklearn.metrics import roc_auc_score

from src.validation import binary_target, probabilities


def evaluate(y_true, y_prob) -> float:
    """Dùng predict_proba(X_val)[:, 1] khi classes_ == [0, 1].

    predict() đã áp ngưỡng và làm mất thông tin xếp hạng của ROC-AUC.
    Hàm không thể tự phân biệt xác suất 0/1 hợp lệ với hard labels;
    người gọi phải cung cấp xác suất, không dùng predict().
    """
    target = binary_target(y_true)
    scores = probabilities(y_prob, len(target))
    return float(roc_auc_score(target, scores))
