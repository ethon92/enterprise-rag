"""提供報告彙整用的通用平均分數計算。"""


def average_metric(results: list[dict], metric_name: str) -> float | None:
    """略過失敗、缺漏與非有限分數，只彙整有效的數值結果。"""
    values = [row["metrics"].get(metric_name) for row in results]
    numeric = [
        value for value in values
        if isinstance(value, (int, float)) and value == value
        and value not in (float("inf"), float("-inf"))
    ]
    return sum(numeric) / len(numeric) if numeric else None
