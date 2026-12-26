"""將一輪 RAG 評估寫成可閱讀、可分享的 Markdown 報告。"""

import json
from datetime import datetime, timezone
from pathlib import Path


def _format_duration(seconds: float) -> str:
    """將評估總秒數轉為分秒格式，讓長時間執行結果更容易閱讀。"""
    total_seconds = max(0, int(round(seconds)))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    return f"{minutes}分{remaining_seconds}秒"


def write_markdown_report(report_dir: Path, report: dict) -> str:
    """輸出唯一的 Markdown 報告，內容同時保存總分、個案和重現設定。"""
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = report_dir / f"rag_eval_{stamp}.md"
    dataset = report["dataset"]
    reproducibility = report["reproducibility"]
    summary = report["summary"]

    lines = [
        f"# RAG 評估報告：{dataset['dataset_id']}",
        "",
        "## 執行摘要",
        "",
        f"- 評估版本：`{report['evaluation_version']}`",
        f"- 資料集版本：`{dataset['version']}`",
        f"- 執行時間 (UTC)：`{reproducibility['run_timestamp_utc']}`",
        f"- 測試案例數：{summary['case_count']}",
        f"- 評估處理耗時：{_format_duration(summary.get('processing_duration_seconds', 0))}",
        "",
        "## 平均指標",
        "",
        "| 指標 | 平均分數 |",
        "|---|---:|",
    ]
    for name, value in summary["metrics"].items():
        score = "N/A" if value is None else f"{value:.4f}"
        lines.append(f"| `{name}` | {score} |")

    lines.extend([
        "",
        "## 重現資訊",
        "",
        f"- 資料集路徑：`{dataset['path']}`",
        f"- 資料集 SHA-256：`{dataset['sha256']}`",
        f"- Git revision：`{reproducibility.get('git_revision') or 'N/A'}`",
        f"- Python：`{reproducibility['python_version']}`",
        f"- Ragas：`{reproducibility['ragas_version']}`",
        f"- 生成模型：`{reproducibility['generation_model']}`",
        f"- Embedding 模型：`{reproducibility['embedding_model']}`",
        f"- Judge 模型：`{reproducibility['judge_model']}`",
        f"- Generation temperature：`{reproducibility['generation_temperature']}`",
        f"- Generation num_predict：`{reproducibility['generation_num_predict']}`",
        f"- Judge num_predict：`{reproducibility['judge_num_predict']}`",
        f"- Faithfulness num_predict：`{reproducibility['faithfulness_num_predict']}`",
        f"- top_k：`{reproducibility['top_k']}`",
        f"- Ragas 指標併行數：`{reproducibility['ragas_metric_concurrency']}`",
        f"- Ollama 請求期限：`{reproducibility['ollama_request_timeout_seconds']}` 秒",
        f"- Chroma collection：`{reproducibility['chroma_collection']}`",
        f"- Chroma 路徑：`{reproducibility['chroma_persist_directory']}`",
        "",
        "## 個別案例",
        "",
    ])

    for row in report["results"]:
        lines.extend([
            f"### {row['id']}",
            "",
            f"**問題**：{row['question']}",
            "",
            f"**標準答案**：{row['reference_answer']}",
            "",
            f"**模型答案**：{row['answer']}",
            "",
            "**指標分數**：",
            "",
            "| 指標 | 分數 | 耗時（秒） | 評分理由 |",
            "|---|---:|---:|---|",
        ])
        for name, value in row["metrics"].items():
            score = "N/A" if value is None else f"{value:.4f}"
            duration = row.get("metric_durations_seconds", {}).get(name, "N/A")
            reason = row.get("metric_reasons", {}).get(name) or ""
            safe_reason = str(reason).replace("|", "\\|")
            lines.append(f"| `{name}` | {score} | {duration} | {safe_reason} |")
        lines.extend([
            "",
            f"- 階段耗時（秒）：`{json.dumps(row.get('stage_durations_seconds', {}), ensure_ascii=False)}`",
            f"- 標註相關頁面：`{json.dumps(row['relevant_pages'], ensure_ascii=False)}`",
            f"- 實際檢索來源：`{json.dumps(row['retrieved_pages'], ensure_ascii=False)}`",
        ])
        if row.get("metric_errors"):
            lines.append(
                f"- 指標錯誤：`{json.dumps(row['metric_errors'], ensure_ascii=False)}`"
            )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path)
