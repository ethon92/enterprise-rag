"""命令列評估入口：載入資料集、執行 RAG、評分並保存重現資訊。"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from config.setting import load_settings
from evaluation.metrics import average_metric
from evaluation.ragas_metrics import RagasEvaluator
from evaluation.reporting import write_markdown_report
from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.llm_service import LLMService
from llm.providers.ollama_embeddings import OllamaEmbedder
from llm.providers.ollama_provider import OllamaProvider
from rag.rag_service import RAGService
from rag.retriever import RAGRetriever

ROOT = Path(__file__).resolve().parents[1]


def _project_revision() -> str | None:
    """記錄 Git commit，讓相同程式碼版本可以再次執行比對。"""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _resolve(path: str) -> Path:
    """將設定中的相對路徑固定解讀為專案根目錄下的路徑。"""
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


async def _run_async(
    dataset_path: Path | None = None,
    report_dir: Path | None = None,
    top_k: int | None = None,
) -> dict:
    """完整執行一個資料集；單題 judge 失敗會記錄錯誤並繼續其他題。"""
    run_started = time.perf_counter()
    settings = load_settings()
    dataset_path = dataset_path or _resolve(settings.evaluation.dataset_path)
    report_dir = report_dir or _resolve(settings.evaluation.report_directory)
    dataset_bytes = dataset_path.read_bytes()
    dataset = json.loads(dataset_bytes.decode("utf-8"))
    k = settings.rag.top_k if top_k is None else top_k
    if k < 1:
        raise ValueError("top_k 必須大於 0")

    # ChromaVectorStore 與 OllamaEmbedder 皆為同步初始化，避免每題重複初始化，先建立好再傳入每題。
    store = ChromaVectorStore(
        persist_directory=_resolve(settings.chroma.persist_directory),
        collection_name=settings.chroma.collection,
    )
    embedder = OllamaEmbedder(settings.ollama.base_url, settings.embedding.model)
    retriever = RAGRetriever(embedder, store)
    provider = OllamaProvider(
        base_url=settings.ollama.base_url,
        model=settings.ollama.model,
        temperature=settings.generation.temperature,
        num_predict=settings.generation.num_predict,
    )
    # RAGService 與 RagasEvaluator 皆為非同步，避免每題重複初始化，先建立好再傳入每題。
    rag = RAGService(retriever, LLMService(provider), top_k=k)
    judge = RagasEvaluator(
        settings.ollama.base_url,
        settings.evaluation.judge_model,
        settings.embedding.model,
        settings.evaluation.judge_num_predict,
        settings.evaluation.faithfulness_num_predict,
        settings.evaluation.metric_concurrency,
        settings.evaluation.request_timeout,
    )

    results = []
    for index, case in enumerate(dataset["cases"], start=1):
        case_started = time.perf_counter()
        retrieval_started = time.perf_counter()
        # 每個模型呼叫可能耗時數十秒，分階段輸出進度，避免長時間無輸出被誤認為程式停止。
        print(f"[{index}/{len(dataset['cases'])}] {case['id']}: retrieval", flush=True)
        matches = retriever.retrieve(case["question"], top_k=k)
        retrieval_seconds = round(time.perf_counter() - retrieval_started, 2)
        generation_started = time.perf_counter()
        print(f"[{index}/{len(dataset['cases'])}] {case['id']}: generation", flush=True)
        response = rag.answer_with_matches(case["question"], matches)
        generation_seconds = round(time.perf_counter() - generation_started, 2)
        answer = response["answer"]
        contexts = [match["text"] for match in matches]
        print(
            f"[{index}/{len(dataset['cases'])}] {case['id']}: ragas metrics", flush=True
        )
        metrics, ragas_reasons, judge_errors, metric_durations = await judge.evaluate(
            question=case["question"],
            answer=answer,
            reference=case["reference_answer"],
            contexts=contexts,
        )
        if judge_errors:
            print(
                f"[{index}/{len(dataset['cases'])}] {case['id']}: metric errors "
                f"{', '.join(judge_errors)}",
                flush=True,
            )
        else:
            print(
                f"[{index}/{len(dataset['cases'])}] {case['id']}: complete", flush=True
            )
        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "reference_answer": case["reference_answer"],
                "answer": answer,
                "relevant_pages": case["relevant_pages"],
                "retrieved_pages": response["sources"],
                "metrics": metrics,
                "metric_reasons": ragas_reasons,
                "metric_errors": judge_errors,
                "metric_durations_seconds": metric_durations,
                "stage_durations_seconds": {
                    "retrieval": retrieval_seconds,
                    "generation": generation_seconds,
                    "ragas_total": round(sum(metric_durations.values()), 2),
                    "case_total": round(time.perf_counter() - case_started, 2),
                },
            }
        )

    metric_names = [
        "context_precision",
        "context_recall",
        "faithfulness",
        "answer_relevancy",
    ]
    report = {
        "evaluation_version": settings.evaluation.version,
        "dataset": {
            "dataset_id": dataset["dataset_id"],
            "version": dataset["version"],
            "path": str(dataset_path),
            "sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        },
        "reproducibility": {
            "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_revision": _project_revision(),
            "python_version": platform.python_version(),
            "generation_model": settings.ollama.model,
            "embedding_model": settings.embedding.model,
            "judge_model": settings.evaluation.judge_model,
            "ragas_version": importlib.metadata.version("ragas"),
            "evaluation_embedding_model": settings.embedding.model,
            "generation_temperature": settings.generation.temperature,
            "generation_num_predict": settings.generation.num_predict,
            "judge_num_predict": settings.evaluation.judge_num_predict,
            "faithfulness_num_predict": settings.evaluation.faithfulness_num_predict,
            "ragas_metric_concurrency": settings.evaluation.metric_concurrency,
            "ollama_request_timeout_seconds": settings.evaluation.request_timeout,
            "top_k": k,
            "chroma_collection": settings.chroma.collection,
            "chroma_persist_directory": str(
                _resolve(settings.chroma.persist_directory)
            ),
        },
        "summary": {
            "case_count": len(results),
            "processing_duration_seconds": round(time.perf_counter() - run_started, 2),
            "metrics": {name: average_metric(results, name) for name in metric_names},
        },
        "results": results,
    }
    report["report_path"] = write_markdown_report(report_dir, report)
    await judge.aclose()
    return report


def run(
    dataset_path: Path | None = None,
    report_dir: Path | None = None,
    top_k: int | None = None,
) -> dict:
    """從同步 CLI 啟動單一 asyncio event loop 執行非同步 Ragas 指標。"""
    return asyncio.run(_run_async(dataset_path, report_dir, top_k))


def main() -> None:
    """提供 --help、資料集、報告目錄及 k 值等常用命令列選項。"""
    settings = load_settings()
    parser = argparse.ArgumentParser(
        description="使用本機 Chroma、Ollama 與 Ragas collections 執行 Enterprise RAG 評估。"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_resolve(settings.evaluation.dataset_path),
        help="標準答案 JSON 資料集路徑",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=_resolve(settings.evaluation.report_directory),
        help="Markdown 報告的輸出目錄",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.rag.top_k,
        help="檢索片段數及 Precision/Recall 的 k 值",
    )
    args = parser.parse_args()
    report = run(args.dataset, args.report_dir, args.top_k)
    print(f"Markdown report: {report['report_path']}")


if __name__ == "__main__":
    main()
