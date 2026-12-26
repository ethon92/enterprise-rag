"""以 Ragas collections API 和本機 Ollama 非同步計算 RAG 評估指標。"""

import asyncio
import time

import requests
from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)


def format_duration(seconds: float) -> str:
    """將耗時秒數格式化為易讀文字，供請求與指標日誌共用。"""
    if seconds > 60:
        minutes, remainder = divmod(int(round(seconds)), 60)
        return f"{minutes}分{remainder}秒"
    return f"{seconds:.2f}秒"


class OllamaRagasLLM(InstructorBaseRagasLLM):
    """將 Ragas 的結構化輸出請求轉送至 Ollama 原生 JSON Schema API。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        num_predict: int,
        faithfulness_num_predict: int,
        request_timeout: int = 600,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_predict = num_predict
        self.faithfulness_num_predict = faithfulness_num_predict
        # 評估 prompt 可能包含多段檢索內容，給本機模型較長的讀取期限，避免生成中途被 HTTP client 中斷。
        self.request_timeout = request_timeout
        # Context Precision 會依序為每個片段建立獨立請求，此序號讓日誌能對照當次評估中的片段位置。
        self.context_precision_request_index = 0

    async def agenerate(self, prompt: str, response_model):
        """以非同步執行緒呼叫 Ollama，解析結果為 Ragas 指定的 Pydantic 型別。"""
        schema = response_model.model_json_schema()
        # 若是 Faithfulness 指標，則給予較多的生成 token 預算，避免模型因輸出被截斷而無法完成判斷。
        output_budget = (
            self.faithfulness_num_predict
            if response_model.__name__ == "NLIStatementOutput"
            else self.num_predict
        )

        # 以 Ragas 回應 schema 判斷所屬子步驟，才能把 Faithfulness 的兩次呼叫與
        # Context Precision 的每一片段請求分開記錄，而非只看到整個指標的總耗時。
        model_name = response_model.__name__
        if model_name == "StatementGeneratorOutput":
            request_label = "faithfulness.statement_generation"
        elif model_name == "NLIStatementOutput":
            request_label = "faithfulness.nli_verdicts"
        elif model_name == "ContextPrecisionOutput":
            self.context_precision_request_index += 1
            request_label = (
                "context_precision.context_" f"{self.context_precision_request_index}"
            )
        else:
            request_label = f"ragas.{model_name}"

        def request_model():
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "format": schema,
                    "stream": False,
                    # Qwen3.5 的思考 token 會佔用結構化回答上限，評估輸出不需要思考過程。
                    "think": False,
                    "options": {"temperature": 0, "num_predict": output_budget},
                },
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            return response.json()["response"]

        started = time.perf_counter()
        request_succeeded = False
        try:
            raw = await asyncio.to_thread(request_model)
            result = response_model.model_validate_json(raw)
            request_succeeded = True
            return result
        finally:
            # finally 可確保成功與逾時等錯誤都留下實際 HTTP 呼叫耗時。
            elapsed = time.perf_counter() - started
            outcome = "completed" if request_succeeded else "failed"
            print(
                f"    request:{request_label} "
                f"{outcome} in {format_duration(elapsed)}",
                flush=True,
            )

    def generate(self, prompt: str, response_model):
        """提供 Ragas 介面要求的同步方法；CLI 評估流程使用的是 agenerate。"""
        return asyncio.run(self.agenerate(prompt, response_model))


class RagasEvaluator:
    """共用評分模型與 embedding client，避免每項指標重複建立連線。"""

    def __init__(
        self,
        base_url: str,
        judge_model: str,
        embedding_model: str,
        max_tokens: int = 512,
        faithfulness_num_predict: int = 2048,
        metric_concurrency: int = 1,
        request_timeout: int = 600,
    ):
        # Ragas collections 使用 OpenAI client 介面；Ollama 提供相容的 /v1 API，
        # 因此評估仍在本機執行，不需要 OpenAI 金鑰或外部評估服務。
        self.client = AsyncOpenAI(
            api_key="ollama",
            base_url=f"{base_url.rstrip('/')}/v1",
            timeout=request_timeout,
        )
        self.llm = OllamaRagasLLM(
            base_url,
            judge_model,
            max_tokens,
            faithfulness_num_predict,
            request_timeout,
        )
        self.metric_concurrency = max(1, metric_concurrency)
        self.embeddings = embedding_factory(
            "openai", model=embedding_model, client=self.client
        )
        self.metrics = {
            "context_precision": ContextPrecision(llm=self.llm),
            "context_recall": ContextRecall(llm=self.llm),
            "faithfulness": Faithfulness(llm=self.llm),
            "answer_relevancy": AnswerRelevancy(
                llm=self.llm, embeddings=self.embeddings
            ),
        }

    async def evaluate(
        self, question: str, answer: str, reference: str, contexts: list[str]
    ) -> tuple[dict, dict, dict, dict]:
        """逐項 await Ragas 非同步指標，回傳分數、理由及各指標錯誤。"""
        # 每筆測試案例重新編號，讓日誌中的 context_1 對應該案例第一個檢索片段。
        self.llm.context_precision_request_index = 0
        shared = {
            "user_input": question,
            "response": answer,
            "reference": reference,
            "retrieved_contexts": contexts,
        }
        inputs = {
            "context_precision": {
                k: shared[k] for k in ("user_input", "reference", "retrieved_contexts")
            },
            "context_recall": {
                k: shared[k] for k in ("user_input", "reference", "retrieved_contexts")
            },
            "faithfulness": {
                k: shared[k] for k in ("user_input", "response", "retrieved_contexts")
            },
            "answer_relevancy": {k: shared[k] for k in ("user_input", "response")},
        }
        scores, reasons, errors, durations = {}, {}, {}, {}
        semaphore = asyncio.Semaphore(self.metric_concurrency)

        # 單一指標可能需要多次呼叫模型，或是依序為每個檢索片段建立獨立請求，因此使用 semaphore 控制同時執行的指標數量，避免本機 Ollama 服務被過度壓力而逾時。
        async def score_one(name, metric):
            started = time.perf_counter()
            async with semaphore:
                try:
                    print(f"    ragas:{name}", flush=True)
                    result = await metric.ascore(**inputs[name])
                    value = float(result.value)
                    if value != value or value in (float("inf"), float("-inf")):
                        scores[name] = None
                        errors[name] = "Ragas returned a non-finite score"
                    else:
                        scores[name] = value
                    reasons[name] = getattr(result, "reason", None)
                    durations[name] = round(time.perf_counter() - started, 2)
                    print(
                        f"    ragas:{name} finished in "
                        f"{format_duration(durations[name])}",
                        flush=True,
                    )
                except Exception as exc:
                    # 單一指標格式不相容時，仍執行其餘指標並在報告中留下原因。
                    scores[name] = None
                    reasons[name] = None
                    errors[name] = f"{type(exc).__name__}: {exc}"
                    durations[name] = round(time.perf_counter() - started, 2)
                    print(
                        f"    ragas:{name} failed in "
                        f"{format_duration(durations[name])}",
                        flush=True,
                    )

        await asyncio.gather(
            *(score_one(name, metric) for name, metric in self.metrics.items())
        )
        return scores, reasons, errors, durations

    async def aclose(self) -> None:
        """關閉共用的非同步 HTTP client，釋放 Ollama API 連線資源。"""
        await self.client.close()
