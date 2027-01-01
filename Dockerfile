# syntax=docker/dockerfile:1

# ==============================================================================
# 共用基礎層：統一 Python 版本、執行環境參數與 non-root 使用者。
# 透過多階段 target 同時支援 api 與 frontend 兩個獨立映像檔，共用底層快取。
# ==============================================================================
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # 關閉 Chroma 匿名遙測，避免容器在受限網路環境下產生多餘連線或錯誤訊息。
    ANONYMIZED_TELEMETRY=FALSE

WORKDIR /app

# 建立無特權使用者 appuser 及其家目錄，降低容器執行時的權限風險。
RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home --home-dir /home/appuser appuser

# ==============================================================================
# API 後端映像檔：僅安裝精簡後端套件，負責 RAG 檢索、PDF 自動匯入與 FastAPI 服務。
# ==============================================================================
FROM base AS api

# 先複製並安裝相依套件，讓原始碼變更時仍能重複使用 Docker layer cache。
COPY api/requirements.txt /app/api/requirements.txt
RUN pip install -r /app/api/requirements.txt

# 僅複製 API 與共用 RAG / 文件匯入模組，並直接指定擁有者避免額外 chown 層。
COPY --chown=appuser:appuser api/ /app/api/
COPY --chown=appuser:appuser config/ /app/config/
COPY --chown=appuser:appuser ingestion/ /app/ingestion/
COPY --chown=appuser:appuser llm/ /app/llm/
COPY --chown=appuser:appuser prompts/ /app/prompts/
COPY --chown=appuser:appuser rag/ /app/rag/

# 預先建立持久化目錄並交由 appuser 擁有，確保首次掛載 named volume 時具有寫入權限。
RUN mkdir -p /app/chroma_db && chown -R appuser:appuser /app/chroma_db

USER appuser

EXPOSE 8000

# 使用 Python 內建 urllib 執行健康檢查，不需額外安裝 curl；
# 保留較長的 start-period 以容納首次啟動在 CPU 上自動匯入參考 PDF 的時間。
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ==============================================================================
# Streamlit 前端映像檔：Docker 部署僅使用地端 FastAPI + Ollama 模式。
# 安裝時排除 fastembed（保留 frontend/requirements.txt 原檔以相容 Community Cloud），
# 其餘相依套件仍保留以符合 streamlit_app.py 頂部既有的模組匯入結構。
# ==============================================================================
FROM base AS frontend

COPY frontend/requirements.txt /app/frontend/requirements.txt
RUN grep -vi '^fastembed' /app/frontend/requirements.txt > /tmp/frontend-requirements.txt \
    && pip install -r /tmp/frontend-requirements.txt \
    && rm /tmp/frontend-requirements.txt

# 複製前端主程式、Streamlit 主題設定，以及 streamlit_app.py 啟動匯入與 PDF 檢視器所需的共用模組。
COPY --chown=appuser:appuser frontend/ /app/frontend/
COPY --chown=appuser:appuser .streamlit/ /app/.streamlit/
COPY --chown=appuser:appuser config/ /app/config/
COPY --chown=appuser:appuser ingestion/ /app/ingestion/
COPY --chown=appuser:appuser llm/ /app/llm/
COPY --chown=appuser:appuser prompts/ /app/prompts/
COPY --chown=appuser:appuser rag/ /app/rag/

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
