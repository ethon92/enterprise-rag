# Enterprise RAG

以企業 PDF 為知識來源的 RAG 作品，提供文件匯入、混合檢索、Ollama 問答與 Ragas 評估。

## 展示頁

Streamlit 前端包含互動問答、引用來源與檢索片段、兩份來源 PDF 檢視器，以及系統架構說明。FastAPI 負責 RAG API，Ollama 負責本機生成和 embedding。

## 啟動

先確認 Ollama 服務已啟動，並已下載 `qwen3.5:4b` 和 `bge-m3:latest`。Windows 可在專案根目錄執行：

```powershell
uv pip install -r requirements.txt
.\start_demo.bat
```

Streamlit 預設網址為 `http://localhost:8501`，FastAPI 文件網址為 `http://127.0.0.1:8000/docs`。也可以分別啟動：

```powershell
uv run python -m uvicorn api.main:app --reload
uv run python -m streamlit run frontend/streamlit_app.py
```

若尚未建立向量索引，先執行：

```powershell
uv run python -m ingestion.ingest_pdf
```

