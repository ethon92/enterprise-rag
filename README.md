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

## 部署到 Streamlit Community Cloud

1. 將專案推送到 GitHub，並在 Streamlit Community Cloud 建立 App。
2. 將主程式路徑設為 `frontend/streamlit_app.py`。
3. 在 App 的 Secrets 設定加入 OpenRouter API key：

```toml
OPENROUTER_API_KEY = "sk-or-v1-your-key"
```

部署模式選擇 Community Cloud / OpenRouter 後，前端使用 `openrouter/free` 產生回答，並用 FastEmbed 的 `BAAI/bge-small-zh-v1.5` 在 App 執行環境內嵌入專案 PDF。Chroma 使用記憶體索引，App 啟動時會從 `ingestion/docs` 重新建立。OpenRouter key 只放在 Streamlit App Secrets，不要提交真正的 key 到 GitHub。

第一次啟動會下載 embedding 模型並建立索引，因此需要等待一段時間。`openrouter/free` 會在可用免費模型間路由，供應模型與免費額度可能變動。

若尚未建立向量索引，先執行：

```powershell
uv run python -m ingestion.ingest_pdf
```

