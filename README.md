# Enterprise RAG

以企業 PDF 為知識來源的 RAG 作品，提供文件匯入、混合檢索、Ollama／OpenRouter 問答與 Ragas 評估。

## 展示頁

Streamlit 前端包含互動問答、引用來源與檢索片段、兩份來源 PDF 檢視器，以及系統架構說明。支援兩種執行模式：本機模式透過 FastAPI 呼叫 Ollama 進行生成與 embedding；Community Cloud 模式則以本機 FastEmbed 建立記憶體 Chroma 索引，並透過 OpenRouter 產生回答。

## 專案架構

```text
enterprise-rag/
├── api/                    # FastAPI 應用程式進入點與 /llm/chat 路由
├── config/                 # model_config.yaml 與 Pydantic 設定驗證 (setting.py)
├── ingestion/              # PDF 解析 (PyMuPDF)、文字/表格切分與 Chroma 匯入腳本
│   ├── docs/               # 來源參考 PDF 文件
│   ├── loaders/            # PDF 文字區塊與表格擷取器
│   └── stores/             # ChromaDB 封裝（支援持久化與記憶體模式）
├── llm/providers/          # LLM 與 Embedding 抽象層（Ollama、OpenRouter、FastEmbed）
├── prompts/                # 共用系統提示詞 (system_prompt.txt)
├── rag/                    # 混合檢索器 (RAGRetriever) 與問答編排 (RAGService)
├── evaluation/             # Ragas 非同步評估執行器、指標封裝、資料集與 Markdown 報告
├── frontend/               # Streamlit 展示介面與雲端部署用 requirements.txt
├── scripts/                # Playwright 巡檢與喚醒 Streamlit Cloud 腳本
├── check/                  # PDF 載入與切分的手動驗證腳本
├── .streamlit/             # Streamlit 主題、伺服器設定與 secrets 範例
└── .github/workflows/      # GitHub Actions 定期喚醒 Streamlit workflow
```

### 資料與執行流程

1. **文件匯入**：`ingestion/loaders/pdf_loader.py` 以 PyMuPDF 擷取頁面文字（排除表格區域避免重複索引）與表格資料；`ingestion/chunking.py` 進行文字切分、表格語境補全，並額外建立跨頁完整產品目錄 chunk（`complete_catalog`），以 SHA-256 產生唯一 ID。
2. **向量索引**：本機透過 Ollama `bge-m3:latest` 產生向量並寫入持久化 Chroma（`chroma_db`，collection：`enterprise_docs`）；雲端展示模式則在啟動時以 FastEmbed `BAAI/bge-small-zh-v1.5` 建立記憶體 Chroma（`enterprise_docs_community_cloud`）。
3. **混合檢索**：`rag/retriever.py` 先取較大向量候選集，再依語意相似度（0.45）、中英文詞彙 IDF 加權分數（中文以 bigram 雙字切分，0.45）與產品表格主題加權（0.10）重排，產品清單查詢另對完整目錄 chunk 加權（+0.25）。
4. **回答生成**：`rag/rag_service.py` 組裝含來源頁碼與引用規範的 prompt，透過統一的 `LLMService` 介面呼叫 Ollama 或 OpenRouter，共用 `prompts/system_prompt.txt`，並回傳回答、來源清單與實際檢索片段。
5. **品質評估**：`evaluation/runner.py` 搭配 Ragas 指標與本機 Ollama judge 執行 `context_precision`、`context_recall`、`faithfulness`、`answer_relevancy`，並輸出含版本、SHA-256、模型參數與耗時資訊的 Markdown 報告。

## 技術棧

| 類別 | 技術 / 套件 | 版本 | 用途 |
|---|---|---|---|
| **語言與環境** | Python | `3.11.15` | 核心後端、文件處理、RAG、前端與評估 |
| | uv | — | Python 套件管理與指令執行 |
| | Node.js | `24` | GitHub Actions 執行 Playwright 喚醒腳本 |
| **前端展示** | Streamlit | `1.68.0` | 互動問答、PDF 檢視器、模式切換與架構說明 |
| **後端 API** | FastAPI | `0.166.0` | 提供 `POST /llm/chat` REST API 與生命週期管理 |
| | Uvicorn | `0.56.0` | FastAPI ASGI 伺服器 |
| | Pydantic | `2.14.4` | API Schema 與 YAML 設定檔驗證 |
| | PyYAML | `6.0.4` | 讀取 `config/model_config.yaml` |
| | Requests | `2.34.2` | 呼叫 FastAPI、Ollama 與 OpenRouter HTTP API |
| **文件處理** | PyMuPDF (`pymupdf`) | `2.2` | PDF 文字/表格擷取與前端頁面 PNG 轉譯 |
| | LangChain Text Splitters | `1.2.0` | `RecursiveCharacterTextSplitter` 文字切分（700/100） |
| **向量資料庫** | ChromaDB | `1.5.9` | `cosine` 向量儲存（本機持久化 / 雲端記憶體） |
| **LLM 與 Embedding** | Ollama | — | 本機推論與嵌入服務（`qwen3.5:4b`、`bge-m3:latest`） |
| | OpenRouter API | — | Community Cloud 雲端對話模型（預設 `openrouter/free`） |
| | FastEmbed (ONNX) | `0.10.0` | Community Cloud 本機中文嵌入（`BAAI/bge-small-zh-v1.5`） |
| **RAG 評估** | Ragas | `0.4.4` | 檢索與生成品質指標計算（collections API） |
| | OpenAI SDK (`AsyncOpenAI`) | 間接依賴 | 連接 Ollama `/v1` 相容端點供 Ragas embedding 使用 |
| **部署與自動化** | Streamlit Community Cloud | — | 公開展示頁託管（`frontend/requirements.txt`） |
| | GitHub Actions | — | 每 8 小時排程與手動觸發巡檢工作流 |
| | Playwright (Chromium) | 執行時安裝 | 無頭瀏覽器檢查並喚醒休眠中的 Streamlit app |

> 版本號依 [requirements.txt](requirements.txt)、`.venv` 環境與 [.github/workflows/wake-streamlit.yml](.github/workflows/wake-streamlit.yml) 記錄。

## 啟動

先確認 Ollama 服務已啟動，並已下載 `qwen3.5:4b` 和 `bge-m3:latest`。Windows 可在專案根目錄執行：

```powershell
pip install -r requirements.txt
```

Streamlit 預設網址為 `http://localhost:8501`，FastAPI 文件網址為 `http://127.0.0.1:8000/docs`。也可以分別啟動：

```powershell
python -m uvicorn api.main:app --reload
python -m streamlit run frontend/streamlit_app.py
```

若尚未建立向量索引，先執行：

```powershell
python -m ingestion.ingest_pdf
```

執行 Ragas 評估：

```powershell
python -m evaluation.runner
```

