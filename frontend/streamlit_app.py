"""提供 Enterprise RAG 作品展示介面，並透過 HTTP 呼叫 FastAPI 後端。"""

import logging
import os
from pathlib import Path
import sys

import pymupdf
import requests
import streamlit as st

# Community Cloud 從 frontend/ 子目錄執行入口檔，先加入專案根目錄才能匯入共用模組。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.setting import load_settings
from ingestion.chunking import chunk_pages
from ingestion.loaders.pdf_loader import load_pdf
from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.fastembed_embeddings import FastEmbedder
from llm.providers.llm_service import LLMService
from llm.providers.openrouter_provider import OpenRouterProvider
from rag.rag_service import RAGService
from rag.retriever import RAGRetriever


PDF_DIRECTORY = PROJECT_ROOT / "ingestion" / "docs"
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def _build_cloud_rag_service(api_key: str) -> RAGService:
    """在 Community Cloud 建立本機 embedding 與記憶體 Chroma 索引。"""
    settings = load_settings()
    embedder = FastEmbedder(model="BAAI/bge-small-zh-v1.5")
    vector_store = ChromaVectorStore(
        persist_directory=None,
        collection_name="enterprise_docs_community_cloud",
    )

    # Community Cloud 不會連到開發者電腦的 Chroma，啟動時從 Git 專案內的 PDF 重建索引。
    pdf_paths = sorted(PDF_DIRECTORY.glob("*.pdf"), key=lambda path: path.name)
    if not pdf_paths:
        raise FileNotFoundError(f"No reference PDF files found in {PDF_DIRECTORY}")
    for pdf_path in pdf_paths:
        chunks = chunk_pages(load_pdf(pdf_path), source=pdf_path.name)
        vectors = embedder.embed_documents([chunk["text"] for chunk in chunks])
        vector_store.replace_source(pdf_path.name, chunks, vectors)

    provider = OpenRouterProvider(
        api_key=api_key,
        model=settings.openrouter.model,
        base_url=settings.openrouter.base_url,
        temperature=settings.generation.temperature,
        max_tokens=settings.generation.num_predict,
    )
    return RAGService(
        retriever=RAGRetriever(embedder, vector_store),
        llm_service=LLMService(provider),
        top_k=settings.rag.top_k,
    )


def _read_openrouter_api_key() -> str | None:
    """從 Streamlit secrets 讀取金鑰，開發環境沒有 secrets 時回傳 None。"""
    try:
        api_key = st.secrets.get("OPENROUTER_API_KEY")
    except Exception:
        # 本機或容器若沒有 secrets.toml，Streamlit 會在讀取 secrets 時拋出例外，這代表改用 FastAPI 模式。
        return None
    return str(api_key).strip() if api_key else None


@st.cache_data(show_spinner=False)
def _load_pdf_page(pdf_path: str, page_number: int, modified_time: float) -> tuple[bytes, str, int]:
    """轉譯單頁 PDF 供網頁顯示，並同時回傳可搜尋、複製的文字內容。"""
    # 使用修改時間作為快取參數，PDF 更新後會重新載入而不顯示舊頁面。
    del modified_time
    document = pymupdf.open(pdf_path)
    try:
        page = document[page_number - 1]
        image = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
        return image.tobytes("png"), page.get_text("text"), len(document)
    finally:
        document.close()


def _render_chat(api_base_url: str, cloud_rag_service: RAGService | None) -> None:
    """呈現聊天紀錄、呼叫 FastAPI，並附上每個回答的引用與檢索文字。"""
    st.subheader("文件知識問答")
    st.caption("輸入文件相關問題，查看模型回答、來源頁碼和實際檢索片段。")

    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    for message in st.session_state.rag_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                sources = message.get("sources", [])
                if sources:
                    st.markdown("**引用來源**")
                    source_labels = [
                        f"{source['source']} · 第 {source['page']} 頁"
                        for source in sources
                    ]
                    st.caption("　｜　".join(source_labels))

                for index, context in enumerate(
                    message.get("retrieved_contexts", []), start=1
                ):
                    with st.expander(f"檢索片段 {index}"):
                        st.text(context)

    question = st.chat_input("例如：宏智資通的 NetCore-X9000 有哪些核心功能？")
    if not question:
        return

    st.session_state.rag_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("正在檢索文件並產生回答…"):
            try:
                if cloud_rag_service is not None:
                    result = cloud_rag_service.ask(question)
                    answer = result.get("answer", "")
                else:
                    # 雲端初始化失敗時，api_base_url 會是空字串；不可把它組成相對路徑送出 HTTP 請求。
                    if not api_base_url:
                        raise RuntimeError("目前選取的 RAG 服務尚未初始化")
                    response = requests.post(
                        f"{api_base_url}/llm/chat",
                        json={"message": question},
                        # 本機模型生成可能需要較久，連線建立和模型回覆採不同期限。
                        timeout=(5, 600),
                    )
                    response.raise_for_status()
                    result = response.json()
                    answer = result.get("llm_response", "")
            except Exception:
                # 詳細例外只寫入 Streamlit App logs；頁面僅顯示一般使用者可採取的提示。
                LOGGER.exception("RAG 查詢失敗")
                st.error("目前無法完成查詢，請稍後再試；若持續發生，請聯絡系統管理者。")
                st.session_state.rag_messages.append(
                    {"role": "assistant", "content": "目前服務暫時無法回答，請稍後再試。"}
                )
                return

        st.markdown(answer or "模型未回傳文字。")
        sources = result.get("sources", [])
        if sources:
            st.markdown("**引用來源**")
            st.caption(
                "　｜　".join(
                    f"{source['source']} · 第 {source['page']} 頁"
                    for source in sources
                )
            )

        contexts = result.get("retrieved_contexts", [])
        for index, context in enumerate(contexts, start=1):
            with st.expander(f"檢索片段 {index}"):
                st.text(context)

    st.session_state.rag_messages.append(
        {
            "role": "assistant",
            "content": answer or "模型未回傳文字。",
            "sources": sources,
            "retrieved_contexts": contexts,
        }
    )


def _render_reference_documents() -> None:
    """呈現 ingestion/docs 內兩份參考 PDF 的原頁影像、文字與下載入口。"""
    st.subheader("參考文件")
    st.caption("直接檢視專案知識庫使用的來源 PDF，並可切換頁面或下載原檔。")

    documents = sorted(PDF_DIRECTORY.glob("*.pdf"), key=lambda path: path.name)
    if not documents:
        st.warning(f"找不到參考 PDF。預期資料夾為 `{PDF_DIRECTORY}`。")
        return

    selected_path = st.selectbox(
        "選擇文件",
        documents,
        format_func=lambda path: path.stem,
    )
    try:
        _, _, page_count = _load_pdf_page(
            str(selected_path), 1, selected_path.stat().st_mtime
        )
    except (OSError, RuntimeError, ValueError):
        LOGGER.exception("參考 PDF 載入失敗")
        st.error("參考文件暫時無法開啟，請稍後再試。")
        return

    controls = st.columns([1, 1, 3])
    with controls[0]:
        page_number = st.selectbox(
            "頁面",
            range(1, page_count + 1),
            format_func=lambda number: f"第 {number} 頁 / 共 {page_count} 頁",
            key=f"reference_pdf_page_{selected_path.name}",
        )
    with controls[1]:
        st.download_button(
            "下載 PDF",
            data=selected_path.read_bytes(),
            file_name=selected_path.name,
            mime="application/pdf",
            key=f"download_{selected_path.name}",
        )

    try:
        page_image, page_text, _ = _load_pdf_page(
            str(selected_path), page_number, selected_path.stat().st_mtime
        )
    except (OSError, RuntimeError, ValueError):
        LOGGER.exception("參考 PDF 頁面轉譯失敗")
        st.error("目前無法顯示這一頁，請改選其他頁面或稍後再試。")
        return

    st.image(page_image, caption=f"{selected_path.stem} · 第 {page_number} 頁")
    with st.expander("查看可複製的頁面文字"):
        st.text(page_text or "此頁沒有可擷取的文字內容。")


def _render_architecture() -> None:
    """用簡單流程說明作品的文件匯入、檢索與生成資料路徑。"""
    st.subheader("系統架構")
    steps = [
        ("01 · 文件匯入", "PyMuPDF 擷取 PDF 文字與表格，切成可檢索的 chunks。"),
        ("02 · 向量索引", "Ollama embedding 產生向量，寫入持久化 Chroma。"),
        ("03 · 混合檢索", "向量搜尋搭配詞彙比對和產品表格重排。"),
        ("04 · 回答與評估", "Ollama 依據檢索內容回答，Ragas 評估檢索和生成品質。"),
    ]
    columns = st.columns(len(steps))
    for column, (title, description) in zip(columns, steps):
        with column:
            st.markdown(f"#### {title}")
            st.write(description)


def main() -> None:
    """建立作品首頁、API 連線設定與展示分頁。"""
    st.set_page_config(
        page_title="Enterprise RAG 作品展示",
        page_icon="📚",
        layout="wide",
    )

    st.title("Enterprise RAG")
    st.markdown(
        "以企業 PDF 為知識來源的檢索增強生成作品，展示文件問答、引用依據、來源 PDF 與系統架構。"
    )

    with st.sidebar:
        st.header("執行模式")
        api_key = _read_openrouter_api_key()
        mode_options = ["本機 FastAPI", "Community Cloud / OpenRouter"]
        default_mode = 1 if api_key else 0
        mode = st.radio("選擇 RAG 執行環境", mode_options, index=default_mode)
        api_base_url = ""
        cloud_rag_service = None
        if mode == "本機 FastAPI":
            # 容器環境可透過 API_BASE_URL 指向 Compose 服務名稱（如 http://api:8000），本機仍預設 127.0.0.1。
            default_api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
            api_base_url = st.text_input(
                "FastAPI 網址",
                value=default_api_url,
                help="請輸入已啟動的 Enterprise RAG API 位址。",
            ).rstrip("/")
            try:
                health = requests.get(f"{api_base_url}/openapi.json", timeout=3)
                health.raise_for_status()
                st.success("FastAPI 已連線")
            except requests.RequestException:
                st.warning("FastAPI 尚未連線")
        elif not api_key:
            st.error("請在 Streamlit App Secrets 設定 OPENROUTER_API_KEY。")
        else:
            try:
                with st.spinner("首次啟動會下載中文 embedding 並建立 PDF 索引…"):
                    cloud_rag_service = _build_cloud_rag_service(api_key)
                st.success("OpenRouter 已設定，PDF 索引已就緒")
            except Exception:
                LOGGER.exception("雲端 RAG 初始化失敗")
                st.error("雲端 RAG 初始化失敗。請查看 App logs。")
        st.divider()
        st.caption(
            "本機模式使用 FastAPI 與 Ollama。Community Cloud 模式使用 OpenRouter 和本機 FastEmbed。"
        )

    chat_tab, documents_tab, architecture_tab = st.tabs(
        ["互動問答", "參考文件", "系統架構"]
    )
    with chat_tab:
        _render_chat(api_base_url, cloud_rag_service)
    with documents_tab:
        _render_reference_documents()
    with architecture_tab:
        _render_architecture()


if __name__ == "__main__":
    main()
