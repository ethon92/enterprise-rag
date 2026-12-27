"""提供 Enterprise RAG 作品展示介面，並透過 HTTP 呼叫 FastAPI 後端。"""

from pathlib import Path

import pymupdf
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_DIRECTORY = PROJECT_ROOT / "ingestion" / "docs"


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


def _render_chat(api_base_url: str) -> None:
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
                response = requests.post(
                    f"{api_base_url}/llm/chat",
                    json={"message": question},
                    # 本機模型生成可能需要較久，連線建立和模型回覆採不同期限。
                    timeout=(5, 600),
                )
                response.raise_for_status()
                result = response.json()
            except requests.RequestException as exc:
                st.error(
                    "無法取得回答。請確認 FastAPI 已啟動，且 Ollama 與 Chroma 可正常使用。"
                )
                st.caption(str(exc))
                st.session_state.rag_messages.append(
                    {"role": "assistant", "content": "目前無法連線到 RAG API。"}
                )
                return

        answer = result.get("llm_response", "")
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
    except (OSError, RuntimeError, ValueError) as exc:
        st.error("PDF 無法開啟，請確認文件完整且格式正確。")
        st.caption(str(exc))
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
    except (OSError, RuntimeError, ValueError) as exc:
        st.error("PDF 頁面轉譯失敗。")
        st.caption(str(exc))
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
        st.header("連線設定")
        api_base_url = st.text_input(
            "FastAPI 網址",
            value="http://127.0.0.1:8000",
            help="請輸入已啟動的 Enterprise RAG API 位址。",
        ).rstrip("/")
        try:
            health = requests.get(f"{api_base_url}/openapi.json", timeout=3)
            health.raise_for_status()
            st.success("FastAPI 已連線")
        except requests.RequestException:
            st.warning("FastAPI 尚未連線")
        st.divider()
        st.caption("FastAPI 提供問答服務，Ollama 負責本機生成與向量嵌入。")

    chat_tab, documents_tab, architecture_tab = st.tabs(
        ["互動問答", "參考文件", "系統架構"]
    )
    with chat_tab:
        _render_chat(api_base_url)
    with documents_tab:
        _render_reference_documents()
    with architecture_tab:
        _render_architecture()


if __name__ == "__main__":
    main()
