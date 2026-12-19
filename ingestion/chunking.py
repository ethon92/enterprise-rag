from hashlib import sha256

from langchain_text_splitters import RecursiveCharacterTextSplitter

# 文本分割器，400 個字符的塊大小，100 個字符的重疊
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    length_function=len,
    separators=["\n\n", "\n", "\u3002", "\uff1b", "\uff0c", " ", ""],
)

# 產品類別、專有名詞的tuple，用於識別表格的第一行是否為標題行
_TABLE_HEADER_PREFIXES = ("\u7522\u54c1\u985e\u5225", "\u5c08\u6709\u540d\u8a5e")

# 將文本和表格行轉換為帶有元數據的字典，元數據包括源文件、頁碼、塊類型和索引
def _make_chunk(text: str, source: str, page: int, kind: str, index: int) -> dict:
    identity = f"{source}|{page}|{kind}|{index}|{text}"
    return {
        "id": sha256(identity.encode("utf-8")).hexdigest(),
        "text": text,
        "metadata": {
            "source": source,
            "page": page,
            "kind": kind,
            "chunk_index": index,
        },
    }

# 將表格行轉換為帶有元數據的字典，元數據包括源文件、頁碼、表格索引和行索引
def _table_chunks(rows: list[list[str]], source: str, page: int, table_index: int) -> list[dict]:
    if not rows:
        return []

    first_cell = rows[0][0] if rows[0] else ""
    chunks = []

    if any(first_cell.startswith(prefix) for prefix in _TABLE_HEADER_PREFIXES):
        headers = rows[0]
        for row_index, row in enumerate(rows[1:]):
            fields = [
                f"{header}: {value}"
                for header, value in zip(headers, row)
                if header and value
            ]
            if fields:
                text = "\n".join(fields)
                chunks.append(
                    _make_chunk(
                        text, source, page, f"table-{table_index}", row_index
                    )
                )
        return chunks

    # 表格的第一行是鍵/值對，而不是標題行。將每一行的鍵/值對轉換為文本塊。
    for row_index, row in enumerate(rows):
        fields = []
        for column in range(0, len(row) - 1, 2):
            label, value = row[column], row[column + 1]
            if label and value:
                fields.append(f"{label}: {value}")
        if fields:
            chunks.append(
                _make_chunk(
                    "\n".join(fields), source, page,
                    f"table-{table_index}", row_index
                )
            )
    return chunks

# 將 PDF 頁面分割為文本和表格塊，並為每個塊生成帶有元數據的字典
def chunk_pages(pages: list[dict], source: str) -> list[dict]:
    chunks = []

    for page in pages:
        page_number = page["page"]
        text_parts = _TEXT_SPLITTER.split_text(page["text"].strip())
        for index, text in enumerate(text_parts):
            if text.strip():
                chunks.append(
                    _make_chunk(text.strip(), source, page_number, "text", index)
                )

        for table_index, rows in enumerate(page.get("tables", [])):
            chunks.extend(_table_chunks(rows, source, page_number, table_index))

    return chunks
