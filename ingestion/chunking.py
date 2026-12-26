from hashlib import sha256

from langchain_text_splitters import RecursiveCharacterTextSplitter

# 文本分割器，700 個字符的塊大小，100 個字符的重疊
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    length_function=len,
    # 分割器使用的分隔符列表，按優先順序排列。首先嘗試使用兩個換行符分割文本，
    # 如果找不到，則依次嘗試單個換行符、句號、分號、逗號、空格和空字符串。
    separators=["\n\n", "\n", "\u3002", "\uff1b", "\uff0c", " ", ""],
)

# 產品類別、專有名詞的tuple，用於識別表格的第一行是否為標題行
_TABLE_HEADER_PREFIXES = ("產品類別", "專有名詞", "服務類別")

# 這些欄位組合代表產品目錄。索引時為每列加入一致的主題語境，避免產品名稱與功能描述
# 分散在表格欄位後，查詢「公司提供哪些產品」時只命中公司介紹或文件中繼資料。
_PRODUCT_TABLE_HEADERS = ("服務類別", "產品 / 方案名稱", "核心內容與技術特色")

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
    headers = rows[0]
    is_product_service_table = all(
        any(header and expected in header for header in headers)
        for expected in _PRODUCT_TABLE_HEADERS
    )
    chunks = []

    if any(first_cell.startswith(prefix) for prefix in _TABLE_HEADER_PREFIXES) or is_product_service_table:
        for row_index, row in enumerate(rows[1:]):
            fields = [
                f"{header}: {value}"
                for header, value in zip(headers, row)
                if header and value
            ]
            if fields:
                # 將表頭語意與每列資料一起嵌入，讓產品名稱、服務類別和功能描述都能獨立被查到。
                # 公司名稱只在已辨識的電信產品表加入，避免把錯誤公司資訊擴散到其他 PDF。
                context = (
                    "遠聯電信股份有限公司主要產品與服務方案資料。"
                    if is_product_service_table and "電信服務業" in source
                    else "產品與服務方案資料。"
                    if is_product_service_table
                    else ""
                )
                text = "\n".join(part for part in (context, *fields) if part)
                chunk = _make_chunk(
                    text, source, page, f"table-{table_index}", row_index
                )
                if is_product_service_table:
                    # metadata 供混合檢索做結構化加權，不必從每筆文字重新猜測表格用途。
                    chunk["metadata"]["topic"] = "products_services"
                chunks.append(chunk)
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

    # 跨頁產品目錄保留逐列 chunks 供單一方案查詢；另建完整目錄 chunk，
    # 讓「列出所有產品」這類問題能在單一檢索上下文中取得完整答案依據。
    product_rows = [
        chunk for chunk in chunks
        if chunk["metadata"].get("topic") == "products_services"
    ]
    if product_rows:
        product_pages = sorted({chunk["metadata"]["page"] for chunk in product_rows})
        summary = _make_chunk(
            "遠聯電信股份有限公司完整產品與服務方案目錄：\n\n"
            + "\n\n".join(chunk["text"] for chunk in product_rows),
            source,
            product_pages[0],
            "product-catalog-summary",
            0,
        )
        summary["metadata"]["topic"] = "products_services"
        # Chroma metadata 使用字串保存跨頁範圍，避免把整份目錄錯標成單一頁面。
        summary["metadata"]["pages"] = ",".join(str(number) for number in product_pages)
        summary["metadata"]["chunk_role"] = "complete_catalog"
        chunks.append(summary)

    return chunks
