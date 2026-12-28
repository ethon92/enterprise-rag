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


def _is_ict_product_table(headers: list[str]) -> bool:
    """辨識 ICT 文件中以產品類別、型號、功能和用途描述的產品表格。"""
    normalized_headers = [header.replace(" ", "") for header in headers if header]
    has_category = any("產品類別" in header for header in normalized_headers)
    has_product_name = any(
        "產品名稱" in header or ("產品" in header and "型號" in header)
        for header in normalized_headers
    )
    has_features = any(
        "核心技術" in header and ("功能" in header or "特色" in header)
        for header in normalized_headers
    )
    has_application = any("主要應用" in header for header in normalized_headers)
    return has_category and has_product_name and has_features and has_application


def _extract_company_name(pages: list[dict]) -> str | None:
    """從 PDF 的鍵值表格讀出公司名稱，供同文件的產品列補上企業語境。"""
    for page in pages:
        for rows in page.get("tables", []):
            for row in rows:
                # PDF 公司資料表以標籤、值交錯排列；檢查每組相鄰欄位即可取得名稱。
                for column in range(0, len(row) - 1, 2):
                    label, value = row[column].strip(), row[column + 1].strip()
                    if "公司名稱" in label and value:
                        return value
    return None


def _is_example_document(pages: list[dict]) -> bool:
    """判斷 PDF 是否明確聲明企業與產品內容屬於範例佔位資料。"""
    document_text = []
    for page in pages:
        document_text.append(page.get("text", ""))
        # PDF 的版本標籤與範例公司欄名可能只被表格抽取器讀到，故一併檢查表格儲存格。
        document_text.extend(
            cell
            for table in page.get("tables", [])
            for row in table
            for cell in row
        )
    combined_text = " ".join(document_text)
    return any(
        marker in combined_text
        for marker in ("範例佔位資料", "範例公司名稱", "範例版")
    )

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
def _table_chunks(
    rows: list[list[str]],
    source: str,
    page: int,
    table_index: int,
    company_name: str | None = None,
    is_example_document: bool = False,
) -> list[dict]:
    if not rows:
        return []

    first_cell = rows[0][0] if rows[0] else ""
    headers = rows[0]
    is_product_service_table = all(
        any(header and expected in header for header in headers)
        for expected in _PRODUCT_TABLE_HEADERS
    )
    is_ict_product_table = _is_ict_product_table(headers)
    is_product_catalog = is_product_service_table or is_ict_product_table
    chunks = []

    if any(first_cell.startswith(prefix) for prefix in _TABLE_HEADER_PREFIXES) or is_product_catalog:
        for row_index, row in enumerate(rows[1:]):
            fields = [
                f"{header}: {value}"
                for header, value in zip(headers, row)
                if header and value
            ]
            if fields:
                # 把從同一份 PDF 讀到的公司名稱加進每列，讓公司名稱查詢能命中產品內容。
                # 產品表格主題文字也補足欄位語境，支援「主要產品有哪些」這類整體問題。
                if is_product_catalog:
                    context_parts = []
                    if company_name:
                        context_parts.append(
                            f"{company_name}主要產品與服務方案資料。"
                        )
                    else:
                        context_parts.append("產品與服務方案資料。")
                    if is_example_document:
                        context_parts.append(
                            "文件標示此公司與產品內容為範例佔位資料，並非經查證的真實企業資訊。"
                        )
                    context = " ".join(context_parts)
                else:
                    context = ""
                text = "\n".join(part for part in (context, *fields) if part)
                chunk = _make_chunk(
                    text, source, page, f"table-{table_index}", row_index
                )
                if is_product_catalog:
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
    company_name = _extract_company_name(pages)
    is_example_document = _is_example_document(pages)

    for page in pages:
        page_number = page["page"]
        text_parts = _TEXT_SPLITTER.split_text(page["text"].strip())
        for index, text in enumerate(text_parts):
            if text.strip():
                chunks.append(
                    _make_chunk(text.strip(), source, page_number, "text", index)
                )

        for table_index, rows in enumerate(page.get("tables", [])):
            chunks.extend(
                _table_chunks(
                    rows,
                    source,
                    page_number,
                    table_index,
                    company_name=company_name,
                    is_example_document=is_example_document,
                )
            )

    # 跨頁產品目錄保留逐列 chunks 供單一方案查詢；另建完整目錄 chunk，
    # 讓「列出所有產品」這類問題能在單一檢索上下文中取得完整答案依據。
    product_rows = [
        chunk for chunk in chunks
        if chunk["metadata"].get("topic") == "products_services"
    ]
    if product_rows:
        product_pages = sorted({chunk["metadata"]["page"] for chunk in product_rows})
        catalog_title = (
            f"{company_name}完整主要產品與服務方案目錄："
            if company_name
            else "完整主要產品與服務方案目錄："
        )
        example_notice = (
            "文件標示以下公司與產品資料為範例佔位資料，並非經查證的真實企業資訊。\n\n"
            if is_example_document
            else ""
        )
        summary = _make_chunk(
            catalog_title + "\n\n" + example_notice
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
