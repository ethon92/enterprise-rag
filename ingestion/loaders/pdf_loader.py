from pathlib import Path

import pymupdf

# _clean_cell 函數用於清理表格單元格的內容，將多餘的空白字符替換為單個空格，並返回清理後的字符串。
def _clean_cell(value: str | None) -> str:
    return " ".join((value or "").split())

# load_pdf 函數用於從指定的 PDF 文件中提取每一頁的文本和表格信息，並返回一個包含頁面號、文本和表格的字典列表。
def load_pdf(file_path: str | Path) -> list[dict]:
    pages = []

    # 使用 pymupdf 打開 PDF 文件，遍歷每一頁，提取文本和表格信息
    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            found_tables = page.find_tables().tables
            table_rects = [pymupdf.Rect(table.bbox) for table in found_tables]

            # 擷取常規文本，避免表格行被重複索引
            text_blocks = []
            for block in page.get_text("blocks", sort=True):
                block_rect = pymupdf.Rect(block[:4])
                if any(block_rect.intersects(table_rect) for table_rect in table_rects):
                    continue
                text = block[4].strip()
                if text:
                    text_blocks.append(text)

            tables = []
            for table in found_tables:
                rows = [
                    [_clean_cell(cell) for cell in row]
                    for row in table.extract()
                ]
                rows = [row for row in rows if any(row)]
                if rows:
                    tables.append(rows)

            pages.append({
                "page": page_number,
                "text": "\n\n".join(text_blocks),
                "tables": tables,
            })

    return pages
