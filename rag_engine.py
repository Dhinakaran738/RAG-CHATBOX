import csv
import io
import json
import os
import re
from functools import lru_cache

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Extensions the app accepts (no leading dot). app.py imports this list.
SUPPORTED_EXTENSIONS = [
    "pdf",
    "docx",
    "pptx",
    "xlsx", "xlsm", "xls",
    "csv", "tsv",
    "txt", "log", "md", "json",
]

# Old binary Office formats cannot be read reliably without extra system tools.
LEGACY_FORMATS = {
    "doc": "Legacy .doc is not supported. Please save it as .docx.",
    "ppt": "Legacy .ppt is not supported. Please save it as .pptx.",
}

ROWS_PER_BLOCK = 25      # spreadsheet / CSV rows grouped into one entry
LINES_PER_BLOCK = 150    # text / log lines grouped into one entry
CHARS_PER_PART = 3000    # Word paragraphs grouped into one entry

csv.field_size_limit(10_000_000)


class _NumpyIndexFlatIP:
    """Small inner-product index used when FAISS is not installed."""

    def __init__(self, dimension):
        self.dimension = dimension
        self._vectors = np.empty((0, dimension), dtype="float32")

    def add(self, vectors):
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError("Vectors must match the index dimension.")
        self._vectors = np.concatenate((self._vectors, vectors), axis=0)

    def search(self, queries, k):
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
            raise TypeError("k must be an integer.")
        if k < 0:
            raise ValueError("k cannot be negative.")

        queries = np.asarray(queries, dtype="float32")
        if queries.ndim != 2 or queries.shape[1] != self.dimension:
            raise ValueError("Queries must match the index dimension.")

        k = min(k, len(self._vectors))
        if k <= 0:
            return (
                np.empty((len(queries), 0), dtype="float32"),
                np.empty((len(queries), 0), dtype="int64"),
            )

        similarities = queries @ self._vectors.T
        indices = np.argsort(-similarities, axis=1)[:, :k]
        scores = np.take_along_axis(similarities, indices, axis=1)
        return scores.astype("float32"), indices.astype("int64")


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _entry(text, source, location):
    return {"text": text, "source": source, "location": location}


def _decode_bytes(data):
    """Decode text files, trying common encodings."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _rows_to_entries(rows, source, prefix=""):
    """
    Turn table rows into text entries.
    Every row is written as "Header: value | Header: value" so each
    chunk stays understandable on its own.
    """
    numbered = [
        (number, [str(cell).strip() if cell is not None else "" for cell in row])
        for number, row in enumerate(rows, start=1)
    ]
    numbered = [(n, row) for n, row in numbered if any(row)]
    if not numbered:
        return []

    _, header_row = numbered[0]
    headers = [
        header if header else f"Column {i + 1}"
        for i, header in enumerate(header_row)
    ]
    data_rows = numbered[1:]

    # Header-only table: keep the headers so they are still searchable.
    if not data_rows:
        return [_entry("Columns: " + " | ".join(headers), source, f"{prefix}Header")]

    entries = []
    for start in range(0, len(data_rows), ROWS_PER_BLOCK):
        block = data_rows[start:start + ROWS_PER_BLOCK]
        lines = []
        for _, row in block:
            pairs = []
            for i, value in enumerate(row):
                if not value:
                    continue
                name = headers[i] if i < len(headers) else f"Column {i + 1}"
                pairs.append(f"{name}: {value}")
            if pairs:
                lines.append(" | ".join(pairs))
        if lines:
            first, last = block[0][0], block[-1][0]
            entries.append(
                _entry("\n".join(lines), source, f"{prefix}Rows {first}-{last}")
            )
    return entries


# ----------------------------------------------------------------------
# Extractors: each returns a list of {"text", "source", "location"}
# ----------------------------------------------------------------------

def _extract_pdf(data, name):
    reader = PdfReader(io.BytesIO(data))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("PDF is password protected.")

    entries = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text())
        if text:
            entries.append(_entry(text, name, f"Page {page_number}"))
    return entries


def _extract_docx(data, name):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(io.BytesIO(data))
    parts = []

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]

        if tag == "p":
            text = _clean(Paragraph(child, document).text)
            if text:
                parts.append(text)

        elif tag == "tbl":
            table = Table(child, document)
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    value = _clean(cell.text)
                    # merged cells repeat; skip consecutive duplicates
                    if value and (not cells or cells[-1] != value):
                        cells.append(value)
                if cells:
                    parts.append(" | ".join(cells))

    entries = []
    buffer, size, part_number = [], 0, 1

    def flush():
        nonlocal buffer, size, part_number
        if buffer:
            entries.append(_entry("\n".join(buffer), name, f"Part {part_number}"))
            part_number += 1
            buffer, size = [], 0

    for text in parts:
        buffer.append(text)
        size += len(text)
        if size >= CHARS_PER_PART:
            flush()
    flush()
    return entries


def _extract_pptx(data, name):
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    def shape_text(shape):
        texts = []
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            for inner in shape.shapes:
                texts.extend(shape_text(inner))
            return texts
        if shape.has_text_frame:
            text = _clean(shape.text_frame.text)
            if text:
                texts.append(text)
        if getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                cells = [_clean(cell.text) for cell in row.cells]
                cells = [c for c in cells if c]
                if cells:
                    texts.append(" | ".join(cells))
        return texts

    presentation = Presentation(io.BytesIO(data))
    entries = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        texts = []
        for shape in slide.shapes:
            texts.extend(shape_text(shape))

        if slide.has_notes_slide:
            notes = _clean(slide.notes_slide.notes_text_frame.text)
            if notes:
                texts.append(f"Speaker notes: {notes}")

        if texts:
            entries.append(
                _entry("\n".join(texts), name, f"Slide {slide_number}")
            )
    return entries


def _extract_xlsx(data, name):
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    entries = []
    try:
        for sheet in workbook.worksheets:
            rows = list(sheet.iter_rows(values_only=True))
            entries.extend(
                _rows_to_entries(rows, name, prefix=f"Sheet '{sheet.title}', ")
            )
    finally:
        workbook.close()
    return entries


def _extract_xls(data, name):
    import xlrd

    book = xlrd.open_workbook(file_contents=data)
    entries = []
    for sheet in book.sheets():
        rows = [sheet.row_values(r) for r in range(sheet.nrows)]
        entries.extend(
            _rows_to_entries(rows, name, prefix=f"Sheet '{sheet.name}', ")
        )
    return entries


def _extract_delimited(data, name, delimiter=None):
    text = _decode_bytes(data)
    if not delimiter:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return _rows_to_entries(rows, name)


def _extract_plain_text(data, name):
    """txt, log, md: grouped by blocks of lines so sources can cite line ranges."""
    lines = _decode_bytes(data).splitlines()
    entries = []
    for start in range(0, len(lines), LINES_PER_BLOCK):
        block = lines[start:start + LINES_PER_BLOCK]
        text = "\n".join(line for line in block if line.strip())
        if text.strip():
            entries.append(
                _entry(text, name, f"Lines {start + 1}-{start + len(block)}")
            )
    return entries


def _extract_json(data, name):
    text = _decode_bytes(data)
    try:
        text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except ValueError:
        pass  # not valid JSON (e.g. JSON-lines) -> treat as plain text
    return _extract_plain_text(text.encode("utf-8"), name)


def extract_documents(uploaded_file):
    """Read one uploaded file and return a list of text entries."""
    name = uploaded_file.name
    extension = os.path.splitext(name)[1].lower().lstrip(".")
    data = uploaded_file.getvalue()

    if extension in LEGACY_FORMATS:
        raise ValueError(LEGACY_FORMATS[extension])

    extractors = {
        "pdf": _extract_pdf,
        "docx": _extract_docx,
        "pptx": _extract_pptx,
        "xlsx": _extract_xlsx,
        "xlsm": _extract_xlsx,
        "xls": _extract_xls,
        "csv": lambda d, n: _extract_delimited(d, n),
        "tsv": lambda d, n: _extract_delimited(d, n, delimiter="\t"),
        "txt": _extract_plain_text,
        "log": _extract_plain_text,
        "md": _extract_plain_text,
        "json": _extract_json,
    }

    extractor = extractors.get(extension)
    if extractor is None:
        raise ValueError(f"Unsupported file type: .{extension}")

    return extractor(data, name)


# Kept so older imports of extract_pdf_pages do not break.
def extract_pdf_pages(uploaded_file):
    return [
        {"text": e["text"], "source": e["source"], "page": e["location"]}
        for e in _extract_pdf(uploaded_file.getvalue(), uploaded_file.name)
    ]


# ----------------------------------------------------------------------
# Chunking, indexing, retrieval
# ----------------------------------------------------------------------

def split_text(text, chunk_size=900, overlap=150):
    if not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, (bool, np.bool_)):
        raise TypeError("chunk_size must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not isinstance(overlap, (int, np.integer)) or isinstance(overlap, (bool, np.bool_)):
        raise TypeError("overlap must be an integer.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    if text is None:
        return []

    words = str(text).split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


def build_vector_store(uploaded_files):
    """
    Returns (index, chunks, skipped).
    `skipped` is a list of (filename, reason) for files that could not be read.
    """
    all_chunks = []
    skipped = []

    for uploaded_file in uploaded_files:
        try:
            entries = extract_documents(uploaded_file)
        except Exception as error:
            skipped.append((uploaded_file.name, str(error)))
            continue

        file_chunks = 0
        for entry in entries:
            for chunk in split_text(entry["text"]):
                all_chunks.append({
                    "text": chunk,
                    "source": entry["source"],
                    "location": entry["location"],
                })
                file_chunks += 1

        if file_chunks == 0:
            skipped.append((uploaded_file.name, "No readable text found."))

    if not all_chunks:
        details = "; ".join(f"{n}: {r}" for n, r in skipped)
        raise ValueError(
            "No readable text found in the uploaded files."
            + (f" ({details})" if details else "")
        )

    model = get_embedding_model()

    embeddings = model.encode(
        [item["text"] for item in all_chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    ).astype("float32")

    index = _NumpyIndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, all_chunks, skipped


def retrieve_chunks(question, index, chunks, top_k=4):
    if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, (bool, np.bool_)):
        raise TypeError("top_k must be an integer.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not chunks:
        return []

    model = get_embedding_model()

    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(query_vector, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)

    return results
