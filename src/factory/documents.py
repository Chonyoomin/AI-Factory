import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from factory.config import FactoryError
from factory.persistence import redact
from factory.schemas import SourceSection

SECTION_BYTES = 3250
MAX_PAGES = 100
MAX_DOCUMENT_BYTES = 2_000_000


def load_sections(path: Path) -> list[SourceSection]:
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise FactoryError("PRD file exceeds the document size limit")
    try:
        if path.suffix.casefold() == ".pdf":
            reader = PdfReader(path)
            if reader.is_encrypted or len(reader.pages) > MAX_PAGES:
                raise FactoryError("Provide an unencrypted, text-based PDF under 100 pages")
            units = [
                (f"page {index}", page.extract_text() or "")
                for index, page in enumerate(reader.pages, 1)
            ]
        elif path.suffix.casefold() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8-sig")
            units = [
                (f"section {index}", body)
                for index, body in enumerate(re.split(r"(?m)(?=^#{1,6} )", text), 1)
            ]
        else:
            raise FactoryError("PRDs must be PDF, Markdown or plain text")
    except (PdfReadError, UnicodeError) as exc:
        raise FactoryError("The PRD could not be read") from exc
    sections = []
    for locator, body in units:
        clean_text = redact(body).strip()
        parts = []
        while len(clean_text.encode("utf-8")) > SECTION_BYTES:
            window = clean_text.encode("utf-8")[:SECTION_BYTES].decode("utf-8", "ignore")
            cut = max(window.rfind("\n"), window.rfind(" "))
            if cut < len(window) // 2:
                cut = len(window)
            parts.append(clean_text[:cut])
            clean_text = clean_text[cut:].lstrip()
        if clean_text:
            parts.append(clean_text)
        for index, part in enumerate(parts, 1):
            label = f"{locator}, part {index}" if len(parts) > 1 else locator
            sections.append(SourceSection(source=path.name, locator=label, text=part))
    if not sections:
        raise FactoryError("No extractable PRD text was found")
    if len(sections) > MAX_PAGES * 3:
        raise FactoryError("PRD has too many sections for bootstrap planning")
    return sections


def declared_requirement_ids(text: str) -> set[str]:
    """Return explicitly labeled requirements from the approved section."""
    pattern = r"(?m)^[ \t]*(?:(?:[-+*]|\d+[.)]|#{1,6})[ \t]+)?(?:\*\*)?(REQ[-_][A-Za-z0-9][A-Za-z0-9_-]{0,73})(?:\*\*)?[ \t]*(?::|$)"
    return set(re.findall(pattern, text))
