from PyPDF2 import PdfReader
from io import BytesIO
import re

def clean_text(text: str) -> str:
    """
    Remove quebras de linha desnecessárias e múltiplos espaços,
    preservando parágrafos.
    """
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extrai o texto de um PDF a partir dos bytes e limpa quebras de linha."""
    reader = PdfReader(BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    return clean_text(text.strip())

