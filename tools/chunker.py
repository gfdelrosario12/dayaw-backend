# tools/chunker.py
import re
from typing import List

def chunk_text(text: str, max_len:int = 800, overlap:int = 200) -> List[str]:
    """
    Simple chunker: split text into chunks of approx max_len characters with overlap.
    Keeps words intact.
    """
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    i = 0
    N = len(text)
    while i < N:
        end = min(i + max_len, N)
        # try to break at last space before end
        if end < N:
            j = text.rfind(" ", i, end)
            if j > i:
                end = j
        chunk = text[i:end].strip()
        chunks.append(chunk)
        i = end - overlap if end - overlap > i else end
    return chunks
