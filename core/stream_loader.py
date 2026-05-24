"""Streaming corpus loader for memory-efficient text ingestion.

Yields raw lines one at a time from .txt and .jsonl files, so the full
corpus never needs to reside in memory simultaneously.
"""

import json
import os
from pathlib import Path
from typing import Generator, Set, Dict, List

from core.text_utils import clean_text, detect_script_type, chunk_line


def stream_corpus_lines(corpus_dir: Path) -> Generator[str, None, None]:

    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    for file_path in sorted(corpus_path.glob("**/*.txt")):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                yield line

    for file_path in sorted(corpus_path.glob("**/*.jsonl")):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    text = data.get('text', data.get('sentence', ''))
                    if text:
                        yield text
                except json.JSONDecodeError:
                    continue


def stream_files_lines(file_paths: List[Path]) -> Generator[str, None, None]:
    """Yield raw lines one at a time from a list of txt and jsonl files."""
    for file_path in file_paths:
        if file_path.suffix == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    yield line
        elif file_path.suffix == '.jsonl':
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        text = data.get('text', data.get('sentence', ''))
                        if text:
                            yield text
                    except json.JSONDecodeError:
                        continue


def stream_chunks(
    corpus_dir: Path,
    allowed_chars: Set[str],
    word_range: tuple = (1, 12),
    max_chars: int = 60,
) -> Generator[Dict, None, None]:

    for raw_line in stream_corpus_lines(corpus_dir):
        cleaned = clean_text(raw_line, allowed_chars)

        if not cleaned:
            continue

        for chunk in chunk_line(cleaned, word_range, max_chars):
            yield {
                'text': chunk,
                'length': len(chunk),
                'script_type': detect_script_type(chunk),
                'source': 'raw_corpus'
            }


def get_corpus_stats(corpus_dir: Path) -> Dict:

    corpus_path = Path(corpus_dir)
    txt_files = sorted(corpus_path.glob("**/*.txt"))
    jsonl_files = sorted(corpus_path.glob("**/*.jsonl"))

    total_size = 0
    for f in txt_files + jsonl_files:
        try:
            total_size += f.stat().st_size
        except OSError:
            continue

    return {
        'total_files': len(txt_files) + len(jsonl_files),
        'txt_files': len(txt_files),
        'jsonl_files': len(jsonl_files),
        'total_size_gb': total_size / (1024**3)
    }