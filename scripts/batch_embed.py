#!/usr/bin/env python3
"""Batch-embed texts from a file and save results as JSON.

Usage:
    python scripts/batch_embed.py --input-file docs.txt --output embeddings.json

Each line in the input file is treated as a separate text to embed.
Large files are processed in batches to respect API limits.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.embeddings import generate_embeddings, extract_vectors
from src.embeddings.extractor import get_usage
from src.utils import prepare_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Groq allows up to 2048 items per request; use a conservative default
DEFAULT_BATCH_SIZE = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        required=True,
        help="Text file with one document per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--model",
        default="nomic-embed-text-v1.5",
        help="Embedding model (default: nomic-embed-text-v1.5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Texts per API call (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Groq API key. Falls back to GROQ_API_KEY env var.",
    )
    return parser.parse_args()


def batch_list(items: List[str], size: int) -> List[List[str]]:
    """Split a list into chunks of the given size."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> None:
    args = parse_args()

    lines = [
        line.strip()
        for line in args.input_file.read_text().splitlines()
        if line.strip()
    ]
    if not lines:
        logger.error("Input file is empty.")
        sys.exit(1)

    lines = prepare_input(lines)
    client = create_client(api_key=args.api_key)

    all_embeddings: list = []
    total_tokens = 0
    batches = batch_list(lines, args.batch_size)

    for batch_idx, batch in enumerate(batches):
        logger.info(
            "Processing batch %d/%d (%d texts)",
            batch_idx + 1,
            len(batches),
            len(batch),
        )
        response = generate_embeddings(client=client, input_texts=batch, model=args.model)
        vectors = extract_vectors(response)
        usage = get_usage(response)
        total_tokens += usage["total_tokens"]

        offset = batch_idx * args.batch_size
        for i, vec in enumerate(vectors):
            all_embeddings.append({
                "index": offset + i,
                "text": batch[i],
                "vector_dim": len(vec),
                "vector": vec,
            })

    result = {
        "model": args.model,
        "total_texts": len(lines),
        "total_tokens": total_tokens,
        "embeddings": all_embeddings,
    }

    args.output.write_text(json.dumps(result, indent=2))
    logger.info(
        "Saved %d embeddings to %s (%d tokens total)",
        len(all_embeddings),
        args.output,
        total_tokens,
    )


if __name__ == "__main__":
    main()
