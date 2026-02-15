#!/usr/bin/env python3
"""Generate text embeddings using the Groq API.

Usage:
    # Embed a single string
    python scripts/embed.py "Hello, world!"

    # Embed multiple strings
    python scripts/embed.py "first text" "second text"

    # Read texts from a file (one per line)
    python scripts/embed.py --input-file texts.txt

    # Save embeddings to a JSON file
    python scripts/embed.py "some text" --output embeddings.json

    # Use a specific model
    python scripts/embed.py "some text" --model nomic-embed-text-v1.5
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from the repo root without installing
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "texts",
        nargs="*",
        help="Text string(s) to embed. Omit if using --input-file.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Path to a file containing one text per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write embeddings to this JSON file instead of stdout.",
    )
    parser.add_argument(
        "--model",
        default="nomic-embed-text-v1.5",
        help="Embedding model identifier (default: nomic-embed-text-v1.5).",
    )
    parser.add_argument(
        "--encoding-format",
        choices=["float", "base64"],
        default="float",
        help="Vector encoding format (default: float).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Groq API key. Falls back to GROQ_API_KEY env var.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Collect input texts
    if args.input_file:
        texts = [
            line.strip()
            for line in args.input_file.read_text().splitlines()
            if line.strip()
        ]
    elif args.texts:
        texts = args.texts
    else:
        parser_msg = "Provide text arguments or --input-file. See --help."
        logger.error(parser_msg)
        sys.exit(1)

    texts = prepare_input(texts)

    # Initialise client
    client = create_client(api_key=args.api_key)

    # Generate embeddings
    logger.info("Embedding %d text(s) with model=%s", len(texts), args.model)
    response = generate_embeddings(
        client=client,
        input_texts=texts,
        model=args.model,
        encoding_format=args.encoding_format,
    )

    # Extract results
    vectors = extract_vectors(response)
    usage = get_usage(response)

    result = {
        "model": response.model,
        "usage": usage,
        "embeddings": [
            {
                "index": i,
                "text": texts[i] if isinstance(texts, list) else texts,
                "vector_dim": len(v),
                "vector": v,
            }
            for i, v in enumerate(vectors)
        ],
    }

    # Output
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
        logger.info("Embeddings written to %s", args.output)
    else:
        # Print a summary to stdout (vectors can be very long)
        print(f"Model: {result['model']}")
        print(f"Usage: {usage['total_tokens']} tokens")
        for emb in result["embeddings"]:
            preview = emb["vector"][:5]
            print(
                f"  [{emb['index']}] dim={emb['vector_dim']}  "
                f"preview={preview}..."
            )

    logger.info("Done — %d embedding(s), %d tokens used", len(vectors), usage["total_tokens"])


if __name__ == "__main__":
    main()
