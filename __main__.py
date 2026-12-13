import argparse
import logging
from pathlib import Path

from .encoding import MODEL
from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="Score Chinese–English medical term pairs.")
    parser.add_argument("--input", type=Path, default=Path("examples"))
    parser.add_argument("--output", type=Path, default=Path("run"))
    parser.add_argument("--encode", action="store_true", help="Recompute all embeddings")
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the DistilBERT checkpoint")
    parser.add_argument("--neighbors", type=int, default=4, help="Top k per language")
    args = parser.parse_args()
    logging.getLogger("jieba").setLevel(logging.WARNING)
    cache = None if args.encode or args.checkpoint else args.input / "embeddings.npz"
    try:
        rows = run(args.input, args.output, cache, args.checkpoint or MODEL, args.neighbors)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Chinese\tEnglish\tDirect cosine\tNeighborhood r")
    for row in rows:
        correlation = row.get("neighborhood_r") or row.get("neighborhood_status", "")
        print(row["zh"], row["en"], row["cosine"] or row["status"], correlation, sep="\t")


if __name__ == "__main__":
    main()
