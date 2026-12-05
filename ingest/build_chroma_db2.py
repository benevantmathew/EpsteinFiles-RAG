"""Build a separate Chroma index from the Hub's raw filename,text export."""

import argparse
import csv
import os
import re
import tempfile
from itertools import islice


DEFAULT_INPUT = os.path.join("data", "epstein-files-20k", "EPS_FILES_20K_NOV2025.txt")
OUTPUT = "chroma_db2"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 400
OVERLAP = 80
BATCH_SIZE = 512


def split_text(text):
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end + 1)
            if boundary != -1:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        next_start = end - OVERLAP
        boundary = text.rfind(" ", start + 1, next_start + 1)
        start = boundary + 1 if boundary != -1 else next_start


def read_chunks(input_file):
    csv.field_size_limit(10_000_000)
    with open(input_file, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        if next(rows, None) != ["filename", "text"]:
            raise ValueError("Expected a filename,text header in the raw export.")
        for record, row in enumerate(rows, 1):
            if len(row) != 2:
                raise ValueError(f"Expected two columns at record {record}.")
            source, text = row
            source = source.strip()
            text = re.sub(r"\s+", " ", text).strip()
            if not source or not text:
                continue
            # Keep identical passages from separate sources for provenance.
            for chunk, passage in enumerate(split_text(text)):
                yield f"{record}:{chunk}", passage, {"source": source, "chunk": chunk, "record": record}


def select_device(torch):
    if torch.version.hip and torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(index)
            if "7900 XT" in name:
                return f"cuda:{index}", f"{name} (ROCm)"
    return "cpu", "CPU"


def build(input_file):
    if os.path.lexists(OUTPUT):
        raise FileExistsError(f"{OUTPUT}/ already exists; move it aside before building again.")
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Dataset not found: {input_file}. Run bash setup/download_dataset.sh --run.")

    import chromadb
    import torch
    from sentence_transformers import SentenceTransformer

    device, label = select_device(torch)
    print(f"Embedding device: {label}", flush=True)
    model = SentenceTransformer(MODEL, device=device, local_files_only=True)
    chunks = read_chunks(input_file)
    total = 0
    # Publish the index only after all batches have been added and counted.
    with tempfile.TemporaryDirectory(prefix=".chroma_db2-build-", dir=".") as staging:
        db_path = os.path.join(staging, "index")
        client = chromadb.PersistentClient(path=db_path)
        collection = client.create_collection(
            name="epstein", embedding_function=None,
            metadata={"embedding_model": MODEL, "chunk_size": CHUNK_SIZE, "chunk_overlap": OVERLAP},
        )
        while batch := list(islice(chunks, BATCH_SIZE)):
            ids, documents, metadata = map(list, zip(*batch))
            embeddings = model.encode(documents, batch_size=64, show_progress_bar=False)
            collection.add(ids=ids, documents=documents, metadatas=metadata, embeddings=embeddings)
            total += len(batch)
            if total == len(batch) or total % (BATCH_SIZE * 10) == 0:
                print(f"Indexed {total:,} chunks", flush=True)
        if total == 0 or collection.count() != total:
            raise RuntimeError("Index is empty or the stored chunk count does not match the build count.")
        if os.path.lexists(OUTPUT):
            raise FileExistsError(f"{OUTPUT}/ appeared during ingestion; refusing to overwrite it.")
        os.rename(db_path, OUTPUT)
    print(f"Saved {total:,} chunks to {OUTPUT}/ (collection: epstein).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true", help="Build chroma_db2/; never overwrite it.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Optional local filename,text export.")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    try:
        build(args.input)
    except (OSError, ValueError, csv.Error, RuntimeError) as exc:
        parser.exit(1, f"Ingestion failed: {exc}\n")


if __name__ == "__main__":
    main()
