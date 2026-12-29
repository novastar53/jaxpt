#!/usr/bin/env python3
"""Inspect LLaVA conversations and write CSV and JSONL previews.

Run either command from this directory.
    python sample.py --splits train --sample-size 64
    python sample.py --sampling uniform --sample-size 1000

The default streaming preview shuffles shards and a small buffer. Use uniform
sampling for split-wide statistics. It reads every row when streaming.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Image as DatasetImage
from datasets import Sequence, load_dataset
from PIL import Image
from tqdm import tqdm

DATASET = "HuggingFaceH4/llava-instruct-mix-vsft"
PREVIEW_FIELDS = (
    "row_idx",
    "num_messages",
    "num_images",
    "first_user_text",
    "first_assistant_text",
)


def _bool(value):
    if value.lower() in {"true", "1", "yes", "y", "t"}:
        return True
    if value.lower() in {"false", "0", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="rows per split (default 1000, 0 reads every row)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--streaming",
        type=_bool,
        default=True,
        help="use false to download the split locally",
    )
    parser.add_argument(
        "--sampling",
        choices=["buffered", "uniform"],
        default="buffered",
        help="buffered preview or uniform sample",
    )
    parser.add_argument("--outdir", type=Path, default=Path("out"))
    args = parser.parse_args()
    if args.sample_size < 0 or args.seed < 0:
        parser.error("--sample-size and --seed must be nonnegative")
    if any(not re.fullmatch(r"[\w.-]+", s) for s in args.splits):
        parser.error("use plain split names, such as train or test")
    return args


def _reservoir(rows, size, seed):
    """Sample uniformly without knowing the length of the stream."""
    rng = random.Random(seed)
    sample = []
    for i, row in enumerate(rows):
        if i < size:
            sample.append(row)
        else:
            j = rng.randrange(i + 1)
            if j < size:
                sample[j] = row
    return sample


def sample_rows(
    split, size, seed, *, dataset=DATASET, streaming=True, sampling="buffered"
):
    """Yield examples for the CLI and the notebook using the same seed."""
    rows = load_dataset(dataset, split=split, streaming=streaming)
    # Keep compressed images in the shuffle buffer and decode only on demand.
    images = (rows.features or {}).get("images")
    if isinstance(images, Sequence) and isinstance(
        images.feature, DatasetImage
    ):
        rows = rows.cast_column("images", Sequence(DatasetImage(decode=False)))
    elif (
        isinstance(images, list)
        and images
        and isinstance(images[0], DatasetImage)
    ):
        rows = rows.cast_column("images", [DatasetImage(decode=False)])

    if size == 0:
        yield from rows
    elif not streaming:
        indices = random.Random(seed).sample(
            range(len(rows)), min(size, len(rows))
        )
        yield from rows.select(indices)
    elif sampling == "uniform":
        yield from _reservoir(rows, size, seed)
    else:
        shuffled = rows.shuffle(seed=seed, buffer_size=64)
        yield from islice(shuffled, size)


def message_text(message):
    content = message.get("content") or []
    if isinstance(content, str):
        return content.strip()
    return " ".join(
        part["text"]
        for part in content
        if part.get("type") == "text" and part.get("text")
    ).strip()


@contextmanager
def open_image(item):
    """Leave borrowed PIL images open and close any files opened here."""
    if isinstance(item, Image.Image):
        yield item
        return
    if not isinstance(item, dict):
        raise ValueError("Missing image")
    data = item.get("bytes")
    source = BytesIO(data) if data is not None else item.get("path")
    if not source:
        raise ValueError("Missing image data")
    with Image.open(source) as image:
        yield image


def write_preview(rows, outdir, split):
    """Write each row once and retain only aggregate counts in memory."""
    roles, turns = Counter(), Counter()
    image_counts, resolutions = Counter(), Counter()
    count = chars = words = unreadable = 0
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"preview_{split}.csv"
    json_path = outdir / f"preview_{split}.jsonl"

    # Leave existing previews intact if iteration or decoding fails mid-stream.
    with TemporaryDirectory(dir=outdir) as tmp:
        csv_tmp = Path(tmp) / csv_path.name
        json_tmp = Path(tmp) / json_path.name
        with (
            csv_tmp.open("w", encoding="utf-8", newline="") as table,
            json_tmp.open("w", encoding="utf-8") as records,
        ):
            writer = csv.DictWriter(table, fieldnames=PREVIEW_FIELDS)
            writer.writeheader()
            for idx, row in enumerate(rows):
                messages = row.get("messages") or []
                images = row.get("images") or []
                count += 1
                turns[len(messages)] += 1
                image_counts[len(images)] += 1
                first = {}
                for message in messages:
                    role = message.get("role") or "unknown"
                    roles[role] += 1
                    text = message_text(message)
                    chars += len(text)
                    words += len(text.split())
                    if text:
                        first.setdefault(role, text[:300])

                for item in images:
                    try:
                        with open_image(item) as image:
                            resolutions[image.size] += 1
                    except (OSError, ValueError, Image.DecompressionBombError):
                        unreadable += 1

                preview = {
                    "row_idx": idx,
                    "num_messages": len(messages),
                    "num_images": len(images),
                    "first_user_text": first.get("user", ""),
                    "first_assistant_text": first.get("assistant", ""),
                }
                writer.writerow(preview)
                records.write(json.dumps(preview, ensure_ascii=False) + "\n")

        if not count:
            print(f"{split} is empty. No previews written.")
            return
        csv_tmp.replace(csv_path)
        json_tmp.replace(json_path)

    print(f"\n{split} · {count:,} rows")
    print(f"Messages per row: {roles.total() / count:.2f} · {dict(turns)}")
    print(f"Messages by role: {dict(roles)}")
    print(
        f"Mean text per row: {chars / count:.1f} characters, {words / count:.1f} words"
    )
    print(f"Mean characters per message: {chars / max(roles.total(), 1):.1f}")
    print(f"Images per row: {dict(image_counts)}")
    print(
        f"Most common image sizes (width, height): {resolutions.most_common(10)}"
    )
    print(f"Unreadable images: {unreadable}")
    print(f"Saved {csv_path} and {json_path}")


def main():
    args = parse_args()
    print(f"{args.dataset} · seed {args.seed}")
    if not args.sample_size:
        print("Reading all rows in split order.")
    elif not args.streaming or args.sampling == "uniform":
        print(
            "Uniform sampling across each split. This can read the full dataset."
        )
    else:
        print(
            "Buffered streaming preview. Use --sampling uniform for split-wide statistics."
        )
    for split in args.splits:
        rows = sample_rows(
            split,
            args.sample_size,
            args.seed,
            dataset=args.dataset,
            streaming=args.streaming,
            sampling=args.sampling,
        )
        write_preview(tqdm(rows, desc=split, unit=" rows"), args.outdir, split)


if __name__ == "__main__":
    main()
