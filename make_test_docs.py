"""Create N test documents of mixed types and sizes for the Folder jobs tab.

Run:  .venv/bin/python make_test_docs.py 400            (writes ./test_documents)
The folder is emptied first; it is git-ignored. Files over 1 MB are sparse, so they
report their full size but use almost no disk space.
"""
import pathlib
import random
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "test_documents"
WORDS = ("cluster node agent broker bid task queue memory cpu schedule latency "
         "report quarter revenue analysis").split()
GROUPS = [  # folder, extensions, share of files, (min bytes, max bytes)
    ("reports",  ["txt", "md", "docx", "pdf"],       0.40, (500, 900_000)),
    ("data",     ["csv", "json", "xlsx", "parquet"], 0.23, (1_000, 5_000_000)),
    ("web",      ["html", "css", "js", "png", "jpg"], 0.27, (200, 400_000)),
    ("archives", ["zip", "tar.gz", "mp4", "iso"],    0.10, (10_500_000, 400_000_000)),
]


def make_docs(n, folder=DEFAULT_DIR, seed=42):
    """Empty `folder`, write n files into it, return {subfolder: count}."""
    folder = pathlib.Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    rng = random.Random(seed)
    counts = [round(n * g[2]) for g in GROUPS]
    counts[0] += n - sum(counts)                     # make the total exactly n
    made = {}
    for (name, exts, _, (lo, hi)), count in zip(GROUPS, counts):
        for i in range(count):
            sub = folder / name / f"batch_{i // 250:02d}"
            sub.mkdir(parents=True, exist_ok=True)
            size = int(lo * (hi / lo) ** rng.random())   # log-uniform sizes
            p = sub / f"{name}_{i:05d}.{exts[i % len(exts)]}"
            if size <= 1_000_000:                        # small: real text content
                line = (" ".join(rng.choice(WORDS) for _ in range(12)) + "\n").encode()
                p.write_bytes((line * (size // len(line) + 1))[:size])
            else:                                        # large: sparse file
                with open(p, "wb") as f:
                    f.truncate(size)
        made[name] = count
    return made


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    print(make_docs(n), "->", DEFAULT_DIR)
