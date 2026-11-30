from __future__ import annotations

import argparse
import csv
import math
import statistics
import json
import platform
import sys
import time
import urllib.request
import zipfile
from array import array
from pathlib import Path

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MASK64 = (1 << 64) - 1
FNV_OFFSET = 1469598103934665603
FNV_PRIME = 1099511628211


def fnv1a64_int(x: int, seed: int = 0) -> int:
    """Deterministic 64-bit hash implemented from scratch."""
    h = (FNV_OFFSET ^ (seed * 0x9E3779B97F4A7C15)) & MASK64
    for b in str(x).encode("ascii"):
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    # final avalanche to improve bit diffusion
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & MASK64
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & MASK64
    h ^= h >> 33
    return h


class BloomFilter:
    def __init__(self, m_bits: int, k: int):
        self.m_bits = m_bits
        self.k = k
        self.bits = bytearray((m_bits + 7) // 8)

    def _indexes(self, item: int):
        # Double hashing: k hashes are generated from two base hashes.
        h1 = fnv1a64_int(item, 0)
        h2 = fnv1a64_int(item, 1) | 1
        for i in range(self.k):
            yield (h1 + i * h2) % self.m_bits

    def add(self, item: int) -> None:
        for idx in self._indexes(item):
            self.bits[idx >> 3] |= 1 << (idx & 7)

    def contains(self, item: int) -> bool:
        for idx in self._indexes(item):
            if not (self.bits[idx >> 3] & (1 << (idx & 7))):
                return False
        return True

    @property
    def memory_bytes(self) -> int:
        # Actual Python object sizes for the main structure + wrapper object.
        return sys.getsizeof(self.bits) + sys.getsizeof(self)


class CountMinSketch:
    def __init__(self, width: int, depth: int):
        self.width = width
        self.depth = depth
        # uint32 counters: compact 4-byte counters instead of Python int objects.
        self.table = array("I", [0]) * (width * depth)

    def _index(self, item: int, row: int) -> int:
        col = fnv1a64_int(item, row + 17) % self.width
        return row * self.width + col

    def add(self, item: int, count: int = 1) -> None:
        for row in range(self.depth):
            idx = self._index(item, row)
            self.table[idx] += count

    def estimate(self, item: int) -> int:
        return min(self.table[self._index(item, row)] for row in range(self.depth))

    @property
    def memory_bytes(self) -> int:
        return sys.getsizeof(self.table) + sys.getsizeof(self)


def download_dataset(data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    target = data_root / "ml-100k" / "u.data"
    if target.exists():
        return target

    zip_path = data_root / "ml-100k.zip"
    print(f"[download] {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)
    return target


def iter_movie_ids(path: Path):
    """Stream u.data one line at a time; never loads the entire file into RAM."""
    with path.open("r", encoding="latin-1") as f:
        for line in f:
            if not line.strip():
                continue
            # MovieLens 100K format: user_id\tmovie_id\trating\ttimestamp
            parts = line.rstrip("\n").split("\t")
            yield int(parts[1])


def ground_truth(path: Path):
    exact_counts: dict[int, int] = {}
    records = 0
    for movie_id in iter_movie_ids(path):
        records += 1
        exact_counts[movie_id] = exact_counts.get(movie_id, 0) + 1
    return records, exact_counts


def benchmark_bloom(path: Path, exact_counts: dict[int, int], m_bits: int, k: int, repeats: int = 5):
    times = []
    bf = None
    for _ in range(repeats):
        bf = BloomFilter(m_bits, k)
        t0 = time.perf_counter()
        for movie_id in iter_movie_ids(path):
            bf.add(movie_id)
        times.append(time.perf_counter() - t0)

    assert bf is not None
    false_negatives = sum(1 for movie_id in exact_counts if not bf.contains(movie_id))

    # All actual MovieLens 100K movie IDs are <= 1682.
    # Use 10,000 definitely-unseen IDs to estimate the false positive rate.
    unseen = [movie_id for movie_id in range(2000, 12000) if movie_id not in exact_counts]
    if not unseen:
        raise ValueError("No absent IDs in the evaluation range.")
    false_positives = sum(1 for movie_id in unseen if bf.contains(movie_id))
    fpr = false_positives / len(unseen)

    assert false_negatives == 0, "Bloom Filter must not produce false negatives."
    n = len(exact_counts)
    theoretical_fpr = (1 - math.exp(-k * n / m_bits)) ** k
    avg_time = statistics.mean(times)

    return {
        "m_bits": m_bits,
        "k": k,
        "memory_bytes": bf.memory_bytes,
        "time_sec": avg_time,
        "throughput_rps": sum(exact_counts.values()) / avg_time,
        "false_positives": false_positives,
        "fpr": fpr,
        "theoretical_fpr": theoretical_fpr,
        "false_negatives": false_negatives,
    }


def benchmark_cms(path: Path, exact_counts: dict[int, int], width: int, depth: int, repeats: int = 5):
    times = []
    cms = None
    for _ in range(repeats):
        cms = CountMinSketch(width, depth)
        t0 = time.perf_counter()
        for movie_id in iter_movie_ids(path):
            cms.add(movie_id)
        times.append(time.perf_counter() - t0)

    assert cms is not None
    errors = []
    relative_errors = []
    exact_matches = 0
    for movie_id, true_count in exact_counts.items():
        est = cms.estimate(movie_id)
        error = est - true_count  # CMS should never underestimate.
        assert error >= 0, "CMS must not underestimate positive updates."
        errors.append(error)
        relative_errors.append(error / true_count)
        exact_matches += int(error == 0)

    total_true = sum(exact_counts.values())
    avg_time = statistics.mean(times)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))

    top100 = sorted(exact_counts, key=exact_counts.get, reverse=True)[:100]
    top100_mre = statistics.mean(
        (cms.estimate(x) - exact_counts[x]) / exact_counts[x] for x in top100
    )

    return {
        "width": width,
        "depth": depth,
        "memory_bytes": cms.memory_bytes,
        "time_sec": avg_time,
        "throughput_rps": sum(exact_counts.values()) / avg_time,
        "mae": statistics.mean(errors),
        "rmse": rmse,
        "weighted_relative_error": sum(errors) / total_true,
        "mean_relative_error": statistics.mean(relative_errors),
        "top100_mean_relative_error": top100_mre,
        "max_error": max(errors),
        "exact_match_rate": exact_matches / len(exact_counts),
    }


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_charts(out_dir: Path, bloom_rows: list[dict], cms_rows: list[dict]):
    # Non-interactive backend works in Colab and headless environments.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    bloom_labels = [f"{r['m_bits']}/{r['k']}" for r in bloom_rows]
    cms_labels = [f"{r['width']}x{r['depth']}" for r in cms_rows]

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Figure 1: measured and theoretical false positive rates.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(bloom_labels, [r['fpr'] * 100 for r in bloom_rows], label="Measured")
    ax.plot(bloom_labels, [r['theoretical_fpr'] * 100 for r in bloom_rows],
            marker="o", label="Theoretical")
    ax.set(xlabel="Bloom parameter (m bits / k hashes)",
           ylabel="False Positive Rate (%)", title="Bloom Filter: false positive rate")
    ax.legend()
    save(fig, "bloom_fpr.png")

    # Figure 2: logarithmic scale makes small MAE values visible.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mae = [r['mae'] for r in cms_rows]
    ax.bar(cms_labels, mae)
    if all(v > 0 for v in mae):
        ax.set_yscale("log")
    ax.set(xlabel="Count-Min Sketch (width x depth)", ylabel="MAE (count)",
           title="Count-Min Sketch: estimation error")
    save(fig, "cms_mae.png")

    # Figure 3: Bloom memory vs true-negative accuracy.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = [r['memory_bytes'] / 1024 for r in bloom_rows]
    y = [100 * (1 - r['fpr']) for r in bloom_rows]
    ax.scatter(x, y)
    for i, (xx, yy, label) in enumerate(zip(x, y, bloom_labels)):
        ax.annotate(label, (xx, yy), xytext=(6, -12 if i == 2 else 6),
                    textcoords="offset points", fontsize=8)
    ax.margins(x=0.15, y=0.15)
    ax.set(xlabel="Memory (KiB)", ylabel="True-negative accuracy (%)",
           title="Bloom Filter: memory-accuracy trade-off")
    save(fig, "bloom_tradeoff.png")

    # Figure 4: CMS memory vs mean absolute error.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = [r['memory_bytes'] / 1024 for r in cms_rows]
    ax.plot(x, mae, marker="o")
    if all(v > 0 for v in mae):
        ax.set_yscale("log")
    for xx, yy, label in zip(x, mae, cms_labels):
        ax.annotate(label, (xx, yy), xytext=(5, 6),
                    textcoords="offset points", fontsize=8)
    ax.margins(x=0.15, y=0.15)
    ax.set(xlabel="Memory (KiB)", ylabel="MAE (count)",
           title="Count-Min Sketch: memory-error trade-off")
    save(fig, "cms_tradeoff.png")

    # Figure 5: average stream processing time across all 12 settings.
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["BF " + x for x in bloom_labels] + ["CMS " + x for x in cms_labels]
    values = [r['time_sec'] for r in bloom_rows + cms_rows]
    ax.bar(labels[:len(bloom_rows)], values[:len(bloom_rows)], label="Bloom Filter")
    ax.bar(labels[len(bloom_rows):], values[len(bloom_rows):], label="Count-Min Sketch")
    ax.tick_params(axis="x", labelrotation=45)
    ax.set(ylabel="Mean processing time (s)", title="Stream processing time by parameter")
    ax.legend()
    save(fig, "time_compare.png")


def main():
    parser = argparse.ArgumentParser(description="Streaming algorithms assignment experiment")
    parser.add_argument("--data", type=Path, default=None, help="Path to MovieLens 100K u.data")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    data_path = args.data if args.data else download_dataset(args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)

    records, exact_counts = ground_truth(data_path)
    print(f"records={records:,}, unique_movies={len(exact_counts):,}")
    if records < 100000:
        raise ValueError("Assignment requires at least 100,000 records.")

    bloom_params = [(4096, 3), (8192, 3), (8192, 5), (8192, 7), (16384, 7), (32768, 7)]
    cms_params = [(100, 3), (300, 3), (500, 3), (500, 5), (1000, 5), (2000, 7)]

    bloom_rows = [benchmark_bloom(data_path, exact_counts, m, k, args.repeats) for m, k in bloom_params]
    cms_rows = [benchmark_cms(data_path, exact_counts, w, d, args.repeats) for w, d in cms_params]

    write_csv(args.out / "bloom_results.csv", bloom_rows)
    write_csv(args.out / "cms_results.csv", cms_rows)
    make_charts(args.out, bloom_rows, cms_rows)

    # Record the actual runtime environment for reproducibility.
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "records": records,
        "unique_movies": len(exact_counts),
        "repeats": args.repeats,
        "timing": "file reading and algorithm updates; mean of repeats",
        "memory": "sys.getsizeof(main array) + sys.getsizeof(wrapper); excludes ground truth",
    }
    (args.out / "experiment_info.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[Bloom Filter]")
    for r in bloom_rows:
        print(r)
    print("\n[Count-Min Sketch]")
    for r in cms_rows:
        print(r)
    print(f"\nResults saved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
