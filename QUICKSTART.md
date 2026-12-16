# Parallel Visual Product Search — setup and demo

Run these commands from the repository root, where `CMakeLists.txt` lives. The full demo uses the Amazon Berkeley Objects (ABO) catalog and the 500 held-out queries from the [performance report](reports/sequential-performance-report.html). Get the repository and the companion file `p24-abo-review-data.tar.gz` from the project author.

## 1. Build and test

On **macOS**, install the Xcode Command Line Tools and use Homebrew for CMake and OpenMP.

```bash
brew install cmake libomp
cmake -S . -B build/reviewer -DCMAKE_BUILD_TYPE=Release \
  -DANN_ENABLE_OPENMP=ON -DCMAKE_PREFIX_PATH="$(brew --prefix libomp)"
```

On **Ubuntu or Debian**, use GCC for OpenMP. These commands also work in Ubuntu on WSL.

```bash
sudo apt install build-essential cmake python3 python3-venv
CXX=g++ cmake -S . -B build/reviewer -DCMAKE_BUILD_TYPE=Release -DANN_ENABLE_OPENMP=ON
```

Build the executable and run the tests with CTest.

```bash
cmake --build build/reviewer --parallel
(cd build/reviewer && OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE ctest --output-on-failure)
```

Use the fresh `build/reviewer` directory so CMake detects the compiler and OpenMP runtime on your machine.

## 2. Extract the ABO data

Save the companion archive (2.8 GB) in Downloads and extract it from the repository root. Adjust the path below if you saved it elsewhere. Allow about 5 GB for the extracted files.

```bash
tar -xzf "$HOME/Downloads/p24-abo-review-data.tar.gz"
```

| File | Use |
| --- | --- |
| `build/abo-eval.ivf` | Saved benchmark index with 397,670 catalog vectors |
| `data/abo/queries-eval.csv` | The 500 queries held out from that index |
| `build/abo-full.ivf` | Saved index with all 398,170 catalog vectors for photo search |
| `data/abo/manifest-full.csv` | Product titles, IDs and catalog image paths |
| `data/abo/vectors-full.csv` | The 512-dimensional embeddings for rebuilding either index |

The archive also contains a sample ABO photo and the dataset attribution and license. The saved indexes are ready to use as soon as extraction finishes.

## 3. Run the real benchmark

Run the serial baseline and compare the three OpenMP schedules on the same index and held-out queries.

```bash
run_abo_bench() {
  build/reviewer/ann_cli bench --index build/abo-eval.ivf \
    --queries data/abo/queries-eval.csv --nprobe 8 --topk 10 \
    --warmup 100 --min-duration 3 "$@"
}

run_abo_bench --backend serial
for threads in 8 12; do
  OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE run_abo_bench \
    --backend openmp --schedule static --candidate-chunk 256
  OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE run_abo_bench \
    --backend openmp --schedule dynamic --candidate-chunk 96 --schedule-chunk 1
  OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE run_abo_bench \
    --backend openmp --schedule guided --candidate-chunk 128 --schedule-chunk 1
done
```

Compare `mean_search_us`, `p95_search_us` and `queries_per_second`. Use thread counts that suit your CPU. Repeat the commands to check run-to-run variation. To measure recall against exhaustive search over all 500 queries, run this evaluation.

```bash
OMP_NUM_THREADS=12 OMP_DYNAMIC=FALSE build/reviewer/ann_cli evaluate \
  --index build/abo-eval.ivf --queries data/abo/queries-eval.csv \
  --nprobe 8 --topk 10 --backend openmp \
  --schedule dynamic --candidate-chunk 96 --schedule-chunk 1
```

## 4. Search the full catalog with a photo

Use Python 3.12 or 3.13. The first search downloads OpenCLIP weights to embed the query photo. The catalog is already indexed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-embeddings.txt
```

Create a wrapper to pass the OpenMP search settings to the C++ executable. Run the first search with the supplied catalog photo, then replace the image path with a photo of your choice.

```bash
cat > build/reviewer/ann_cli_openmp <<'SH'
#!/bin/sh
exec "$(dirname "$0")/ann_cli" "$@" --backend openmp \
  --schedule dynamic --candidate-chunk 96 --schedule-chunk 1
SH
chmod +x build/reviewer/ann_cli_openmp

OMP_NUM_THREADS=12 OMP_DYNAMIC=FALSE .venv/bin/python scripts/search_image.py \
  --image data/abo/images/small/8c/8ccb5859.jpg --index build/abo-full.ivf \
  --manifest data/abo/manifest-full.csv --cli build/reviewer/ann_cli_openmp \
  --topk 5 --nprobe 8 --deduplicate-products
```

The first result for the supplied photo should have a distance near zero. Searches print product titles and the paths to their catalog images. If the image encoder reports a device error, add `--device cpu` to the search command. To view the matched photos locally, download Amazon’s [small catalog image archive](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/archives/abo-images-small.tar) (about 3 GB) to Downloads and extract it into the ABO directory.

```bash
tar -xf "$HOME/Downloads/abo-images-small.tar" -C data/abo
```

## 5. Rebuild from the big CSV

The same OpenCLIP vectors can be loaded from `data/abo/vectors-full.csv` to build an index locally. Allow about 5 GB of additional disk space if you rebuild both indexes and recreate the split.

```bash
OMP_NUM_THREADS=12 OMP_DYNAMIC=FALSE build/reviewer/ann_cli build \
  --input data/abo/vectors-full.csv --output build/reviewer/abo-full-rebuilt.ivf \
  --clusters 128 --iterations 20 --train-size 20000 --seed 42 --backend openmp
```

Use `build/reviewer/abo-full-rebuilt.ivf` as the photo search index. To recreate the benchmark index, first split out the 500 queries so they are excluded from the index you build.

```bash
mkdir -p build/reviewer/heldout
python3 scripts/create_evaluation_split.py --input data/abo/vectors-full.csv \
  --train-output build/reviewer/heldout/train.csv \
  --queries-output build/reviewer/heldout/queries.csv --query-count 500 --seed 42

OMP_NUM_THREADS=12 OMP_DYNAMIC=FALSE build/reviewer/ann_cli build \
  --input build/reviewer/heldout/train.csv --output build/reviewer/abo-eval-rebuilt.ivf \
  --clusters 128 --iterations 20 --train-size 20000 --seed 42 --backend openmp
```

Use `build/reviewer/abo-eval-rebuilt.ivf` and `build/reviewer/heldout/queries.csv` **together** in the benchmark and recall commands. For the exact saved index used in the report, use the supplied `build/abo-eval.ivf` and `data/abo/queries-eval.csv`.

Dataset credits and license are in [docs/DATASETS.md](docs/DATASETS.md) and in `data/abo/REVIEW-DATA-ATTRIBUTION.md` from the archive.
