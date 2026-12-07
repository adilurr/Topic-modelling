# Benchmarks — `adilurr/Topic-modelling`

- **Date:** 2026-12-07 (`2026-12-07T17:55:17+05:30`)
- **Commit:** `2c663630769cbb95073db71fcb83a602841c2c3d`
- **Raw Logs:** [`benchmarks/logs/`](benchmarks/logs/)

## Machine & Runtime Environment

| Component | Value |
| --- | --- |
| CPU | `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` (2 cores, 4 logical processors, 2995 MHz) |
| RAM | `7.79 GB` (`8,362,713,088` bytes) |
| OS | `Microsoft Windows 11 Home Single Language 10.0.26300` (Build `26300`, 64-bit) |
| Python | `3.11.9` (`backend\.venv\Scripts\python.exe`) |
| Node.js | `v26.14.0` |
| Docker | Not installed (`docker` command not recognized) |

---

## Summary of Results

| Category | Metric | Measured Result | Log |
| --- | --- | --- | --- |
| Backend tests (`pytest`) | Pass count / duration | **16 passed, 0 failed** (`6.01s`) | [`pytest.log`](benchmarks/logs/pytest.log) |
| Test coverage | Coverage percentage | Not configured (no `pytest-cov` in `backend/requirements.txt` or CI) | — |
| Frontend build (`vite build`) | Modules / duration | `1809 modules transformed`, built in `5.32s` | [`frontend_build.log`](benchmarks/logs/frontend_build.log) |
| Server startup | Cold start to `GET /` 200 | `2.67 s` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `GET /` (`n=100`, warmup `10`) | Median / p95 latency | `0.803 ms` / `2.761 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `POST /predict` LDA small (`685` chars, `n=60`, warmup `5`) | Median / p95 latency | `30.285 ms` / `33.105 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `POST /predict` LDA medium (`2,876` chars, `n=60`, warmup `5`) | Median / p95 latency | `80.470 ms` / `114.480 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `POST /predict` LDA large (`28,769` chars, `n=60`, warmup `5`) | Median / p95 latency | `627.992 ms` / `870.917 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `POST /predict` NMF small (`685` chars, `n=60`, warmup `5`) | Median / p95 latency | `4.716 ms` / `6.936 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `POST /predict` NMF medium (`2,876` chars, `n=60`, warmup `5`) | Median / p95 latency | `21.322 ms` / `26.177 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| `POST /predict` NMF large (`28,769` chars, `n=60`, warmup `5`) | Median / p95 latency | `38.438 ms` / `46.217 ms` | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| Peak process memory (uvicorn worker) | Baseline / peak RSS (`PeakWorkingSetSize`) | Baseline `139.23 MB` (tree `143.41 MB`) -> **`148.43 MB`** peak worker RSS | [`api_bench.log`](benchmarks/logs/api_bench.log) |
| Model accuracy / precision / recall / mAP | Evaluation on repo data | **Not reproducible** — LDA and NMF are unsupervised topic models and the repo contains no labeled topic evaluation dataset or accuracy script | — |
| Docker image size | `docker build` / `docker images` | **Not reproducible** — Docker CLI / daemon is not installed on this machine | — |

---

## Detailed Measurements & Exact Commands

### 1. Backend Test Suite (`pytest`)
**Command:**
```powershell
cd "m:\Topic-modelling\backend"
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short 2>&1 | Tee-Object -FilePath "m:\Topic-modelling\benchmarks\logs\pytest.log"
```
**Raw Output:**
```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.2.0, pluggy-1.7.0 -- M:\Topic-modelling\backend\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: M:\Topic-modelling\backend
plugins: anyio-4.16.0
collecting ... collected 16 items

tests/test_api.py::test_health_check PASSED                              [  6%]
tests/test_api.py::test_presets_returns_four_items PASSED                [ 12%]
tests/test_api.py::test_suggest_topics_short_text PASSED                 [ 18%]
tests/test_api.py::test_suggest_topics_rich_text PASSED                  [ 25%]
tests/test_api.py::test_suggest_topics_missing_param PASSED              [ 31%]
tests/test_api.py::test_predict_lda_success PASSED                       [ 37%]
tests/test_api.py::test_predict_lda_stats PASSED                         [ 43%]
tests/test_api.py::test_predict_nmf_success PASSED                       [ 50%]
tests/test_api.py::test_predict_empty_text PASSED                        [ 56%]
tests/test_api.py::test_predict_too_short_for_topics PASSED              [ 62%]
tests/test_api.py::test_predict_invalid_num_topics_too_low PASSED        [ 68%]
tests/test_api.py::test_predict_invalid_num_topics_too_high PASSED       [ 75%]
tests/test_api.py::test_upload_plain_text PASSED                         [ 81%]
tests/test_api.py::test_upload_empty_file PASSED                         [ 87%]
tests/test_api.py::test_upload_csv PASSED                                [ 93%]
tests/test_api.py::test_export_csv_returns_csv PASSED                    [100%]

============================== warnings summary ===============================
.venv\Lib\site-packages\starlette\testclient.py:40
  M:\Topic-modelling\backend\.venv\Lib\site-packages\starlette\testclient.py:40: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = typing.Callable[[], typing.ContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 16 passed, 1 warning in 6.01s ========================
```

### 2. Frontend Production Build
**Command:**
```powershell
cd "m:\Topic-modelling\frontend"
npm run build 2>&1 | Tee-Object -FilePath "m:\Topic-modelling\benchmarks\logs\frontend_build.log"
```
**Raw Output:**
```text
> topic-modeling-demo-frontend@0.1.0 build
> vite build

vite v5.4.21 building for production...
transforming...
✓ 1809 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.95 kB │ gzip:  0.53 kB
dist/assets/index-B_0Hni96.css   17.84 kB │ gzip:  4.07 kB
dist/assets/index-BH6Kw33-.js   177.51 kB │ gzip: 56.12 kB
✓ built in 5.32s
```

### 3. API Latency & Peak Memory (`GET /` and `POST /predict` for LDA & NMF)
Measured against a live `uvicorn main:app --host 127.0.0.1 --port 8105` server using inputs constructed directly from `PRESETS` in `backend/main.py`:
- **Small:** `PRESETS["tech"]["text"]` (`685` chars, `num_topics=3`, `use_bigrams=True`)
- **Medium:** All 4 `PRESETS` combined (`2,876` chars, `num_topics=4`, `use_bigrams=True`)
- **Large:** `medium` repeated 10× (`28,769` chars, 240 sentences, `num_topics=4`, `use_bigrams=True`)

Each `POST /predict` configuration ran 5 warm-up requests followed by 60 measured requests (`GET /` ran 10 warm-up + 100 measured). Memory was measured across the process tree (`PIDs=[14916, 16128]`) via `psapi.GetProcessMemoryInfo`.

**Raw Output ([`benchmarks/logs/api_bench.log`](benchmarks/logs/api_bench.log)):**
```text
Server startup: 2.67 s
Server PIDs=[14916, 16128] | baseline RSS=143.41 MB, worker peak=139.23 MB
Inputs: small=685 chars, medium=2876 chars, large=28769 chars
GET / (n=100, warmup=10): median=0.803 ms, p95=2.761 ms, min=0.719 ms, max=3.550 ms
POST /predict [LDA small] (n=60, warmup=5): median=30.285 ms, p95=33.105 ms, min=26.888 ms, max=46.594 ms | tree_rss=144.23 MB, worker_peak_rss=140.05 MB
POST /predict [LDA medium] (n=60, warmup=5): median=80.470 ms, p95=114.480 ms, min=76.828 ms, max=166.891 ms | tree_rss=144.88 MB, worker_peak_rss=140.70 MB
POST /predict [LDA large] (n=60, warmup=5): median=627.992 ms, p95=870.917 ms, min=579.592 ms, max=1024.470 ms | tree_rss=145.23 MB, worker_peak_rss=141.08 MB
POST /predict [NMF small] (n=60, warmup=5): median=4.716 ms, p95=6.936 ms, min=4.394 ms, max=7.638 ms | tree_rss=145.48 MB, worker_peak_rss=141.33 MB
POST /predict [NMF medium] (n=60, warmup=5): median=21.322 ms, p95=26.177 ms, min=19.345 ms, max=34.889 ms | tree_rss=149.45 MB, worker_peak_rss=145.30 MB
POST /predict [NMF large] (n=60, warmup=5): median=38.438 ms, p95=46.217 ms, min=36.185 ms, max=61.846 ms | tree_rss=148.93 MB, worker_peak_rss=148.43 MB
```

### 4. Non-Reproducible Items
- **Model Accuracy / Precision / Recall / mAP:** Not reproducible. `LatentDirichletAllocation` and `NMF` are unsupervised algorithms and no labeled ground-truth corpus or accuracy evaluation script is present in the repository.
- **Docker Image Size:** Not reproducible on this host because Docker CLI/daemon is not installed.
