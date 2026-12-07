# Topic Modeling & Semantic Discovery

A React 18 and FastAPI web service that extracts LDA or NMF topics from text or uploaded documents with sentence-level assignments and CSV/JSON exports.

[![CI](https://github.com/adilurr/Topic-modelling/actions/workflows/ci.yml/badge.svg)](https://github.com/adilurr/Topic-modelling/actions/workflows/ci.yml)

- **Live Demo:** https://topic-modelling-rouge.vercel.app

---

## Architecture

```mermaid
flowchart LR
    UI["React 18 + Vite UI (:5173)"] -->|"POST /predict or /upload-file"| API["FastAPI Backend (:8000)"]
    API -->|"CountVectorizer / TfidfVectorizer"| ML["Scikit-Learn LDA / NMF"]
    ML -->|"Topics + segment confidences"| UI
    API -->|"POST /export-csv"| CSV["Downloadable CSV"]
```

---

## Benchmarks ([BENCHMARKS.md](BENCHMARKS.md))

- **Server startup:** `2.67 s` | **`GET /` (`n=100`, warmup `10`):** `0.803 ms` median (`2.761 ms` p95)
- **`POST /predict` (`n=60`, warmup `5`) across repo `PRESETS`:**
  - **LDA:** small (`685` chars) `30.285 ms` median (`33.105 ms` p95); medium (`2,876` chars) `80.470 ms` median (`114.480 ms` p95); large (`28,769` chars) `627.992 ms` median (`870.917 ms` p95)
  - **NMF:** small `4.716 ms` median (`6.936 ms` p95); medium `21.322 ms` median (`26.177 ms` p95); large `38.438 ms` median (`46.217 ms` p95)
- **Peak worker memory (`PeakWorkingSetSize`):** `139.23 MB` baseline -> `148.43 MB` peak
- **Backend tests (`pytest`):** `16 passed, 1 warning in 6.01s`
- **Frontend build (`npm run build`):** `1809 modules transformed`, built in `5.32s`

---

## Run Locally (Verified Commands)

### Backend
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
- Health check: `http://127.0.0.1:8000/` (`{"status":"ok","version":"2.1.0"}`)
- Swagger docs: `http://127.0.0.1:8000/docs`

### Frontend
```powershell
cd frontend
npm run build
```
- Development server can be started with `npm run dev`.

### Docker Compose (Not Executed Locally)
`docker compose up --build` is defined in `docker-compose.yml`, **not executed on this host** because Docker is not installed.

---

## Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short
```
- **Verified result:** `16 passed, 1 warning` (coverage is not configured).

---

## Screenshots

| Desktop Initial | Desktop Results (`AI & Cloud Tech`, LDA) | Mobile Topic Cards |
| :---: | :---: | :---: |
| ![Desktop empty](docs/screenshots/desktop-empty.png) | ![Desktop results](docs/screenshots/desktop-results.png) | ![Phone topic cards](docs/screenshots/phone-results-topics.png) |

---

## Limitations

- **Unsupervised modeling:** LDA and NMF extract latent clusters without ground-truth labels, so accuracy/precision/recall/mAP are not applicable (`BENCHMARKS.md`).
- **Topic stability & naming:** Quality depends on text length across the `2–8` topic range; labels use the first top word/bigram rather than a generative naming model.
- **Synchronous execution & CORS:** `POST /predict` runs synchronously in FastAPI with `allow_origins=["*"]` in `backend/main.py`, which is unsuitable for untrusted high-concurrency workloads without queuing and stricter origin controls.
- **NMF iteration limit:** `NMF(..., max_iter=500)` can emit scikit-learn `ConvergenceWarning` on some inputs.
