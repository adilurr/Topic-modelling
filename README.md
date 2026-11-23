# Topic Modeling & Semantic Discovery

A FastAPI and React application for extracting LDA or NMF topics from pasted text or uploaded documents and assigning each text segment to its dominant topic.

## Architecture & Tech Stack

- **Backend:** FastAPI 0.115, Uvicorn, Pydantic, and Python 3.11
- **ML:** Scikit-learn `LatentDirichletAllocation`, `NMF`, `CountVectorizer`, and `TfidfVectorizer`
- **Document parsing:** python-multipart, python-docx, pypdf, CSV/TSV, and plain text
- **Frontend:** React 18, Vite 5, JavaScript, and Lucide React
- **Containerization:** Docker and Docker Compose
- **CI:** GitHub Actions running pytest and a Vite production build
- **Exports:** CSV streaming and client-side JSON downloads

## Project Structure

```text
backend/
├── main.py            # API routes and modeling logic
├── requirements.txt   # Python and test dependencies
├── Dockerfile         # Python 3.11 API container
└── tests/test_api.py  # API and file-upload tests
frontend/
├── src/App.jsx        # Analysis controls and results UI
├── src/App.css        # Application styles
└── package.json       # React and Vite dependencies
docker-compose.yml     # Backend and frontend services
.github/workflows/ci.yml
```

## Local Setup & Usage

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`; Swagger documentation is at `http://localhost:8000/docs`. The frontend is available at `http://localhost:5173`.

For separate processes:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

cd ../frontend
npm ci
cp .env.example .env
npm run dev -- --host 0.0.0.0
```

Run the test suite and frontend build from the repository root:

```bash
cd backend && python -m pytest tests/ -v
cd frontend && npm ci && npm run build
```

## Engineering Notes & Limitations

- Topic quality depends on the split segments and the requested 2–8 topic count; short or repetitive text can produce unstable or difficult-to-interpret components.
- Topic labels are inferred from the first top word or bigram rather than from an external label-generation model.
- The API permits CORS from any origin and runs modeling synchronously, so it is currently suited to local or low-load use rather than concurrent production inference.
