<div align="center">

# Aero **Tower**

**Airborne Drone 3D Gaussian Splatting, SAM 3 / 2.1 Auto-Segmentation & Multi-Operator RF Asset Intelligence Platform**

[![React](https://img.shields.io/badge/React-19-0f172a?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-0f172a?style=for-the-badge&logo=typescript&logoColor=3178C6)](https://www.typescriptlang.org/)
[![Express](https://img.shields.io/badge/Express-4_%2B_PostgreSQL%2FSQLite-0f172a?style=for-the-badge&logo=express&logoColor=white)](https://expressjs.com/)
[![Three.js](https://img.shields.io/badge/Three.js-3DGS_WebGL2-0f172a?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Google Maps](https://img.shields.io/badge/Google_Maps-JS_API-0f172a?style=for-the-badge&logo=googlemaps&logoColor=4285F4)](https://developers.google.com/maps)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-v4-0f172a?style=for-the-badge&logo=tailwindcss&logoColor=38BDF8)](https://tailwindcss.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Colab_GPU-0f172a?style=for-the-badge&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_3DGS-0f172a?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)

<br/>

<a href="https://colab.research.google.com/github/Muhammad-Yunus/AeroTower/blob/main/colab_backend/AeroTower_Colab_Backend.ipynb" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Launch_in-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Launch in Google Colab" /></a>

</div>

---

**Aero Tower** transforms raw drone inspection videos (`.MP4` / `.MOV` / `.WEBM` up to **1.5 GB**), flight subtitle telemetry (`.SRT`), and airborne RF scanner logs (`.CSV` / `.JSON`) into interactive **3D Gaussian Splatting (3DGS)** tower digital twins, **SAM 3 PCS / SAM 2.1** segmented antenna/RRU/MW inventories, and geospatial **RSRP/SINR/PCI** overlays on Google Maps.

The application runs as a **full-stack TypeScript + PostgreSQL/SQLite platform** (`server.ts` + React 19 SPA) with **zero browser-storage dummy injection**, persistent **PostgreSQL** (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_SSL`, automatic **SQLite** fallback when `DB_HOST` is blank) & **RustFS (S3-compatible)** binary storage, HTTP `206` Byte-Range drone video streaming, and an **integrated Google Colab GPU (T4/L4/A100) full-stack runtime** with `/colab-gpu` same-origin proxying, async SSE streaming, and live job diagnostics.

---

## Application Screenshots (5 Pages)

| 1. GIS Dashboard & Geospatial RF Map | 2. 3D Twin & SAM 3 / 2.1 Inspector |
| :---: | :---: |
| ![GIS Dashboard](docs/01-gis-dashboard.png) | ![3D Twin & SAM 3.1 Inspector](docs/02-3d-twin-inspector.png) |
| Interactive **Google Maps** tower portfolio, directional tenant sector beams, RSRP flight path polylines, Bento scan thumbnails, and live portfolio KPIs. | **Three.js 3DGS Splat Shader** with 48,000-point uniform strided `.splat`/`.ply` sampling, quaternion covariance & depth sorting, SAM 3D asset boxes, articulated quadcopter + handheld RF scanner, multi-survey diff, and CSV/PDF export. |

| 3. Tower Asset Directory | 4. Operators & Frequency Bands Registry |
| :---: | :---: |
| ![Tower Management](docs/03-tower-management.png) | ![Operators & Frequency Bands](docs/04-operators-bands.png) |
| Backend-backed multi-site tower catalog (`SST 4-Leg`, `SST 3-Leg`, `Monopole`) with provenance badges, search, site CRUD, and opname verification metrics. | Master **MCC-MNC** cellular operator directory and **EARFCN / NR-ARFCN** spectrum decoder (`B1`, `B3`, `B5`, `B8`, `B40`, `n3`, `n40`) synced via SQLite APIs. |

<div align="center">

### 5. RF Sync & 3DGS Data-Fusion Pipeline

![RF Sync & Data-Fusion Pipeline](docs/05-sync-fusion-pipeline.png)

*Interactive **pan-and-zoom DAG flow canvas** (mouse drag-to-pan, cursor-anchored wheel zoom `45%–200%`, Fit/Reset layout, draggable stage nodes) paired with chunked Video (up to `1.5 GB`) / `.SRT` / RF `.CSV` upload (`0–100%` XHR progress), `Δt` drift & MSL-to-AGL calibration, cooperative cancellation, and integrated GPU async SSE execution with collapsible job diagnostics.*

</div>

---

## Key Architecture & Production Capabilities

- **Backend-Only Source of Truth (Zero `localStorage` / Dummy Seeds)**: Starts cleanly with an empty production SQLite workspace (`towersCount: 0`) populated solely from uploaded drone scans, `.SRT`/`.CSV` ingestion, and authenticated CRUD APIs—no synthetic client-side seed injection or browser storage fallback.
- **Full-Stack Express + SQLite + Large Video Streaming (`server.ts`)**:
  - `node:sqlite` (`WAL` mode) persists `towers`, `tower_media`, `operators`, `bands`, `rf_logs`, `audit_snapshots`, and workspace `config`.
  - Handles full-flight **0.5 GB–1.5 GB drone videos** (`MAX_VIDEO_UPLOAD_MB=1536`) via chunked disk spooling on Express and Colab (`413` early abort + temp cleanup on overflow), plus **RustFS / S3-compatible object storage** (`@aws-sdk/client-s3`) with local disk fallback and orphan cleanup on delete/clear.
  - **HTTP `206 Partial Content` Byte-Range Streaming** (`GET /api/towers/:id/video`) for instant timeline scrubbing, plus `GET /api/towers/:id/cloud.splat` binary downloads.
- **Security, Workspace Auth & SSRF Guards**:
  - Supports **first-run Workspace Passcode claim** (`/api/auth/claim` & `/api/auth/login` issuing HMAC-signed Bearer tokens) or server-side `AEROTOWER_API_KEY` protection on mutating routes (`POST`/`PUT`/`PATCH`/`DELETE`), backed by a sliding-window `429` auth rate limiter.
  - `POST /api/workspace/clear` requires both auth and `X-Confirm-Clear: true`.
  - Strict filename sanitization, root-confined media resolution, SSRF validation for remote Colab URLs, built-in `/colab-gpu` proxy support, and CORS allowlist (`CORS_ALLOW_ORIGINS`).
- **True 3D Gaussian Splatting (3DGS) & Hardened RF + Video Fusion**:
  - Supports **32-byte `.splat`** and **`.ply`** files carrying trained quaternions (`aQuat`), per-splat opacity (`aOpacity`), anisotropic scale vectors, **2D view-space covariance eigendecomposition**, **back-to-front depth sorting**, and **48,000-point uniform strided sampling** (`fusionEngine.ts`) across full tower height.
  - **Hardened Ingestion & RF Calibration**: Strips UTF-8 BOM headers, filters `(0, 0)` GPS-loss & impossible RSRP values (`< -165` or `> 0 dBm`), preserves `bandHint` across GPU engine JSON sync, separates `PCI-ARFCN` multi-band clusters, enforces monotonic `Δt` time-drift weighting + spatio-temporal lock gating, uses VFR-safe sequential OpenCV frame extraction with time-based Video-to-SRT matching, infers `relAltM` heights on `NEW_FROM_SCAN`, and synthesizes chronological poses for RF-only / Video-only browser scans without `.SRT`.
  - Articulated 3D quadcopter + slung handheld RF scanner (`createDronePayloadModel.ts`), real-time video projection frustum, RF sector radiation lobes, **Multi-Survey Audit Snapshots & Diff** (`auditDiff.ts`), and **Audit CSV / Printable PDF** export (`reportGenerator.ts`).
- **Interactive Pan & Zoom Flow Orchestrator (`SyncPipelinePage.tsx`)**:
  - Infinite-style dotted grid DAG flow canvas supporting **left-click / middle-click background drag-to-pan**, **cursor-anchored mouse wheel zoom (`45%–200%`)**, **Fit / Reset** view controls, zoom-calibrated node dragging, **0–100% XHR multipart upload tracking**, and cooperative **`AbortController` + backend job cancellation**.
- **Integrated Colab GPU Engine (`colab_backend/`): SAM 3 PCS + SAM 2.1 + Diagnostics**:
  - Runs alongside `server.ts` inside a single Colab runtime (proxied via `/colab-gpu` → `http://127.0.0.1:8000`) using FastAPI + PyTorch CUDA / `gsplat` (with NaN/Inf guards, short-tower `max_rad` bounds, and `torch.cuda.empty_cache()`), VFR-safe OpenCV optical flow (`calcOpticalFlowPyrLK`), and **`facebook/sam3` Promptable Concept Segmentation** (with automatic **`facebook/sam2.1-hiera-large`** fallback + 3DGS spatial clustering, promoting unmatched visual hardware to `Pending RF` while preserving `No RF Lock` on telemetry-only gaps).
  - Streams live progress via authenticated SSE (`GET /api/fusion/jobs/:id/events`) and provides ContextVar job-scoped rotating logs (`logging_utils.py`), `GET /api/logs`, `stageTimingsMs`, `samNotice` / `gsplatNotice` fallback banners, and a collapsible **"Colab Pipeline Diagnostics"** viewer in `SyncPipelinePage.tsx`.

---

## Project Structure

```text
aerotower/
├── server.ts                              # Express 4 + Node SQLite (WAL) + RustFS S3 + Auth + 206 Video Streaming
├── docs/                                  # 5-page verified live screenshots
│   ├── 01-gis-dashboard.png
│   ├── 02-3d-twin-inspector.png
│   ├── 03-tower-management.png
│   ├── 04-operators-bands.png
│   └── 05-sync-fusion-pipeline.png
├── colab_backend/                         # Integrated Google Colab GPU FastAPI engine & full-stack notebook
│   ├── AeroTower_Colab_Backend.ipynb      # All-in-one Colab T4/L4/A100 runtime with pre-flight checks & ngrok
│   ├── README.md                          # Colab runtime & secret setup guide
│   ├── colab_launch.py                    # Optional standalone Uvicorn + Cloudflare / ngrok launcher
│   ├── fusion_pipeline.py                 # VFR OpenCV LK optical flow, CUDA gsplat 3DGS, SAM 3 PCS / SAM 2.1 & RF fusion
│   ├── logging_utils.py                   # ContextVar job-scoped structured logger, rotating log file & ring buffer
│   ├── main.py                            # FastAPI async queue, SSE /events, /api/logs, Bearer auth, 1.5GB spool & reports
│   ├── storage_db.py                      # SQLite persistent job registry & RustFS boto3 S3 client
│   ├── requirements.txt                   # Core Python GPU engine dependencies
│   └── .env.example                       # GPU engine env template
├── src/
│   ├── assets/images/                     # Local UI graphic assets
│   ├── components/
│   │   ├── layout/
│   │   │   ├── FluentShell.tsx            # Fluent glass shell, nav rails, workspace auth & settings drawer
│   │   │   └── GlobalSearchModal.tsx      # Ctrl+K command palette across towers, PCIs, and operators
│   │   ├── map/
│   │   │   └── VectorGisMap.tsx           # Google Maps Platform vector map, sector beams & RSRP flight polyline
│   │   └── twin/
│   │       ├── TowerThreeViewport.tsx     # Three.js tower lattice/monopole, anisotropic GLSL 3DGS & SAM boxes
│   │       └── createDronePayloadModel.ts # Articulated quadcopter + slung handheld RF scanner w/ live OLED canvas
│   ├── context/
│   │   └── AeroTowerContext.tsx           # Backend-hydrated React state, auth tokens, XHR upload & SSE diagnostics
│   ├── pages/
│   │   ├── GisDashboardPage.tsx           # Page 1: GIS map + Bento media collage + site telemetry
│   │   ├── TowerTwinPage.tsx              # Page 2: 3DGS Digital Twin, 4D timeline, survey diff & CSV/PDF reports
│   │   ├── TowerManagementPage.tsx        # Page 3: Tower directory, filters & site CRUD
│   │   ├── OperatorsRegistryPage.tsx      # Page 4: Telco MCC-MNC & LTE/5G NR ARFCN spectrum registry
│   │   └── SyncPipelinePage.tsx           # Page 5: Interactive pan/zoom DAG canvas, uploader & Colab diagnostics
│   ├── types/
│   │   └── aerotower.ts                   # Core TypeScript domain, snapshot diff, telemetry & diagnostics types
│   ├── utils/
│   │   ├── auditDiff.ts                   # Multi-survey asset & RF comparison diff engine
│   │   ├── fusionEngine.ts                # Hardened .SRT/.CSV/.splat/.ply parsers, 48k strided loader & RF fusion
│   │   ├── previewRenderer.ts             # Server/client 3DGS preview card helpers
│   │   └── reportGenerator.ts             # Technical audit CSV & printable PDF/HTML report exporter
│   ├── App.tsx
│   ├── index.css
│   └── main.tsx
├── tests/
│   ├── fusionAndPhysics.test.ts           # Vitest suite (12 tests): .SRT/.CSV/.splat, BOM/GPS/RSRP guards, fusion & diff
│   ├── serverApi.test.ts                  # Vitest suite (4 tests): Express API, auth/rate-limit, SQLite & 206 streaming
│   └── test_colab_pipeline.py             # Python unittest suite (10 tests): Colab async jobs, SSE, logs, cancel, S3 & auth
├── .env.example                           # Environment template (GMAPS_API_KEY, MAX_VIDEO_UPLOAD_MB, AUTH, RUSTFS)
├── .gitignore
├── index.html
├── metadata.json
├── package.json
├── tsconfig.json
└── vite.config.ts
```

---

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs["Field Capture Inputs"]
        V["Drone Video (.MP4/.MOV/.WEBM, <= 1.5 GB)"]
        S["Drone Telemetry (.SRT)"]
        R["Airborne RF Scanner (.CSV/.JSON)"]
    end

    subgraph Browser["Aero Tower SPA (React 19 + Vite)"]
        UI["5-Page Fluent UI, DAG Flow & Diagnostics"]
        FE["Browser Fusion Engine\n(Sobel + 48k Strided .SPLAT/.PLY + Pose Synth)"]
        GM["Google Maps JS API\n(Pins, Tenant Beams, RF Path)"]
        TH["Three.js WebGL2\n(Anisotropic 3DGS + Depth Sort + SAM Boxes)"]
    end

    subgraph Server["Express Full-Stack Backend (server.ts)"]
        API["REST API + Bearer Auth\n& Rate Limiter"]
        DB[("Node SQLite (WAL)\nSites, Operators, Bands, Snapshots")]
        OBJ[("RustFS S3 / Local Disk\n.splat, 1.5GB Video 206 Range, Frames")]
    end

    subgraph Colab["Integrated GPU Engine (FastAPI :8000 via /colab-gpu)"]
        CAPI["Async Job Queue + SSE /events\n& /api/logs (Bearer COLAB_API_TOKEN)"]
        CV["VFR OpenCV Optical Flow +\nCUDA gsplat 3DGS + SAM 3 PCS / 2.1"]
        CDB[("SQLite + RustFS S3\n.splat / .ply + Rotating Logs + Reports")]
    end

    V & S & R --> UI
    UI -->|Browser WebGL Mode| FE --> API
    UI -->|Same-Origin /colab-gpu + SSE| CAPI --> CV --> CDB
    CDB -->|JSON + .splat + Diagnostics| UI
    UI -->|Hydrate & Mutate| API
    API --> DB & OBJ
    DB & OBJ --> GM & TH
```

### Data Processing Flow
1. **Sanitized Ingestion & Calibration**: Strips UTF-8 BOM headers, parses DJI/Autel/generic `.SRT` GPS + MSL/AGL altitude + gimbal blocks (`gb_yaw`, `gb_pitch`, `focal_len`), ingests `.CSV`/`.JSON` airborne RF measurements while dropping `(0, 0)` GPS-loss & impossible RSRP rows (`[-165, 0] dBm`), preserves `bandHint`, and applies monotonic `Δt` drift + ground datum calibration with spatio-temporal lock gating.
2. **3D Gaussian Splatting Reconstruction**:
   - **Browser Mode**: Extracts video keyframes, synthesizes chronological poses if `.SRT` is absent (RF-only or Video-only scans), runs Sobel edge + parallax disparity fusion or loads external `.splat`/`.ply` payloads via **48,000-point uniform strided sampling**, and uploads binaries directly to Express (`POST /api/towers/:id/cloud.splat` / `POST /api/towers/:id/media`).
   - **Colab GPU Mode**: Spools up to `1.5 GB` flight videos to temp disk, queues async GPU jobs (`POST /api/fusion/jobs`), streams stage progress & `stageTimingsMs` over authenticated SSE (`GET /api/fusion/jobs/:id/events`), runs sequential VFR-safe OpenCV Lucas-Kanade optical flow + CUDA `gsplat`/PyTorch 3DGS (with NaN/Inf guards & short-tower clipping fixes) + **`facebook/sam3` PCS** (auto-fallback to **`facebook/sam2.1-hiera-large`** & 3DGS spatial clustering), and supports `/cancel` + `/api/logs`.
3. **Asset Clustering, RF Boresight Fusion & Audit Diff**: Groups elevated hardware (`Sectoral Antenna`, `RRU`, `MW Dish`), separates `PCI-ARFCN` clusters, marks unmatched visual protrusions as `Pending RF` (and telemetry-only gaps as `No RF Lock`), visualizes boresight RF peaks along the 4D timeline, diffs historical survey snapshots (`auditDiff.ts`), and exports CSV/printable PDF reports.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React 19, TypeScript 7, Tailwind CSS v4, Lucide Icons, Motion (`motion/react`), pan/zoom DAG flow canvas & Colab diagnostics panel |
| **3D & WebGL2** | Three.js `0.187` (`OrbitControls`, anisotropic `ShaderMaterial` 3DGS with camera-distance depth sorting & 48k strided loader, articulated 3D drone + OLED canvas) |
| **Geospatial & Mapping** | `@vis.gl/react-google-maps`, Google Maps JavaScript API (`Polyline`, `Polygon`/`Circle`, `AdvancedMarker`) |
| **Full-Stack Server & DB** | Node.js `>= 22`, Express 4, `node:sqlite` (`DatabaseSync` WAL), Multer disk spooling (`1.5 GB` default), HTTP `206` Byte-Range video streaming |
| **Object Storage** | Optional RustFS / S3-compatible bucket via `@aws-sdk/client-s3` (Node) & `boto3` (Python), with local disk fallback |
| **Colab GPU Backend** | Python 3.10+, FastAPI, Uvicorn, OpenCV (`calcOpticalFlowPyrLK`), PyTorch CUDA / `gsplat`, Hugging Face `facebook/sam3` & `facebook/sam2.1-hiera-large`, ContextVar rotating logger, NumPy, SciPy |
| **Testing & Tooling** | Vitest 5 (`npm test`), Python `unittest`, Vite 8, `tsx`, `tsc` |

---

## How to Build & Run

### Prerequisites
- **Node.js** `>= 22.0.0` (required for built-in `node:sqlite`)
- A **Google Maps JavaScript API Key** (with Maps JavaScript API enabled)
- *(Optional)* **RustFS** (or any S3-compatible object store) and/or **Google Colab** runtime with **T4/L4/A100 GPU**

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Muhammad-Yunus/AeroTower.git
cd AeroTower
npm install
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate the values you need:

```bash
cp .env.example .env
```

```env
# Google Maps Platform (required for interactive map on GIS Dashboard)
GMAPS_API_KEY="MY_GOOGLE_MAPS_API_KEY"

# Server & Storage
PORT=3000
NODE_ENV=development
APP_URL="http://localhost:3000"
# Database (PostgreSQL — leave DB_HOST blank for automatic local SQLite fallback)
DB_HOST=
DB_PORT=5432
DB_NAME=aerotower
DB_USER=postgres
DB_PASSWORD=
DB_SSL=false
DB_SCHEMA=public
DB_POOL_MAX=10

# SQLite fallback & local media storage
AEROTOWER_DATA_DIR=./data
AEROTOWER_DB_PATH=./data/aerotower.db
MAX_VIDEO_UPLOAD_MB=1536

# Security, Sessions & Auth (leave AEROTOWER_API_KEY blank for first-run UI passcode claim)
SESSION_SECRET=
AEROTOWER_API_KEY=
COLAB_API_TOKEN=
CORS_ALLOW_ORIGINS=

# Integrated GPU Engine Proxy (auto-set to /colab-gpu in Colab All-in-One mode)
COLAB_BACKEND_URL=
COLAB_LOCAL_URL=http://127.0.0.1:8000

# Python GPU Engine: SAM 3 / 2.1, Logging & Colab Tunnel
HF_TOKEN=
SAM_MODEL_ID=facebook/sam3
AEROTOWER_LOG_LEVEL=INFO
NGROK_AUTHTOKEN=

# Optional RustFS / S3-Compatible Object Storage (.splat, drone videos, frame JPEGs)
RUSTFS_ENDPOINT=
RUSTFS_ACCESS_KEY=
RUSTFS_SECRET_KEY=
RUSTFS_BUCKET=aerotower-scans
RUSTFS_REGION=us-east-1
```

> `vite.config.ts` forwards `GMAPS_API_KEY` (also accepting `VITE_GMAPS_API_KEY` or `VITE_GOOGLE_MAPS_API_KEY`) into `import.meta.env.VITE_GMAPS_API_KEY` during dev and production builds. Leave `AEROTOWER_API_KEY` blank to claim a workspace passcode interactively on first write, or set `AEROTOWER_API_KEY` to lock mutations immediately. When running the integrated GPU engine, optionally set `HF_TOKEN` (for gated Hugging Face `facebook/sam3` / `facebook/sam2.1-hiera-large` weights) and `SAM_MODEL_ID` (defaults to `facebook/sam3`).

### 3. Run Development Server, Tests & Build

```bash
# Start full-stack Express + Vite middleware dev server on http://localhost:3000
npm run dev

# Type-check TypeScript
npm run lint

# Run Vitest frontend, fusion physics & backend API integration suite (16 tests)
npm test

# Run Colab Python pipeline, logging, SSE & auth unit tests (10 tests)
python3 -m unittest discover -s tests -p "test_*.py" -v

# Build production client bundle into dist/
npm run build

# Start production Express server (serves dist/ + /api/* on port 3000)
npm start
```

---

## How to Deploy

### Option A: Deploy Full-Stack App (Cloud Run / VPS / Docker / Node.js)

Aero Tower runs as a single Node.js service (`server.ts`) serving both `/api/*` and the compiled `dist/` frontend:

```bash
npm ci
npm run build
NODE_ENV=production PORT=3000 npm start
```

- Mount persistent storage at `AEROTOWER_DATA_DIR` (defaults to `./data`, holding `aerotower.db` and media) or connect **RustFS** (`RUSTFS_ENDPOINT`, `RUSTFS_ACCESS_KEY`, `RUSTFS_SECRET_KEY`, `RUSTFS_BUCKET`) for stateless container deployments.
- Set `GMAPS_API_KEY` at build time (`npm run build`), plus `SESSION_SECRET`, `AEROTOWER_API_KEY` (optional), and `CORS_ALLOW_ORIGINS` at runtime.

### Option B: Run the Whole Aero Tower App on Google Colab (All-in-One)

<a href="https://colab.research.google.com/github/Muhammad-Yunus/AeroTower/blob/main/colab_backend/AeroTower_Colab_Backend.ipynb" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Launch_in-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Launch in Google Colab" /></a>

Everything runs inside **one Google Colab T4/L4/A100 runtime** — the React frontend, Express + SQLite backend (`:3000`), and the FastAPI PyTorch/CUDA GPU engine (`127.0.0.1:8000`) connected internally via the same-origin `/colab-gpu` proxy and exposed through a single **ngrok HTTPS URL**:

1. Click **Launch in Google Colab** (or open `colab_backend/AeroTower_Colab_Backend.ipynb` in Google Colab) and set **Runtime → Change runtime type → T4 GPU**.
2. Run **Cells 1–5** to verify hardware/Python/Node 22 + `ffmpeg`, clone the repo, install all npm and Python GPU dependencies (preserving Colab's CUDA `torch`), verify imports and a smoke test of `node:sqlite`, load `.env` / **Colab Secrets** (`GMAPS_API_KEY`, `NGROK_AUTHTOKEN`, optional `HF_TOKEN` & `RUSTFS_*`), run type-checking, build `dist/`, and execute unit tests.
3. Run the final **Pre-Flight Gate & Launch** cell — it validates `dist/`, dependencies, disk space, and token readiness, starts both services, confirms `/health`, `/api/health`, **and the internal `/colab-gpu/health` proxy** are all healthy, and **only then** opens the single `ngrok` HTTPS URL.

*(Optional: For split hosting where only the Python GPU worker runs on Colab, run `python colab_launch.py` inside `colab_backend/`. See [`colab_backend/README.md`](colab_backend/README.md) for details.)*
