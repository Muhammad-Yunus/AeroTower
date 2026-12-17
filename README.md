<div align="center">

# Aero **Tower**

**Airborne Drone 3D Gaussian Splatting, SAM 3.1 Auto-Segmentation & Multi-Operator RF Asset Intelligence Platform**

[![React](https://img.shields.io/badge/React-19-0f172a?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5%2B-0f172a?style=for-the-badge&logo=typescript&logoColor=3178C6)](https://www.typescriptlang.org/)
[![Express](https://img.shields.io/badge/Express-4_%2B_SQLite-0f172a?style=for-the-badge&logo=express&logoColor=white)](https://expressjs.com/)
[![Three.js](https://img.shields.io/badge/Three.js-3DGS_WebGL2-0f172a?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Google Maps](https://img.shields.io/badge/Google_Maps-JS_API-0f172a?style=for-the-badge&logo=googlemaps&logoColor=4285F4)](https://developers.google.com/maps)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-v4-0f172a?style=for-the-badge&logo=tailwindcss&logoColor=38BDF8)](https://tailwindcss.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Colab_GPU-0f172a?style=for-the-badge&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_3DGS-0f172a?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)

<br/>

<a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Launch_in-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Launch in Google Colab" /></a>

</div>

---

**Aero Tower** transforms raw drone inspection videos (`.MP4` / `.MOV` / `.WEBM`), flight subtitle telemetry (`.SRT`), and airborne RF scanner logs (`.CSV` / `.JSON`) into interactive **3D Gaussian Splatting (3DGS)** tower digital twins, **SAM 3.1** segmented antenna/RRU/MW inventories, and geospatial **RSRP/SINR/PCI** overlays on Google Maps.

The application runs as a **full-stack TypeScript + SQLite platform** (`server.ts` + React 19 SPA) with **zero browser-storage dummy injection**, persistent **Node SQLite** & **RustFS (S3-compatible)** binary storage, HTTP `206` Byte-Range drone video streaming, and optional **Google Colab GPU (T4/L4/A100)** offloading via async SSE streaming.

---

## Application Screenshots (5 Pages)

| 1. GIS Dashboard & Geospatial RF Map | 2. 3D Twin & SAM 3.1 Inspector |
| :---: | :---: |
| ![GIS Dashboard](docs/01-gis-dashboard.png) | ![3D Twin & SAM 3.1 Inspector](docs/02-3d-twin-inspector.png) |
| Interactive **Google Maps** tower portfolio, directional tenant sector beams, RSRP flight path polylines, Bento scan thumbnails, and live portfolio KPIs. | **Three.js 3DGS Splat Shader** with quaternion covariance & depth sorting, SAM 3.1 3D boxes, articulated quadcopter + handheld RF scanner, multi-survey diff, and CSV/PDF export. |

| 3. Tower Asset Directory | 4. Operators & Frequency Bands Registry |
| :---: | :---: |
| ![Tower Management](docs/03-tower-management.png) | ![Operators & Frequency Bands](docs/04-operators-bands.png) |
| Backend-backed multi-site tower catalog (`SST 4-Leg`, `SST 3-Leg`, `Monopole`) with provenance badges, search, site CRUD, and opname verification metrics. | Master **MCC-MNC** cellular operator directory and **EARFCN / NR-ARFCN** spectrum decoder (`B1`, `B3`, `B5`, `B8`, `B40`, `n3`, `n40`) synced via SQLite APIs. |

<div align="center">

### 5. RF Sync & 3DGS Data-Fusion Pipeline

![RF Sync & Data-Fusion Pipeline](docs/05-sync-fusion-pipeline.png)

*Interactive **pan-and-zoom DAG flow canvas** (mouse drag-to-pan, cursor-anchored wheel zoom `45%–200%`, Fit/Reset layout, draggable stage nodes) paired with real Video/`.SRT`/RF `.CSV` upload (`0–100%` XHR progress), `Δt` drift & MSL-to-AGL calibration, cooperative cancellation, and optional Colab GPU async SSE execution.*

</div>

---

## Key Architecture & Production Capabilities

- **Backend-Only Source of Truth (Zero `localStorage` / Dummy Seeds)**: Starts cleanly with an empty production SQLite workspace (`towersCount: 0`) populated solely from uploaded drone scans, `.SRT`/`.CSV` ingestion, and authenticated CRUD APIs—no synthetic client-side seed injection or browser storage fallback.
- **Full-Stack Express + SQLite + RustFS S3 (`server.ts`)**:
  - `node:sqlite` (`WAL` mode) persists `towers`, `tower_media`, `operators`, `bands`, `rf_logs`, `audit_snapshots`, and workspace `config`.
  - Optional **RustFS / S3-compatible object storage** (`@aws-sdk/client-s3`) stores `.splat` binaries, drone inspection video, and extracted JPEG frames with automatic local disk fallback and orphan cleanup on tower delete or workspace clear.
  - **HTTP `206 Partial Content` Byte-Range Streaming** (`GET /api/towers/:id/video`) for instant timeline scrubbing across drone inspection videos, plus `GET /api/towers/:id/cloud.splat` binary downloads.
- **Security, Workspace Auth & SSRF Guards**:
  - Supports **first-run Workspace Passcode claim** (`/api/auth/claim` & `/api/auth/login` issuing HMAC-signed Bearer tokens) or server-side `AEROTOWER_API_KEY` protection on mutating routes (`POST`/`PUT`/`PATCH`/`DELETE`), backed by a sliding-window `429` auth rate limiter.
  - `POST /api/workspace/clear` requires both auth and `X-Confirm-Clear: true`.
  - Strict filename sanitization, root-confined media resolution, SSRF validation for remote Colab URLs, and CORS allowlist support (`CORS_ALLOW_ORIGINS`).
- **True 3D Gaussian Splatting (3DGS) & Interactive GIS/3D Inspector**:
  - Supports standard **32-byte `.splat`** and **`.ply`** files carrying trained quaternions (`aQuat`), per-splat opacity (`aOpacity`), anisotropic scale vectors, **2D view-space covariance eigendecomposition**, and **back-to-front camera-distance depth sorting** in `TowerThreeViewport.tsx`.
  - Articulated 3D quadcopter + slung handheld RF scanner (`createDronePayloadModel.ts`), real-time video projection frustum, RF sector radiation lobes, **Multi-Survey Audit Snapshots & Diff** (`auditDiff.ts`), and **Audit CSV / Printable PDF** export (`reportGenerator.ts`).
- **Interactive Pan & Zoom Flow Orchestrator (`SyncPipelinePage.tsx`)**:
  - Infinite-style dotted grid DAG flow canvas supporting **left-click / middle-click background drag-to-pan**, **cursor-anchored mouse wheel zoom (`45%–200%`)**, **Fit / Reset** view controls, zoom-calibrated node dragging, **0–100% XHR multipart upload tracking**, and cooperative **`AbortController` + backend job cancellation**.
- **Optional Google Colab GPU Async Pipeline (`colab_backend/`)**:
  - Offloads heavy compute to FastAPI + PyTorch CUDA + OpenCV (`calcOpticalFlowPyrLK`) + optional gated Hugging Face neural SAM (`HF_TOKEN`) via `POST /api/fusion/jobs` with **authenticated `fetch()` SSE progress streaming (`/events`)**, cooperative **`/cancel`**, SQLite job persistence (`storage_db.py`), RustFS S3 upload/presigned read, and Bearer `COLAB_API_TOKEN` auth.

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
├── colab_backend/                         # Standalone Google Colab GPU FastAPI server
│   ├── AeroTower_Colab_Backend.ipynb      # Ready-to-run Colab T4/L4/A100 GPU notebook
│   ├── README.md                          # Colab endpoint & secret setup guide
│   ├── colab_launch.py                    # Uvicorn + automatic Cloudflare / ngrok HTTPS tunnel
│   ├── fusion_pipeline.py                 # OpenCV LK optical flow, PyTorch/gsplat 3DGS, SAM 2.1 & RF fusion
│   ├── main.py                            # FastAPI async job queue, SSE events, Bearer auth, .splat/.ply & reports
│   ├── storage_db.py                      # SQLite persistent job registry & RustFS boto3 S3 client
│   ├── requirements.txt                   # Colab Python dependencies
│   └── .env.example                       # Colab backend env template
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
│   │   └── AeroTowerContext.tsx           # Backend-hydrated React state, auth token handling & XHR/SSE fusion state
│   ├── pages/
│   │   ├── GisDashboardPage.tsx           # Page 1: GIS map + Bento media collage + site telemetry
│   │   ├── TowerTwinPage.tsx              # Page 2: 3DGS Digital Twin, 4D timeline, survey diff & CSV/PDF reports
│   │   ├── TowerManagementPage.tsx        # Page 3: Tower directory, filters & site CRUD
│   │   ├── OperatorsRegistryPage.tsx      # Page 4: Telco MCC-MNC & LTE/5G NR ARFCN spectrum registry
│   │   └── SyncPipelinePage.tsx           # Page 5: Interactive pan/zoom DAG canvas & Video/.SRT/RF CSV uploader
│   ├── types/
│   │   └── aerotower.ts                   # Core TypeScript domain, snapshot diff & API types
│   ├── utils/
│   │   ├── auditDiff.ts                   # Multi-survey asset & RF comparison diff engine
│   │   ├── fusionEngine.ts                # .SRT/.CSV/.splat/.ply parsers, 3DGS WebGL fusion & boresight matcher
│   │   ├── previewRenderer.ts             # Server/client 3DGS preview card helpers
│   │   └── reportGenerator.ts             # Technical audit CSV & printable PDF/HTML report exporter
│   ├── App.tsx
│   ├── index.css
│   └── main.tsx
├── tests/
│   ├── fusionAndPhysics.test.ts           # Vitest suite: .SRT/.CSV/.splat parsers, covariance & survey diff
│   ├── serverApi.test.ts                  # Vitest suite: Express API, auth/rate-limit, SQLite & 206 streaming
│   └── test_colab_pipeline.py             # Python unittest suite: Colab async jobs, SSE, cancel, S3 & auth
├── .env.example                           # Environment template (GMAPS_API_KEY, GEMINI_API_KEY, AUTH, RUSTFS)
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
        V["Drone Video (.MP4/.MOV/.WEBM)"]
        S["Drone Telemetry (.SRT)"]
        R["Airborne RF Scanner (.CSV/.JSON)"]
    end

    subgraph Browser["Aero Tower SPA (React 19 + Vite)"]
        UI["5-Page Fluent UI & Pan/Zoom Flow Canvas"]
        FE["Browser Fusion Engine\n(Sobel + Parallax 3DGS + .SPLAT/.PLY)"]
        GM["Google Maps JS API\n(Pins, Tenant Beams, RF Path)"]
        TH["Three.js WebGL2\n(Anisotropic 3DGS + Depth Sort + SAM 3.1)"]
    end

    subgraph Server["Express Full-Stack Backend (server.ts)"]
        API["REST API + Bearer Auth\n& Rate Limiter"]
        DB[("Node SQLite (WAL)\nSites, Operators, Bands, Snapshots")]
        OBJ[("RustFS S3 / Local Disk\n.splat, Video 206 Range, Frames")]
    end

    subgraph Colab["Optional Google Colab GPU Backend (FastAPI)"]
        CAPI["Async Job Queue + SSE /events\n(Bearer COLAB_API_TOKEN)"]
        CV["OpenCV Optical Flow +\nPyTorch / gsplat 3DGS + SAM 2.1"]
        CDB[("Colab SQLite + RustFS S3\n.splat / .ply + Reports")]
    end

    V & S & R --> UI
    UI -->|Browser WebGL Mode| FE --> API
    UI -->|Colab GPU Mode + SSE| CAPI --> CV --> CDB
    CDB -->|JSON + .splat + Previews| UI
    UI -->|Hydrate & Mutate| API
    API --> DB & OBJ
    DB & OBJ --> GM & TH
```

### Data Processing Flow
1. **Ingestion & Calibration**: Parses DJI/Autel/generic `.SRT` GPS + MSL/AGL altitude + gimbal blocks (`gb_yaw`, `gb_pitch`, `focal_len`) alongside `.CSV`/`.JSON` airborne RF measurements (`lat`, `lon`, `altitude`, `mcc`, `mnc`, `rat`, `arfcn`, `pci`, `rsrp`, `rsrq`, `sinr`) with user-tunable `Δt` drift and ground datum offsets.
2. **3D Gaussian Splatting Reconstruction**:
   - **Browser Mode**: Extracts video keyframes, computes Sobel edge features + multi-frame parallax disparity, generates anisotropic 32-byte `.splat` payloads, and uploads binaries directly to Express (`POST /api/towers/:id/cloud.splat` / `POST /api/towers/:id/media`).
   - **Colab GPU Mode**: Queues async GPU jobs (`POST /api/fusion/jobs`), streams live stage progress over authenticated SSE (`GET /api/fusion/jobs/:id/events`), runs OpenCV Lucas-Kanade optical flow + PyTorch/gsplat 3DGS optimization + neural SAM 2.1 (when `HF_TOKEN` is set) or spatial 3D clustering, and supports instant `/cancel`.
3. **SAM 3.1 Clustering, RF Boresight Fusion & Audit Diff**: Groups elevated hardware (`Sectoral Antenna`, `RRU`, `MW Dish`), decodes operator & band via `MCC-MNC` + `EARFCN`/`NR-ARFCN`, visualizes boresight RF peaks along the 4D timeline, diffs historical survey snapshots (`auditDiff.ts`), and exports CSV/printable PDF reports.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React 19, TypeScript, Tailwind CSS v4, Lucide Icons, Motion (`motion/react`), custom pan/zoom DAG flow canvas |
| **3D & WebGL2** | Three.js (`OrbitControls`, custom anisotropic `ShaderMaterial` 3DGS renderer with camera-distance depth sorting, articulated 3D drone + OLED canvas) |
| **Geospatial & Mapping** | `@vis.gl/react-google-maps`, Google Maps JavaScript API (`Polyline`, `Polygon`/`Circle`, `AdvancedMarker`) |
| **Full-Stack Server & DB** | Node.js `>= 22`, Express 4, `node:sqlite` (`DatabaseSync` WAL), Multer, HTTP `206` Byte-Range video streaming |
| **Object Storage** | Optional RustFS / S3-compatible bucket via `@aws-sdk/client-s3` (Node) & `boto3` (Python), with local disk fallback |
| **Colab GPU Backend** | Python 3.10+, FastAPI, Uvicorn, OpenCV (`calcOpticalFlowPyrLK`), PyTorch CUDA / `gsplat`, Hugging Face SAM 2.1, NumPy, SciPy |
| **Testing & Tooling** | Vitest (`npm test`), Python `unittest`, Vite 8, `tsx`, `tsc` |

---

## How to Build & Run

### Prerequisites
- **Node.js** `>= 22.0.0` (required for built-in `node:sqlite`)
- A **Google Maps JavaScript API Key** (with Maps JavaScript API enabled)
- *(Optional)* **RustFS** (or any S3-compatible object store) and/or **Google Colab** runtime with **T4/L4/A100 GPU**

### 1. Clone & Install Dependencies

```bash
git clone <your-repository-url>
cd aerotower
npm install
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate the values you need:

```bash
cp .env.example .env
```

```env
# Google Maps Platform (required for interactive map on GIS Dashboard)
GMAPS_API_KEY="YOUR_GOOGLE_MAPS_API_KEY"
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
APP_URL="http://localhost:3000"

# Optional Server-Side API Protection (leave blank for first-run UI workspace passcode claim)
AEROTOWER_API_KEY=""
COLAB_API_TOKEN=""
CORS_ALLOW_ORIGINS=""

# Optional RustFS / S3-Compatible Object Storage (.splat, drone videos, frame JPEGs)
RUSTFS_ENDPOINT=""
RUSTFS_ACCESS_KEY=""
RUSTFS_SECRET_KEY=""
RUSTFS_BUCKET="aerotower-scans"
RUSTFS_REGION="us-east-1"
```

> `vite.config.ts` forwards `GMAPS_API_KEY` (or `VITE_GMAPS_API_KEY`) into `import.meta.env.VITE_GMAPS_API_KEY` during dev and production builds. Leave `AEROTOWER_API_KEY` blank to claim a workspace passcode interactively on first write, or set `AEROTOWER_API_KEY` to lock mutations immediately.

### 3. Run Development Server, Tests & Build

```bash
# Start full-stack Express + Vite middleware dev server on http://localhost:3000
npm run dev

# Type-check TypeScript
npm run lint

# Run Vitest frontend + backend API integration suite
npm test

# Run Colab Python pipeline & auth unit tests
python3 -m unittest tests/test_colab_pipeline.py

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

### Option B: Run Full-Stack App + GPU Backend on Google Colab

<a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Launch_in-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Launch in Google Colab" /></a>

1. Open `colab_backend/AeroTower_Colab_Backend.ipynb` in **Google Colab** and set **Runtime → Change runtime type → T4 GPU**.
2. Run the notebook cells to **clone the repository**, install **Node.js 22 + `npm install`**, install **Python GPU dependencies** (`colab_backend/requirements.txt` + `pyngrok`), configure `.env` / **Colab Secrets** (`GMAPS_API_KEY`, `NGROK_AUTHTOKEN`, optional `HF_TOKEN` & `RUSTFS_*`), and build (`npm run build`).
3. Execute the final launch cell to start both the **FastAPI GPU worker (`127.0.0.1:8000`)** and the **Express full-stack server (`0.0.0.0:3000`, with `/colab-gpu` pre-wired)** exposed behind a single **ngrok HTTPS URL**.

*(If you prefer hosting the Node.js server separately and running only the Python GPU worker in Colab, run `python colab_launch.py` inside `colab_backend/`. See [`colab_backend/README.md`](colab_backend/README.md) for details.)*

