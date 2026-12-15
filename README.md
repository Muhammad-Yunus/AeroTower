<div align="center">

# Aero Tower

**Airborne Drone 3D Gaussian Splatting, SAM 3.1 Auto-Segmentation & Multi-Operator RF Asset Intelligence Platform**

[![React](https://img.shields.io/badge/React-19-0f172a?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5%2F7-0f172a?style=for-the-badge&logo=typescript&logoColor=3178C6)](https://www.typescriptlang.org/)
[![Three.js](https://img.shields.io/badge/Three.js-3DGS_WebGL-0f172a?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Google Maps](https://img.shields.io/badge/Google_Maps-JS_API-0f172a?style=for-the-badge&logo=googlemaps&logoColor=4285F4)](https://developers.google.com/maps)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-v4-0f172a?style=for-the-badge&logo=tailwindcss&logoColor=38BDF8)](https://tailwindcss.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Colab_Backend-0f172a?style=for-the-badge&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_3DGS-0f172a?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Optical_Flow-0f172a?style=for-the-badge&logo=opencv&logoColor=5C3EE8)](https://opencv.org/)

<br/>

<a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Launch_in-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Launch in Google Colab" /></a>

</div>

---

**Aero Tower** transforms raw drone inspection videos (`.MP4` / `.MOV` / `.WEBM`), flight subtitle telemetry (`.SRT`), and airborne handheld RF scanner logs (`.CSV` / `.JSON`) into interactive **3D Gaussian Splatting (3DGS)** tower digital twins, **SAM 3.1** segmented antenna/RRU/MW inventories, and geospatial **RSRP/SINR/PCI** overlays on Google Maps.

It runs both **100% in-browser** (WebGL GLSL Gaussian Splats + Sobel/parallax optical flow + IndexedDB cloud persistence) and optionally offloads heavy compute to a **Google Colab T4/L4/A100 GPU FastAPI backend**.

---

## Application Screenshots (5 Pages)

| 1. GIS Dashboard & Geospatial RF Map | 2. 3D Twin & SAM 3.1 Inspector |
| :---: | :---: |
| ![GIS Dashboard](docs/01-gis-dashboard.png) | ![3D Twin & SAM 3.1 Inspector](docs/02-3d-twin-inspector.png) |
| Interactive **Google Maps** tower portfolio, RSRP flight path polylines, Bento media collage, and KPI telemetry. | Real-time **Three.js 3DGS Splat Shader**, SAM 3.1 3D bounding boxes, 3D Drone + handheld RF scanner payload, and inline asset-to-telco mapping. |

| 3. Tower Asset Directory | 4. Operators & Frequency Bands Registry |
| :---: | :---: |
| ![Tower Management](docs/03-tower-management.png) | ![Operators & Frequency Bands](docs/04-operators-bands.png) |
| Multi-site tower catalog (`SST 4-Leg`, `SST 3-Leg`, `Monopole`) with provenance badges, search, registration, and 3D opname progress. | Master **MCC-MNC** cellular operator directory and **EARFCN / NR-ARFCN** spectrum decoder (`B1`, `B3`, `B5`, `B8`, `B40`, `n3`, `n40`). |

<div align="center">

### 5. RF Sync & 3DGS Data-Fusion Pipeline

![RF Sync & Data-Fusion Pipeline](docs/05-sync-fusion-pipeline.png)

*6-stage airborne fusion orchestrator accepting Drone Video + `.SRT` + RF `.CSV`/`.JSON` with `Δt` drift & MSL-to-AGL calibration, `.splat`/`.ply` export, and optional Colab GPU offloading.*

</div>

---

## Project Structure

```text
aerotower/
├── docs/                                  # Documentation assets & 5-page live screenshots
│   ├── 01-gis-dashboard.png
│   ├── 02-3d-twin-inspector.png
│   ├── 03-tower-management.png
│   ├── 04-operators-bands.png
│   └── 05-sync-fusion-pipeline.png
├── colab_backend/                         # Standalone Google Colab GPU FastAPI server
│   ├── AeroTower_Colab_Backend.ipynb      # Ready-to-run Colab T4 GPU notebook
│   ├── README.md                          # Colab deployment & endpoint reference
│   ├── colab_launch.py                    # Uvicorn + automatic Cloudflare / ngrok HTTPS tunnel
│   ├── fusion_pipeline.py                 # OpenCV LK optical flow, PyTorch 3DGS, SAM 3D clustering & RF fusion
│   ├── main.py                            # FastAPI REST endpoints (/health, /api/fusion/process, .splat/.ply)
│   └── requirements.txt                   # FastAPI + Uvicorn + Multipart deps for Colab
├── src/
│   ├── assets/images/                     # Bundled baseline visual thumbnails
│   ├── components/
│   │   ├── layout/
│   │   │   ├── FluentShell.tsx            # Fluent acrylic shell, concave notched rails & workspace reset
│   │   │   └── GlobalSearchModal.tsx      # Ctrl+K command palette across towers, PCIs, and operators
│   │   ├── map/
│   │   │   └── VectorGisMap.tsx           # Google Maps Platform vector map, tenant arcs & RF flight polyline
│   │   └── twin/
│   │       ├── TowerThreeViewport.tsx     # Three.js tower lattice/monopole, custom GLSL 3DGS shader & SAM boxes
│   │       └── createDronePayloadModel.ts # Articulated quadcopter + slung handheld RF scanner w/ live OLED canvas
│   ├── context/
│   │   └── AeroTowerContext.tsx           # Global state, localStorage persistence & IndexedDB 3DGS hydration
│   ├── data/
│   │   └── seedData.ts                    # Baseline Indonesian telco sites, operators & spectrum allocations
│   ├── pages/
│   │   ├── GisDashboardPage.tsx           # Page 1: GIS map + Bento inspector + site telemetry
│   │   ├── TowerTwinPage.tsx              # Page 2: 3DGS Digital Twin, 4D timeline scrubber & asset audit table
│   │   ├── TowerManagementPage.tsx        # Page 3: Tower directory, filters & site CRUD
│   │   ├── OperatorsRegistryPage.tsx      # Page 4: Telco MCC-MNC & LTE/5G NR ARFCN spectrum registry
│   │   └── SyncPipelinePage.tsx           # Page 5: Video/.SRT/RF CSV ingestion & Colab/Browser fusion pipeline
│   ├── types/
│   │   └── aerotower.ts                   # Core TypeScript domain models
│   ├── utils/
│   │   ├── fusionEngine.ts                # In-browser .SRT/.CSV parser, Sobel/parallax 3DGS & boresight matcher
│   │   └── mediaStore.ts                  # IndexedDB binary storage for 3DGS point clouds & frame previews
│   ├── App.tsx
│   ├── index.css
│   └── main.tsx
├── .env.example                           # Environment template (GMAPS_API_KEY, GEMINI_API_KEY, APP_URL)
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
        UI["5-Page Fluent UI & Global Context"]
        FE["Browser Fusion Engine\n(Sobel + Parallax 3DGS)"]
        IDB[("IndexedDB\n3DGS Clouds & Previews")]
        LS[("localStorage\nSites, Assets, Operators")]
        GM["Google Maps JS API\n(Pins, Tenant Arcs, RF Path)"]
        TH["Three.js WebGL2\n(GLSL 3DGS Shader + Drone + SAM 3.1)"]
    end

    subgraph Colab["Optional Google Colab T4 GPU Backend"]
        API["FastAPI + Uvicorn\n(Cloudflare HTTPS Tunnel)"]
        CV["OpenCV Keyframes &\nLucas-Kanade Optical Flow"]
        PT["PyTorch CUDA\n3DGS Tensor Refinement"]
        EXP[".SPLAT / .PLY\nBinary Exporters"]
    end

    V & S & R --> UI
    UI -->|Local Mode| FE
    UI -->|GPU Mode HTTPS| API
    API --> CV --> PT --> EXP
    EXP -->|JSON + Previews + .splat/.ply| UI
    FE --> IDB
    UI --> IDB & LS
    IDB & LS --> GM & TH
```

### Data Processing Flow
1. **Ingestion & Calibration**: Parses DJI/Autel/generic `.SRT` GPS + MSL/AGL altitude + gimbal blocks alongside `.CSV`/`.JSON` airborne RF measurements (`lat`, `lon`, `altitude`, `mcc`, `mnc`, `rat`, `arfcn`, `pci`, `rsrp`, `rsrq`, `sinr`) with user-tunable `Δt` time-drift and ground datum offsets.
2. **3D Gaussian Splatting Reconstruction**:
   - **Browser Mode**: Extracts HTML5 canvas video keyframes, detects Sobel edge features + multi-frame parallax disparity, projects splats into 3D world space, and renders them via a custom Three.js GLSL elliptical Gaussian splat shader.
   - **Colab GPU Mode**: Uses OpenCV `cv2.calcOpticalFlowPyrLK` (Lucas-Kanade pyramidal optical flow) and PyTorch CUDA tensor optimization (`Adam` radial-coherence smoothing), outputting both WebGL float arrays and standard `.splat` / `.ply` files.
3. **SAM 3.1 Spatial Clustering & RF Boresight Fusion**: Clusters elevated 3D points across tower ring elevations and 30° azimuth sectors (`Sectoral Antenna`, `RRU`, `MW Dish`), decodes operator & band from `MCC-MNC` + `EARFCN`/`NR-ARFCN`, and binds each flight timeline frame to its peak boresight RF reading.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React 19, TypeScript, Tailwind CSS v4, Lucide Icons, Motion (`motion/react`) |
| **3D & WebGL** | Three.js (`OrbitControls`, custom `ShaderMaterial` 3DGS point renderer, 3D Drone + OLED canvas texture) |
| **Geospatial & Mapping** | `@vis.gl/react-google-maps`, Google Maps JavaScript API (`Polyline`, `Circle`, `AdvancedMarker`) |
| **Client Persistence** | IndexedDB (`aerotower-media-v1` for 3DGS float buffers & thumbnails), `localStorage` |
| **Colab GPU Backend** | Python 3.10+, FastAPI, Uvicorn, OpenCV (`calcOpticalFlowPyrLK`, `Sobel`), PyTorch (CUDA), NumPy, SciPy |
| **Build & Tooling** | Vite 8, `@vitejs/plugin-react`, `tsc` |

---

## How to Build

### Prerequisites
- **Node.js** `>= 20.x` (or **Bun**)
- A **Google Maps JavaScript API Key** (with Maps JavaScript API enabled)
- *(Optional)* **Google Colab** runtime with **T4 GPU** for remote Python backend acceleration

### 1. Clone & Install Dependencies

```bash
git clone <your-repository-url>
cd aerotower
npm install
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate your API key:

```bash
cp .env.example .env
```

```env
GMAPS_API_KEY="YOUR_GOOGLE_MAPS_API_KEY"
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
APP_URL="http://localhost:3000"
```

> `vite.config.ts` automatically forwards `GMAPS_API_KEY` (or `VITE_GMAPS_API_KEY`) into `import.meta.env.VITE_GMAPS_API_KEY` during dev and production builds.

### 3. Run Development Server & Verify Build

```bash
# Start Vite dev server on http://localhost:3000
npm run dev

# Type-check TypeScript
npm run lint

# Build production static bundle into dist/
npm run build

# Preview production build locally
npm run preview
```

---

## How to Deploy

### Option A: Deploy Frontend (Static / Cloud Run / Vercel / Netlify)

The frontend builds into a self-contained static bundle in `dist/`:

```bash
npm run build
```

- **Vercel / Netlify / Cloudflare Pages**: Set build command to `npm run build`, output directory to `dist`, and add `GMAPS_API_KEY` as a build-time environment variable.
- **Google Cloud Run / Nginx**: Serve the compiled `dist/` directory on port `3000` or `8080` after running `npm run build` with `GMAPS_API_KEY` injected at build time.

### Option B: Deploy GPU Backend on Google Colab

<a href="https://colab.research.google.com/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Launch_in-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Launch in Google Colab" /></a>

1. Click **Launch in Google Colab** above (or point directly to your GitHub fork via `https://colab.research.google.com/github/<OWNER>/<REPO>/blob/main/colab_backend/AeroTower_Colab_Backend.ipynb`), switch runtime to **Runtime → Change runtime type → T4 GPU**, and open/upload `colab_backend/AeroTower_Colab_Backend.ipynb`.
2. Upload the contents of `colab_backend/` (`main.py`, `fusion_pipeline.py`, `colab_launch.py`, `requirements.txt`) into `/content/colab_backend/`.
3. Run the notebook cells (or execute in Colab terminal):

```bash
cd /content/colab_backend
pip install -q -r requirements.txt
python colab_launch.py
```

4. Copy the generated public HTTPS URL (`https://xxxx.trycloudflare.com`), verify `<URL>/health`, or open `<URL>/docs` for interactive Swagger API documentation.
5. Paste the Colab URL into the **Colab GPU Backend** option inside Aero Tower's **Settings** or **RF Sync & Data-Fusion Pipeline** page (or submit directly via `POST /api/fusion/process`).
