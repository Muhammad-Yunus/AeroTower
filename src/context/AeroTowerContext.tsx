import React, { createContext, useContext, useEffect, useMemo, useState } from 'react';
import {
  ASSET_IMAGES,
  INITIAL_BANDS,
  INITIAL_OPERATORS,
  INITIAL_RAW_LOGS,
  INITIAL_TOWERS,
} from '../data/seedData';
import {
  AppRoute,
  FrequencyBand,
  FusionExecutionReport,
  PipelineConfig,
  RawRfLogEntry,
  SplatPointCloud,
  SrtTelemetryPoint,
  StructureType,
  TelcoOperator,
  TowerAsset,
  TowerMediaBundle,
  TowerSite,
  WorkspaceProfile,
} from '../types/aerotower';
import {
  ExtractedVideoFrame,
  extractVideoFramesForSrt,
  generateReal3DGaussianSplat,
  haversineMeters,
  renderSplatPreviewImage,
  runSam31AutoSegmentationAndFusion,
} from '../utils/fusionEngine';
import {
  clearAllTowerMedia,
  loadAllTowerMedia,
  saveTowerMedia,
} from '../utils/mediaStore';

export interface FullFusionParams {
  targetTowerId: string; // existing tower ID or 'NEW_FROM_SCAN'
  newTowerMeta?: {
    code: string;
    name: string;
    region: string;
    structureType: StructureType;
    heightMeters: number;
  };
  videoFile: File | null;
  srtPoints: SrtTelemetryPoint[];
  srtFileName?: string;
  rfLogsOverride?: RawRfLogEntry[];
  rfFileName?: string;
  customSplat?: SplatPointCloud | null;
  timeDriftSec: number;
  datumM: number;
  onStageProgress?: (stepIndex: number, detail: string) => void;
}

interface AeroTowerContextValue {
  route: AppRoute;
  navigate: (route: AppRoute, options?: { towerId?: string; pipelineTab?: 'logs' | 'pipeline' }) => void;
  pipelineTab: 'logs' | 'pipeline';
  setPipelineTab: (tab: 'logs' | 'pipeline') => void;
  towers: TowerSite[];
  selectedTowerId: string;
  setSelectedTowerId: (id: string) => void;
  selectedTower: TowerSite | null;
  operators: TelcoOperator[];
  bands: FrequencyBand[];
  rawLogs: RawRfLogEntry[];
  setRawLogs: React.Dispatch<React.SetStateAction<RawRfLogEntry[]>>;
  pipelineConfig: PipelineConfig;
  setPipelineConfig: React.Dispatch<React.SetStateAction<PipelineConfig>>;
  towerMedia: Record<string, TowerMediaBundle>;
  saveTowerSplat: (towerId: string, splat: SplatPointCloud) => Promise<void>;
  // Asset & Tower mutations
  updateTowerAsset: (towerId: string, assetId: string, patch: Partial<TowerAsset>) => void;
  addTower: (tower: TowerSite) => void;
  deleteTower: (id: string) => void;
  // Operator CRUD
  addOperator: (op: TelcoOperator) => void;
  updateOperator: (id: string, patch: Partial<TelcoOperator>) => void;
  deleteOperator: (id: string) => void;
  // Band CRUD
  addBand: (band: FrequencyBand) => void;
  updateBand: (id: string, patch: Partial<FrequencyBand>) => void;
  deleteBand: (id: string) => void;
  // Bulk RF Tagging & Real End-to-End Fusion
  autoTagRawLogs: (datumOffsetM?: number) => number;
  applyTaggedLogsToTowers: () => number;
  executeFullFusionPipeline: (params: FullFusionParams) => Promise<FusionExecutionReport>;
  clearToEmptyWorkspace: () => void;
  resetDemoData: () => void;
  exportWorkspaceBackup: () => void;
  // Workspace Profile
  profile: WorkspaceProfile;
  setProfile: React.Dispatch<React.SetStateAction<WorkspaceProfile>>;
  // Global Search Modal
  searchOpen: boolean;
  setSearchOpen: (open: boolean) => void;
}

const STORAGE_KEY = 'aerotower_enterprise_state_v2';

const AeroTowerContext = createContext<AeroTowerContextValue | null>(null);

export const AeroTowerProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const loadPersisted = () => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      return JSON.parse(raw);
    } catch {
      return null;
    }
  };

  const persisted = useMemo(() => loadPersisted(), []);

  const [route, setRoute] = useState<AppRoute>('dashboard');
  const [pipelineTab, setPipelineTab] = useState<'logs' | 'pipeline'>('pipeline');
  const [towers, setTowers] = useState<TowerSite[]>(persisted?.towers ?? INITIAL_TOWERS);
  const [selectedTowerId, setSelectedTowerId] = useState<string>(
    persisted?.selectedTowerId ?? INITIAL_TOWERS[0]?.id ?? ''
  );
  const [operators, setOperators] = useState<TelcoOperator[]>(
    persisted?.operators || INITIAL_OPERATORS
  );
  const [bands, setBands] = useState<FrequencyBand[]>(persisted?.bands || INITIAL_BANDS);
  const [rawLogs, setRawLogs] = useState<RawRfLogEntry[]>(persisted?.rawLogs || INITIAL_RAW_LOGS);
  const [pipelineConfig, setPipelineConfig] = useState<PipelineConfig>(
    persisted?.pipelineConfig || {
      timeDriftOffsetSec: -1.5,
      groundElevationDatumM: 6,
      targetTowerId: INITIAL_TOWERS[0]?.id || 'NEW_FROM_SCAN',
      lastFusionRunAt: null,
      lastMatchedCount: 0,
      colabBackendUrl: '',
      useColabBackend: false,
    }
  );
  const [profile, setProfile] = useState<WorkspaceProfile>(
    persisted?.profile || {
      displayName: 'RF Lead',
      roleTitle: 'Airborne 3DGS & RF Engineer',
      unitCode: 'JKT-OPNAME-01',
    }
  );
  const [towerMedia, setTowerMedia] = useState<Record<string, TowerMediaBundle>>({});
  const [searchOpen, setSearchOpen] = useState(false);

  // Hydrate persistent IndexedDB 3DGS point clouds & video keyframes on mount
  useEffect(() => {
    let mounted = true;
    loadAllTowerMedia().then((bundles) => {
      if (mounted && Object.keys(bundles).length > 0) {
        setTowerMedia(bundles);
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    try {
      // Strip inline base64 framePreviewUrl before saving lightweight JSON to localStorage
      // (heavy blobs live cleanly in IndexedDB via towerMedia)
      const compactTowers = towers.map((t) => ({
        ...t,
        flightFrames: t.flightFrames.map(({ framePreviewUrl: _omit, ...rest }) => rest),
      }));
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          towers: compactTowers,
          selectedTowerId,
          operators,
          bands,
          rawLogs,
          pipelineConfig,
          profile,
        })
      );
    } catch {
      // Ignore storage quota issues
    }
  }, [towers, selectedTowerId, operators, bands, rawLogs, pipelineConfig, profile]);

  const selectedTower = useMemo(
    () => towers.find((t) => t.id === selectedTowerId) || towers[0] || null,
    [towers, selectedTowerId]
  );

  const navigate = (
    nextRoute: AppRoute,
    options?: { towerId?: string; pipelineTab?: 'logs' | 'pipeline' }
  ) => {
    if (options?.towerId) {
      setSelectedTowerId(options.towerId);
    }
    if (options?.pipelineTab) {
      setPipelineTab(options.pipelineTab);
    }
    setRoute(nextRoute);
  };

  const recomputeTowerProgress = (tower: TowerSite): TowerSite => {
    const total = tower.assets.length;
    if (total === 0) {
      return {
        ...tower,
        rfVerifiedProgress: 0,
      };
    }
    const verifiedCount = tower.assets.filter((a) => a.auditStatus === 'Verified').length;
    const rfVerifiedProgress = Math.round((verifiedCount / total) * 100);
    return {
      ...tower,
      rfVerifiedProgress,
    };
  };

  const updateTowerAsset = (towerId: string, assetId: string, patch: Partial<TowerAsset>) => {
    setTowers((prev) =>
      prev.map((t) => {
        if (t.id !== towerId) return t;
        const updatedAssets = t.assets.map((a) => (a.id === assetId ? { ...a, ...patch } : a));
        return recomputeTowerProgress({ ...t, assets: updatedAssets });
      })
    );
  };

  const addTower = (tower: TowerSite) => {
    setTowers((prev) => [tower, ...prev]);
    setSelectedTowerId(tower.id);
  };

  const deleteTower = (id: string) => {
    setTowers((prev) => {
      const next = prev.filter((t) => t.id !== id);
      if (selectedTowerId === id) {
        setSelectedTowerId(next[0]?.id || '');
      }
      return next;
    });
    setTowerMedia((prev) => {
      if (!prev[id]) return prev;
      const copy = { ...prev };
      delete copy[id];
      return copy;
    });
  };

  const addOperator = (op: TelcoOperator) => setOperators((prev) => [...prev, op]);
  const updateOperator = (id: string, patch: Partial<TelcoOperator>) =>
    setOperators((prev) => prev.map((o) => (o.id === id ? { ...o, ...patch } : o)));
  const deleteOperator = (id: string) => {
    setOperators((prev) => prev.filter((o) => o.id !== id));
    setBands((prev) => prev.filter((b) => b.operatorId !== id));
  };

  const addBand = (band: FrequencyBand) => setBands((prev) => [...prev, band]);
  const updateBand = (id: string, patch: Partial<FrequencyBand>) =>
    setBands((prev) => prev.map((b) => (b.id === id ? { ...b, ...patch } : b)));
  const deleteBand = (id: string) => setBands((prev) => prev.filter((b) => b.id !== id));

  const saveTowerSplat = async (towerId: string, splat: SplatPointCloud) => {
    const target = towers.find((t) => t.id === towerId);
    const previewUrl = renderSplatPreviewImage(splat, target?.heightMeters || 64);

    const bundle: TowerMediaBundle = {
      towerId,
      splat,
      splatPreviewUrl: previewUrl,
    };

    setTowerMedia((prev) => ({
      ...prev,
      [towerId]: { ...prev[towerId], ...bundle },
    }));
    await saveTowerMedia(bundle);

    setTowers((prev) =>
      prev.map((t) =>
        t.id === towerId
          ? {
              ...t,
              splatPointCount: splat.pointCount,
              opnameProgress: Math.max(t.opnameProgress, 96),
              lastAuditAt: `3DGS Cloud Loaded (${splat.pointCount.toLocaleString()} splats)`,
            }
          : t
      )
    );
  };

  const autoTagRawLogs = (datumOffsetM?: number): number => {
    let matchedCount = 0;
    const tagged = rawLogs.map((log) => {
      let bestTower: TowerSite | null = null;
      let bestDist = Infinity;

      for (const t of towers) {
        const d = haversineMeters(log.lat, log.lon, t.lat, t.lon);
        if (d < bestDist) {
          bestDist = d;
          bestTower = t;
        }
      }

      const decodedOp = operators.find(
        (o) => o.mcc === log.mcc && (o.mnc === log.mnc || Number(o.mnc) === Number(log.mnc))
      );
      const decodedBand = bands.find(
        (b) =>
          (!decodedOp || b.operatorId === decodedOp.id) &&
          log.arfcn >= b.arfcnMin &&
          log.arfcn <= b.arfcnMax
      );

      if (bestTower && bestDist <= 450) {
        matchedCount++;
        const datum = datumOffsetM ?? bestTower.groundElevationMsl;
        const agl = Number(Math.max(5, log.altitude - datum).toFixed(1));
        const closestAsset =
          bestTower.assets.length > 0
            ? bestTower.assets.reduce((acc, cur) => {
                const curDiff = Math.abs(cur.heightMeters - agl);
                const accDiff = Math.abs(acc.heightMeters - agl);
                return curDiff < accDiff ? cur : acc;
              }, bestTower.assets[0])
            : undefined;

        return {
          ...log,
          operator_name: decodedOp?.name || log.operator_name,
          matchedTowerId: bestTower.id,
          matchedTowerName: bestTower.name,
          distanceMeters: Number(bestDist.toFixed(1)),
          altitudeAgl: agl,
          decodedBand: decodedBand
            ? `${decodedBand.band} (${decodedBand.frequencyLabel})`
            : log.bandHint || log.freq,
          matchedAssetId: closestAsset?.id,
        };
      }

      return {
        ...log,
        operator_name: decodedOp?.name || log.operator_name,
        decodedBand: decodedBand
          ? `${decodedBand.band} (${decodedBand.frequencyLabel})`
          : log.bandHint || log.freq,
      };
    });

    setRawLogs(tagged);
    return matchedCount;
  };

  const applyTaggedLogsToTowers = (): number => {
    let updatedAssetsCount = 0;
    setTowers((prev) =>
      prev.map((tower) => {
        const logsForTower = rawLogs.filter((l) => l.matchedTowerId === tower.id);
        if (logsForTower.length === 0) return tower;

        const nextAssets = tower.assets.map((asset) => {
          const matchedLog = logsForTower.find(
            (l) => l.matchedAssetId === asset.id || (l.arfcn === asset.arfcn && l.pci === asset.pci)
          );
          if (!matchedLog) return asset;
          updatedAssetsCount++;
          const op = operators.find(
            (o) => o.mcc === matchedLog.mcc && (o.mnc === matchedLog.mnc || Number(o.mnc) === Number(matchedLog.mnc))
          );
          const band = bands.find(
            (b) =>
              (!op || b.operatorId === op.id) &&
              matchedLog.arfcn >= b.arfcnMin &&
              matchedLog.arfcn <= b.arfcnMax
          );
          return {
            ...asset,
            operatorId: op?.id || asset.operatorId,
            rat: matchedLog.rat,
            band: band?.band || matchedLog.bandHint || asset.band,
            frequencyLabel: band?.frequencyLabel || asset.frequencyLabel,
            arfcn: matchedLog.arfcn,
            pci: matchedLog.pci,
            peakRsrp: Math.max(asset.peakRsrp, matchedLog.rsrp),
            auditStatus: 'Verified' as const,
          };
        });

        return recomputeTowerProgress({
          ...tower,
          lastAuditAt: 'Just now · Auto-Tagged RF Sync',
          assets: nextAssets,
        });
      })
    );
    return updatedAssetsCount;
  };

  const executeFullFusionPipeline = async (
    params: FullFusionParams
  ): Promise<FusionExecutionReport> => {
    const {
      targetTowerId,
      newTowerMeta,
      videoFile,
      srtPoints,
      srtFileName,
      rfLogsOverride,
      rfFileName,
      customSplat,
      timeDriftSec,
      datumM,
      onStageProgress,
    } = params;

    const pause = (ms: number) => new Promise((r) => window.setTimeout(r, ms));
    const activeRfPool = rfLogsOverride && rfLogsOverride.length > 0 ? rfLogsOverride : rawLogs;

    // Resolve or Create Target Tower Site
    let targetTower = towers.find((t) => t.id === targetTowerId);
    let isNewTower = false;

    if (!targetTower || targetTowerId === 'NEW_FROM_SCAN') {
      isNewTower = true;
      const gpsSamples =
        srtPoints.length > 0
          ? srtPoints
          : activeRfPool.map((l) => ({ lat: l.lat, lon: l.lon, altitudeMsl: l.altitude }));
      const avgLat =
        gpsSamples.length > 0
          ? gpsSamples.reduce((s, p) => s + p.lat, 0) / gpsSamples.length
          : -6.18;
      const avgLon =
        gpsSamples.length > 0
          ? gpsSamples.reduce((s, p) => s + p.lon, 0) / gpsSamples.length
          : 106.84;

      const maxAltMsl = gpsSamples.reduce((m, p) => Math.max(m, p.altitudeMsl), 60);
      const inferredH = Math.max(32, Math.min(110, Math.round(maxAltMsl - datumM)));
      const h = newTowerMeta?.heightMeters || inferredH;
      const newId = `tower-scan-${Date.now()}`;

      targetTower = {
        id: newId,
        code: newTowerMeta?.code.trim().toUpperCase() || `SCAN-${String(towers.length + 1).padStart(3, '0')}`,
        name: newTowerMeta?.name.trim() || `Scanned Site (${avgLat.toFixed(4)}, ${avgLon.toFixed(4)})`,
        region: newTowerMeta?.region.trim() || 'Field Scan Upload',
        address: `GPS ${avgLat.toFixed(5)}, ${avgLon.toFixed(5)} · Uploaded Drone Scan`,
        lat: Number(avgLat.toFixed(6)),
        lon: Number(avgLon.toFixed(6)),
        structureType: newTowerMeta?.structureType || 'SST 4-Leg',
        heightMeters: h,
        ringCount: Math.max(8, Math.round(h / 4)),
        groundElevationMsl: datumM,
        lastAuditAt: 'Processing...',
        opnameProgress: 0,
        rfVerifiedProgress: 0,
        summary: '3D Digital Twin generated from uploaded drone video, .SRT flight telemetry, and airborne RF scanner CSV.',
        thumbnailUrl: ASSET_IMAGES.droneOrbit,
        splatPreviewUrl: ASSET_IMAGES.tower3dgs,
        samMaskUrl: ASSET_IMAGES.samMask,
        rfHeatmapUrl: ASSET_IMAGES.rfHeatmap,
        assets: [],
        flightFrames: [],
      };
    }

    // Optional real Google Colab GPU FastAPI offload when enabled in Settings
    const colabUrl = pipelineConfig.colabBackendUrl?.trim().replace(/\/+$/, '');
    if (pipelineConfig.useColabBackend && colabUrl && !customSplat) {
      onStageProgress?.(0, `Uploading scan files to Colab GPU (${colabUrl})...`);
      const fd = new FormData();
      if (videoFile) fd.append('video', videoFile);
      if (srtPoints.length > 0) {
        const srtText = srtPoints
          .map(
            (p, idx) =>
              `${idx + 1}\n00:00:${String(Math.floor(p.startTimeSec)).padStart(2, '0')},000 --> 00:00:${String(
                Math.floor(p.endTimeSec)
              ).padStart(2, '0')},000\n${p.scanTimeIso} [latitude: ${p.lat}] [longitude: ${p.lon}] [rel_alt: ${
                p.relAltM ?? Math.max(8, p.altitudeMsl - datumM)
              } abs_alt: ${p.altitudeMsl}]${
                p.gimbalYawDeg !== undefined ? ` [gb_yaw: ${p.gimbalYawDeg}]` : ''
              }${
                p.gimbalPitchDeg !== undefined ? ` [gb_pitch: ${p.gimbalPitchDeg}]` : ''
              }${p.focalLenMm !== undefined ? ` [focal_len: ${p.focalLenMm}]` : ''}`
          )
          .join('\n\n');
        fd.append('srt', new Blob([srtText], { type: 'text/plain' }), srtFileName || 'flight.srt');
      }
      if (activeRfPool.length > 0) {
        fd.append(
          'rf_csv',
          new Blob([JSON.stringify(activeRfPool)], { type: 'application/json' }),
          rfFileName?.endsWith('.json') ? rfFileName : 'rf_logs.json'
        );
      }
      fd.append('tower_id', targetTower.id);
      fd.append('tower_name', targetTower.name);
      fd.append('tower_lat', String(targetTower.lat));
      fd.append('tower_lon', String(targetTower.lon));
      fd.append('height_meters', String(targetTower.heightMeters));
      fd.append('ring_count', String(targetTower.ringCount));
      fd.append('structure_type', targetTower.structureType);
      fd.append('time_drift_sec', String(timeDriftSec));
      fd.append('datum_m', String(datumM));
      fd.append('operators_json', JSON.stringify(operators));
      fd.append('bands_json', JSON.stringify(bands));

      onStageProgress?.(3, 'Running PyTorch 3DGS + OpenCV Optical Flow on Colab GPU...');
      const resp = await fetch(`${colabUrl}/api/fusion/process`, {
        method: 'POST',
        body: fd,
      });
      if (!resp.ok) {
        const msg = await resp.text().catch(() => resp.statusText);
        throw new Error(`Colab GPU Backend HTTP ${resp.status}: ${msg}`);
      }
      const data = await resp.json();
      onStageProgress?.(6, 'Persisting Colab 3DGS cloud & verified SAM assets...');

      const colabSplat: SplatPointCloud = {
        positions: new Float32Array(data.splat.positions),
        colors: new Float32Array(data.splat.colors),
        pointCount: Number(data.splat.pointCount),
        source: data.splat.source || 'video-3dgs',
        sourceName: data.splat.sourceName || videoFile?.name || 'Colab GPU 3DGS',
        generatedAt: data.splat.generatedAt || new Date().toISOString(),
      };

      const framePreviews: Record<number, string> = {};
      (data.flightFrames || []).forEach((f: { index: number; framePreviewUrl?: string }) => {
        if (f.framePreviewUrl) framePreviews[f.index] = f.framePreviewUrl;
      });

      const bundle: TowerMediaBundle = {
        towerId: targetTower.id,
        splat: colabSplat,
        framePreviews: Object.keys(framePreviews).length > 0 ? framePreviews : undefined,
        splatPreviewUrl: data.splatPreviewUrl,
        samMaskUrl: data.samMaskUrl,
        rfHeatmapUrl: data.rfHeatmapUrl,
        thumbnailUrl: data.thumbnailUrl || targetTower.thumbnailUrl,
      };
      setTowerMedia((prev) => ({
        ...prev,
        [targetTower!.id]: { ...prev[targetTower!.id], ...bundle },
      }));
      await saveTowerMedia(bundle);

      const colabAssets: TowerAsset[] = data.assets || [];
      const colabVerified = colabAssets.filter((a) => a.auditStatus === 'Verified').length;
      const verifiedPct = colabAssets.length > 0 ? Math.round((colabVerified / colabAssets.length) * 100) : 0;

      const updatedTower: TowerSite = {
        ...targetTower,
        groundElevationMsl: datumM,
        opnameProgress: Math.min(100, colabSplat.pointCount >= 1200 ? 99 : 90),
        rfVerifiedProgress: verifiedPct,
        lastAuditAt: `Colab GPU 3DGS Synced (${timeDriftSec >= 0 ? '+' : ''}${timeDriftSec.toFixed(1)}s Δt)`,
        splatPointCount: colabSplat.pointCount,
        videoSourceName: videoFile?.name || targetTower.videoSourceName,
        srtSourceName: srtFileName || targetTower.srtSourceName,
        rfCsvSourceName: rfFileName || targetTower.rfCsvSourceName,
        assets: colabAssets,
        flightFrames: data.flightFrames || [],
        summary: `${targetTower.structureType} digital twin reconstructed via Colab GPU with ${colabSplat.pointCount.toLocaleString()} 3DGS splats and ${colabAssets.length} SAM 3.1 assemblies.`,
      };

      if (isNewTower) {
        setTowers((prev) => [updatedTower, ...prev]);
      } else {
        setTowers((prev) => prev.map((t) => (t.id === updatedTower.id ? updatedTower : t)));
      }
      setSelectedTowerId(updatedTower.id);

      setPipelineConfig((prev) => ({
        ...prev,
        timeDriftOffsetSec: timeDriftSec,
        groundElevationDatumM: datumM,
        targetTowerId: updatedTower.id,
        lastFusionRunAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        lastMatchedCount: colabVerified,
        lastSplatCount: colabSplat.pointCount,
      }));

      return {
        ...(data.report as FusionExecutionReport),
        jobId: data.jobId,
        samMode: data.samMode || data.report?.samMode,
        gsplatMode: data.gsplatMode || data.report?.gsplatMode,
        rustfsBucket: data.rustfs?.bucket ?? null,
        rustfsSplatKey: data.rustfs?.splatKey ?? null,
        rustfsSplatUrl: data.rustfs?.splatPresignedUrl ?? null,
        rustfsPlyUrl: data.rustfs?.plyPresignedUrl ?? null,
        downloadSplatPath: data.downloadSplatPath ? `${colabUrl}${data.downloadSplatPath}` : undefined,
        downloadPlyPath: data.downloadPlyPath ? `${colabUrl}${data.downloadPlyPath}` : undefined,
      };
    }

    // Stage 0: Drone Video Keyframe & Sobel Edge Feature Extraction
    let videoFrames: ExtractedVideoFrame[] = [];
    if (videoFile) {
      onStageProgress?.(0, `Decoding ${videoFile.name} keyframes...`);
      videoFrames = await extractVideoFramesForSrt(videoFile, srtPoints, (pct) => {
        onStageProgress?.(0, `Extracting video frames (${pct}%)...`);
      });
    } else {
      onStageProgress?.(0, `Using ${srtPoints.length || targetTower.flightFrames.length} telemetry poses`);
      await pause(220);
    }

    // Stage 1: RF Scanner CSV Ingestion
    onStageProgress?.(1, `Validating ${activeRfPool.length} RF scanner records...`);
    await pause(220);

    // Stage 2: Time Drift (Δt) & MSL -> AGL Sync
    onStageProgress?.(2, `Aligning Δt ${timeDriftSec.toFixed(1)}s & datum ${datumM}m MSL...`);
    await pause(220);

    // Stage 3: 3D Gaussian Splatting Point-Cloud Reconstruction
    onStageProgress?.(3, 'Reconstructing volumetric 3DGS splat cloud...');
    const splat =
      customSplat ||
      generateReal3DGaussianSplat({
        srtPoints,
        videoFrames,
        towerLat: targetTower.lat,
        towerLon: targetTower.lon,
        heightMeters: targetTower.heightMeters,
        structureType: targetTower.structureType,
        datumM,
        sourceName: videoFile?.name || srtFileName || `${targetTower.code} 3DGS`,
      });
    await pause(240);

    // Stage 4: AI SAM 3.1 3D Object Segmentation
    onStageProgress?.(4, 'Running SAM 3.1 elevation & azimuth clustering...');
    await pause(240);

    // Stage 5: Boresight Raycast & Peak-RSRP Matcher
    onStageProgress?.(5, 'Matching boresight rays to MCC-MNC & ARFCN bands...');
    const fusion = runSam31AutoSegmentationAndFusion({
      tower: targetTower,
      srtPoints,
      rfLogs: activeRfPool,
      videoFrames,
      splat,
      timeDriftSec,
      datumM,
      operators,
      bands,
    });
    await pause(220);

    // Stage 6: Commit to IndexedDB Media Store + Verified Digital Twin State
    onStageProgress?.(6, 'Persisting 3DGS cloud & verified SAM assets...');
    const framePreviews: Record<number, string> = {};
    fusion.flightFrames.forEach((f) => {
      if (f.framePreviewUrl) framePreviews[f.index] = f.framePreviewUrl;
    });

    const bundle: TowerMediaBundle = {
      towerId: targetTower.id,
      splat,
      framePreviews: Object.keys(framePreviews).length > 0 ? framePreviews : undefined,
      splatPreviewUrl: fusion.splatPreviewUrl,
      samMaskUrl: fusion.samMaskUrl,
      rfHeatmapUrl: fusion.rfHeatmapUrl,
      thumbnailUrl: fusion.thumbnailUrl,
    };

    setTowerMedia((prev) => ({
      ...prev,
      [targetTower!.id]: { ...prev[targetTower!.id], ...bundle },
    }));
    await saveTowerMedia(bundle);

    const verifiedPct =
      fusion.assets.length > 0
        ? Math.round((fusion.report.verifiedAssetCount / fusion.assets.length) * 100)
        : 0;

    const updatedTower: TowerSite = {
      ...targetTower,
      groundElevationMsl: datumM,
      opnameProgress: Math.min(100, splat.pointCount >= 1200 ? 98 : 88),
      rfVerifiedProgress: verifiedPct,
      lastAuditAt: `3DGS + SAM 3.1 Synced (${timeDriftSec >= 0 ? '+' : ''}${timeDriftSec.toFixed(1)}s Δt)`,
      splatPointCount: splat.pointCount,
      videoSourceName: videoFile?.name || targetTower.videoSourceName,
      srtSourceName: srtFileName || targetTower.srtSourceName,
      rfCsvSourceName: rfFileName || targetTower.rfCsvSourceName,
      assets: fusion.assets,
      flightFrames: fusion.flightFrames,
      summary: `${targetTower.structureType} digital twin reconstructed with ${splat.pointCount.toLocaleString()} 3DGS splats and ${fusion.assets.length} SAM 3.1 segmented assemblies (${fusion.report.verifiedAssetCount} RF verified).`,
    };

    if (isNewTower) {
      setTowers((prev) => [updatedTower, ...prev]);
      setSelectedTowerId(updatedTower.id);
    } else {
      setTowers((prev) => prev.map((t) => (t.id === updatedTower.id ? updatedTower : t)));
      setSelectedTowerId(updatedTower.id);
    }

    setPipelineConfig((prev) => ({
      ...prev,
      timeDriftOffsetSec: timeDriftSec,
      groundElevationDatumM: datumM,
      targetTowerId: updatedTower.id,
      lastFusionRunAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      lastMatchedCount: fusion.report.verifiedAssetCount,
      lastSplatCount: splat.pointCount,
    }));

    return fusion.report;
  };

  const clearToEmptyWorkspace = () => {
    localStorage.removeItem(STORAGE_KEY);
    clearAllTowerMedia();
    setTowerMedia({});
    setTowers([]);
    setRawLogs([]);
    setSelectedTowerId('');
    setPipelineConfig((prev) => ({
      ...prev,
      timeDriftOffsetSec: 0,
      groundElevationDatumM: 6,
      targetTowerId: 'NEW_FROM_SCAN',
      lastFusionRunAt: null,
      lastMatchedCount: 0,
      lastSplatCount: 0,
    }));
  };

  const resetDemoData = () => {
    localStorage.removeItem(STORAGE_KEY);
    clearAllTowerMedia();
    setTowerMedia({});
    setTowers(INITIAL_TOWERS);
    setOperators(INITIAL_OPERATORS);
    setBands(INITIAL_BANDS);
    setRawLogs(INITIAL_RAW_LOGS);
    setSelectedTowerId(INITIAL_TOWERS[0].id);
    setPipelineConfig((prev) => ({
      ...prev,
      timeDriftOffsetSec: -1.5,
      groundElevationDatumM: 6,
      targetTowerId: INITIAL_TOWERS[0].id,
      lastFusionRunAt: null,
      lastMatchedCount: 0,
    }));
  };

  const exportWorkspaceBackup = () => {
    const compactTowers = towers.map((t) => ({
      ...t,
      flightFrames: t.flightFrames.map(({ framePreviewUrl: _omit, ...rest }) => rest),
    }));
    const payload = {
      exportedAt: new Date().toISOString(),
      profile,
      pipelineConfig,
      operators,
      bands,
      towers: compactTowers,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `aerotower_workspace_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <AeroTowerContext.Provider
      value={{
        route,
        navigate,
        pipelineTab,
        setPipelineTab,
        towers,
        selectedTowerId,
        setSelectedTowerId,
        selectedTower,
        operators,
        bands,
        rawLogs,
        setRawLogs,
        pipelineConfig,
        setPipelineConfig,
        towerMedia,
        saveTowerSplat,
        updateTowerAsset,
        addTower,
        deleteTower,
        addOperator,
        updateOperator,
        deleteOperator,
        addBand,
        updateBand,
        deleteBand,
        autoTagRawLogs,
        applyTaggedLogsToTowers,
        executeFullFusionPipeline,
        clearToEmptyWorkspace,
        resetDemoData,
        exportWorkspaceBackup,
        profile,
        setProfile,
        searchOpen,
        setSearchOpen,
      }}
    >
      {children}
    </AeroTowerContext.Provider>
  );
};

export function useAeroTower() {
  const ctx = useContext(AeroTowerContext);
  if (!ctx) throw new Error('useAeroTower must be used within AeroTowerProvider');
  return ctx;
}
