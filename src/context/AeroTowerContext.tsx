import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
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
  encodeSplatBinary,
  extractVideoFramesForSrt,
  generateReal3DGaussianSplat,
  haversineMeters,
  parsePointCloudFile,
  renderSplatPreviewImage,
  runSam31AutoSegmentationAndFusion,
} from '../utils/fusionEngine';
import {
  renderDataDrivenOrbitSvg,
  renderDataDrivenRfHeatmapSvg,
  renderDataDrivenSamSvg,
  renderDataDrivenSplatSvg,
} from '../utils/previewRenderer';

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
  isHydrated: boolean;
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
  updateTowerAsset: (towerId: string, assetId: string, patch: Partial<TowerAsset>) => void;
  addTower: (tower: TowerSite) => void;
  deleteTower: (id: string) => void;
  addOperator: (op: TelcoOperator) => void;
  updateOperator: (id: string, patch: Partial<TelcoOperator>) => void;
  deleteOperator: (id: string) => void;
  addBand: (band: FrequencyBand) => void;
  updateBand: (id: string, patch: Partial<FrequencyBand>) => void;
  deleteBand: (id: string) => void;
  autoTagRawLogs: (datumOffsetM?: number) => number;
  applyTaggedLogsToTowers: () => number;
  executeFullFusionPipeline: (params: FullFusionParams) => Promise<FusionExecutionReport>;
  syncFromColabBackend: (overrideUrl?: string) => Promise<number>;
  clearToEmptyWorkspace: () => Promise<void>;
  exportWorkspaceBackup: () => void;
  profile: WorkspaceProfile;
  setProfile: React.Dispatch<React.SetStateAction<WorkspaceProfile>>;
  searchOpen: boolean;
  setSearchOpen: (open: boolean) => void;
}

const DEFAULT_CONFIG: PipelineConfig = {
  timeDriftOffsetSec: -1.5,
  groundElevationDatumM: 6,
  targetTowerId: 'NEW_FROM_SCAN',
  lastFusionRunAt: null,
  lastMatchedCount: 0,
  lastSplatCount: 0,
  colabBackendUrl: '',
  useColabBackend: false,
};

const DEFAULT_PROFILE: WorkspaceProfile = {
  displayName: 'RF Lead',
  roleTitle: 'Airborne 3DGS & RF Engineer',
  unitCode: 'OPNAME-01',
};

const OPERATOR_PALETTE = ['#EF4444', '#F59E0B', '#0078D4', '#EC4899', '#10B981', '#8B5CF6'];

const AeroTowerContext = createContext<AeroTowerContextValue | null>(null);

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`API ${url} failed (${res.status}): ${text}`);
  }
  return (await res.json()) as T;
}

async function persistMediaToBackend(bundle: TowerMediaBundle): Promise<void> {
  const { towerId, splat, framePreviews, splatPreviewUrl, samMaskUrl, rfHeatmapUrl, thumbnailUrl } =
    bundle;

  if (splat) {
    const bin = encodeSplatBinary(splat);
    const params = new URLSearchParams({
      source: splat.source,
      sourceName: splat.sourceName,
      generatedAt: splat.generatedAt || new Date().toISOString(),
    });
    await fetch(`/api/towers/${encodeURIComponent(towerId)}/cloud.splat?${params.toString()}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: bin.buffer as ArrayBuffer,
    });
  }

  await apiJson(`/api/towers/${encodeURIComponent(towerId)}/media`, {
    method: 'POST',
    body: JSON.stringify({
      splatPointCount: splat?.pointCount,
      splatSource: splat?.source,
      splatSourceName: splat?.sourceName,
      splatGeneratedAt: splat?.generatedAt,
      splatPreviewUrl,
      samMaskUrl,
      rfHeatmapUrl,
      thumbnailUrl,
      framePreviews,
    }),
  });
}

export const AeroTowerProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [isHydrated, setIsHydrated] = useState(false);
  const [route, setRoute] = useState<AppRoute>('dashboard');
  const [pipelineTab, setPipelineTab] = useState<'logs' | 'pipeline'>('pipeline');
  const [towers, setTowers] = useState<TowerSite[]>([]);
  const [selectedTowerId, setSelectedTowerIdState] = useState<string>('');
  const [operators, setOperators] = useState<TelcoOperator[]>([]);
  const [bands, setBands] = useState<FrequencyBand[]>([]);
  const [rawLogs, setRawLogsState] = useState<RawRfLogEntry[]>([]);
  const [pipelineConfig, setPipelineConfigState] = useState<PipelineConfig>(DEFAULT_CONFIG);
  const [profile, setProfileState] = useState<WorkspaceProfile>(DEFAULT_PROFILE);
  const [towerMedia, setTowerMedia] = useState<Record<string, TowerMediaBundle>>({});
  const [searchOpen, setSearchOpen] = useState(false);

  const splatFetchInFlight = useRef<Set<string>>(new Set());
  const splatMetaIndex = useRef<Record<string, { hasSplatBinary?: boolean; splatSource?: SplatPointCloud['source']; splatSourceName?: string; splatGeneratedAt?: string; heightMeters?: number }>>({});

  const loadSplatFromBackend = useCallback(async (towerId: string, heightMeters = 60, sourceUrl?: string) => {
    if (!towerId || splatFetchInFlight.current.has(towerId)) return;
    splatFetchInFlight.current.add(towerId);
    try {
      const targetUrl = sourceUrl || `/api/towers/${encodeURIComponent(towerId)}/cloud.splat`;
      const res = await fetch(targetUrl);
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      const parsed = parsePointCloudFile(buf, `${towerId}.splat`, heightMeters);
      if (!parsed) return;
      const meta = splatMetaIndex.current[towerId];
      const splat: SplatPointCloud = {
        positions: parsed.positions,
        colors: parsed.colors,
        ...(parsed.scales ? { scales: parsed.scales } : {}),
        pointCount: parsed.positions.length / 3,
        source: meta?.splatSource || 'photogrammetry',
        sourceName: meta?.splatSourceName || `${towerId}.splat`,
        generatedAt: meta?.splatGeneratedAt || '',
      };
      setTowerMedia((prev) => ({
        ...prev,
        [towerId]: {
          ...prev[towerId],
          towerId,
          splat,
        },
      }));
    } catch {
      // ignore fetch abort
    } finally {
      splatFetchInFlight.current.delete(towerId);
    }
  }, []);

  const syncFromColabBackend = useCallback(
    async (overrideUrl?: string): Promise<number> => {
      const baseUrl = (overrideUrl ?? pipelineConfig.colabBackendUrl ?? '').trim().replace(/\/+$/, '');
      if (!baseUrl) return 0;

      const res = await fetch(`${baseUrl}/api/towers`);
      if (!res.ok) {
        throw new Error(`Colab backend /api/towers HTTP ${res.status}`);
      }
      const payload = (await res.json()) as {
        towers?: Array<
          TowerSite & {
            previews?: { splatPreviewUrl?: string; samMaskUrl?: string; rfHeatmapUrl?: string };
            downloadSplatPath?: string;
          }
        >;
      };
      const remoteTowers = payload.towers || [];
      if (remoteTowers.length === 0) return 0;

      const normalized: TowerSite[] = [];
      for (const rt of remoteTowers) {
        const previews = rt.previews || {};
        const t: TowerSite = {
          id: rt.id,
          code: rt.code,
          name: rt.name,
          region: rt.region,
          address: rt.address,
          lat: Number(rt.lat),
          lon: Number(rt.lon),
          structureType: rt.structureType,
          heightMeters: Number(rt.heightMeters),
          ringCount: Number(rt.ringCount),
          groundElevationMsl: Number(rt.groundElevationMsl || 6),
          lastAuditAt: rt.lastAuditAt,
          opnameProgress: Number(rt.opnameProgress || 0),
          rfVerifiedProgress: Number(rt.rfVerifiedProgress || 0),
          summary: rt.summary || '',
          thumbnailUrl: rt.thumbnailUrl || renderDataDrivenOrbitSvg(rt, operators),
          splatPreviewUrl: previews.splatPreviewUrl || rt.splatPreviewUrl || renderDataDrivenSplatSvg(rt, operators),
          samMaskUrl: previews.samMaskUrl || rt.samMaskUrl || renderDataDrivenSamSvg(rt, operators),
          rfHeatmapUrl: previews.rfHeatmapUrl || rt.rfHeatmapUrl || renderDataDrivenRfHeatmapSvg(rt),
          splatPointCount: Number(rt.splatPointCount || 0),
          assets: rt.assets || [],
          flightFrames: rt.flightFrames || [],
        };
        normalized.push(t);

        await apiJson('/api/towers', { method: 'POST', body: JSON.stringify(t) }).catch(() => undefined);
        const mediaBundle: TowerMediaBundle = {
          towerId: t.id,
          splatPreviewUrl: t.splatPreviewUrl,
          samMaskUrl: t.samMaskUrl,
          rfHeatmapUrl: t.rfHeatmapUrl,
          thumbnailUrl: t.thumbnailUrl,
        };
        setTowerMedia((prev) => ({
          ...prev,
          [t.id]: { ...prev[t.id], ...mediaBundle },
        }));
        await persistMediaToBackend(mediaBundle).catch(() => undefined);

        if (rt.downloadSplatPath) {
          void loadSplatFromBackend(t.id, t.heightMeters, `${baseUrl}${rt.downloadSplatPath}`);
        }
      }

      setTowers((prev) => {
        const map = new Map<string, TowerSite>();
        normalized.forEach((nt) => map.set(nt.id, nt));
        prev.forEach((pt) => {
          if (!map.has(pt.id)) map.set(pt.id, pt);
        });
        return Array.from(map.values());
      });
      setSelectedTowerIdState((prev) => prev || normalized[0]?.id || '');
      return normalized.length;
    },
    [pipelineConfig.colabBackendUrl, operators, loadSplatFromBackend]
  );

  // Hydrate ALL workspace state strictly from backend SQLite on startup
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const data = await apiJson<{
          towers: TowerSite[];
          operators: TelcoOperator[];
          bands: FrequencyBand[];
          rawLogs: RawRfLogEntry[];
          mediaMeta: Record<
            string,
            TowerMediaBundle & {
              hasSplatBinary?: boolean;
              splatSource?: SplatPointCloud['source'];
              splatSourceName?: string;
              splatGeneratedAt?: string;
            }
          >;
          selectedTowerId: string;
          pipelineConfig: PipelineConfig;
          profile: WorkspaceProfile;
        }>('/api/bootstrap');

        if (!active) return;
        setTowers(data.towers || []);
        setOperators(data.operators || []);
        setBands(data.bands || []);
        setRawLogsState(data.rawLogs || []);
        setPipelineConfigState(data.pipelineConfig || DEFAULT_CONFIG);
        setProfileState(data.profile || DEFAULT_PROFILE);

        const initialTowerId =
          data.selectedTowerId && data.towers.some((t) => t.id === data.selectedTowerId)
            ? data.selectedTowerId
            : data.towers[0]?.id || '';
        setSelectedTowerIdState(initialTowerId);

        const bundles: Record<string, TowerMediaBundle> = {};
        Object.entries(data.mediaMeta || {}).forEach(([tid, meta]) => {
          splatMetaIndex.current[tid] = meta;
          bundles[tid] = {
            towerId: tid,
            splatPreviewUrl: meta.splatPreviewUrl,
            samMaskUrl: meta.samMaskUrl,
            rfHeatmapUrl: meta.rfHeatmapUrl,
            thumbnailUrl: meta.thumbnailUrl,
            framePreviews: meta.framePreviews,
          };
        });
        setTowerMedia(bundles);

        // If Colab backend offload is configured in SQLite settings, sync remote Colab DB too
        if (data.pipelineConfig?.useColabBackend && data.pipelineConfig?.colabBackendUrl) {
          void syncFromColabBackend(data.pipelineConfig.colabBackendUrl).catch(() => undefined);
        }
      } catch {
        // Backend unreachable
      } finally {
        if (active) setIsHydrated(true);
      }
    })();

    return () => {
      active = false;
    };
  }, []);

  const selectedTower = useMemo(
    () => towers.find((t) => t.id === selectedTowerId) || towers[0] || null,
    [towers, selectedTowerId]
  );

  // Lazily stream binary .splat from backend disk when user selects a tower that has one
  useEffect(() => {
    if (!selectedTower) return;
    const tid = selectedTower.id;
    const meta = splatMetaIndex.current[tid];
    if (meta?.hasSplatBinary && !towerMedia[tid]?.splat) {
      void loadSplatFromBackend(tid, selectedTower.heightMeters);
    }
  }, [selectedTower?.id, selectedTower?.heightMeters, towerMedia, loadSplatFromBackend]);

  const persistConfig = useCallback(
    (patch: {
      selectedTowerId?: string;
      pipelineConfig?: PipelineConfig;
      profile?: WorkspaceProfile;
    }) => {
      void apiJson('/api/config', {
        method: 'PUT',
        body: JSON.stringify(patch),
      }).catch(() => undefined);
    },
    []
  );

  const setSelectedTowerId = useCallback(
    (id: string) => {
      setSelectedTowerIdState(id);
      persistConfig({ selectedTowerId: id });
    },
    [persistConfig]
  );

  const setPipelineConfig: React.Dispatch<React.SetStateAction<PipelineConfig>> = useCallback(
    (updater) => {
      setPipelineConfigState((prev) => {
        const next = typeof updater === 'function' ? updater(prev) : updater;
        persistConfig({ pipelineConfig: next });
        return next;
      });
    },
    [persistConfig]
  );

  const setProfile: React.Dispatch<React.SetStateAction<WorkspaceProfile>> = useCallback(
    (updater) => {
      setProfileState((prev) => {
        const next = typeof updater === 'function' ? updater(prev) : updater;
        persistConfig({ profile: next });
        return next;
      });
    },
    [persistConfig]
  );

  const setRawLogs: React.Dispatch<React.SetStateAction<RawRfLogEntry[]>> = useCallback(
    (updater) => {
      setRawLogsState((prev) => {
        const next = typeof updater === 'function' ? updater(prev) : updater;
        void apiJson('/api/rf-logs', {
          method: 'PUT',
          body: JSON.stringify({ rawLogs: next }),
        }).catch(() => undefined);
        return next;
      });
    },
    []
  );

  const syncTowerToActiveBackends = useCallback(
    (tower: TowerSite) => {
      void apiJson('/api/towers', {
        method: 'POST',
        body: JSON.stringify(tower),
      }).catch(() => undefined);

      const colabUrl = pipelineConfig.colabBackendUrl?.trim().replace(/\/+$/, '');
      if (pipelineConfig.useColabBackend && colabUrl) {
        void fetch(`${colabUrl}/api/towers`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(tower),
        }).catch(() => undefined);
      }
    },
    [pipelineConfig.useColabBackend, pipelineConfig.colabBackendUrl]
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
      return { ...tower, rfVerifiedProgress: 0 };
    }
    const verifiedCount = tower.assets.filter((a) => a.auditStatus === 'Verified').length;
    return {
      ...tower,
      rfVerifiedProgress: Math.round((verifiedCount / total) * 100),
    };
  };

  const updateTowerAsset = (towerId: string, assetId: string, patch: Partial<TowerAsset>) => {
    setTowers((prev) =>
      prev.map((t) => {
        if (t.id !== towerId) return t;
        const updatedAssets = t.assets.map((a) => (a.id === assetId ? { ...a, ...patch } : a));
        const nextTower = recomputeTowerProgress({ ...t, assets: updatedAssets });
        syncTowerToActiveBackends(nextTower);
        return nextTower;
      })
    );
  };

  const addTower = (tower: TowerSite) => {
    setTowers((prev) => [tower, ...prev]);
    setSelectedTowerId(tower.id);
    syncTowerToActiveBackends(tower);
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
    void fetch(`/api/towers/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => undefined);
    const colabUrl = pipelineConfig.colabBackendUrl?.trim().replace(/\/+$/, '');
    if (pipelineConfig.useColabBackend && colabUrl) {
      void fetch(`${colabUrl}/api/towers/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(
        () => undefined
      );
    }
  };

  const addOperator = (op: TelcoOperator) => {
    setOperators((prev) => [...prev, op]);
    void apiJson('/api/operators', { method: 'POST', body: JSON.stringify(op) }).catch(() => undefined);
  };

  const updateOperator = (id: string, patch: Partial<TelcoOperator>) => {
    setOperators((prev) =>
      prev.map((o) => {
        if (o.id !== id) return o;
        const updated = { ...o, ...patch };
        void apiJson('/api/operators', { method: 'POST', body: JSON.stringify(updated) }).catch(
          () => undefined
        );
        return updated;
      })
    );
  };

  const deleteOperator = (id: string) => {
    setOperators((prev) => prev.filter((o) => o.id !== id));
    setBands((prev) => prev.filter((b) => b.operatorId !== id));
    void fetch(`/api/operators/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => undefined);
  };

  const addBand = (band: FrequencyBand) => {
    setBands((prev) => [...prev, band]);
    void apiJson('/api/bands', { method: 'POST', body: JSON.stringify(band) }).catch(() => undefined);
  };

  const updateBand = (id: string, patch: Partial<FrequencyBand>) => {
    setBands((prev) =>
      prev.map((b) => {
        if (b.id !== id) return b;
        const updated = { ...b, ...patch };
        void apiJson('/api/bands', { method: 'POST', body: JSON.stringify(updated) }).catch(
          () => undefined
        );
        return updated;
      })
    );
  };

  const deleteBand = (id: string) => {
    setBands((prev) => prev.filter((b) => b.id !== id));
    void fetch(`/api/bands/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => undefined);
  };

  // Auto-discover operators & bands from real uploaded RF CSV telemetry so a clean SQLite DB needs zero manual pre-seeding
  const ensureOperatorsAndBandsFromLogs = (logs: RawRfLogEntry[]) => {
    let nextOps = [...operators];
    let nextBands = [...bands];

    logs.forEach((log) => {
      const mcc = String(log.mcc || '').trim();
      const mnc = String(log.mnc || '').trim();
      if (!mcc || !mnc) return;

      let op = nextOps.find(
        (o) => o.mcc === mcc && (o.mnc === mnc || Number(o.mnc) === Number(mnc))
      );
      if (!op) {
        const name = log.operator_name?.trim() || `Carrier ${mcc}-${mnc}`;
        op = {
          id: `op-${mcc}-${mnc}`,
          name,
          mcc,
          mnc,
          color: OPERATOR_PALETTE[nextOps.length % OPERATOR_PALETTE.length],
          shortCode: name.slice(0, 4).toUpperCase(),
        };
        nextOps.push(op);
        void apiJson('/api/operators', { method: 'POST', body: JSON.stringify(op) }).catch(() => undefined);
      }

      const bandHit = nextBands.find(
        (b) => b.operatorId === op!.id && log.arfcn >= b.arfcnMin && log.arfcn <= b.arfcnMax
      );
      if (!bandHit && log.arfcn > 0) {
        const bandName = log.bandHint || (log.rat === '5G NR' ? 'n40' : 'B3');
        const freqLabel = log.freq || (log.rat === '5G NR' ? '2300 MHz' : '1800 MHz');
        const span = log.rat === '5G NR' ? 5000 : 150;
        const newBand: FrequencyBand = {
          id: `band-${op.id}-${bandName}-${log.rat.replace(/\s+/g, '')}`,
          operatorId: op.id,
          rat: log.rat,
          band: bandName,
          frequencyLabel: freqLabel,
          arfcnMin: Math.max(0, log.arfcn - span),
          arfcnMax: log.arfcn + span,
          bandwidthMhz: log.rat === '5G NR' ? 30 : 20,
          spectrumOffsetPct: (nextBands.length * 14) % 80,
          spectrumWidthPct: 14,
        };
        nextBands.push(newBand);
        void apiJson('/api/bands', { method: 'POST', body: JSON.stringify(newBand) }).catch(() => undefined);
      }
    });

    if (nextOps.length !== operators.length) setOperators(nextOps);
    if (nextBands.length !== bands.length) setBands(nextBands);
    return { nextOps, nextBands };
  };

  const saveTowerSplat = async (towerId: string, splat: SplatPointCloud) => {
    const target = towers.find((t) => t.id === towerId);
    const previewUrl = renderSplatPreviewImage(splat, target?.heightMeters || 64);

    const bundle: TowerMediaBundle = {
      towerId,
      splat,
      splatPreviewUrl: previewUrl,
    };

    splatMetaIndex.current[towerId] = {
      hasSplatBinary: true,
      splatSource: splat.source,
      splatSourceName: splat.sourceName,
      splatGeneratedAt: splat.generatedAt,
      heightMeters: target?.heightMeters,
    };

    setTowerMedia((prev) => ({
      ...prev,
      [towerId]: { ...prev[towerId], ...bundle },
    }));
    await persistMediaToBackend(bundle);

    setTowers((prev) =>
      prev.map((t) => {
        if (t.id !== towerId) return t;
        const nextTower: TowerSite = {
          ...t,
          splatPointCount: splat.pointCount,
          splatPreviewUrl: previewUrl,
          opnameProgress: Math.max(t.opnameProgress, 96),
          lastAuditAt: `3DGS Cloud Loaded (${splat.pointCount.toLocaleString()} splats)`,
        };
        syncTowerToActiveBackends(nextTower);
        return nextTower;
      })
    );
  };

  const autoTagRawLogs = (datumOffsetM?: number): number => {
    const { nextOps, nextBands } = ensureOperatorsAndBandsFromLogs(rawLogs);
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

      const decodedOp = nextOps.find(
        (o) => o.mcc === log.mcc && (o.mnc === log.mnc || Number(o.mnc) === Number(log.mnc))
      );
      const decodedBand = nextBands.find(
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
            (o) =>
              o.mcc === matchedLog.mcc &&
              (o.mnc === matchedLog.mnc || Number(o.mnc) === Number(matchedLog.mnc))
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

        const nextTower = recomputeTowerProgress({
          ...tower,
          lastAuditAt: 'Just now · Auto-Tagged RF Sync',
          assets: nextAssets,
        });
        syncTowerToActiveBackends(nextTower);
        return nextTower;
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
    const { nextOps, nextBands } = ensureOperatorsAndBandsFromLogs(activeRfPool);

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

      const stubTower = {
        id: newId,
        code:
          newTowerMeta?.code.trim().toUpperCase() ||
          `SCAN-${String(towers.length + 1).padStart(3, '0')}`,
        name:
          newTowerMeta?.name.trim() || `Scanned Site (${avgLat.toFixed(4)}, ${avgLon.toFixed(4)})`,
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
        summary:
          '3D Digital Twin generated from uploaded drone video, .SRT flight telemetry, and airborne RF scanner CSV.',
        assets: [] as TowerAsset[],
        flightFrames: [] as TowerSite['flightFrames'],
      };

      targetTower = {
        ...stubTower,
        thumbnailUrl: renderDataDrivenOrbitSvg(stubTower, nextOps),
        splatPreviewUrl: renderDataDrivenSplatSvg(stubTower, nextOps),
        samMaskUrl: renderDataDrivenSamSvg(stubTower, nextOps),
        rfHeatmapUrl: renderDataDrivenRfHeatmapSvg(stubTower),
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
      fd.append('tower_code', targetTower.code);
      fd.append('tower_region', targetTower.region);
      fd.append('tower_address', targetTower.address);
      fd.append('tower_lat', String(targetTower.lat));
      fd.append('tower_lon', String(targetTower.lon));
      fd.append('height_meters', String(targetTower.heightMeters));
      fd.append('ring_count', String(targetTower.ringCount));
      fd.append('structure_type', targetTower.structureType);
      fd.append('time_drift_sec', String(timeDriftSec));
      fd.append('datum_m', String(datumM));
      fd.append('operators_json', JSON.stringify(nextOps));
      fd.append('bands_json', JSON.stringify(nextBands));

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
      onStageProgress?.(6, 'Persisting Colab 3DGS cloud & verified SAM assets to backend DB...');

      const colabSplat: SplatPointCloud = {
        positions: new Float32Array(data.splat.positions),
        colors: new Float32Array(data.splat.colors),
        ...(Array.isArray(data.splat.scales)
          ? { scales: new Float32Array(data.splat.scales) }
          : {}),
        pointCount: Number(data.splat.pointCount),
        source: data.splat.source || 'video-3dgs',
        sourceName: data.splat.sourceName || videoFile?.name || 'Colab GPU 3DGS',
        generatedAt: data.splat.generatedAt || new Date().toISOString(),
      };

      const framePreviews: Record<number, string> = {};
      (data.flightFrames || []).forEach((f: { index: number; framePreviewUrl?: string }) => {
        if (f.framePreviewUrl) framePreviews[f.index] = f.framePreviewUrl;
      });

      const colabAssets: TowerAsset[] = data.assets || [];
      const colabVerified = colabAssets.filter((a) => a.auditStatus === 'Verified').length;
      const verifiedPct =
        colabAssets.length > 0 ? Math.round((colabVerified / colabAssets.length) * 100) : 0;

      const updatedBase: TowerSite = {
        ...targetTower,
        id: data.towerId || targetTower.id,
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

      const resolvedThumb = data.thumbnailUrl || renderDataDrivenOrbitSvg(updatedBase, nextOps);
      const updatedTower: TowerSite = {
        ...updatedBase,
        thumbnailUrl: resolvedThumb,
        splatPreviewUrl: data.splatPreviewUrl,
        samMaskUrl: data.samMaskUrl,
        rfHeatmapUrl: data.rfHeatmapUrl,
      };

      const bundle: TowerMediaBundle = {
        towerId: updatedTower.id,
        splat: colabSplat,
        framePreviews: Object.keys(framePreviews).length > 0 ? framePreviews : undefined,
        splatPreviewUrl: data.splatPreviewUrl,
        samMaskUrl: data.samMaskUrl,
        rfHeatmapUrl: data.rfHeatmapUrl,
        thumbnailUrl: resolvedThumb,
      };

      splatMetaIndex.current[updatedTower.id] = {
        hasSplatBinary: true,
        splatSource: colabSplat.source,
        splatSourceName: colabSplat.sourceName,
        splatGeneratedAt: colabSplat.generatedAt,
        heightMeters: updatedTower.heightMeters,
      };

      setTowerMedia((prev) => ({
        ...prev,
        [updatedTower.id]: { ...prev[updatedTower.id], ...bundle },
      }));

      await Promise.all([
        apiJson('/api/towers', { method: 'POST', body: JSON.stringify(updatedTower) }),
        persistMediaToBackend(bundle),
      ]);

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

    // Standard full-stack pipeline (extract video keyframes + 3DGS + SAM clustering + backend SQLite persistence)
    let videoFrames: ExtractedVideoFrame[] = [];
    if (videoFile) {
      onStageProgress?.(0, `Decoding ${videoFile.name} keyframes...`);
      videoFrames = await extractVideoFramesForSrt(videoFile, srtPoints, (pct) => {
        onStageProgress?.(0, `Extracting video frames (${pct}%)...`);
      });
    } else {
      onStageProgress?.(0, `Using ${srtPoints.length || targetTower.flightFrames.length} telemetry poses`);
      await pause(180);
    }

    onStageProgress?.(1, `Validating ${activeRfPool.length} RF scanner records...`);
    await pause(180);

    onStageProgress?.(2, `Aligning Δt ${timeDriftSec.toFixed(1)}s & datum ${datumM}m MSL...`);
    await pause(180);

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
    await pause(180);

    onStageProgress?.(4, 'Running SAM 3.1 elevation & azimuth clustering...');
    await pause(180);

    onStageProgress?.(5, 'Matching boresight rays to MCC-MNC & ARFCN bands...');
    const fusion = runSam31AutoSegmentationAndFusion({
      tower: targetTower,
      srtPoints,
      rfLogs: activeRfPool,
      videoFrames,
      splat,
      timeDriftSec,
      datumM,
      operators: nextOps,
      bands: nextBands,
    });
    await pause(160);

    onStageProgress?.(6, 'Persisting 3DGS cloud & verified SAM assets to backend SQLite...');
    const framePreviews: Record<number, string> = {};
    fusion.flightFrames.forEach((f) => {
      if (f.framePreviewUrl) framePreviews[f.index] = f.framePreviewUrl;
    });

    const verifiedPct =
      fusion.assets.length > 0
        ? Math.round((fusion.report.verifiedAssetCount / fusion.assets.length) * 100)
        : 0;

    const updatedBase: TowerSite = {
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

    const resolvedThumb = fusion.thumbnailUrl || renderDataDrivenOrbitSvg(updatedBase, nextOps);
    const updatedTower: TowerSite = {
      ...updatedBase,
      thumbnailUrl: resolvedThumb,
      splatPreviewUrl: fusion.splatPreviewUrl,
      samMaskUrl: fusion.samMaskUrl,
      rfHeatmapUrl: fusion.rfHeatmapUrl,
    };

    const bundle: TowerMediaBundle = {
      towerId: updatedTower.id,
      splat,
      framePreviews: Object.keys(framePreviews).length > 0 ? framePreviews : undefined,
      splatPreviewUrl: fusion.splatPreviewUrl,
      samMaskUrl: fusion.samMaskUrl,
      rfHeatmapUrl: fusion.rfHeatmapUrl,
      thumbnailUrl: resolvedThumb,
    };

    splatMetaIndex.current[updatedTower.id] = {
      hasSplatBinary: true,
      splatSource: splat.source,
      splatSourceName: splat.sourceName,
      splatGeneratedAt: splat.generatedAt,
      heightMeters: updatedTower.heightMeters,
    };

    setTowerMedia((prev) => ({
      ...prev,
      [updatedTower.id]: { ...prev[updatedTower.id], ...bundle },
    }));

    await Promise.all([
      apiJson('/api/towers', { method: 'POST', body: JSON.stringify(updatedTower) }),
      persistMediaToBackend(bundle),
    ]);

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
      lastMatchedCount: fusion.report.verifiedAssetCount,
      lastSplatCount: splat.pointCount,
    }));

    return fusion.report;
  };

  const clearToEmptyWorkspace = async () => {
    await apiJson('/api/workspace/clear', { method: 'POST' });
    splatMetaIndex.current = {};
    setTowerMedia({});
    setTowers([]);
    setOperators([]);
    setBands([]);
    setRawLogsState([]);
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
        isHydrated,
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
        syncFromColabBackend,
        clearToEmptyWorkspace,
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
