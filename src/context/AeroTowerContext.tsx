import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import {
  AppRoute,
  AuditSnapshot,
  AuthStatus,
  ColabLogEntry,
  FrequencyBand,
  FusionExecutionReport,
  PipelineConfig,
  RawRfLogEntry,
  SplatPointCloud,
  SrtTelemetryPoint,
  StorageStatus,
  StructureType,
  TelcoOperator,
  TowerAsset,
  TowerMediaBundle,
  TowerSite,
  WorkspaceProfile,
} from '../types/aerotower';
import {
  DEFAULT_MAX_VIDEO_UPLOAD_MB,
  ExtractedVideoFrame,
  encodeSplatBinary,
  extractVideoFramesForSrt,
  generateReal3DGaussianSplat,
  haversineMeters,
  parsePointCloudFile,
  renderSplatPreviewImage,
  runSam31AutoSegmentationAndFusion,
  validateVideoUploadFile,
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
  signal?: AbortSignal;
  onUploadProgress?: (pct: number) => void;
  onJobCreated?: (jobId: string) => void;
  onStageProgress?: (stepIndex: number, detail: string) => void;
}

interface AeroTowerContextValue {
  isHydrated: boolean;
  route: AppRoute;
  navigate: (
    route: AppRoute,
    options?: { towerId?: string; assetId?: string; pipelineTab?: 'logs' | 'pipeline' }
  ) => void;
  pendingFocusAssetId: string | null;
  clearPendingFocusAsset: () => void;
  mutationError: string | null;
  clearMutationError: () => void;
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
  cancelColabFusionJob: (jobId: string) => Promise<void>;
  syncFromColabBackend: (overrideUrl?: string) => Promise<number>;
  clearToEmptyWorkspace: () => Promise<void>;
  exportWorkspaceBackup: () => void;
  profile: WorkspaceProfile;
  setProfile: React.Dispatch<React.SetStateAction<WorkspaceProfile>>;
  searchOpen: boolean;
  setSearchOpen: (open: boolean) => void;
  // Auth, Storage & Multi-Survey Snapshots
  authStatus: AuthStatus;
  authModalOpen: boolean;
  setAuthModalOpen: (open: boolean) => void;
  claimWorkspacePasscode: (passcode: string) => Promise<void>;
  loginWorkspacePasscode: (passcode: string) => Promise<void>;
  logoutWorkspaceSession: () => Promise<void>;
  storageStatus: StorageStatus | null;
  refreshStorageStatus: () => Promise<void>;
  maxVideoUploadMb: number;
  colabApiToken: string;
  setColabApiToken: (token: string) => void;
  auditSnapshots: Record<string, AuditSnapshot[]>;
  loadSnapshotsForTower: (towerId: string) => Promise<AuditSnapshot[]>;
  createAuditSnapshot: (towerId: string, sourceLabel?: string) => Promise<AuditSnapshot | null>;
  deleteAuditSnapshot: (towerId: string, snapshotId: string) => Promise<void>;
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

const DEFAULT_AUTH_STATUS: AuthStatus = {
  authRequired: false,
  claimed: false,
  envConfigured: false,
  authenticated: true,
};

const OPERATOR_PALETTE = ['#EF4444', '#F59E0B', '#0078D4', '#EC4899', '#10B981', '#8B5CF6'];

const AeroTowerContext = createContext<AeroTowerContextValue | null>(null);

// In-memory session Bearer token (never persisted to localStorage / sessionStorage)
let _sessionBearerToken: string | null = null;
let _onUnauthorizedCallback: (() => void) | null = null;

function buildAuthHeaders(extra?: HeadersInit): Record<string, string> {
  const merged: Record<string, string> = {};
  if (extra) {
    if (extra instanceof Headers) {
      extra.forEach((v, k) => {
        merged[k] = v;
      });
    } else if (Array.isArray(extra)) {
      extra.forEach(([k, v]) => {
        merged[k] = v;
      });
    } else {
      Object.assign(merged, extra);
    }
  }
  if (_sessionBearerToken) {
    merged.Authorization = `Bearer ${_sessionBearerToken}`;
  }
  return merged;
}

async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(url, {
    ...init,
    headers: buildAuthHeaders(init?.headers),
  });
  if (res.status === 401 && _onUnauthorizedCallback) {
    _onUnauthorizedCallback();
  }
  return res;
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await apiFetch(url, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`API ${url} failed (${res.status}): ${text}`);
  }
  return (await res.json()) as T;
}

function dataUrlToBlob(dataUrl: string): Blob | null {
  const commaIdx = dataUrl.indexOf(',');
  if (commaIdx === -1) return null;
  const header = dataUrl.slice(0, commaIdx);
  const b64 = dataUrl.slice(commaIdx + 1);
  const mimeMatch = header.match(/data:([^;]+)/);
  const mime = mimeMatch ? mimeMatch[1] : 'image/jpeg';
  const binStr = atob(b64);
  const arr = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) {
    arr[i] = binStr.charCodeAt(i);
  }
  return new Blob([arr], { type: mime });
}

function uploadFormDataWithProgress(
  url: string,
  body: FormData,
  headers: Record<string, string>,
  onProgress?: (pct: number) => void,
  signal?: AbortSignal
): Promise<{ status: number; ok: boolean; text: string }> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Pipeline cancelled by operator.', 'AbortError'));
      return;
    }

    const xhr = new XMLHttpRequest();
    xhr.open('POST', url, true);
    xhr.timeout = 0;
    Object.entries(headers).forEach(([k, v]) => {
      if (v) xhr.setRequestHeader(k, v);
    });

    const onAbort = () => {
      xhr.abort();
      reject(new DOMException('Pipeline cancelled by operator.', 'AbortError'));
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        const pct = Math.min(100, Math.max(0, Math.round((ev.loaded / Math.max(1, ev.total)) * 100)));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      if (signal) signal.removeEventListener('abort', onAbort);
      resolve({
        status: xhr.status,
        ok: xhr.status >= 200 && xhr.status < 300,
        text: xhr.responseText || '',
      });
    };

    xhr.onerror = () => {
      if (signal) signal.removeEventListener('abort', onAbort);
      reject(new Error(`Network error uploading to ${url}`));
    };

    xhr.onabort = () => {
      if (signal) signal.removeEventListener('abort', onAbort);
      reject(new DOMException('Pipeline cancelled by operator.', 'AbortError'));
    };

    xhr.send(body);
  });
}

function toCompactTowerPayload(tower: TowerSite): TowerSite {
  const compactFrames = (tower.flightFrames || []).map((f) => {
    if (typeof f.framePreviewUrl === 'string' && f.framePreviewUrl.startsWith('data:')) {
      const { framePreviewUrl: _omit, ...rest } = f;
      return rest;
    }
    return f;
  });
  return {
    ...tower,
    flightFrames: compactFrames,
  };
}

async function persistMediaToBackend(
  bundle: TowerMediaBundle,
  videoFile?: File | null,
  onUploadProgress?: (pct: number) => void,
  signal?: AbortSignal,
  rustfsVideoKey?: string
): Promise<Record<string, string> | undefined> {
  const { towerId, splat, framePreviews, splatPreviewUrl, samMaskUrl, rfHeatmapUrl, thumbnailUrl } =
    bundle;

  let uploadedFrameUrls: Record<string, string> | undefined;

  // Stream video + .splat + deduplicated JPEG keyframes via multipart/form-data
  const fd = new FormData();
  let hasMultipart = false;

  if (videoFile && !rustfsVideoKey) {
    fd.append('video', videoFile, videoFile.name);
    hasMultipart = true;
  }
  if (splat) {
    const bin = encodeSplatBinary(splat);
    fd.append(
      'splat',
      new Blob([bin.buffer as ArrayBuffer], { type: 'application/octet-stream' }),
      `${towerId}.splat`
    );
    hasMultipart = true;
  }

  // Deduplicate shared keyframe data URLs (e.g. 1,235 SRT poses referencing 40 unique keyframes)
  const uniqueDataUrlToRepIdx = new Map<string, number>();
  const frameAliases = new Map<string, number>();
  const frameIndices: number[] = [];

  Object.entries(framePreviews || {}).forEach(([idxStr, url]) => {
    if (typeof url !== 'string' || !url.startsWith('data:image/')) return;
    let repIdx = uniqueDataUrlToRepIdx.get(url);
    if (repIdx === undefined) {
      if (uniqueDataUrlToRepIdx.size >= 64) return;
      const blob = dataUrlToBlob(url);
      if (!blob) return;
      repIdx = Number.isFinite(Number(idxStr)) ? Number(idxStr) : uniqueDataUrlToRepIdx.size;
      uniqueDataUrlToRepIdx.set(url, repIdx);
      fd.append('frames', blob, `frame_${repIdx}.jpg`);
      frameIndices.push(repIdx);
      hasMultipart = true;
    }
    frameAliases.set(idxStr, repIdx);
  });

  if (frameIndices.length > 0) {
    fd.append('frameIndices', JSON.stringify(frameIndices));
  }

  if (hasMultipart) {
    const upRes = await uploadFormDataWithProgress(
      `/api/towers/${encodeURIComponent(towerId)}/media-upload`,
      fd,
      buildAuthHeaders(),
      onUploadProgress,
      signal
    );
    if (upRes.status === 401 && _onUnauthorizedCallback) {
      _onUnauthorizedCallback();
    }
    if (!upRes.ok) {
      let errMsg = `Media upload failed (HTTP ${upRes.status})`;
      try {
        const parsed = JSON.parse(upRes.text || '{}') as { error?: string };
        if (parsed.error) errMsg = parsed.error;
      } catch {
        if (upRes.text) errMsg = `${errMsg}: ${upRes.text.slice(0, 140)}`;
      }
      throw new Error(errMsg);
    }
    if (upRes.text) {
      try {
        const upJson = JSON.parse(upRes.text) as { framePreviews?: Record<string, string> };
        if (upJson.framePreviews) {
          const expanded: Record<string, string> = { ...upJson.framePreviews };
          frameAliases.forEach((repIdx, origIdxStr) => {
            const servedUrl = upJson.framePreviews?.[String(repIdx)];
            if (servedUrl) expanded[origIdxStr] = servedUrl;
          });
          uploadedFrameUrls = expanded;
        }
      } catch {
        // ignore JSON parse errors
      }
    }
  }

  // Persist lightweight metadata (non-base64 frame URLs + SVG previews)
  const externalFramePreviews: Record<string, string> = {};
  Object.entries(framePreviews || {}).forEach(([k, v]) => {
    if (typeof v === 'string' && !v.startsWith('data:image/')) {
      externalFramePreviews[k] = v;
    }
  });
  const finalFramePreviews = uploadedFrameUrls
    ? { ...externalFramePreviews, ...uploadedFrameUrls }
    : externalFramePreviews;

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
      ...(rustfsVideoKey ? { rustfsVideoKey } : {}),
      framePreviews: Object.keys(finalFramePreviews).length > 0 ? finalFramePreviews : undefined,
    }),
  });

  return uploadedFrameUrls;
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
  const [authStatus, setAuthStatus] = useState<AuthStatus>(DEFAULT_AUTH_STATUS);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [storageStatus, setStorageStatus] = useState<StorageStatus | null>(null);
  const [maxVideoUploadMb, setMaxVideoUploadMb] = useState<number>(DEFAULT_MAX_VIDEO_UPLOAD_MB);
  const [colabApiToken, setColabApiToken] = useState<string>('');
  const [auditSnapshots, setAuditSnapshots] = useState<Record<string, AuditSnapshot[]>>({});
  const [pendingFocusAssetId, setPendingFocusAssetId] = useState<string | null>(null);
  const [mutationError, setMutationError] = useState<string | null>(null);

  const clearPendingFocusAsset = useCallback(() => setPendingFocusAssetId(null), []);
  const clearMutationError = useCallback(() => setMutationError(null), []);

  const towersRef = useRef(towers);
  towersRef.current = towers;
  const selectedTowerIdRef = useRef(selectedTowerId);
  selectedTowerIdRef.current = selectedTowerId;
  const operatorsRef = useRef(operators);
  operatorsRef.current = operators;
  const bandsRef = useRef(bands);
  bandsRef.current = bands;
  const rawLogsRef = useRef(rawLogs);
  rawLogsRef.current = rawLogs;
  const pipelineConfigRef = useRef(pipelineConfig);
  pipelineConfigRef.current = pipelineConfig;
  const profileRef = useRef(profile);
  profileRef.current = profile;

  const splatFetchInFlight = useRef<Set<string>>(new Set());
  const failedSplatFetches = useRef<Set<string>>(new Set());
  const splatMetaIndex = useRef<Record<string, { hasSplatBinary?: boolean; splatSource?: SplatPointCloud['source']; splatSourceName?: string; splatGeneratedAt?: string; heightMeters?: number }>>({});

  const refreshAuthStatus = useCallback(async () => {
    try {
      const st = await apiJson<AuthStatus>('/api/auth/status');
      setAuthStatus(st);
      if (st.authRequired && !st.authenticated) {
        setAuthModalOpen(true);
      }
    } catch {
      // ignore
    }
  }, []);

  const refreshStorageStatus = useCallback(async () => {
    try {
      const [st, health] = await Promise.all([
        apiJson<StorageStatus>('/api/storage/status'),
        apiJson<{ maxVideoUploadMb?: number }>('/api/health').catch(() => ({} as { maxVideoUploadMb?: number })),
      ]);
      setStorageStatus(st);
      if (typeof health.maxVideoUploadMb === 'number' && health.maxVideoUploadMb >= 256) {
        setMaxVideoUploadMb(health.maxVideoUploadMb);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    _onUnauthorizedCallback = () => {
      setAuthModalOpen(true);
      void refreshAuthStatus();
    };
    return () => {
      _onUnauthorizedCallback = null;
    };
  }, [refreshAuthStatus]);

  const claimWorkspacePasscode = useCallback(
    async (passcode: string) => {
      const res = await apiJson<{ ok: boolean; token: string }>('/api/auth/claim', {
        method: 'POST',
        body: JSON.stringify({ passcode }),
      });
      _sessionBearerToken = res.token;
      await refreshAuthStatus();
      setAuthModalOpen(false);
    },
    [refreshAuthStatus]
  );

  const loginWorkspacePasscode = useCallback(
    async (passcode: string) => {
      const res = await apiJson<{ ok: boolean; token: string }>('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ passcode }),
      });
      _sessionBearerToken = res.token;
      await refreshAuthStatus();
      setAuthModalOpen(false);
    },
    [refreshAuthStatus]
  );

  const logoutWorkspaceSession = useCallback(async () => {
    _sessionBearerToken = null;
    await refreshAuthStatus();
  }, [refreshAuthStatus]);

  const loadSnapshotsForTower = useCallback(async (towerId: string): Promise<AuditSnapshot[]> => {
    if (!towerId) return [];
    const data = await apiJson<{ snapshots: AuditSnapshot[] }>(
      `/api/towers/${encodeURIComponent(towerId)}/snapshots`
    );
    const list = data.snapshots || [];
    setAuditSnapshots((prev) => ({ ...prev, [towerId]: list }));
    return list;
  }, []);

  const createAuditSnapshot = useCallback(
    async (towerId: string, sourceLabel?: string): Promise<AuditSnapshot | null> => {
      if (!towerId) return null;
      const towerObj = towers.find((t) => t.id === towerId);
      const data = await apiJson<{ ok: boolean; snapshot: AuditSnapshot | null; snapshots: AuditSnapshot[] }>(
        `/api/towers/${encodeURIComponent(towerId)}/snapshots`,
        {
          method: 'POST',
          body: JSON.stringify(
            towerObj
              ? {
                  sourceLabel: sourceLabel || towerObj.lastAuditAt || 'Manual Audit Snapshot',
                  opnameProgress: towerObj.opnameProgress,
                  rfVerifiedProgress: towerObj.rfVerifiedProgress,
                  splatPointCount: towerObj.splatPointCount || 0,
                  assets: towerObj.assets,
                  summary: towerObj.summary,
                }
              : { sourceLabel: sourceLabel || 'Manual Audit Snapshot' }
          ),
        }
      );
      setAuditSnapshots((prev) => ({ ...prev, [towerId]: data.snapshots || [] }));
      return data.snapshot || null;
    },
    [towers]
  );

  const deleteAuditSnapshot = useCallback(async (towerId: string, snapshotId: string) => {
    await apiJson(
      `/api/towers/${encodeURIComponent(towerId)}/snapshots/${encodeURIComponent(snapshotId)}`,
      { method: 'DELETE' }
    );
    setAuditSnapshots((prev) => ({
      ...prev,
      [towerId]: (prev[towerId] || []).filter((s) => s.id !== snapshotId),
    }));
  }, []);

  const loadSplatFromBackend = useCallback(
    async (
      towerId: string,
      heightMeters = 60,
      sourceUrl?: string,
      headers?: Record<string, string>
    ) => {
      if (!towerId || splatFetchInFlight.current.has(towerId)) return;
      if (!sourceUrl && failedSplatFetches.current.has(towerId)) return;
      splatFetchInFlight.current.add(towerId);
      try {
        const targetUrl = sourceUrl || `/api/towers/${encodeURIComponent(towerId)}/cloud.splat`;
        const res = await fetch(targetUrl, headers ? { headers } : undefined);
        if (!res.ok) {
          if (!sourceUrl) {
            failedSplatFetches.current.add(towerId);
            if (splatMetaIndex.current[towerId]) {
              splatMetaIndex.current[towerId].hasSplatBinary = false;
            }
          }
          return;
        }
        const buf = await res.arrayBuffer();
        const parsed = parsePointCloudFile(buf, `${towerId}.splat`, heightMeters);
        if (!parsed) {
          if (!sourceUrl) {
            failedSplatFetches.current.add(towerId);
            if (splatMetaIndex.current[towerId]) {
              splatMetaIndex.current[towerId].hasSplatBinary = false;
            }
          }
          return;
        }
        failedSplatFetches.current.delete(towerId);
        const meta = splatMetaIndex.current[towerId];
        const splat: SplatPointCloud = {
          positions: parsed.positions,
          colors: parsed.colors,
          ...(parsed.scales ? { scales: parsed.scales } : {}),
          ...(parsed.quats ? { quats: parsed.quats } : {}),
          ...(parsed.opacities ? { opacities: parsed.opacities } : {}),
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
        if (!sourceUrl) {
          failedSplatFetches.current.add(towerId);
        }
      } finally {
        splatFetchInFlight.current.delete(towerId);
      }
    },
    []
  );

  const syncFromColabBackend = useCallback(
    async (overrideUrl?: string, opsOverride?: TelcoOperator[]): Promise<number> => {
      const baseUrl = (overrideUrl ?? pipelineConfigRef.current.colabBackendUrl ?? '').trim().replace(/\/+$/, '');
      if (!baseUrl) return 0;

      const opsList = opsOverride ?? operatorsRef.current;
      const colabHeaders: Record<string, string> = {};
      if (colabApiToken.trim()) {
        colabHeaders.Authorization = `Bearer ${colabApiToken.trim()}`;
      }

      const res = await fetch(`${baseUrl}/api/towers`, { headers: colabHeaders });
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
          thumbnailUrl: rt.thumbnailUrl || renderDataDrivenOrbitSvg(rt, opsList),
          splatPreviewUrl: previews.splatPreviewUrl || rt.splatPreviewUrl || renderDataDrivenSplatSvg(rt, opsList),
          samMaskUrl: previews.samMaskUrl || rt.samMaskUrl || renderDataDrivenSamSvg(rt, opsList),
          rfHeatmapUrl: previews.rfHeatmapUrl || rt.rfHeatmapUrl || renderDataDrivenRfHeatmapSvg(rt),
          splatPointCount: Number(rt.splatPointCount || 0),
          assets: rt.assets || [],
          flightFrames: rt.flightFrames || [],
        };
        normalized.push(t);

        await apiJson('/api/towers', {
          method: 'POST',
          body: JSON.stringify(toCompactTowerPayload(t)),
        }).catch(() => undefined);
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
          void loadSplatFromBackend(
            t.id,
            t.heightMeters,
            `${baseUrl}${rt.downloadSplatPath}`,
            colabHeaders
          );
        }
      }

      setTowers((prev) => {
        const map = new Map<string, TowerSite>();
        normalized.forEach((nt) => map.set(nt.id, nt));
        prev.forEach((pt) => {
          if (!map.has(pt.id)) map.set(pt.id, pt);
        });
        const nextList = Array.from(map.values());
        towersRef.current = nextList;
        return nextList;
      });
      setSelectedTowerIdState((prev) => prev || normalized[0]?.id || '');
      return normalized.length;
    },
    [colabApiToken, loadSplatFromBackend]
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
        const bootTowers = data.towers || [];
        const bootOps = data.operators || [];
        const bootBands = data.bands || [];
        const bootLogs = data.rawLogs || [];
        const bootCfg = data.pipelineConfig || DEFAULT_CONFIG;
        const bootProfile = data.profile || DEFAULT_PROFILE;

        towersRef.current = bootTowers;
        operatorsRef.current = bootOps;
        bandsRef.current = bootBands;
        rawLogsRef.current = bootLogs;
        pipelineConfigRef.current = bootCfg;
        profileRef.current = bootProfile;

        setTowers(bootTowers);
        setOperators(bootOps);
        setBands(bootBands);
        setRawLogsState(bootLogs);
        setPipelineConfigState(bootCfg);
        setProfileState(bootProfile);

        const initialTowerId =
          data.selectedTowerId && bootTowers.some((t) => t.id === data.selectedTowerId)
            ? data.selectedTowerId
            : bootTowers[0]?.id || '';
        selectedTowerIdRef.current = initialTowerId;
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
            hasVideoStream: Boolean(meta.hasVideoStream),
          };
        });
        setTowerMedia(bundles);

        // Check auth policy & RustFS/S3 storage health in parallel
        void refreshAuthStatus();
        void refreshStorageStatus();

        // If integrated or remote GPU engine URL is configured in SQLite settings, sync its DB too
        if (bootCfg.useColabBackend && bootCfg.colabBackendUrl) {
          void syncFromColabBackend(bootCfg.colabBackendUrl, bootOps).catch(() => undefined);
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
  }, [refreshAuthStatus, refreshStorageStatus]);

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
      selectedTowerIdRef.current = id;
      setSelectedTowerIdState(id);
      persistConfig({ selectedTowerId: id });
    },
    [persistConfig]
  );

  const setPipelineConfig: React.Dispatch<React.SetStateAction<PipelineConfig>> = useCallback(
    (updater) => {
      const next =
        typeof updater === 'function' ? updater(pipelineConfigRef.current) : updater;
      pipelineConfigRef.current = next;
      setPipelineConfigState(next);
      persistConfig({ pipelineConfig: next });
    },
    [persistConfig]
  );

  const setProfile: React.Dispatch<React.SetStateAction<WorkspaceProfile>> = useCallback(
    (updater) => {
      const next = typeof updater === 'function' ? updater(profileRef.current) : updater;
      profileRef.current = next;
      setProfileState(next);
      persistConfig({ profile: next });
    },
    [persistConfig]
  );

  const setRawLogs: React.Dispatch<React.SetStateAction<RawRfLogEntry[]>> = useCallback(
    (updater) => {
      const next = typeof updater === 'function' ? updater(rawLogsRef.current) : updater;
      rawLogsRef.current = next;
      setRawLogsState(next);
      void apiJson('/api/rf-logs', {
        method: 'PUT',
        body: JSON.stringify({ rawLogs: next }),
      }).catch(() => undefined);
    },
    []
  );

  const syncTowerToActiveBackends = useCallback(
    (tower: TowerSite) => {
      const compactPayload = JSON.stringify(toCompactTowerPayload(tower));
      void apiJson('/api/towers', {
        method: 'POST',
        body: compactPayload,
      }).catch(() => undefined);

      const cfg = pipelineConfigRef.current;
      const colabUrl = cfg.colabBackendUrl?.trim().replace(/\/+$/, '');
      if (cfg.useColabBackend && colabUrl) {
        const headers: Record<string, string> = { 'Content-Type': 'application/json' };
        if (colabApiToken.trim()) headers.Authorization = `Bearer ${colabApiToken.trim()}`;
        void fetch(`${colabUrl}/api/towers`, {
          method: 'POST',
          headers,
          body: compactPayload,
        }).catch(() => undefined);
      }
    },
    [colabApiToken]
  );

  const navigate = (
    nextRoute: AppRoute,
    options?: { towerId?: string; assetId?: string; pipelineTab?: 'logs' | 'pipeline' }
  ) => {
    if (options?.towerId) {
      setSelectedTowerId(options.towerId);
    }
    if (options?.assetId) {
      setPendingFocusAssetId(options.assetId);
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

  const mncMatches = (a: unknown, b: unknown): boolean => {
    const sa = String(a ?? '').trim();
    const sb = String(b ?? '').trim();
    if (!sa || !sb) return false;
    if (sa === sb) return true;
    const na = Number(sa);
    const nb = Number(sb);
    return Number.isFinite(na) && Number.isFinite(nb) && na === nb;
  };

  const updateTowerAsset = (towerId: string, assetId: string, patch: Partial<TowerAsset>) => {
    let changedTower: TowerSite | null = null;
    const nextList = towersRef.current.map((t) => {
      if (t.id !== towerId) return t;
      const updatedAssets = t.assets.map((a) => (a.id === assetId ? { ...a, ...patch } : a));
      changedTower = recomputeTowerProgress({ ...t, assets: updatedAssets });
      return changedTower;
    });
    towersRef.current = nextList;
    setTowers(nextList);
    if (changedTower) {
      syncTowerToActiveBackends(changedTower);
    }
  };

  const addTower = (tower: TowerSite) => {
    const nextList = [tower, ...towersRef.current];
    towersRef.current = nextList;
    setTowers(nextList);
    setSelectedTowerId(tower.id);
    syncTowerToActiveBackends(tower);
  };

  const deleteTower = (id: string) => {
    const nextList = towersRef.current.filter((t) => t.id !== id);
    towersRef.current = nextList;
    setTowers(nextList);
    if (selectedTowerIdRef.current === id) {
      setSelectedTowerId(nextList[0]?.id || '');
    }
    setTowerMedia((prev) => {
      if (!prev[id]) return prev;
      const copy = { ...prev };
      delete copy[id];
      return copy;
    });
    void apiFetch(`/api/towers/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => undefined);
    const cfg = pipelineConfigRef.current;
    const colabUrl = cfg.colabBackendUrl?.trim().replace(/\/+$/, '');
    if (cfg.useColabBackend && colabUrl) {
      const headers: Record<string, string> = {};
      if (colabApiToken.trim()) headers.Authorization = `Bearer ${colabApiToken.trim()}`;
      void fetch(`${colabUrl}/api/towers/${encodeURIComponent(id)}`, {
        method: 'DELETE',
        headers,
      }).catch(() => undefined);
    }
  };

  const addOperator = (op: TelcoOperator) => {
    setMutationError(null);
    const nextOps = [...operatorsRef.current, op];
    operatorsRef.current = nextOps;
    setOperators(nextOps);
    void apiJson('/api/operators', { method: 'POST', body: JSON.stringify(op) }).catch((err) => {
      setMutationError(err instanceof Error ? err.message : 'Failed to save operator to backend.');
    });
  };

  const updateOperator = (id: string, patch: Partial<TelcoOperator>) => {
    setMutationError(null);
    let updatedOp: TelcoOperator | null = null;
    const nextOps = operatorsRef.current.map((o) => {
      if (o.id !== id) return o;
      updatedOp = { ...o, ...patch };
      return updatedOp;
    });
    operatorsRef.current = nextOps;
    setOperators(nextOps);
    if (updatedOp) {
      void apiJson('/api/operators', { method: 'POST', body: JSON.stringify(updatedOp) }).catch(
        (err) => {
          setMutationError(
            err instanceof Error ? err.message : 'Failed to update operator in backend.'
          );
        }
      );
    }
  };

  const deleteOperator = (id: string) => {
    setMutationError(null);
    const nextOps = operatorsRef.current.filter((o) => o.id !== id);
    const nextBands = bandsRef.current.filter((b) => b.operatorId !== id);
    operatorsRef.current = nextOps;
    bandsRef.current = nextBands;
    setOperators(nextOps);
    setBands(nextBands);
    void apiFetch(`/api/operators/${encodeURIComponent(id)}`, { method: 'DELETE' })
      .then((res) => {
        if (!res.ok) throw new Error(`Delete operator failed (HTTP ${res.status})`);
      })
      .catch((err) => {
        setMutationError(
          err instanceof Error ? err.message : 'Failed to delete operator from backend.'
        );
      });
  };

  const addBand = (band: FrequencyBand) => {
    setMutationError(null);
    const nextBands = [...bandsRef.current, band];
    bandsRef.current = nextBands;
    setBands(nextBands);
    void apiJson('/api/bands', { method: 'POST', body: JSON.stringify(band) }).catch((err) => {
      setMutationError(err instanceof Error ? err.message : 'Failed to save frequency band.');
    });
  };

  const updateBand = (id: string, patch: Partial<FrequencyBand>) => {
    setMutationError(null);
    let updatedBand: FrequencyBand | null = null;
    const nextBands = bandsRef.current.map((b) => {
      if (b.id !== id) return b;
      updatedBand = { ...b, ...patch };
      return updatedBand;
    });
    bandsRef.current = nextBands;
    setBands(nextBands);
    if (updatedBand) {
      void apiJson('/api/bands', { method: 'POST', body: JSON.stringify(updatedBand) }).catch(
        (err) => {
          setMutationError(
            err instanceof Error ? err.message : 'Failed to update frequency band.'
          );
        }
      );
    }
  };

  const deleteBand = (id: string) => {
    setMutationError(null);
    const nextBands = bandsRef.current.filter((b) => b.id !== id);
    bandsRef.current = nextBands;
    setBands(nextBands);
    void apiFetch(`/api/bands/${encodeURIComponent(id)}`, { method: 'DELETE' })
      .then((res) => {
        if (!res.ok) throw new Error(`Delete band failed (HTTP ${res.status})`);
      })
      .catch((err) => {
        setMutationError(err instanceof Error ? err.message : 'Failed to delete frequency band.');
      });
  };

  // Auto-discover operators & bands from real uploaded RF CSV telemetry so a clean SQLite DB needs zero manual pre-seeding
  const ensureOperatorsAndBandsFromLogs = (logs: RawRfLogEntry[]) => {
    const nextOps = [...operatorsRef.current];
    const nextBands = [...bandsRef.current];

    logs.forEach((log) => {
      const mcc = String(log.mcc || '').trim();
      const mnc = String(log.mnc || '').trim();
      if (!mcc || !mnc) return;

      let op = nextOps.find((o) => o.mcc === mcc && mncMatches(o.mnc, mnc));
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

    if (nextOps.length !== operatorsRef.current.length) {
      operatorsRef.current = nextOps;
      setOperators(nextOps);
    }
    if (nextBands.length !== bandsRef.current.length) {
      bandsRef.current = nextBands;
      setBands(nextBands);
    }
    return { nextOps, nextBands };
  };

  const saveTowerSplat = async (towerId: string, splat: SplatPointCloud) => {
    const target = towersRef.current.find((t) => t.id === towerId);
    const previewUrl = renderSplatPreviewImage(splat, target?.heightMeters || 64);

    const bundle: TowerMediaBundle = {
      towerId,
      splat,
      splatPreviewUrl: previewUrl,
    };

    const prevMeta = splatMetaIndex.current[towerId];
    let prevMediaBundle: TowerMediaBundle | undefined;
    failedSplatFetches.current.delete(towerId);
    splatMetaIndex.current[towerId] = {
      hasSplatBinary: true,
      splatSource: splat.source,
      splatSourceName: splat.sourceName,
      splatGeneratedAt: splat.generatedAt,
      heightMeters: target?.heightMeters,
    };

    setTowerMedia((prev) => {
      prevMediaBundle = prev[towerId];
      return {
        ...prev,
        [towerId]: { ...prev[towerId], ...bundle },
      };
    });
    try {
      await persistMediaToBackend(bundle);
    } catch (err) {
      if (prevMeta) {
        splatMetaIndex.current[towerId] = prevMeta;
      } else {
        delete splatMetaIndex.current[towerId];
      }
      setTowerMedia((prev) => {
        const copy = { ...prev };
        if (prevMediaBundle) copy[towerId] = prevMediaBundle;
        else delete copy[towerId];
        return copy;
      });
      throw err;
    }

    let updatedTower: TowerSite | null = null;
    const nextList = towersRef.current.map((t) => {
      if (t.id !== towerId) return t;
      updatedTower = {
        ...t,
        splatPointCount: splat.pointCount,
        splatPreviewUrl: previewUrl,
        opnameProgress: Math.max(t.opnameProgress, 96),
        lastAuditAt: `3DGS Cloud Loaded (${splat.pointCount.toLocaleString()} splats)`,
      };
      return updatedTower;
    });
    towersRef.current = nextList;
    setTowers(nextList);
    if (updatedTower) {
      syncTowerToActiveBackends(updatedTower);
    }
  };

  const autoTagRawLogs = (datumOffsetM?: number): number => {
    const currentLogs = rawLogsRef.current;
    const currentTowers = towersRef.current;
    const { nextOps, nextBands } = ensureOperatorsAndBandsFromLogs(currentLogs);
    let matchedCount = 0;
    const tagged = currentLogs.map((log) => {
      let bestTower: TowerSite | null = null;
      let bestDist = Infinity;

      for (const t of currentTowers) {
        const d = haversineMeters(log.lat, log.lon, t.lat, t.lon);
        if (d < bestDist) {
          bestDist = d;
          bestTower = t;
        }
      }

      const decodedOp = nextOps.find((o) => o.mcc === log.mcc && mncMatches(o.mnc, log.mnc));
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
    const currentLogs = rawLogsRef.current;
    const currentOps = operatorsRef.current;
    const currentBands = bandsRef.current;
    let updatedAssetsCount = 0;
    const changedTowers: TowerSite[] = [];

    const nextList = towersRef.current.map((tower) => {
      const logsForTower = currentLogs.filter((l) => l.matchedTowerId === tower.id);
      if (logsForTower.length === 0) return tower;

      const nextAssets = tower.assets.map((asset) => {
        const candidateLogs = logsForTower.filter(
          (l) =>
            l.matchedAssetId === asset.id ||
            (asset.arfcn > 0 && asset.pci > 0 && l.arfcn === asset.arfcn && l.pci === asset.pci)
        );
        if (candidateLogs.length === 0) return asset;
        const matchedLog = candidateLogs.reduce((best, cur) => (cur.rsrp > best.rsrp ? cur : best));
        updatedAssetsCount++;
        const op = currentOps.find(
          (o) => o.mcc === matchedLog.mcc && mncMatches(o.mnc, matchedLog.mnc)
        );
        const band = currentBands.find(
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
      changedTowers.push(nextTower);
      return nextTower;
    });

    towersRef.current = nextList;
    setTowers(nextList);
    changedTowers.forEach((nt) => syncTowerToActiveBackends(nt));
    return updatedAssetsCount;
  };

  const cancelColabFusionJob = useCallback(
    async (jobId: string): Promise<void> => {
      const colabUrl = pipelineConfig.colabBackendUrl?.trim().replace(/\/+$/, '');
      if (!colabUrl || !jobId) return;
      const colabHeaders: Record<string, string> = {};
      if (colabApiToken.trim()) {
        colabHeaders.Authorization = `Bearer ${colabApiToken.trim()}`;
      }
      await fetch(`${colabUrl}/api/fusion/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: 'POST',
        headers: colabHeaders,
      }).catch(() => undefined);
    },
    [pipelineConfig.colabBackendUrl, colabApiToken]
  );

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
      signal,
      onUploadProgress,
      onJobCreated,
      onStageProgress,
    } = params;

    const assertNotAborted = () => {
      if (signal?.aborted) {
        throw new DOMException('Pipeline cancelled by operator.', 'AbortError');
      }
    };
    assertNotAborted();

    if (videoFile) {
      const videoValidationErr = validateVideoUploadFile(videoFile, maxVideoUploadMb);
      if (videoValidationErr) {
        throw new Error(videoValidationErr);
      }
    }

    const pause = (ms: number) => new Promise((r) => window.setTimeout(r, ms));
    const activeRfPool = rfLogsOverride && rfLogsOverride.length > 0 ? rfLogsOverride : rawLogsRef.current;
    const { nextOps, nextBands } = ensureOperatorsAndBandsFromLogs(activeRfPool);

    let targetTower = towersRef.current.find((t) => t.id === targetTowerId);
    let isNewTower = false;

    if (!targetTower || targetTowerId === 'NEW_FROM_SCAN') {
      isNewTower = true;
      const gpsSamples =
        srtPoints.length > 0
          ? srtPoints.map((p) => ({
              lat: p.lat,
              lon: p.lon,
              aglM: p.relAltM ?? p.altitudeMsl - datumM,
            }))
          : activeRfPool.map((l) => ({
              lat: l.lat,
              lon: l.lon,
              aglM: l.altitude - datumM,
            }));
      const avgLat =
        gpsSamples.length > 0
          ? gpsSamples.reduce((s, p) => s + p.lat, 0) / gpsSamples.length
          : -6.18;
      const avgLon =
        gpsSamples.length > 0
          ? gpsSamples.reduce((s, p) => s + p.lon, 0) / gpsSamples.length
          : 106.84;

      const maxAglM =
        gpsSamples.length > 0 ? gpsSamples.reduce((m, p) => Math.max(m, p.aglM), 16) : 54;
      const inferredH = Math.max(20, Math.min(115, Math.round(maxAglM + 6)));
      const h = newTowerMeta?.heightMeters || inferredH;
      const newId = `tower-scan-${Date.now()}`;

      const stubTower = {
        id: newId,
        code:
          newTowerMeta?.code.trim().toUpperCase() ||
          `SCAN-${String(towersRef.current.length + 1).padStart(3, '0')}`,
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

    // Integrated Google Colab GPU engine (/colab-gpu) or optional remote GPU endpoint
    const colabUrl = pipelineConfig.colabBackendUrl?.trim().replace(/\/+$/, '');
    if (pipelineConfig.useColabBackend && colabUrl && !customSplat) {
      onStageProgress?.(0, `Uploading scan files to GPU engine (${colabUrl})...`);
      const fd = new FormData();
      if (videoFile) fd.append('video', videoFile);
      if (srtPoints.length > 0) {
        const formatSrtTs = (totalSec: number) => {
          const clamped = Math.max(0, Number.isFinite(totalSec) ? totalSec : 0);
          const wholeMs = Math.round(clamped * 1000);
          const ms = wholeMs % 1000;
          const totalWholeSec = Math.floor(wholeMs / 1000);
          const s = totalWholeSec % 60;
          const m = Math.floor(totalWholeSec / 60) % 60;
          const h = Math.floor(totalWholeSec / 3600);
          return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
        };
        const srtText = srtPoints
          .map(
            (p, idx) =>
              `${idx + 1}\n${formatSrtTs(p.startTimeSec)} --> ${formatSrtTs(p.endTimeSec)}\n${p.scanTimeIso} [latitude: ${p.lat}] [longitude: ${p.lon}] [rel_alt: ${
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

      onStageProgress?.(0, `Submitting async 3DGS + SAM job to Colab GPU (${colabUrl})...`);
      const colabHeaders: Record<string, string> = {};
      if (colabApiToken.trim()) {
        colabHeaders.Authorization = `Bearer ${colabApiToken.trim()}`;
      }

      // Prefer non-blocking async job queue + authenticated fetch() SSE/polling; fall back to /process if 404
      let data: Record<string, any> | null = null;
      const queueResp = await uploadFormDataWithProgress(
        `${colabUrl}/api/fusion/jobs`,
        fd,
        colabHeaders,
        (pct) => {
          onUploadProgress?.(pct);
          onStageProgress?.(0, `Uploading scan files to Colab GPU (${pct}%)...`);
        },
        signal
      );
      onUploadProgress?.(100);

      if (queueResp.status === 202 || queueResp.ok) {
        const queued = JSON.parse(queueResp.text || '{}') as { jobId: string; detail?: string };
        const asyncJobId = queued.jobId;
        onJobCreated?.(asyncJobId);
        onStageProgress?.(0, queued.detail || `Job ${asyncJobId} queued on Colab GPU...`);

        // Stream live progress via authenticated fetch() ReadableStream (with HTTP polling fallback)
        data = await new Promise<Record<string, any>>((resolve, reject) => {
          let settled = false;
          let pollTimer: number | undefined;
          const sseAbort = new AbortController();

          const onExternalAbort = () => {
            void fetch(`${colabUrl}/api/fusion/jobs/${encodeURIComponent(asyncJobId)}/cancel`, {
              method: 'POST',
              headers: colabHeaders,
            }).catch(() => undefined);
            finish(() => reject(new DOMException('Pipeline cancelled by operator.', 'AbortError')));
          };

          const finish = (fn: () => void) => {
            if (settled) return;
            settled = true;
            if (pollTimer) window.clearInterval(pollTimer);
            signal?.removeEventListener('abort', onExternalAbort);
            sseAbort.abort();
            fn();
          };

          if (signal) {
            if (signal.aborted) {
              onExternalAbort();
              return;
            }
            signal.addEventListener('abort', onExternalAbort, { once: true });
          }

          const handleStatusEvent = (st: {
            status: string;
            stageIndex?: number;
            detail?: string;
            error?: string;
            logs?: ColabLogEntry[];
            result?: Record<string, any>;
          }) => {
            onStageProgress?.(st.stageIndex ?? 3, st.detail || 'Processing...');
            if (st.status === 'completed') {
              if (st.result) {
                finish(() => resolve(st.result!));
              } else {
                void checkStatusPoll();
              }
            } else if (st.status === 'cancelled') {
              finish(() => reject(new DOMException(st.detail || 'Colab job cancelled.', 'AbortError')));
            } else if (st.status === 'failed') {
              const err = new Error(st.error || st.detail || 'Colab job failed') as Error & {
                colabLogs?: ColabLogEntry[];
              };
              if (Array.isArray(st.logs)) {
                err.colabLogs = st.logs;
              }
              finish(() => reject(err));
            }
          };

          let consecutive404 = 0;
          let consecutiveErrors = 0;

          const checkStatusPoll = async () => {
            if (settled) return;
            try {
              const stRes = await fetch(`${colabUrl}/api/fusion/jobs/${asyncJobId}/status`, {
                headers: colabHeaders,
                signal: sseAbort.signal,
              });
              if (stRes.status === 401 || stRes.status === 403) {
                finish(() =>
                  reject(new Error(`Colab GPU Backend unauthorized (HTTP ${stRes.status}). Check Bearer token.`))
                );
                return;
              }
              if (stRes.status === 404) {
                consecutive404 += 1;
                if (consecutive404 >= 2) {
                  finish(() =>
                    reject(
                      new Error(
                        `Colab job ${asyncJobId} was not found (runtime may have restarted or job expired).`
                      )
                    )
                  );
                }
                return;
              }
              if (!stRes.ok) {
                consecutiveErrors += 1;
                if (consecutiveErrors >= 8) {
                  finish(() =>
                    reject(new Error(`Colab job polling failed (HTTP ${stRes.status}).`))
                  );
                }
                return;
              }
              consecutive404 = 0;
              consecutiveErrors = 0;
              const st = (await stRes.json()) as {
                status: string;
                stageIndex: number;
                detail: string;
                error?: string;
                logs?: ColabLogEntry[];
                result?: Record<string, any>;
              };
              handleStatusEvent(st);
            } catch (err) {
              if (sseAbort.signal.aborted || settled) return;
              consecutiveErrors += 1;
              if (consecutiveErrors >= 8) {
                const msg = err instanceof Error ? err.message : 'Network error';
                finish(() => reject(new Error(`Lost connection to Colab GPU job: ${msg}`)));
              }
            }
          };

          // Authenticated fetch() SSE stream so Bearer token is never leaked in URLs
          void (async () => {
            try {
              const streamRes = await fetch(`${colabUrl}/api/fusion/jobs/${asyncJobId}/events`, {
                headers: {
                  ...colabHeaders,
                  Accept: 'text/event-stream',
                },
                signal: sseAbort.signal,
              });
              if (streamRes.status === 401 || streamRes.status === 403) {
                finish(() =>
                  reject(new Error(`Colab GPU Backend unauthorized (HTTP ${streamRes.status}). Check Bearer token.`))
                );
                return;
              }
              if (!streamRes.ok || !streamRes.body) return;
              const reader = streamRes.body.getReader();
              const decoder = new TextDecoder();
              let buffer = '';

              while (!settled) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split(/\r?\n/);
                buffer = lines.pop() ?? '';
                for (const rawLine of lines) {
                  const line = rawLine.trim();
                  if (!line.startsWith('data:')) continue;
                  const jsonStr = line.slice(5).trim();
                  if (!jsonStr) continue;
                  try {
                    const parsed = JSON.parse(jsonStr);
                    handleStatusEvent(parsed);
                  } catch {
                    // ignore partial SSE payload
                  }
                }
              }
              if (!settled && !sseAbort.signal.aborted) {
                void checkStatusPoll();
              }
            } catch {
              // Fallback polling interval continues seamlessly
            }
          })();

          pollTimer = window.setInterval(() => {
            void checkStatusPoll();
          }, 900);
        });
      } else if (queueResp.status === 404) {
        onStageProgress?.(3, 'Running PyTorch 3DGS + OpenCV Optical Flow on Colab GPU...');
        const resp = await uploadFormDataWithProgress(
          `${colabUrl}/api/fusion/process`,
          fd,
          colabHeaders,
          onUploadProgress,
          signal
        );
        if (!resp.ok) {
          let detail = resp.text;
          let colabLogs: ColabLogEntry[] | undefined;
          try {
            const parsed = JSON.parse(resp.text || '{}') as {
              detail?: string;
              error?: string;
              logs?: ColabLogEntry[];
            };
            detail = parsed.detail || parsed.error || resp.text;
            if (Array.isArray(parsed.logs)) colabLogs = parsed.logs;
          } catch {
            // keep raw text
          }
          const err = new Error(`Colab GPU Backend HTTP ${resp.status}: ${detail}`) as Error & {
            colabLogs?: ColabLogEntry[];
          };
          if (colabLogs) err.colabLogs = colabLogs;
          throw err;
        }
        data = JSON.parse(resp.text || '{}');
      } else {
        let detail = queueResp.text;
        try {
          const parsed = JSON.parse(queueResp.text || '{}') as { detail?: string; error?: string };
          detail = parsed.detail || parsed.error || queueResp.text;
        } catch {
          // keep raw text
        }
        throw new Error(`Colab GPU Backend HTTP ${queueResp.status}: ${detail}`);
      }
      if (!data || !data.splat) {
        throw new Error('Colab GPU backend returned an empty fusion payload.');
      }
      onStageProgress?.(6, 'Persisting Colab 3DGS cloud & verified SAM assets to backend DB...');

      const colabSplat: SplatPointCloud = {
        positions: new Float32Array(data.splat.positions),
        colors: new Float32Array(data.splat.colors),
        ...(Array.isArray(data.splat.scales)
          ? { scales: new Float32Array(data.splat.scales) }
          : {}),
        ...(Array.isArray(data.splat.quats)
          ? { quats: new Float32Array(data.splat.quats) }
          : {}),
        ...(Array.isArray(data.splat.opacities)
          ? { opacities: new Float32Array(data.splat.opacities) }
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
        hasVideoStream: Boolean(videoFile),
      };

      const prevMeta = splatMetaIndex.current[updatedTower.id];
      let prevMediaBundle: TowerMediaBundle | undefined;
      failedSplatFetches.current.delete(updatedTower.id);
      splatMetaIndex.current[updatedTower.id] = {
        hasSplatBinary: true,
        splatSource: colabSplat.source,
        splatSourceName: colabSplat.sourceName,
        splatGeneratedAt: colabSplat.generatedAt,
        heightMeters: updatedTower.heightMeters,
      };

      setTowerMedia((prev) => {
        prevMediaBundle = prev[updatedTower.id];
        return {
          ...prev,
          [updatedTower.id]: {
            ...prev[updatedTower.id],
            ...bundle,
            hasVideoStream: Boolean(videoFile) || prev[updatedTower.id]?.hasVideoStream,
          },
        };
      });

      const colabRustfsVideoKey =
        data.rustfs?.videoKey && storageStatus?.configured ? String(data.rustfs.videoKey) : undefined;
      if (videoFile && !colabRustfsVideoKey) {
        onStageProgress?.(6, 'Streaming flight video & 3DGS assets to backend media store...');
      }

      let finalSavedTower: TowerSite;
      try {
        const uploadedFrameMap = await persistMediaToBackend(
          bundle,
          videoFile,
          onUploadProgress,
          signal,
          colabRustfsVideoKey
        );
        const syncedFlightFrames = uploadedFrameMap
          ? updatedTower.flightFrames.map((f) => ({
              ...f,
              framePreviewUrl: uploadedFrameMap[String(f.index)] || f.framePreviewUrl,
            }))
          : updatedTower.flightFrames;

        finalSavedTower = {
          ...updatedTower,
          flightFrames: syncedFlightFrames,
        };

        if (uploadedFrameMap) {
          setTowerMedia((prev) => ({
            ...prev,
            [finalSavedTower.id]: {
              ...prev[finalSavedTower.id],
              framePreviews: uploadedFrameMap,
            },
          }));
        }

        await apiJson('/api/towers', {
          method: 'POST',
          body: JSON.stringify(toCompactTowerPayload(finalSavedTower)),
        });
      } catch (persistErr) {
        if (prevMeta) {
          splatMetaIndex.current[updatedTower.id] = prevMeta;
        } else {
          delete splatMetaIndex.current[updatedTower.id];
        }
        setTowerMedia((prev) => {
          const copy = { ...prev };
          if (prevMediaBundle) copy[updatedTower.id] = prevMediaBundle;
          else delete copy[updatedTower.id];
          return copy;
        });
        throw persistErr;
      }

      // Automatically record an audit snapshot for multi-survey time-series tracking
      void apiJson(`/api/towers/${encodeURIComponent(finalSavedTower.id)}/snapshots`, {
        method: 'POST',
        body: JSON.stringify({
          sourceLabel: finalSavedTower.lastAuditAt,
          opnameProgress: finalSavedTower.opnameProgress,
          rfVerifiedProgress: finalSavedTower.rfVerifiedProgress,
          splatPointCount: colabSplat.pointCount,
          assets: finalSavedTower.assets,
          summary: finalSavedTower.summary,
        }),
      })
        .then((res) => {
          const snapRes = res as { snapshots?: AuditSnapshot[] };
          if (snapRes.snapshots) {
            setAuditSnapshots((prev) => ({ ...prev, [finalSavedTower.id]: snapRes.snapshots! }));
          }
        })
        .catch(() => undefined);

      const nextList = isNewTower
        ? [finalSavedTower, ...towersRef.current]
        : towersRef.current.map((t) => (t.id === finalSavedTower.id ? finalSavedTower : t));
      towersRef.current = nextList;
      setTowers(nextList);
      setSelectedTowerId(finalSavedTower.id);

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
        samNotice: data.samNotice ?? data.report?.samNotice ?? null,
        gsplatNotice: data.gsplatNotice ?? data.report?.gsplatNotice ?? null,
        stageTimingsMs: data.stageTimingsMs ?? data.report?.stageTimingsMs,
        logs: Array.isArray(data.logs) ? (data.logs as ColabLogEntry[]) : undefined,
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
      videoFrames = await extractVideoFramesForSrt(
        videoFile,
        srtPoints,
        (pct) => {
          onStageProgress?.(0, `Extracting video frames (${pct}%)...`);
        },
        signal
      );
    } else {
      onStageProgress?.(0, `Using ${srtPoints.length || targetTower.flightFrames.length} telemetry poses`);
      await pause(180);
    }

    onStageProgress?.(1, `Validating ${activeRfPool.length} RF scanner records...`);
    await pause(180);
    assertNotAborted();

    onStageProgress?.(2, `Aligning Δt ${timeDriftSec.toFixed(1)}s & datum ${datumM}m MSL...`);
    await pause(180);
    assertNotAborted();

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
    assertNotAborted();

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
      hasVideoStream: Boolean(videoFile),
    };

    const prevMeta = splatMetaIndex.current[updatedTower.id];
    let prevMediaBundle: TowerMediaBundle | undefined;
    failedSplatFetches.current.delete(updatedTower.id);
    splatMetaIndex.current[updatedTower.id] = {
      hasSplatBinary: true,
      splatSource: splat.source,
      splatSourceName: splat.sourceName,
      splatGeneratedAt: splat.generatedAt,
      heightMeters: updatedTower.heightMeters,
    };

    setTowerMedia((prev) => {
      prevMediaBundle = prev[updatedTower.id];
      return {
        ...prev,
        [updatedTower.id]: {
          ...prev[updatedTower.id],
          ...bundle,
          hasVideoStream: Boolean(videoFile) || prev[updatedTower.id]?.hasVideoStream,
        },
      };
    });

    let finalSavedTower: TowerSite;
    try {
      const uploadedFrameMap = await persistMediaToBackend(
        bundle,
        videoFile,
        onUploadProgress,
        signal
      );
      const syncedFlightFrames = uploadedFrameMap
        ? updatedTower.flightFrames.map((f) => ({
            ...f,
            framePreviewUrl: uploadedFrameMap[String(f.index)] || f.framePreviewUrl,
          }))
        : updatedTower.flightFrames;

      finalSavedTower = {
        ...updatedTower,
        flightFrames: syncedFlightFrames,
      };

      if (uploadedFrameMap) {
        setTowerMedia((prev) => ({
          ...prev,
          [finalSavedTower.id]: {
            ...prev[finalSavedTower.id],
            framePreviews: uploadedFrameMap,
          },
        }));
      }

      await apiJson('/api/towers', {
        method: 'POST',
        body: JSON.stringify(toCompactTowerPayload(finalSavedTower)),
      });
    } catch (persistErr) {
      if (prevMeta) {
        splatMetaIndex.current[updatedTower.id] = prevMeta;
      } else {
        delete splatMetaIndex.current[updatedTower.id];
      }
      setTowerMedia((prev) => {
        const copy = { ...prev };
        if (prevMediaBundle) copy[updatedTower.id] = prevMediaBundle;
        else delete copy[updatedTower.id];
        return copy;
      });
      throw persistErr;
    }

    // Automatically record a time-series audit snapshot after every fusion run
    void apiJson(`/api/towers/${encodeURIComponent(finalSavedTower.id)}/snapshots`, {
      method: 'POST',
      body: JSON.stringify({
        sourceLabel: finalSavedTower.lastAuditAt,
        opnameProgress: finalSavedTower.opnameProgress,
        rfVerifiedProgress: finalSavedTower.rfVerifiedProgress,
        splatPointCount: splat.pointCount,
        assets: finalSavedTower.assets,
        summary: finalSavedTower.summary,
      }),
    })
      .then((res) => {
        const snapRes = res as { snapshots?: AuditSnapshot[] };
        if (snapRes.snapshots) {
          setAuditSnapshots((prev) => ({ ...prev, [finalSavedTower.id]: snapRes.snapshots! }));
        }
      })
      .catch(() => undefined);

    const nextList = isNewTower
      ? [finalSavedTower, ...towersRef.current]
      : towersRef.current.map((t) => (t.id === finalSavedTower.id ? finalSavedTower : t));
    towersRef.current = nextList;
    setTowers(nextList);
    setSelectedTowerId(finalSavedTower.id);

    setPipelineConfig((prev) => ({
      ...prev,
      timeDriftOffsetSec: timeDriftSec,
      groundElevationDatumM: datumM,
      targetTowerId: finalSavedTower.id,
      lastFusionRunAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      lastMatchedCount: fusion.report.verifiedAssetCount,
      lastSplatCount: splat.pointCount,
    }));

    return fusion.report;
  };

  const clearToEmptyWorkspace = async () => {
    await apiJson('/api/workspace/clear', {
      method: 'POST',
      headers: { 'X-Confirm-Clear': 'true' },
    });
    splatMetaIndex.current = {};
    failedSplatFetches.current.clear();
    towersRef.current = [];
    operatorsRef.current = [];
    bandsRef.current = [];
    rawLogsRef.current = [];
    setTowerMedia({});
    setAuditSnapshots({});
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
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <AeroTowerContext.Provider
      value={{
        isHydrated,
        route,
        navigate,
        pendingFocusAssetId,
        clearPendingFocusAsset,
        mutationError,
        clearMutationError,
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
        cancelColabFusionJob,
        syncFromColabBackend,
        clearToEmptyWorkspace,
        exportWorkspaceBackup,
        profile,
        setProfile,
        searchOpen,
        setSearchOpen,
        authStatus,
        authModalOpen,
        setAuthModalOpen,
        claimWorkspacePasscode,
        loginWorkspacePasscode,
        logoutWorkspaceSession,
        storageStatus,
        refreshStorageStatus,
        maxVideoUploadMb,
        colabApiToken,
        setColabApiToken,
        auditSnapshots,
        loadSnapshotsForTower,
        createAuditSnapshot,
        deleteAuditSnapshot,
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
