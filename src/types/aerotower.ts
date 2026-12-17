export type AppRoute =
  | 'dashboard'
  | 'tower-twin'
  | 'towers'
  | 'operators'
  | 'sync-pipeline';

export type StructureType = 'SST 4-Leg' | 'SST 3-Leg' | 'Monopole';

export type AssetType = 'Sectoral Antenna' | 'RRU' | 'MW Dish';

export type AuditStatus = 'Verified' | 'Pending RF' | 'Mismatch';

export type RatType = 'LTE' | '5G NR';

export interface TelcoOperator {
  id: string;
  name: string;
  mcc: string;
  mnc: string;
  color: string;
  shortCode: string;
}

export interface FrequencyBand {
  id: string;
  operatorId: string;
  rat: RatType;
  band: string;
  frequencyLabel: string;
  arfcnMin: number;
  arfcnMax: number;
  bandwidthMhz: number;
  spectrumOffsetPct: number;
  spectrumWidthPct: number;
}

export interface TowerAsset {
  id: string;
  towerId: string;
  type: AssetType;
  ringNumber: number;
  heightMeters: number;
  azimuth: number; // 0-359 degrees
  mechanicalTilt: number;
  electricalTilt: number;
  operatorId: string;
  rat: RatType;
  band: string;
  frequencyLabel: string;
  arfcn: number;
  pci: number;
  peakRsrp: number; // dBm, e.g. -52.4
  confidence: number; // 0.0 - 1.0 SAM 3.1 score
  auditStatus: AuditStatus;
  mountAngleDeg: number; // placement angle around tower leg/ring
  radialOffset: number; // distance from tower center in meters
}

export interface DroneFlightFrame {
  index: number;
  scanTime: string;
  elapsedSec: number;
  lat: number;
  lon: number;
  altitudeAgl: number;
  orbitAngleDeg: number;
  orbitRadiusM: number;
  mcc: string;
  mnc: string;
  operatorName: string;
  rat: RatType;
  band: string;
  arfcn: number;
  pci: number;
  rsrp: number;
  rsrq: number;
  sinr: number;
  targetAssetId: string;
  rfMatched?: boolean;
  framePreviewUrl?: string;
  gimbalYawDeg?: number;
  gimbalPitchDeg?: number;
  focalLenMm?: number;
}

export interface SrtTelemetryPoint {
  index: number;
  startTimeSec: number;
  endTimeSec: number;
  scanTimeIso: string;
  epochMs: number;
  lat: number;
  lon: number;
  altitudeMsl: number;
  relAltM?: number;
  gimbalYawDeg?: number;
  gimbalPitchDeg?: number;
  focalLenMm?: number;
}

export interface SplatPointCloud {
  positions: Float32Array;
  colors: Float32Array;
  scales?: Float32Array;
  quats?: Float32Array;
  opacities?: Float32Array;
  pointCount: number;
  source: 'video-3dgs' | 'uploaded-file' | 'photogrammetry';
  sourceName: string;
  generatedAt: string;
}

export interface TowerMediaBundle {
  towerId: string;
  splat?: SplatPointCloud;
  framePreviews?: Record<number, string>;
  splatPreviewUrl?: string;
  samMaskUrl?: string;
  rfHeatmapUrl?: string;
  thumbnailUrl?: string;
  hasVideoStream?: boolean;
}

export interface TowerSite {
  id: string;
  code: string;
  name: string;
  region: string;
  address: string;
  lat: number;
  lon: number;
  structureType: StructureType;
  heightMeters: number;
  ringCount: number;
  groundElevationMsl: number;
  lastAuditAt: string;
  opnameProgress: number; // 0 - 100
  rfVerifiedProgress: number; // 0 - 100
  summary: string;
  thumbnailUrl: string;
  splatPreviewUrl: string;
  samMaskUrl: string;
  rfHeatmapUrl: string;
  assets: TowerAsset[];
  flightFrames: DroneFlightFrame[];
  splatPointCount?: number;
  videoSourceName?: string;
  srtSourceName?: string;
  rfCsvSourceName?: string;
}

export interface RawRfLogEntry {
  id: string;
  scan_time: string;
  lat: number;
  lon: number;
  altitude: number;
  mcc: string;
  mnc: string;
  operator_name: string;
  rat: RatType;
  freq: string;
  arfcn: number;
  pci: number;
  rsrp: number;
  rsrq: number;
  sinr: number;
  bandHint?: string;
  matchedTowerId?: string;
  matchedTowerName?: string;
  distanceMeters?: number;
  altitudeAgl?: number;
  decodedBand?: string;
  matchedAssetId?: string;
}

export interface WorkspaceProfile {
  displayName: string;
  roleTitle: string;
  unitCode: string;
}

export interface PipelineConfig {
  timeDriftOffsetSec: number;
  groundElevationDatumM: number;
  targetTowerId: string;
  lastFusionRunAt: string | null;
  lastMatchedCount: number;
  lastSplatCount?: number;
  colabBackendUrl?: string;
  useColabBackend?: boolean;
}

export interface ColabLogEntry {
  timestamp: string;
  level: string;
  logger?: string;
  module?: string;
  func?: string;
  line?: number;
  jobId?: string | null;
  message: string;
}

export interface FusionExecutionReport {
  towerId: string;
  towerName: string;
  videoFrameCount: number;
  srtCount: number;
  rfCount: number;
  splatPointCount: number;
  segmentedAssetCount: number;
  verifiedAssetCount: number;
  syncedFrameCount: number;
  timeDriftSec: number;
  datumM: number;
  jobId?: string;
  samMode?: string;
  gsplatMode?: string;
  samNotice?: string | null;
  gsplatNotice?: string | null;
  samNeuralDetections?: number;
  stageTimingsMs?: Record<string, number>;
  logs?: ColabLogEntry[];
  rustfsBucket?: string | null;
  rustfsSplatKey?: string | null;
  rustfsSplatUrl?: string | null;
  rustfsPlyUrl?: string | null;
  downloadSplatPath?: string;
  downloadPlyPath?: string;
}

export interface AuditSnapshot {
  id: string;
  towerId: string;
  capturedAt: string;
  sourceLabel: string;
  opnameProgress: number;
  rfVerifiedProgress: number;
  splatPointCount: number;
  assetCount: number;
  verifiedCount: number;
  assets: TowerAsset[];
  summary: string;
}

export interface AssetDiffItem {
  key: string;
  status: 'added' | 'removed' | 'changed' | 'unchanged';
  type: AssetType;
  ringNumber: number;
  band: string;
  pci: number;
  baseline?: TowerAsset;
  current?: TowerAsset;
  azimuthDeltaDeg: number;
  tiltDeltaDeg: number;
  rsrpDeltaDbm: number;
}

export interface AuditDiffSummary {
  baselineId: string;
  currentId: string;
  baselineDate: string;
  currentDate: string;
  addedCount: number;
  removedCount: number;
  changedCount: number;
  unchangedCount: number;
  avgRsrpDeltaDbm: number;
  items: AssetDiffItem[];
}

export interface AuthStatus {
  authRequired: boolean;
  claimed: boolean;
  envConfigured: boolean;
  authenticated: boolean;
}

export interface StorageStatus {
  backend: 'rustfs-s3' | 'local-disk';
  configured: boolean;
  connected: boolean;
  bucket: string;
  endpoint?: string;
  reason?: string;
}

export interface ColabJobProgress {
  jobId: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  stageIndex: number;
  progressPct: number;
  detail: string;
  error?: string;
  logs?: ColabLogEntry[];
}
