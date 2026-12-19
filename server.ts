import dotenv from 'dotenv';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { DatabaseSync } from 'node:sqlite';
import {
  CreateBucketCommand,
  DeleteObjectCommand,
  GetObjectCommand,
  HeadBucketCommand,
  HeadObjectCommand,
  PutObjectCommand,
  S3Client,
} from '@aws-sdk/client-s3';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import multer from 'multer';

if (process.env.AEROTOWER_SKIP_DOTENV !== '1') {
  dotenv.config();
}

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const DATA_DIR = path.resolve(process.env.AEROTOWER_DATA_DIR || path.join(process.cwd(), 'data'));
const MEDIA_DIR = path.resolve(DATA_DIR, 'media');
const TMP_UPLOAD_DIR = path.resolve(DATA_DIR, 'tmp_uploads');
const DB_PATH = path.resolve(process.env.AEROTOWER_DB_PATH || path.join(DATA_DIR, 'aerotower.db'));

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(MEDIA_DIR, { recursive: true });
fs.mkdirSync(TMP_UPLOAD_DIR, { recursive: true });

// Server-side Session Signing Key (never hardcoded; ephemeral fallback in memory if env unset)
const SESSION_SECRET = process.env.SESSION_SECRET?.trim() || crypto.randomBytes(32).toString('hex');
const ENV_API_KEY = process.env.AEROTOWER_API_KEY?.trim() || '';
const MAX_VIDEO_UPLOAD_MB = Math.max(256, Math.round(Number(process.env.MAX_VIDEO_UPLOAD_MB) || 1536));
const MAX_VIDEO_UPLOAD_BYTES = MAX_VIDEO_UPLOAD_MB * 1024 * 1024;
const UPLOAD_REQUEST_TIMEOUT_MS = 30 * 60 * 1000;
const ALLOWED_VIDEO_EXTENSIONS = new Set(['.mp4', '.mov', '.webm', '.mkv', '.m4v', '.avi']);

const db = new DatabaseSync(DB_PATH);
db.exec('PRAGMA journal_mode = WAL;');

db.exec(`
  CREATE TABLE IF NOT EXISTS towers (
    id TEXT PRIMARY KEY,
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    address TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    structure_type TEXT NOT NULL,
    height_meters REAL NOT NULL,
    ring_count INTEGER NOT NULL,
    ground_elevation_msl REAL NOT NULL,
    last_audit_at TEXT NOT NULL,
    opname_progress INTEGER NOT NULL DEFAULT 0,
    rf_verified_progress INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    thumbnail_url TEXT NOT NULL DEFAULT '',
    splat_preview_url TEXT NOT NULL DEFAULT '',
    sam_mask_url TEXT NOT NULL DEFAULT '',
    rf_heatmap_url TEXT NOT NULL DEFAULT '',
    splat_point_count INTEGER NOT NULL DEFAULT 0,
    video_source_name TEXT DEFAULT '',
    srt_source_name TEXT DEFAULT '',
    rf_csv_source_name TEXT DEFAULT '',
    assets_json TEXT NOT NULL DEFAULT '[]',
    flight_frames_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS tower_media (
    tower_id TEXT PRIMARY KEY,
    splat_path TEXT DEFAULT '',
    splat_point_count INTEGER NOT NULL DEFAULT 0,
    splat_source TEXT DEFAULT 'photogrammetry',
    splat_source_name TEXT DEFAULT '',
    splat_generated_at TEXT DEFAULT '',
    splat_preview_url TEXT DEFAULT '',
    sam_mask_url TEXT DEFAULT '',
    rf_heatmap_url TEXT DEFAULT '',
    thumbnail_url TEXT DEFAULT '',
    frame_previews_json TEXT NOT NULL DEFAULT '{}',
    rustfs_splat_key TEXT DEFAULT '',
    rustfs_video_key TEXT DEFAULT '',
    video_path TEXT DEFAULT '',
    frame_keys_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS operators (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mcc TEXT NOT NULL,
    mnc TEXT NOT NULL,
    color TEXT NOT NULL,
    short_code TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS bands (
    id TEXT PRIMARY KEY,
    operator_id TEXT NOT NULL,
    rat TEXT NOT NULL,
    band TEXT NOT NULL,
    frequency_label TEXT NOT NULL,
    arfcn_min INTEGER NOT NULL,
    arfcn_max INTEGER NOT NULL,
    bandwidth_mhz INTEGER NOT NULL,
    spectrum_offset_pct REAL NOT NULL,
    spectrum_width_pct REAL NOT NULL
  );

  CREATE TABLE IF NOT EXISTS rf_logs (
    id TEXT PRIMARY KEY,
    scan_time TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    altitude REAL NOT NULL,
    mcc TEXT NOT NULL,
    mnc TEXT NOT NULL,
    operator_name TEXT NOT NULL,
    rat TEXT NOT NULL,
    freq TEXT NOT NULL,
    arfcn INTEGER NOT NULL,
    pci INTEGER NOT NULL,
    rsrp REAL NOT NULL,
    rsrq REAL NOT NULL,
    sinr REAL NOT NULL,
    band_hint TEXT DEFAULT '',
    matched_tower_id TEXT DEFAULT '',
    matched_tower_name TEXT DEFAULT '',
    distance_meters REAL,
    altitude_agl REAL,
    decoded_band TEXT DEFAULT '',
    matched_asset_id TEXT DEFAULT ''
  );

  CREATE TABLE IF NOT EXISTS workspace_settings (
    id TEXT PRIMARY KEY,
    selected_tower_id TEXT NOT NULL DEFAULT '',
    pipeline_config_json TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    admin_passcode_hash TEXT DEFAULT '',
    updated_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS audit_snapshots (
    id TEXT PRIMARY KEY,
    tower_id TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    source_label TEXT NOT NULL,
    opname_progress INTEGER NOT NULL DEFAULT 0,
    rf_verified_progress INTEGER NOT NULL DEFAULT 0,
    splat_point_count INTEGER NOT NULL DEFAULT 0,
    assets_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT ''
  );
`);

// Safe column migrations for existing aerotower.db files
function ensureColumn(table: string, col: string, defSql: string) {
  const cols = db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
  if (!cols.some((c) => c.name === col)) {
    db.exec(`ALTER TABLE ${table} ADD COLUMN ${col} ${defSql};`);
  }
}

ensureColumn('workspace_settings', 'admin_passcode_hash', "TEXT DEFAULT ''");
ensureColumn('tower_media', 'rustfs_splat_key', "TEXT DEFAULT ''");
ensureColumn('tower_media', 'rustfs_video_key', "TEXT DEFAULT ''");
ensureColumn('tower_media', 'video_path', "TEXT DEFAULT ''");
ensureColumn('tower_media', 'frame_keys_json', "TEXT NOT NULL DEFAULT '{}'");

const ENV_COLAB_BACKEND_URL = process.env.COLAB_BACKEND_URL?.trim() || '';

function getColabLocalTargetUrl(): string {
  return (process.env.COLAB_LOCAL_URL?.trim() || 'http://127.0.0.1:8000').replace(/\/+$/, '');
}

const DEFAULT_PIPELINE_CONFIG = {
  timeDriftOffsetSec: -1.5,
  groundElevationDatumM: 6,
  targetTowerId: 'NEW_FROM_SCAN',
  lastFusionRunAt: null,
  lastMatchedCount: 0,
  lastSplatCount: 0,
  colabBackendUrl: ENV_COLAB_BACKEND_URL,
  useColabBackend: Boolean(ENV_COLAB_BACKEND_URL),
};

const DEFAULT_PROFILE = {
  displayName: 'RF Lead',
  roleTitle: 'Airborne 3DGS & RF Engineer',
  unitCode: 'OPNAME-01',
};

function sanitizeId(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 120) || 'tower';
}

function safeJsonParse<T>(raw: unknown, fallback: T): T {
  if (typeof raw !== 'string' || !raw.trim()) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function finiteOr(val: unknown, fallback: number): number {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function sanitizeVideoExtension(filename: string): string {
  const ext = path.extname(filename || '').toLowerCase();
  return ALLOWED_VIDEO_EXTENSIONS.has(ext) ? ext : '.mp4';
}

function sanitizeRustfsKey(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed || trimmed.includes('..') || trimmed.startsWith('/')) return '';
  return /^(?:raw|videos)\/[a-zA-Z0-9._/-]{1,180}$/.test(trimmed) ? trimmed : '';
}

function getVideoMimeType(nameOrPath: string): string {
  const ext = path.extname(nameOrPath).toLowerCase();
  switch (ext) {
    case '.webm':
      return 'video/webm';
    case '.mov':
      return 'video/quicktime';
    case '.mkv':
      return 'video/x-matroska';
    case '.m4v':
      return 'video/x-m4v';
    case '.avi':
      return 'video/x-msvideo';
    default:
      return 'video/mp4';
  }
}

function resolveConfinedPath(baseDir: string, ...parts: string[]): string {
  const resolved = path.resolve(baseDir, ...parts);
  if (!resolved.startsWith(baseDir + path.sep)) {
    throw new Error('Blocked out-of-bounds file path');
  }
  return resolved;
}

async function persistFileToLocalMediaDir(srcTempPath: string, destPath: string): Promise<void> {
  try {
    fs.renameSync(srcTempPath, destPath);
    return;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    if (code && code !== 'EXDEV') {
      throw err;
    }
  }
  await pipeline(fs.createReadStream(srcTempPath), fs.createWriteStream(destPath));
}

function cleanupStaleTempUploads(dir: string, maxAgeMs = 2 * 60 * 60 * 1000): void {
  try {
    const cutoff = Date.now() - maxAgeMs;
    for (const entry of fs.readdirSync(dir)) {
      const fullPath = resolveConfinedPath(dir, entry);
      const st = fs.statSync(fullPath);
      if (st.isFile() && st.mtimeMs < cutoff) {
        fs.unlinkSync(fullPath);
      }
    }
  } catch {
    // ignore cleanup failures
  }
}

// ---------- Server-Side Passcode Hashing & HMAC Bearer Session Auth ----------

function timingSafeMatch(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function hashPasscode(passcode: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(passcode, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

function verifyPasscodeHash(passcode: string, stored: string): boolean {
  const [salt, expectedHex] = stored.split(':');
  if (!salt || !expectedHex) return false;
  const derived = crypto.scryptSync(passcode, salt, 64);
  const expected = Buffer.from(expectedHex, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function getClaimedPasscodeHash(): string {
  const row = db
    .prepare('SELECT admin_passcode_hash FROM workspace_settings WHERE id = ?')
    .get('default') as { admin_passcode_hash?: string } | undefined;
  return String(row?.admin_passcode_hash || '');
}

function getAuthPolicy() {
  const envConfigured = Boolean(ENV_API_KEY);
  const claimed = Boolean(getClaimedPasscodeHash());
  return {
    envConfigured,
    claimed,
    authRequired: envConfigured || claimed,
  };
}

function verifyWorkspacePasscode(candidate: string): boolean {
  if (!candidate) return false;
  if (ENV_API_KEY) {
    return timingSafeMatch(candidate, ENV_API_KEY);
  }
  const claimedHash = getClaimedPasscodeHash();
  if (!claimedHash) return false;
  return verifyPasscodeHash(candidate, claimedHash);
}

function signSessionToken(ttlMs = 12 * 60 * 60 * 1000): { token: string; expiresAt: string } {
  const exp = Date.now() + ttlMs;
  const payload = Buffer.from(JSON.stringify({ sub: 'workspace-admin', exp }), 'utf8').toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(payload).digest('base64url');
  return {
    token: `${payload}.${sig}`,
    expiresAt: new Date(exp).toISOString(),
  };
}

function verifySessionToken(token: string): boolean {
  const parts = token.split('.');
  if (parts.length !== 2) return false;
  const [payloadB64, sigB64] = parts;
  const expectedSig = crypto.createHmac('sha256', SESSION_SECRET).update(payloadB64).digest('base64url');
  if (!timingSafeMatch(sigB64, expectedSig)) return false;
  try {
    const parsed = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf8')) as { exp?: number };
    return typeof parsed.exp === 'number' && parsed.exp > Date.now();
  } catch {
    return false;
  }
}

function isRequestAuthenticated(req: Request): boolean {
  const authHeader = String(req.headers.authorization || '');
  if (authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice(7).trim();
    if (verifySessionToken(token)) return true;
    if (ENV_API_KEY && timingSafeMatch(token, ENV_API_KEY)) return true;
  }
  const headerKey = String(req.headers['x-api-key'] || '').trim();
  if (headerKey && ENV_API_KEY && timingSafeMatch(headerKey, ENV_API_KEY)) {
    return true;
  }
  return false;
}

function requireMutationAuth(req: Request, res: Response, next: NextFunction) {
  const policy = getAuthPolicy();
  if (!policy.authRequired) {
    return next();
  }
  if (!isRequestAuthenticated(req)) {
    return res.status(401).json({
      error: 'Authentication required. Sign in with your workspace passcode or API key.',
      authRequired: true,
    });
  }
  return next();
}

function createAuthRateLimiter(maxAttempts = 12, windowMs = 5 * 60 * 1000) {
  const hits = new Map<string, number[]>();
  return {
    check(ip: string): { allowed: boolean; retryAfterSec: number } {
      const now = Date.now();
      if (hits.size > 500) {
        for (const [k, timestamps] of hits.entries()) {
          if (!timestamps.some((t) => now - t < windowMs)) {
            hits.delete(k);
          }
        }
      }
      const recent = (hits.get(ip) || []).filter((t) => now - t < windowMs);
      if (recent.length >= maxAttempts) {
        const retryAfterSec = Math.max(1, Math.ceil((recent[0] + windowMs - now) / 1000));
        hits.set(ip, recent);
        return { allowed: false, retryAfterSec };
      }
      recent.push(now);
      hits.set(ip, recent);
      return { allowed: true, retryAfterSec: 0 };
    },
    clear(ip: string) {
      hits.delete(ip);
    },
  };
}

const authRateLimiter = createAuthRateLimiter(12, 5 * 60 * 1000);

// ---------- RustFS / S3-Compatible Object Storage Adapter ----------

class RustFSAdapter {
  private endpoint: string;
  private accessKey: string;
  private secretKey: string;
  public bucket: string;
  private region: string;
  private client: S3Client | null = null;
  private bucketReady = false;

  constructor() {
    this.endpoint = (process.env.RUSTFS_ENDPOINT || '').trim();
    this.accessKey = (process.env.RUSTFS_ACCESS_KEY || '').trim();
    this.secretKey = (process.env.RUSTFS_SECRET_KEY || '').trim();
    this.bucket = (process.env.RUSTFS_BUCKET || 'aerotower-scans').trim() || 'aerotower-scans';
    this.region = (process.env.RUSTFS_REGION || 'us-east-1').trim() || 'us-east-1';
  }

  get configured(): boolean {
    return Boolean(this.endpoint && this.accessKey && this.secretKey);
  }

  private getClient(): S3Client | null {
    if (!this.configured) return null;
    if (!this.client) {
      this.client = new S3Client({
        endpoint: this.endpoint,
        region: this.region,
        forcePathStyle: true,
        credentials: {
          accessKeyId: this.accessKey,
          secretAccessKey: this.secretKey,
        },
      });
    }
    return this.client;
  }

  async ensureBucket(): Promise<{
    backend: 'rustfs-s3' | 'local-disk';
    configured: boolean;
    connected: boolean;
    bucket: string;
    endpoint?: string;
    reason?: string;
  }> {
    if (!this.configured) {
      return {
        backend: 'local-disk',
        configured: false,
        connected: false,
        bucket: this.bucket,
        reason: 'Set RUSTFS_ENDPOINT, RUSTFS_ACCESS_KEY, RUSTFS_SECRET_KEY to enable S3/RustFS',
      };
    }
    const client = this.getClient()!;
    try {
      if (!this.bucketReady) {
        try {
          await client.send(new HeadBucketCommand({ Bucket: this.bucket }));
        } catch {
          await client.send(new CreateBucketCommand({ Bucket: this.bucket }));
        }
        this.bucketReady = true;
      }
      return {
        backend: 'rustfs-s3',
        configured: true,
        connected: true,
        bucket: this.bucket,
        endpoint: this.endpoint,
      };
    } catch (err) {
      return {
        backend: 'local-disk',
        configured: true,
        connected: false,
        bucket: this.bucket,
        endpoint: this.endpoint,
        reason: err instanceof Error ? err.message : 'RustFS connection failed',
      };
    }
  }

  async putObject(key: string, body: Buffer, contentType: string): Promise<boolean> {
    const status = await this.ensureBucket();
    if (!status.connected) return false;
    const client = this.getClient();
    if (!client) return false;
    await client.send(
      new PutObjectCommand({
        Bucket: this.bucket,
        Key: key,
        Body: body,
        ContentType: contentType,
      })
    );
    return true;
  }

  async putFileStream(key: string, filePath: string, contentType: string): Promise<boolean> {
    const status = await this.ensureBucket();
    if (!status.connected) return false;
    const client = this.getClient();
    if (!client) return false;
    const stat = fs.statSync(filePath);
    const stream = fs.createReadStream(filePath);
    try {
      await client.send(
        new PutObjectCommand({
          Bucket: this.bucket,
          Key: key,
          Body: stream,
          ContentLength: stat.size,
          ContentType: contentType,
        })
      );
      return true;
    } finally {
      stream.destroy();
    }
  }

  async getObjectBuffer(key: string): Promise<Buffer | null> {
    if (!key) return null;
    const client = this.getClient();
    if (!client) return null;
    try {
      const resp = await client.send(
        new GetObjectCommand({
          Bucket: this.bucket,
          Key: key,
        })
      );
      if (!resp.Body) return null;
      const bytes = await resp.Body.transformToByteArray();
      return Buffer.from(bytes);
    } catch {
      return null;
    }
  }

  async headObjectSize(key: string): Promise<number | null> {
    if (!key) return null;
    const client = this.getClient();
    if (!client) return null;
    try {
      const resp = await client.send(
        new HeadObjectCommand({
          Bucket: this.bucket,
          Key: key,
        })
      );
      return typeof resp.ContentLength === 'number' ? resp.ContentLength : null;
    } catch {
      return null;
    }
  }

  async getObjectRangeStream(
    key: string,
    rangeHeader?: string
  ): Promise<{ stream: Readable; contentLength?: number; contentRange?: string } | null> {
    if (!key) return null;
    const client = this.getClient();
    if (!client) return null;
    try {
      const resp = await client.send(
        new GetObjectCommand({
          Bucket: this.bucket,
          Key: key,
          ...(rangeHeader ? { Range: rangeHeader } : {}),
        })
      );
      if (!resp.Body) return null;
      const nodeStream =
        resp.Body instanceof Readable
          ? resp.Body
          : Readable.fromWeb(resp.Body.transformToWebStream() as Parameters<typeof Readable.fromWeb>[0]);
      return {
        stream: nodeStream,
        contentLength: resp.ContentLength,
        contentRange: resp.ContentRange,
      };
    } catch {
      return null;
    }
  }

  async deleteObject(key: string): Promise<boolean> {
    if (!key) return false;
    const client = this.getClient();
    if (!client) return false;
    try {
      await client.send(
        new DeleteObjectCommand({
          Bucket: this.bucket,
          Key: key,
        })
      );
      return true;
    } catch {
      return false;
    }
  }
}

const rustfs = new RustFSAdapter();

function parseByteRange(rangeHeader: string | undefined, totalSize: number): { start: number; end: number } | null {
  if (!rangeHeader || !rangeHeader.startsWith('bytes=')) return null;
  const spec = rangeHeader.slice(6).split(',')[0].trim();
  const [startStr, endStr] = spec.split('-');
  let start = startStr ? Number(startStr) : NaN;
  let end = endStr ? Number(endStr) : NaN;
  if (!Number.isFinite(start) && Number.isFinite(end)) {
    const suffixLen = Math.max(1, end);
    start = Math.max(0, totalSize - suffixLen);
    end = totalSize - 1;
  } else {
    if (!Number.isFinite(start)) start = 0;
    if (!Number.isFinite(end) || end >= totalSize) end = totalSize - 1;
  }
  if (start < 0 || start > end || start >= totalSize) return null;
  return { start, end };
}

async function cleanupTowerMediaArtifacts(mediaRow: Record<string, unknown> | undefined) {
  if (!mediaRow) return;
  const localPaths = [mediaRow.splat_path, mediaRow.video_path].map((v) => String(v || ''));
  const s3Keys = [mediaRow.rustfs_splat_key, mediaRow.rustfs_video_key].map((v) => String(v || ''));

  try {
    const frameKeys = JSON.parse(String(mediaRow.frame_keys_json || '{}')) as Record<string, string>;
    Object.values(frameKeys).forEach((ref) => {
      if (ref.startsWith('disk:')) localPaths.push(ref.slice(5));
      else if (ref.startsWith('s3:')) s3Keys.push(ref.slice(3));
    });
  } catch {
    // ignore malformed frame_keys_json
  }

  for (const p of localPaths) {
    if (p && p.startsWith(MEDIA_DIR + path.sep) && fs.existsSync(p)) {
      try {
        fs.unlinkSync(p);
      } catch {
        // ignore
      }
    }
  }
  await Promise.all(s3Keys.filter(Boolean).map((k) => rustfs.deleteObject(k)));
}

// ---------- Database Query Helpers ----------

function getSettingsRow() {
  const row = db
    .prepare('SELECT * FROM workspace_settings WHERE id = ?')
    .get('default') as
    | {
        selected_tower_id: string;
        pipeline_config_json: string;
        profile_json: string;
      }
    | undefined;

  if (!row) {
    return {
      selectedTowerId: '',
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      profile: DEFAULT_PROFILE,
    };
  }
  const parsedCfg = safeJsonParse<Record<string, unknown>>(row.pipeline_config_json, {});
  const parsedProfile = safeJsonParse<Record<string, unknown>>(row.profile_json, {});
  const hasStoredColabUrl =
    typeof parsedCfg.colabBackendUrl === 'string' && parsedCfg.colabBackendUrl.trim().length > 0;
  return {
    selectedTowerId: row.selected_tower_id || '',
    pipelineConfig: {
      ...DEFAULT_PIPELINE_CONFIG,
      ...parsedCfg,
      colabBackendUrl: hasStoredColabUrl
        ? parsedCfg.colabBackendUrl
        : DEFAULT_PIPELINE_CONFIG.colabBackendUrl,
      useColabBackend:
        typeof parsedCfg.useColabBackend === 'boolean' &&
        !(ENV_COLAB_BACKEND_URL && !hasStoredColabUrl)
          ? parsedCfg.useColabBackend
          : DEFAULT_PIPELINE_CONFIG.useColabBackend,
    },
    profile: { ...DEFAULT_PROFILE, ...parsedProfile },
  };
}

function mapTowerRow(r: Record<string, unknown>) {
  return {
    id: String(r.id),
    code: String(r.code),
    name: String(r.name),
    region: String(r.region),
    address: String(r.address),
    lat: Number(r.lat),
    lon: Number(r.lon),
    structureType: String(r.structure_type),
    heightMeters: Number(r.height_meters),
    ringCount: Number(r.ring_count),
    groundElevationMsl: Number(r.ground_elevation_msl),
    lastAuditAt: String(r.last_audit_at),
    opnameProgress: Number(r.opname_progress),
    rfVerifiedProgress: Number(r.rf_verified_progress),
    summary: String(r.summary || ''),
    thumbnailUrl: String(r.thumbnail_url || ''),
    splatPreviewUrl: String(r.splat_preview_url || ''),
    samMaskUrl: String(r.sam_mask_url || ''),
    rfHeatmapUrl: String(r.rf_heatmap_url || ''),
    splatPointCount: Number(r.splat_point_count || 0),
    videoSourceName: r.video_source_name ? String(r.video_source_name) : undefined,
    srtSourceName: r.srt_source_name ? String(r.srt_source_name) : undefined,
    rfCsvSourceName: r.rf_csv_source_name ? String(r.rf_csv_source_name) : undefined,
    assets: safeJsonParse<unknown[]>(r.assets_json, []),
    flightFrames: safeJsonParse<unknown[]>(r.flight_frames_json, []),
  };
}

function listTowersFromDb() {
  const rows = db.prepare('SELECT * FROM towers ORDER BY updated_at DESC').all() as Record<string, unknown>[];
  return rows.map(mapTowerRow);
}

function listOperatorsFromDb() {
  const rows = db.prepare('SELECT * FROM operators ORDER BY name ASC').all() as Record<string, unknown>[];
  return rows.map((r) => ({
    id: String(r.id),
    name: String(r.name),
    mcc: String(r.mcc),
    mnc: String(r.mnc),
    color: String(r.color),
    shortCode: String(r.short_code),
  }));
}

function listBandsFromDb() {
  const rows = db.prepare('SELECT * FROM bands ORDER BY arfcn_min ASC').all() as Record<string, unknown>[];
  return rows.map((r) => ({
    id: String(r.id),
    operatorId: String(r.operator_id),
    rat: String(r.rat),
    band: String(r.band),
    frequencyLabel: String(r.frequency_label),
    arfcnMin: Number(r.arfcn_min),
    arfcnMax: Number(r.arfcn_max),
    bandwidthMhz: Number(r.bandwidth_mhz),
    spectrumOffsetPct: Number(r.spectrum_offset_pct),
    spectrumWidthPct: Number(r.spectrum_width_pct),
  }));
}

function listRfLogsFromDb() {
  const rows = db.prepare('SELECT * FROM rf_logs ORDER BY scan_time DESC').all() as Record<string, unknown>[];
  return rows.map((r) => ({
    id: String(r.id),
    scan_time: String(r.scan_time),
    lat: Number(r.lat),
    lon: Number(r.lon),
    altitude: Number(r.altitude),
    mcc: String(r.mcc),
    mnc: String(r.mnc),
    operator_name: String(r.operator_name),
    rat: String(r.rat),
    freq: String(r.freq),
    arfcn: Number(r.arfcn),
    pci: Number(r.pci),
    rsrp: Number(r.rsrp),
    rsrq: Number(r.rsrq),
    sinr: Number(r.sinr),
    ...(r.band_hint ? { bandHint: String(r.band_hint) } : {}),
    ...(r.matched_tower_id ? { matchedTowerId: String(r.matched_tower_id) } : {}),
    ...(r.matched_tower_name ? { matchedTowerName: String(r.matched_tower_name) } : {}),
    ...(r.distance_meters !== null && r.distance_meters !== undefined
      ? { distanceMeters: Number(r.distance_meters) }
      : {}),
    ...(r.altitude_agl !== null && r.altitude_agl !== undefined
      ? { altitudeAgl: Number(r.altitude_agl) }
      : {}),
    ...(r.decoded_band ? { decodedBand: String(r.decoded_band) } : {}),
    ...(r.matched_asset_id ? { matchedAssetId: String(r.matched_asset_id) } : {}),
  }));
}

function listMediaMetaFromDb() {
  const rows = db.prepare('SELECT * FROM tower_media').all() as Record<string, unknown>[];
  const out: Record<string, Record<string, unknown>> = {};
  for (const r of rows) {
    const tid = String(r.tower_id);
    const splatPath = String(r.splat_path || '');
    const rustfsSplatKey = String(r.rustfs_splat_key || '');
    out[tid] = {
      towerId: tid,
      hasSplatBinary: Boolean((splatPath && fs.existsSync(splatPath)) || rustfsSplatKey),
      splatPointCount: Number(r.splat_point_count || 0),
      splatSource: String(r.splat_source || 'photogrammetry'),
      splatSourceName: String(r.splat_source_name || ''),
      splatGeneratedAt: String(r.splat_generated_at || ''),
      splatPreviewUrl: r.splat_preview_url ? String(r.splat_preview_url) : undefined,
      samMaskUrl: r.sam_mask_url ? String(r.sam_mask_url) : undefined,
      rfHeatmapUrl: r.rf_heatmap_url ? String(r.rf_heatmap_url) : undefined,
      thumbnailUrl: r.thumbnail_url ? String(r.thumbnail_url) : undefined,
      framePreviews: safeJsonParse<Record<string, string>>(r.frame_previews_json, {}),
      hasVideoStream: Boolean((r.video_path && fs.existsSync(String(r.video_path))) || r.rustfs_video_key),
    };
  }
  return out;
}

function listSnapshotsForTower(towerId: string) {
  const rows = db
    .prepare('SELECT * FROM audit_snapshots WHERE tower_id = ? ORDER BY captured_at DESC')
    .all(towerId) as Record<string, unknown>[];
  return rows.map((r) => {
    const assets = safeJsonParse<Array<{ auditStatus?: string }>>(r.assets_json, []);
    const verifiedCount = assets.filter((a) => a.auditStatus === 'Verified').length;
    return {
      id: String(r.id),
      towerId: String(r.tower_id),
      capturedAt: String(r.captured_at),
      sourceLabel: String(r.source_label),
      opnameProgress: Number(r.opname_progress || 0),
      rfVerifiedProgress: Number(r.rf_verified_progress || 0),
      splatPointCount: Number(r.splat_point_count || 0),
      assetCount: assets.length,
      verifiedCount,
      assets,
      summary: String(r.summary || ''),
    };
  });
}

function upsertTowerInDb(tower: Record<string, unknown>) {
  const id = String(tower.id || '').trim();
  const name = String(tower.name || '').trim();
  const lat = Number(tower.lat);
  const lon = Number(tower.lon);
  if (
    !id ||
    !name ||
    !Number.isFinite(lat) ||
    !Number.isFinite(lon) ||
    Math.abs(lat) > 90 ||
    Math.abs(lon) > 180
  ) {
    throw new Error('Invalid tower record: id, name, valid lat (-90..90), and valid lon (-180..180) are required');
  }
  const framesRaw = Array.isArray(tower.flightFrames) ? tower.flightFrames : [];
  // Keep lightweight frame URLs or empty metadata inside flight_frames_json (never giant data URIs)
  const compactFrames = framesRaw.map((f: Record<string, unknown>) => {
    const preview = typeof f.framePreviewUrl === 'string' && !f.framePreviewUrl.startsWith('data:image/jpeg')
      ? f.framePreviewUrl
      : undefined;
    return preview ? { ...f, framePreviewUrl: preview } : { ...f, framePreviewUrl: undefined };
  });
  const nowIso = new Date().toISOString();

  db.prepare(`
    INSERT INTO towers (
      id, code, name, region, address, lat, lon, structure_type, height_meters, ring_count,
      ground_elevation_msl, last_audit_at, opname_progress, rf_verified_progress, summary,
      thumbnail_url, splat_preview_url, sam_mask_url, rf_heatmap_url, splat_point_count,
      video_source_name, srt_source_name, rf_csv_source_name, assets_json, flight_frames_json, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      code=excluded.code,
      name=excluded.name,
      region=excluded.region,
      address=excluded.address,
      lat=excluded.lat,
      lon=excluded.lon,
      structure_type=excluded.structure_type,
      height_meters=excluded.height_meters,
      ring_count=excluded.ring_count,
      ground_elevation_msl=excluded.ground_elevation_msl,
      last_audit_at=excluded.last_audit_at,
      opname_progress=excluded.opname_progress,
      rf_verified_progress=excluded.rf_verified_progress,
      summary=excluded.summary,
      thumbnail_url=excluded.thumbnail_url,
      splat_preview_url=excluded.splat_preview_url,
      sam_mask_url=excluded.sam_mask_url,
      rf_heatmap_url=excluded.rf_heatmap_url,
      splat_point_count=excluded.splat_point_count,
      video_source_name=excluded.video_source_name,
      srt_source_name=excluded.srt_source_name,
      rf_csv_source_name=excluded.rf_csv_source_name,
      assets_json=excluded.assets_json,
      flight_frames_json=excluded.flight_frames_json,
      updated_at=excluded.updated_at
  `).run(
    id,
    String(tower.code || id.toUpperCase().slice(0, 12)),
    name,
    String(tower.region || 'Field Scan'),
    String(tower.address || `GPS ${lat.toFixed(5)}, ${lon.toFixed(5)}`),
    lat,
    lon,
    String(tower.structureType || 'SST 4-Leg'),
    finiteOr(tower.heightMeters, 60),
    Math.max(4, Math.round(finiteOr(tower.ringCount, 15))),
    finiteOr(tower.groundElevationMsl, 0),
    String(tower.lastAuditAt || nowIso),
    Math.round(finiteOr(tower.opnameProgress, 0)),
    Math.round(finiteOr(tower.rfVerifiedProgress, 0)),
    String(tower.summary || ''),
    String(tower.thumbnailUrl || ''),
    String(tower.splatPreviewUrl || ''),
    String(tower.samMaskUrl || ''),
    String(tower.rfHeatmapUrl || ''),
    Math.max(0, Math.round(finiteOr(tower.splatPointCount, 0))),
    String(tower.videoSourceName || ''),
    String(tower.srtSourceName || ''),
    String(tower.rfCsvSourceName || ''),
    JSON.stringify(Array.isArray(tower.assets) ? tower.assets : []),
    JSON.stringify(compactFrames),
    nowIso
  );
}

// Multipart upload configuration (streamed to disk temp then persisted to RustFS or confined MEDIA_DIR)
const uploadMiddleware = multer({
  dest: TMP_UPLOAD_DIR,
  limits: {
    fileSize: MAX_VIDEO_UPLOAD_BYTES, // Configurable max per uploaded drone video / point cloud (default 1.5 GB)
    files: 80,
  },
});

function cleanupTempFiles(files: Express.Multer.File[]) {
  for (const f of files) {
    try {
      if (f.path && fs.existsSync(f.path)) fs.unlinkSync(f.path);
    } catch {
      // ignore cleanup error
    }
  }
}

function createColabProxyMiddleware() {
  return (req: Request, res: Response) => {
    req.setTimeout?.(0);
    res.setTimeout?.(0);
    const rawTarget = getColabLocalTargetUrl();
    let targetUrl: URL;
    try {
      targetUrl = new URL(rawTarget);
    } catch {
      return res.status(500).json({ error: 'Invalid server COLAB_LOCAL_URL configuration' });
    }

    const basePath = targetUrl.pathname.replace(/\/+$/, '');
    const upstreamPath = `${basePath}${req.url && req.url.startsWith('/') ? req.url : `/${req.url || ''}`}`;
    const headers: http.OutgoingHttpHeaders = { ...req.headers };
    delete headers.connection;
    headers.host = targetUrl.host;
    headers['x-forwarded-host'] = req.headers.host || '';
    headers['x-forwarded-proto'] = req.protocol;

    const transport = targetUrl.protocol === 'https:' ? https : http;
    const proxyReq = transport.request(
      {
        protocol: targetUrl.protocol,
        hostname: targetUrl.hostname,
        port: targetUrl.port || (targetUrl.protocol === 'https:' ? 443 : 80),
        method: req.method,
        path: upstreamPath,
        headers,
      },
      (proxyRes) => {
        res.status(proxyRes.statusCode || 502);
        for (const [key, value] of Object.entries(proxyRes.headers)) {
          if (value !== undefined && key.toLowerCase() !== 'transfer-encoding') {
            res.setHeader(key, value);
          }
        }
        res.flushHeaders?.();
        proxyRes.on('error', () => {
          if (!res.writableEnded) res.end();
        });
        proxyRes.pipe(res);
      }
    );

    proxyReq.setTimeout(0);
    proxyReq.on('error', (err) => {
      if (!res.headersSent) {
        res.status(502).json({
          error: `Local Colab GPU service unreachable at ${rawTarget}: ${err.message}`,
        });
      } else {
        res.end();
      }
    });

    req.on('aborted', () => {
      proxyReq.destroy();
    });

    req.on('error', () => {
      proxyReq.destroy();
    });

    res.on('close', () => {
      if (!res.writableEnded) {
        proxyReq.destroy();
      }
    });

    req.pipe(proxyReq);
  };
}

async function buildExpressApp() {
  cleanupStaleTempUploads(TMP_UPLOAD_DIR);
  const app = express();
  app.set('trust proxy', 1);

  // Mount raw streaming reverse-proxy to local Colab GPU FastAPI before JSON body parsing
  app.use('/colab-gpu', createColabProxyMiddleware());

  app.use(express.json({ limit: '16mb' }));

  // Health & Storage Checks
  app.get('/api/health', (_req: Request, res: Response) => {
    const auth = getAuthPolicy();
    res.json({
      status: 'ok',
      engine: 'express-sqlite',
      dbPath: DB_PATH,
      towersCount: listTowersFromDb().length,
      authRequired: auth.authRequired,
      maxVideoUploadMb: MAX_VIDEO_UPLOAD_MB,
      rustfsConfigured: rustfs.configured,
    });
  });

  app.get('/api/storage/status', async (_req: Request, res: Response) => {
    const st = await rustfs.ensureBucket();
    res.json(st);
  });

  // Auth Endpoints (Passcode Claim + Login -> In-Memory Bearer Token)
  app.get('/api/auth/status', (req: Request, res: Response) => {
    const policy = getAuthPolicy();
    res.json({
      ...policy,
      authenticated: policy.authRequired ? isRequestAuthenticated(req) : true,
    });
  });

  app.post('/api/auth/claim', (req: Request, res: Response) => {
    const clientIp = req.ip || 'local';
    const rl = authRateLimiter.check(clientIp);
    if (!rl.allowed) {
      res.setHeader('Retry-After', String(rl.retryAfterSec));
      return res.status(429).json({
        error: `Too many authentication attempts. Try again in ${rl.retryAfterSec}s.`,
      });
    }
    const policy = getAuthPolicy();
    if (policy.envConfigured || policy.claimed) {
      return res.status(409).json({
        error: 'Workspace passcode is already configured. Please sign in instead.',
      });
    }
    const passcode = String((req.body as Record<string, unknown>)?.passcode || '').trim();
    if (passcode.length < 6) {
      return res.status(400).json({ error: 'Workspace passcode must be at least 6 characters.' });
    }
    authRateLimiter.clear(clientIp);
    const hash = hashPasscode(passcode);
    const nowIso = new Date().toISOString();
    const current = getSettingsRow();
    db.prepare(`
      INSERT INTO workspace_settings (id, selected_tower_id, pipeline_config_json, profile_json, admin_passcode_hash, updated_at)
      VALUES ('default', ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        admin_passcode_hash = CASE
          WHEN COALESCE(admin_passcode_hash, '') = '' THEN excluded.admin_passcode_hash
          ELSE admin_passcode_hash
        END,
        updated_at = excluded.updated_at
    `).run(
      current.selectedTowerId || '',
      JSON.stringify(current.pipelineConfig),
      JSON.stringify(current.profile),
      hash,
      nowIso
    );
    const session = signSessionToken();
    res.json({ ok: true, ...session, claimed: true });
  });

  app.post('/api/auth/login', (req: Request, res: Response) => {
    const clientIp = req.ip || 'local';
    const rl = authRateLimiter.check(clientIp);
    if (!rl.allowed) {
      res.setHeader('Retry-After', String(rl.retryAfterSec));
      return res.status(429).json({
        error: `Too many login attempts. Try again in ${rl.retryAfterSec}s.`,
      });
    }
    const policy = getAuthPolicy();
    if (!policy.authRequired) {
      authRateLimiter.clear(clientIp);
      const session = signSessionToken();
      return res.json({ ok: true, ...session });
    }
    const passcode = String((req.body as Record<string, unknown>)?.passcode || '').trim();
    if (!verifyWorkspacePasscode(passcode)) {
      return res.status(401).json({ error: 'Invalid workspace passcode or API key.' });
    }
    authRateLimiter.clear(clientIp);
    const session = signSessionToken();
    return res.json({ ok: true, ...session });
  });

  // Bootstrap Hydration
  app.get('/api/bootstrap', (_req: Request, res: Response) => {
    const settings = getSettingsRow();
    res.json({
      towers: listTowersFromDb(),
      operators: listOperatorsFromDb(),
      bands: listBandsFromDb(),
      rawLogs: listRfLogsFromDb(),
      mediaMeta: listMediaMetaFromDb(),
      selectedTowerId: settings.selectedTowerId,
      pipelineConfig: settings.pipelineConfig,
      profile: settings.profile,
    });
  });

  // Workspace Settings (Protected)
  app.put('/api/config', requireMutationAuth, (req: Request, res: Response) => {
    const current = getSettingsRow();
    const body = (req.body || {}) as Record<string, unknown>;
    const selectedTowerId =
      typeof body.selectedTowerId === 'string' ? body.selectedTowerId : current.selectedTowerId;

    let nextPipelineConfig = current.pipelineConfig;
    if (body.pipelineConfig && typeof body.pipelineConfig === 'object') {
      const rawCfg = body.pipelineConfig as Record<string, unknown>;
      // Validate colabBackendUrl protocol if provided (or allow built-in '/colab-gpu' proxy path)
      if (typeof rawCfg.colabBackendUrl === 'string' && rawCfg.colabBackendUrl.trim()) {
        const trimmedUrl = rawCfg.colabBackendUrl.trim();
        if (trimmedUrl !== '/colab-gpu') {
          try {
            const parsed = new URL(trimmedUrl);
            if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
              return res.status(400).json({ error: 'Colab backend URL must use http:// or https://' });
            }
          } catch {
            return res.status(400).json({ error: 'Invalid Colab backend URL format' });
          }
        }
      }
      nextPipelineConfig = { ...current.pipelineConfig, ...rawCfg };
    }

    const profile =
      body.profile && typeof body.profile === 'object'
        ? { ...current.profile, ...(body.profile as Record<string, unknown>) }
        : current.profile;

    db.prepare(`
      INSERT INTO workspace_settings (id, selected_tower_id, pipeline_config_json, profile_json, updated_at)
      VALUES ('default', ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        selected_tower_id=excluded.selected_tower_id,
        pipeline_config_json=excluded.pipeline_config_json,
        profile_json=excluded.profile_json,
        updated_at=excluded.updated_at
    `).run(
      selectedTowerId,
      JSON.stringify(nextPipelineConfig),
      JSON.stringify(profile),
      new Date().toISOString()
    );
    res.json({ ok: true, selectedTowerId, pipelineConfig: nextPipelineConfig, profile });
  });

  app.post('/api/workspace/clear', requireMutationAuth, async (req: Request, res: Response) => {
    if (String(req.headers['x-confirm-clear'] || '') !== 'true') {
      return res.status(400).json({
        error: 'Explicit confirmation header (X-Confirm-Clear: true) is required to clear workspace records.',
      });
    }
    const mediaRows = db.prepare('SELECT * FROM tower_media').all() as Record<string, unknown>[];
    await Promise.all(mediaRows.map((row) => cleanupTowerMediaArtifacts(row)));

    db.exec(`
      DELETE FROM towers;
      DELETE FROM tower_media;
      DELETE FROM operators;
      DELETE FROM bands;
      DELETE FROM rf_logs;
      DELETE FROM audit_snapshots;
      UPDATE workspace_settings SET selected_tower_id = '' WHERE id = 'default';
    `);
    for (const dir of [MEDIA_DIR, TMP_UPLOAD_DIR]) {
      try {
        for (const f of fs.readdirSync(dir)) {
          const target = resolveConfinedPath(dir, f);
          if (fs.statSync(target).isFile()) fs.unlinkSync(target);
        }
      } catch {
        // ignore missing files
      }
    }
    res.json({ ok: true });
  });

  // Towers CRUD
  app.get('/api/towers', (_req: Request, res: Response) => {
    res.json({ towers: listTowersFromDb() });
  });

  app.post('/api/towers', requireMutationAuth, (req: Request, res: Response) => {
    try {
      const payload = req.body as Record<string, unknown>;
      upsertTowerInDb(payload);
      res.json({ ok: true, id: String(payload.id) });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid tower payload' });
    }
  });

  app.delete('/api/towers/:id', requireMutationAuth, async (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    const mediaRow = db.prepare('SELECT * FROM tower_media WHERE tower_id = ?').get(id) as
      | Record<string, unknown>
      | undefined;
    await cleanupTowerMediaArtifacts(mediaRow);

    db.prepare('DELETE FROM towers WHERE id = ?').run(id);
    db.prepare('DELETE FROM audit_snapshots WHERE tower_id = ?').run(id);
    db.prepare('DELETE FROM tower_media WHERE tower_id = ?').run(id);
    res.json({ ok: true });
  });

  // Multi-Survey Audit Snapshots (Time-Series Diff History)
  app.get('/api/towers/:id/snapshots', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    res.json({ snapshots: listSnapshotsForTower(id) });
  });

  app.post('/api/towers/:id/snapshots', requireMutationAuth, (req: Request, res: Response) => {
    const towerId = String(req.params.id || '').trim();
    if (!towerId) return res.status(400).json({ error: 'Missing tower id' });

    const body = (req.body || {}) as Record<string, unknown>;
    const towerRow = db.prepare('SELECT * FROM towers WHERE id = ?').get(towerId) as
      | Record<string, unknown>
      | undefined;

    const snapshotId = String(body.id || `snap-${Date.now()}-${crypto.randomBytes(3).toString('hex')}`);
    const capturedAt = String(body.capturedAt || new Date().toISOString());
    const sourceLabel = String(
      body.sourceLabel || (towerRow ? String(towerRow.last_audit_at) : 'Manual Audit Snapshot')
    );
    const opnameProgress = Math.round(
      finiteOr(body.opnameProgress !== undefined ? body.opnameProgress : towerRow?.opname_progress, 0)
    );
    const rfVerifiedProgress = Math.round(
      finiteOr(body.rfVerifiedProgress !== undefined ? body.rfVerifiedProgress : towerRow?.rf_verified_progress, 0)
    );
    const splatPointCount = Math.max(
      0,
      Math.round(finiteOr(body.splatPointCount !== undefined ? body.splatPointCount : towerRow?.splat_point_count, 0))
    );
    const assets = Array.isArray(body.assets)
      ? body.assets
      : towerRow
        ? safeJsonParse<unknown[]>(towerRow.assets_json, [])
        : [];
    const summary = String(body.summary || (towerRow ? String(towerRow.summary || '') : ''));

    db.prepare(`
      INSERT INTO audit_snapshots (
        id, tower_id, captured_at, source_label, opname_progress, rf_verified_progress,
        splat_point_count, assets_json, summary
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `).run(
      snapshotId,
      towerId,
      capturedAt,
      sourceLabel,
      opnameProgress,
      rfVerifiedProgress,
      splatPointCount,
      JSON.stringify(assets),
      summary
    );

    const snapshots = listSnapshotsForTower(towerId);
    res.json({
      ok: true,
      snapshot: snapshots.find((s) => s.id === snapshotId),
      snapshots,
    });
  });

  app.delete(
    '/api/towers/:id/snapshots/:snapshotId',
    requireMutationAuth,
    (req: Request, res: Response) => {
      const towerId = String(req.params.id || '');
      const snapshotId = String(req.params.snapshotId || '');
      db.prepare('DELETE FROM audit_snapshots WHERE id = ? AND tower_id = ?').run(snapshotId, towerId);
      res.json({ ok: true });
    }
  );

  // Multipart Streaming Upload for Drone Video + .splat + JPEG Frame Previews (RustFS / Confined Disk)
  app.post(
    '/api/towers/:id/media-upload',
    requireMutationAuth,
    (req: Request, res: Response, next: NextFunction) => {
      req.setTimeout?.(UPLOAD_REQUEST_TIMEOUT_MS);
      res.setTimeout?.(UPLOAD_REQUEST_TIMEOUT_MS);
      req.on('aborted', () => {
        // Reclaim orphaned partial uploads quickly if client disconnects mid-stream
        cleanupStaleTempUploads(TMP_UPLOAD_DIR, 5 * 60 * 1000);
      });
      next();
    },
    uploadMiddleware.fields([
      { name: 'video', maxCount: 1 },
      { name: 'splat', maxCount: 1 },
      { name: 'frames', maxCount: 64 },
    ]),
    async (req: Request, res: Response) => {
      const id = String(req.params.id || '');
      const safeId = sanitizeId(id);
      const filesMap = (req.files || {}) as Record<string, Express.Multer.File[]>;
      const allTempFiles = Object.values(filesMap).flat();

      try {
        if (!id) {
          return res.status(400).json({ error: 'Missing tower id' });
        }

        const existing = db.prepare('SELECT * FROM tower_media WHERE tower_id = ?').get(id) as
          | Record<string, unknown>
          | undefined;

        const framePreviews: Record<string, string> = safeJsonParse<Record<string, string>>(
          existing?.frame_previews_json,
          {}
        );
        const frameKeys: Record<string, string> = safeJsonParse<Record<string, string>>(
          existing?.frame_keys_json,
          {}
        );

        let rustfsVideoKey = String(existing?.rustfs_video_key || '');
        let localVideoPath = String(existing?.video_path || '');
        let rustfsSplatKey = String(existing?.rustfs_splat_key || '');
        let localSplatPath = String(existing?.splat_path || '');
        let splatPointCount = Number(existing?.splat_point_count || 0);

        const videoUpload = filesMap.video?.[0];
        if (videoUpload) {
          const ext = sanitizeVideoExtension(videoUpload.originalname || '.mp4');
          const s3Key = `videos/${safeId}/scan${ext}`;
          const uploadedS3 = await rustfs.putFileStream(
            s3Key,
            videoUpload.path,
            videoUpload.mimetype || getVideoMimeType(ext)
          );
          if (uploadedS3) {
            rustfsVideoKey = s3Key;
            if (localVideoPath && localVideoPath.startsWith(MEDIA_DIR + path.sep) && fs.existsSync(localVideoPath)) {
              try {
                fs.unlinkSync(localVideoPath);
              } catch {
                // ignore
              }
            }
            localVideoPath = '';
          } else {
            const diskPath = resolveConfinedPath(MEDIA_DIR, `${safeId}_video${ext}`);
            if (
              localVideoPath &&
              localVideoPath !== diskPath &&
              localVideoPath.startsWith(MEDIA_DIR + path.sep) &&
              fs.existsSync(localVideoPath)
            ) {
              try {
                fs.unlinkSync(localVideoPath);
              } catch {
                // ignore stale extension cleanup failure
              }
            }
            await persistFileToLocalMediaDir(videoUpload.path, diskPath);
            localVideoPath = diskPath;
            rustfsVideoKey = '';
          }
        }

        const splatUpload = filesMap.splat?.[0];
        if (splatUpload) {
          const splatSize = fs.statSync(splatUpload.path).size;
          splatPointCount = Math.floor(splatSize / 32);
          const s3Key = `clouds/${safeId}/model.splat`;
          const uploadedS3 = await rustfs.putFileStream(s3Key, splatUpload.path, 'application/octet-stream');
          if (uploadedS3) {
            rustfsSplatKey = s3Key;
            if (localSplatPath && localSplatPath.startsWith(MEDIA_DIR + path.sep) && fs.existsSync(localSplatPath)) {
              try {
                fs.unlinkSync(localSplatPath);
              } catch {
                // ignore
              }
            }
            localSplatPath = '';
          } else {
            const diskPath = resolveConfinedPath(MEDIA_DIR, `${safeId}.splat`);
            await persistFileToLocalMediaDir(splatUpload.path, diskPath);
            localSplatPath = diskPath;
            rustfsSplatKey = '';
          }
        }

        const frameIndicesRaw = req.body?.frameIndices;
        let frameIndices: number[] = [];
        if (typeof frameIndicesRaw === 'string') {
          try {
            frameIndices = JSON.parse(frameIndicesRaw);
          } catch {
            frameIndices = [];
          }
        }

        const frameFiles = filesMap.frames || [];
        for (let i = 0; i < frameFiles.length; i++) {
          const ff = frameFiles[i];
          const frameIdx = Number.isFinite(frameIndices[i]) ? Number(frameIndices[i]) : i;
          const s3Key = `frames/${safeId}/frame_${frameIdx}.jpg`;
          const uploadedS3 = await rustfs.putFileStream(s3Key, ff.path, 'image/jpeg');
          if (uploadedS3) {
            frameKeys[String(frameIdx)] = `s3:${s3Key}`;
          } else {
            const diskPath = resolveConfinedPath(MEDIA_DIR, `${safeId}_frame_${frameIdx}.jpg`);
            await persistFileToLocalMediaDir(ff.path, diskPath);
            frameKeys[String(frameIdx)] = `disk:${diskPath}`;
          }
          framePreviews[String(frameIdx)] = `/api/towers/${encodeURIComponent(id)}/frames/${frameIdx}`;
        }

        const nowIso = new Date().toISOString();
        db.prepare(`
          INSERT INTO tower_media (
            tower_id, splat_path, splat_point_count, splat_source, splat_source_name, splat_generated_at,
            splat_preview_url, sam_mask_url, rf_heatmap_url, thumbnail_url,
            frame_previews_json, rustfs_splat_key, rustfs_video_key, video_path, frame_keys_json, updated_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(tower_id) DO UPDATE SET
            splat_path=excluded.splat_path,
            splat_point_count=excluded.splat_point_count,
            frame_previews_json=excluded.frame_previews_json,
            rustfs_splat_key=excluded.rustfs_splat_key,
            rustfs_video_key=excluded.rustfs_video_key,
            video_path=excluded.video_path,
            frame_keys_json=excluded.frame_keys_json,
            updated_at=excluded.updated_at
        `).run(
          id,
          localSplatPath,
          splatPointCount,
          String(existing?.splat_source || 'video-3dgs'),
          String(existing?.splat_source_name || ''),
          String(existing?.splat_generated_at || nowIso),
          String(existing?.splat_preview_url || ''),
          String(existing?.sam_mask_url || ''),
          String(existing?.rf_heatmap_url || ''),
          String(existing?.thumbnail_url || ''),
          JSON.stringify(framePreviews),
          rustfsSplatKey,
          rustfsVideoKey,
          localVideoPath,
          JSON.stringify(frameKeys),
          nowIso
        );

        res.json({
          ok: true,
          framePreviews,
          storageBackend: rustfsSplatKey || rustfsVideoKey ? 'rustfs-s3' : 'local-disk',
        });
      } catch (err) {
        res.status(500).json({ error: err instanceof Error ? err.message : 'Multipart upload failed' });
      } finally {
        cleanupTempFiles(allTempFiles);
      }
    }
  );

  // Serve individual extracted frame JPEG from RustFS or confined local disk
  app.get('/api/towers/:id/frames/:frameIndex', async (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    const frameIndex = String(req.params.frameIndex || '').replace(/[^0-9]/g, '');
    const row = db
      .prepare('SELECT frame_keys_json, frame_previews_json FROM tower_media WHERE tower_id = ?')
      .get(id) as { frame_keys_json?: string; frame_previews_json?: string } | undefined;

    if (!row) return res.status(404).end();
    const frameKeys = safeJsonParse<Record<string, string>>(row.frame_keys_json, {});
    const ref = frameKeys[frameIndex];
    if (ref?.startsWith('s3:')) {
      const buf = await rustfs.getObjectBuffer(ref.slice(3));
      if (buf) {
        res.setHeader('Content-Type', 'image/jpeg');
        res.setHeader('Cache-Control', 'public, max-age=86400');
        return res.send(buf);
      }
    }
    if (ref?.startsWith('disk:')) {
      const diskPath = ref.slice(5);
      if (diskPath.startsWith(MEDIA_DIR + path.sep) && fs.existsSync(diskPath)) {
        res.setHeader('Content-Type', 'image/jpeg');
        res.setHeader('Cache-Control', 'public, max-age=86400');
        const stream = fs.createReadStream(diskPath);
        stream.on('error', () => {
          if (!res.headersSent) res.status(500).end();
          else res.end();
        });
        return stream.pipe(res);
      }
    }
    return res.status(404).end();
  });

  // Serve uploaded drone video with HTTP Byte-Range (206 Partial Content) streaming
  app.get('/api/towers/:id/video', async (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    const row = db
      .prepare('SELECT rustfs_video_key, video_path FROM tower_media WHERE tower_id = ?')
      .get(id) as { rustfs_video_key?: string; video_path?: string } | undefined;

    const rangeHeader = typeof req.headers.range === 'string' ? req.headers.range : undefined;

    const pipeStreamSafely = (stream: Readable) => {
      res.on('close', () => {
        if (!stream.destroyed) stream.destroy();
      });
      stream.on('error', () => {
        if (!res.headersSent) {
          res.status(500).end();
        } else {
          res.end();
        }
      });
      stream.pipe(res);
    };

    if (row?.rustfs_video_key) {
      const totalSize = await rustfs.headObjectSize(row.rustfs_video_key);
      if (totalSize !== null && totalSize > 0) {
        const range = parseByteRange(rangeHeader, totalSize);
        if (rangeHeader && !range) {
          res.setHeader('Content-Range', `bytes */${totalSize}`);
          return res.status(416).end();
        }
        const s3Range = range ? `bytes=${range.start}-${range.end}` : undefined;
        const obj = await rustfs.getObjectRangeStream(row.rustfs_video_key, s3Range);
        if (obj) {
          res.setHeader('Accept-Ranges', 'bytes');
          res.setHeader('Content-Type', getVideoMimeType(row.rustfs_video_key));
          if (range) {
            res.status(206);
            res.setHeader('Content-Range', obj.contentRange || `bytes ${range.start}-${range.end}/${totalSize}`);
            res.setHeader('Content-Length', String(range.end - range.start + 1));
          } else {
            res.status(200);
            res.setHeader('Content-Length', String(totalSize));
          }
          pipeStreamSafely(obj.stream);
          return;
        }
      }
    }

    if (row?.video_path && row.video_path.startsWith(MEDIA_DIR + path.sep) && fs.existsSync(row.video_path)) {
      const stat = fs.statSync(row.video_path);
      const totalSize = stat.size;
      if (totalSize <= 0) {
        return res.status(404).json({ error: 'Drone video stream file is empty' });
      }
      res.setHeader('Accept-Ranges', 'bytes');
      res.setHeader('Content-Type', getVideoMimeType(row.video_path));

      const range = parseByteRange(rangeHeader, totalSize);
      if (rangeHeader && !range) {
        res.setHeader('Content-Range', `bytes */${totalSize}`);
        return res.status(416).end();
      }
      if (range) {
        res.status(206);
        res.setHeader('Content-Range', `bytes ${range.start}-${range.end}/${totalSize}`);
        res.setHeader('Content-Length', String(range.end - range.start + 1));
        pipeStreamSafely(fs.createReadStream(row.video_path, { start: range.start, end: range.end }));
        return;
      }
      res.status(200);
      res.setHeader('Content-Length', String(totalSize));
      pipeStreamSafely(fs.createReadStream(row.video_path));
      return;
    }
    return res.status(404).json({ error: 'Drone video stream not found' });
  });

  // Tower Media Metadata
  app.post('/api/towers/:id/media', requireMutationAuth, (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    if (!id) return res.status(400).json({ error: 'Missing tower id' });

    const body = (req.body || {}) as Record<string, unknown>;
    const existing = db.prepare('SELECT * FROM tower_media WHERE tower_id = ?').get(id) as
      | Record<string, unknown>
      | undefined;

    const nowIso = new Date().toISOString();
    const existingFrames = safeJsonParse<Record<string, string>>(existing?.frame_previews_json, {});
    const incomingFrames =
      body.framePreviews && typeof body.framePreviews === 'object'
        ? (body.framePreviews as Record<string, string>)
        : null;
    const mergedFrames = incomingFrames ? { ...existingFrames, ...incomingFrames } : existingFrames;

    const incomingRustfsVideoKey =
      rustfs.configured ? sanitizeRustfsKey(body.rustfsVideoKey) : '';
    const resolvedRustfsVideoKey = incomingRustfsVideoKey || String(existing?.rustfs_video_key || '');

    db.prepare(`
      INSERT INTO tower_media (
        tower_id, splat_path, splat_point_count, splat_source, splat_source_name, splat_generated_at,
        splat_preview_url, sam_mask_url, rf_heatmap_url, thumbnail_url, frame_previews_json,
        rustfs_splat_key, rustfs_video_key, video_path, frame_keys_json, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(tower_id) DO UPDATE SET
        splat_point_count=excluded.splat_point_count,
        splat_source=excluded.splat_source,
        splat_source_name=excluded.splat_source_name,
        splat_generated_at=excluded.splat_generated_at,
        splat_preview_url=excluded.splat_preview_url,
        sam_mask_url=excluded.sam_mask_url,
        rf_heatmap_url=excluded.rf_heatmap_url,
        thumbnail_url=excluded.thumbnail_url,
        frame_previews_json=excluded.frame_previews_json,
        rustfs_video_key=excluded.rustfs_video_key,
        updated_at=excluded.updated_at
    `).run(
      id,
      String(existing?.splat_path || ''),
      Math.max(
        0,
        Math.round(finiteOr(body.splatPointCount !== undefined ? body.splatPointCount : existing?.splat_point_count, 0))
      ),
      body.splatSource !== undefined ? String(body.splatSource) : String(existing?.splat_source || 'photogrammetry'),
      body.splatSourceName !== undefined ? String(body.splatSourceName) : String(existing?.splat_source_name || ''),
      body.splatGeneratedAt !== undefined ? String(body.splatGeneratedAt) : String(existing?.splat_generated_at || ''),
      body.splatPreviewUrl !== undefined ? String(body.splatPreviewUrl || '') : String(existing?.splat_preview_url || ''),
      body.samMaskUrl !== undefined ? String(body.samMaskUrl || '') : String(existing?.sam_mask_url || ''),
      body.rfHeatmapUrl !== undefined ? String(body.rfHeatmapUrl || '') : String(existing?.rf_heatmap_url || ''),
      body.thumbnailUrl !== undefined ? String(body.thumbnailUrl || '') : String(existing?.thumbnail_url || ''),
      JSON.stringify(mergedFrames),
      String(existing?.rustfs_splat_key || ''),
      resolvedRustfsVideoKey,
      String(existing?.video_path || ''),
      String(existing?.frame_keys_json || '{}'),
      nowIso
    );
    res.json({ ok: true });
  });

  app.post(
    '/api/towers/:id/cloud.splat',
    requireMutationAuth,
    express.raw({ type: 'application/octet-stream', limit: '64mb' }),
    async (req: Request, res: Response) => {
      const id = String(req.params.id || '');
      const buf = req.body as Buffer;
      if (!id || !Buffer.isBuffer(buf) || buf.byteLength < 32) {
        return res.status(400).json({ error: 'Invalid binary .splat payload' });
      }
      const safeId = sanitizeId(id);
      const s3Key = `clouds/${safeId}/model.splat`;
      const uploadedToRustfs = await rustfs.putObject(s3Key, buf, 'application/octet-stream');

      let outPath = '';
      if (!uploadedToRustfs) {
        outPath = resolveConfinedPath(MEDIA_DIR, `${safeId}.splat`);
        fs.writeFileSync(outPath, buf);
      }

      const pointCount = Math.floor(buf.byteLength / 32);
      const source = String(req.query.source || 'photogrammetry');
      const sourceName = String(req.query.sourceName || '3DGS Twin');
      const generatedAt = String(req.query.generatedAt || new Date().toISOString());
      const nowIso = new Date().toISOString();

      const existing = db.prepare('SELECT * FROM tower_media WHERE tower_id = ?').get(id) as
        | Record<string, unknown>
        | undefined;

      db.prepare(`
        INSERT INTO tower_media (
          tower_id, splat_path, splat_point_count, splat_source, splat_source_name, splat_generated_at,
          splat_preview_url, sam_mask_url, rf_heatmap_url, thumbnail_url, frame_previews_json,
          rustfs_splat_key, rustfs_video_key, video_path, frame_keys_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(tower_id) DO UPDATE SET
          splat_path=excluded.splat_path,
          splat_point_count=excluded.splat_point_count,
          splat_source=excluded.splat_source,
          splat_source_name=excluded.splat_source_name,
          splat_generated_at=excluded.splat_generated_at,
          rustfs_splat_key=excluded.rustfs_splat_key,
          updated_at=excluded.updated_at
      `).run(
        id,
        outPath,
        pointCount,
        source,
        sourceName,
        generatedAt,
        String(existing?.splat_preview_url || ''),
        String(existing?.sam_mask_url || ''),
        String(existing?.rf_heatmap_url || ''),
        String(existing?.thumbnail_url || ''),
        String(existing?.frame_previews_json || '{}'),
        uploadedToRustfs ? s3Key : '',
        String(existing?.rustfs_video_key || ''),
        String(existing?.video_path || ''),
        String(existing?.frame_keys_json || '{}'),
        nowIso
      );
      res.json({
        ok: true,
        pointCount,
        storageBackend: uploadedToRustfs ? 'rustfs-s3' : 'local-disk',
      });
    }
  );

  app.get('/api/towers/:id/cloud.splat', async (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    const row = db
      .prepare('SELECT splat_path, rustfs_splat_key FROM tower_media WHERE tower_id = ?')
      .get(id) as { splat_path?: string; rustfs_splat_key?: string } | undefined;

    if (row?.rustfs_splat_key) {
      const s3Buf = await rustfs.getObjectBuffer(row.rustfs_splat_key);
      if (s3Buf) {
        res.setHeader('Content-Type', 'application/octet-stream');
        return res.send(s3Buf);
      }
    }
    if (
      row?.splat_path &&
      row.splat_path.startsWith(MEDIA_DIR + path.sep) &&
      fs.existsSync(row.splat_path)
    ) {
      res.setHeader('Content-Type', 'application/octet-stream');
      return res.send(fs.readFileSync(row.splat_path));
    }
    return res.status(404).json({ error: '3DGS .splat binary not found' });
  });

  // Operators CRUD
  app.get('/api/operators', (_req: Request, res: Response) => {
    res.json({ operators: listOperatorsFromDb() });
  });

  app.post('/api/operators', requireMutationAuth, (req: Request, res: Response) => {
    const op = req.body as Record<string, unknown>;
    if (!op.id || !op.name || !op.mcc || !op.mnc) {
      return res.status(400).json({ error: 'id, name, mcc, and mnc are required' });
    }
    db.prepare(`
      INSERT INTO operators (id, name, mcc, mnc, color, short_code)
      VALUES (?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        name=excluded.name,
        mcc=excluded.mcc,
        mnc=excluded.mnc,
        color=excluded.color,
        short_code=excluded.short_code
    `).run(
      String(op.id),
      String(op.name),
      String(op.mcc),
      String(op.mnc),
      String(op.color || '#0078D4'),
      String(op.shortCode || String(op.name).slice(0, 4).toUpperCase())
    );
    res.json({ ok: true });
  });

  app.delete('/api/operators/:id', requireMutationAuth, (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    db.prepare('DELETE FROM operators WHERE id = ?').run(id);
    db.prepare('DELETE FROM bands WHERE operator_id = ?').run(id);
    res.json({ ok: true });
  });

  // Bands CRUD
  app.get('/api/bands', (_req: Request, res: Response) => {
    res.json({ bands: listBandsFromDb() });
  });

  app.post('/api/bands', requireMutationAuth, (req: Request, res: Response) => {
    const b = req.body as Record<string, unknown>;
    if (!b.id || !b.operatorId || !b.band) {
      return res.status(400).json({ error: 'id, operatorId, and band are required' });
    }
    db.prepare(`
      INSERT INTO bands (
        id, operator_id, rat, band, frequency_label, arfcn_min, arfcn_max,
        bandwidth_mhz, spectrum_offset_pct, spectrum_width_pct
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        operator_id=excluded.operator_id,
        rat=excluded.rat,
        band=excluded.band,
        frequency_label=excluded.frequency_label,
        arfcn_min=excluded.arfcn_min,
        arfcn_max=excluded.arfcn_max,
        bandwidth_mhz=excluded.bandwidth_mhz,
        spectrum_offset_pct=excluded.spectrum_offset_pct,
        spectrum_width_pct=excluded.spectrum_width_pct
    `).run(
      String(b.id),
      String(b.operatorId),
      String(b.rat || 'LTE'),
      String(b.band),
      String(b.frequencyLabel || '1800 MHz'),
      Math.round(finiteOr(b.arfcnMin, 0)),
      Math.round(finiteOr(b.arfcnMax, 999999)),
      Math.max(1, Math.round(finiteOr(b.bandwidthMhz, 20))),
      finiteOr(b.spectrumOffsetPct, 20),
      finiteOr(b.spectrumWidthPct, 14)
    );
    res.json({ ok: true });
  });

  app.delete('/api/bands/:id', requireMutationAuth, (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    db.prepare('DELETE FROM bands WHERE id = ?').run(id);
    res.json({ ok: true });
  });

  // RF Logs CRUD
  app.get('/api/rf-logs', (_req: Request, res: Response) => {
    res.json({ rawLogs: listRfLogsFromDb() });
  });

  app.put('/api/rf-logs', requireMutationAuth, (req: Request, res: Response) => {
    const body = (req.body || {}) as { rawLogs?: Record<string, unknown>[] } | Record<string, unknown>[];
    const logs = Array.isArray(body)
      ? body
      : Array.isArray(body.rawLogs)
      ? body.rawLogs
      : [];
    const insertStmt = db.prepare(`
      INSERT OR REPLACE INTO rf_logs (
        id, scan_time, lat, lon, altitude, mcc, mnc, operator_name, rat, freq, arfcn, pci,
        rsrp, rsrq, sinr, band_hint, matched_tower_id, matched_tower_name, distance_meters,
        altitude_agl, decoded_band, matched_asset_id
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    let savedCount = 0;
    db.exec('BEGIN;');
    try {
      db.exec('DELETE FROM rf_logs;');
      for (const l of logs) {
        if (!l || typeof l !== 'object') continue;
        insertStmt.run(
          String(l.id || `rf-${crypto.randomUUID()}`),
          String(l.scan_time || ''),
          finiteOr(l.lat, 0),
          finiteOr(l.lon, 0),
          finiteOr(l.altitude, 0),
          String(l.mcc || ''),
          String(l.mnc || ''),
          String(l.operator_name || ''),
          String(l.rat || 'LTE'),
          String(l.freq || ''),
          Math.round(finiteOr(l.arfcn, 0)),
          Math.round(finiteOr(l.pci, 0)),
          finiteOr(l.rsrp, -95),
          finiteOr(l.rsrq, -10),
          finiteOr(l.sinr, 10),
          String(l.bandHint || ''),
          String(l.matchedTowerId || ''),
          String(l.matchedTowerName || ''),
          l.distanceMeters !== undefined && Number.isFinite(Number(l.distanceMeters)) ? Number(l.distanceMeters) : null,
          l.altitudeAgl !== undefined && Number.isFinite(Number(l.altitudeAgl)) ? Number(l.altitudeAgl) : null,
          String(l.decodedBand || ''),
          String(l.matchedAssetId || '')
        );
        savedCount++;
      }
      db.exec('COMMIT;');
    } catch (err) {
      db.exec('ROLLBACK;');
      return res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to save RF logs' });
    }
    res.json({ ok: true, count: savedCount });
  });

  // Dev Vite middleware or Production Static Build
  if (!IS_PROD && process.env.AEROTOWER_API_ONLY !== '1') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else if (IS_PROD && process.env.AEROTOWER_API_ONLY !== '1') {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.use((_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  // Structured JSON error handler for Multer upload limits & malformed JSON bodies
  app.use((err: unknown, req: Request, res: Response, _next: NextFunction) => {
    const filesMap = (req.files && typeof req.files === 'object' ? req.files : {}) as Record<
      string,
      Express.Multer.File[]
    >;
    const tempFiles = Object.values(filesMap).flat();
    if (req.file) tempFiles.push(req.file);
    if (tempFiles.length > 0) {
      cleanupTempFiles(tempFiles);
    }

    if (err instanceof multer.MulterError) {
      const status = err.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
      return res.status(status).json({ error: `Upload rejected (${err.code}): ${err.message}` });
    }
    if (err && typeof err === 'object' && 'code' in err && (err as { code?: string }).code === 'ENOSPC') {
      cleanupStaleTempUploads(TMP_UPLOAD_DIR, 0);
      return res.status(507).json({ error: 'Insufficient disk space on server for uploaded scan file.' });
    }
    if (err instanceof SyntaxError && 'body' in err) {
      return res.status(400).json({ error: 'Malformed JSON request body' });
    }
    const message = err instanceof Error ? err.message : 'Internal server error';
    return res.status(500).json({ error: message });
  });

  return app;
}

export async function createAeroTowerApp() {
  return buildExpressApp();
}

async function startServer() {
  const app = await buildExpressApp();
  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`Aero Tower full-stack server running at http://localhost:${PORT}`);
  });
  server.requestTimeout = UPLOAD_REQUEST_TIMEOUT_MS;
  server.headersTimeout = 60 * 1000;
  server.keepAliveTimeout = 65 * 1000;
}

if (process.env.AEROTOWER_NO_LISTEN !== '1') {
  startServer();
}
