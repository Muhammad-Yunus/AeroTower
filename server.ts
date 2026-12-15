import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import express from 'express';
import type { Request, Response } from 'express';

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const DATA_DIR = path.resolve(process.cwd(), 'data');
const MEDIA_DIR = path.join(DATA_DIR, 'media');
const DB_PATH = path.join(DATA_DIR, 'aerotower.db');

fs.mkdirSync(DATA_DIR, { recursive: true });
fs.mkdirSync(MEDIA_DIR, { recursive: true });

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
    updated_at TEXT NOT NULL
  );
`);

const DEFAULT_PIPELINE_CONFIG = {
  timeDriftOffsetSec: -1.5,
  groundElevationDatumM: 6,
  targetTowerId: 'NEW_FROM_SCAN',
  lastFusionRunAt: null,
  lastMatchedCount: 0,
  lastSplatCount: 0,
  colabBackendUrl: '',
  useColabBackend: false,
};

const DEFAULT_PROFILE = {
  displayName: 'RF Lead',
  roleTitle: 'Airborne 3DGS & RF Engineer',
  unitCode: 'OPNAME-01',
};

function sanitizeId(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 120) || 'tower';
}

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
  return {
    selectedTowerId: row.selected_tower_id || '',
    pipelineConfig: { ...DEFAULT_PIPELINE_CONFIG, ...JSON.parse(row.pipeline_config_json) },
    profile: { ...DEFAULT_PROFILE, ...JSON.parse(row.profile_json) },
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
    assets: JSON.parse(String(r.assets_json || '[]')),
    flightFrames: JSON.parse(String(r.flight_frames_json || '[]')),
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
    out[tid] = {
      towerId: tid,
      hasSplatBinary: Boolean(splatPath && fs.existsSync(splatPath)),
      splatPointCount: Number(r.splat_point_count || 0),
      splatSource: String(r.splat_source || 'photogrammetry'),
      splatSourceName: String(r.splat_source_name || ''),
      splatGeneratedAt: String(r.splat_generated_at || ''),
      splatPreviewUrl: r.splat_preview_url ? String(r.splat_preview_url) : undefined,
      samMaskUrl: r.sam_mask_url ? String(r.sam_mask_url) : undefined,
      rfHeatmapUrl: r.rf_heatmap_url ? String(r.rf_heatmap_url) : undefined,
      thumbnailUrl: r.thumbnail_url ? String(r.thumbnail_url) : undefined,
      framePreviews: JSON.parse(String(r.frame_previews_json || '{}')),
    };
  }
  return out;
}

function upsertTowerInDb(tower: Record<string, unknown>) {
  const id = String(tower.id || '').trim();
  const name = String(tower.name || '').trim();
  const lat = Number(tower.lat);
  const lon = Number(tower.lon);
  if (!id || !name || !Number.isFinite(lat) || !Number.isFinite(lon)) {
    throw new Error('Invalid tower payload: id, name, lat, lon are required.');
  }
  const nowIso = new Date().toISOString();
  const compactFrames = Array.isArray(tower.flightFrames)
    ? tower.flightFrames.map((f: Record<string, unknown>) => {
        const { framePreviewUrl: _omit, ...rest } = f;
        return rest;
      })
    : [];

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
    Number(tower.heightMeters) || 60,
    Math.max(4, Math.round(Number(tower.ringCount) || 15)),
    Number(tower.groundElevationMsl) || 0,
    String(tower.lastAuditAt || nowIso),
    Number(tower.opnameProgress) || 0,
    Number(tower.rfVerifiedProgress) || 0,
    String(tower.summary || ''),
    String(tower.thumbnailUrl || ''),
    String(tower.splatPreviewUrl || ''),
    String(tower.samMaskUrl || ''),
    String(tower.rfHeatmapUrl || ''),
    Number(tower.splatPointCount) || 0,
    String(tower.videoSourceName || ''),
    String(tower.srtSourceName || ''),
    String(tower.rfCsvSourceName || ''),
    JSON.stringify(Array.isArray(tower.assets) ? tower.assets : []),
    JSON.stringify(compactFrames),
    nowIso
  );
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '50mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      status: 'ok',
      engine: 'express-sqlite',
      dbPath: DB_PATH,
      towersCount: listTowersFromDb().length,
    });
  });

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

  app.put('/api/config', (req: Request, res: Response) => {
    const current = getSettingsRow();
    const body = (req.body || {}) as Record<string, unknown>;
    const selectedTowerId =
      typeof body.selectedTowerId === 'string' ? body.selectedTowerId : current.selectedTowerId;
    const pipelineConfig =
      body.pipelineConfig && typeof body.pipelineConfig === 'object'
        ? { ...current.pipelineConfig, ...(body.pipelineConfig as Record<string, unknown>) }
        : current.pipelineConfig;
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
      JSON.stringify(pipelineConfig),
      JSON.stringify(profile),
      new Date().toISOString()
    );
    res.json({ ok: true, selectedTowerId, pipelineConfig, profile });
  });

  app.post('/api/workspace/clear', (_req: Request, res: Response) => {
    db.exec(`
      DELETE FROM towers;
      DELETE FROM tower_media;
      DELETE FROM operators;
      DELETE FROM bands;
      DELETE FROM rf_logs;
      UPDATE workspace_settings SET selected_tower_id = '' WHERE id = 'default';
    `);
    try {
      for (const f of fs.readdirSync(MEDIA_DIR)) {
        fs.unlinkSync(path.join(MEDIA_DIR, f));
      }
    } catch {
      // ignore missing files
    }
    res.json({ ok: true });
  });

  // Towers CRUD
  app.get('/api/towers', (_req: Request, res: Response) => {
    res.json({ towers: listTowersFromDb() });
  });

  app.post('/api/towers', (req: Request, res: Response) => {
    try {
      const payload = req.body as Record<string, unknown>;
      upsertTowerInDb(payload);
      res.json({ ok: true, id: String(payload.id) });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid tower payload' });
    }
  });

  app.delete('/api/towers/:id', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    db.prepare('DELETE FROM towers WHERE id = ?').run(id);
    const mediaRow = db.prepare('SELECT splat_path FROM tower_media WHERE tower_id = ?').get(id) as
      | { splat_path?: string }
      | undefined;
    if (mediaRow?.splat_path && fs.existsSync(mediaRow.splat_path)) {
      try {
        fs.unlinkSync(mediaRow.splat_path);
      } catch {
        // ignore
      }
    }
    db.prepare('DELETE FROM tower_media WHERE tower_id = ?').run(id);
    res.json({ ok: true });
  });

  // Tower Media & 3DGS Binary Storage (no browser IndexedDB)
  app.post('/api/towers/:id/media', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    if (!id) return res.status(400).json({ error: 'Missing tower id' });

    const body = (req.body || {}) as Record<string, unknown>;
    const existing = db.prepare('SELECT * FROM tower_media WHERE tower_id = ?').get(id) as
      | Record<string, unknown>
      | undefined;

    const nowIso = new Date().toISOString();
    const framePreviewsJson =
      body.framePreviews !== undefined
        ? JSON.stringify(body.framePreviews || {})
        : String(existing?.frame_previews_json || '{}');

    db.prepare(`
      INSERT INTO tower_media (
        tower_id, splat_path, splat_point_count, splat_source, splat_source_name, splat_generated_at,
        splat_preview_url, sam_mask_url, rf_heatmap_url, thumbnail_url, frame_previews_json, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        updated_at=excluded.updated_at
    `).run(
      id,
      String(existing?.splat_path || ''),
      body.splatPointCount !== undefined ? Number(body.splatPointCount) : Number(existing?.splat_point_count || 0),
      body.splatSource !== undefined ? String(body.splatSource) : String(existing?.splat_source || 'photogrammetry'),
      body.splatSourceName !== undefined ? String(body.splatSourceName) : String(existing?.splat_source_name || ''),
      body.splatGeneratedAt !== undefined ? String(body.splatGeneratedAt) : String(existing?.splat_generated_at || ''),
      body.splatPreviewUrl !== undefined ? String(body.splatPreviewUrl || '') : String(existing?.splat_preview_url || ''),
      body.samMaskUrl !== undefined ? String(body.samMaskUrl || '') : String(existing?.sam_mask_url || ''),
      body.rfHeatmapUrl !== undefined ? String(body.rfHeatmapUrl || '') : String(existing?.rf_heatmap_url || ''),
      body.thumbnailUrl !== undefined ? String(body.thumbnailUrl || '') : String(existing?.thumbnail_url || ''),
      framePreviewsJson,
      nowIso
    );
    res.json({ ok: true });
  });

  app.post(
    '/api/towers/:id/cloud.splat',
    express.raw({ type: 'application/octet-stream', limit: '64mb' }),
    (req: Request, res: Response) => {
      const id = String(req.params.id || '');
      const buf = req.body as Buffer;
      if (!id || !Buffer.isBuffer(buf) || buf.byteLength < 32) {
        return res.status(400).json({ error: 'Invalid binary .splat payload' });
      }
      const safeName = `${sanitizeId(id)}.splat`;
      const outPath = path.join(MEDIA_DIR, safeName);
      fs.writeFileSync(outPath, buf);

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
          splat_preview_url, sam_mask_url, rf_heatmap_url, thumbnail_url, frame_previews_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(tower_id) DO UPDATE SET
          splat_path=excluded.splat_path,
          splat_point_count=excluded.splat_point_count,
          splat_source=excluded.splat_source,
          splat_source_name=excluded.splat_source_name,
          splat_generated_at=excluded.splat_generated_at,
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
        nowIso
      );
      res.json({ ok: true, pointCount });
    }
  );

  app.get('/api/towers/:id/cloud.splat', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    const row = db.prepare('SELECT splat_path FROM tower_media WHERE tower_id = ?').get(id) as
      | { splat_path?: string }
      | undefined;
    if (!row?.splat_path || !fs.existsSync(row.splat_path)) {
      return res.status(404).json({ error: '3DGS .splat binary not found' });
    }
    res.setHeader('Content-Type', 'application/octet-stream');
    res.send(fs.readFileSync(row.splat_path));
  });

  // Operators CRUD
  app.get('/api/operators', (_req: Request, res: Response) => {
    res.json({ operators: listOperatorsFromDb() });
  });

  app.post('/api/operators', (req: Request, res: Response) => {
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

  app.delete('/api/operators/:id', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    db.prepare('DELETE FROM operators WHERE id = ?').run(id);
    db.prepare('DELETE FROM bands WHERE operator_id = ?').run(id);
    res.json({ ok: true });
  });

  // Bands CRUD
  app.get('/api/bands', (_req: Request, res: Response) => {
    res.json({ bands: listBandsFromDb() });
  });

  app.post('/api/bands', (req: Request, res: Response) => {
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
      Number(b.arfcnMin) || 0,
      Number(b.arfcnMax) || 999999,
      Number(b.bandwidthMhz) || 20,
      Number(b.spectrumOffsetPct) || 20,
      Number(b.spectrumWidthPct) || 14
    );
    res.json({ ok: true });
  });

  app.delete('/api/bands/:id', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    db.prepare('DELETE FROM bands WHERE id = ?').run(id);
    res.json({ ok: true });
  });

  // RF Logs CRUD
  app.get('/api/rf-logs', (_req: Request, res: Response) => {
    res.json({ rawLogs: listRfLogsFromDb() });
  });

  app.put('/api/rf-logs', (req: Request, res: Response) => {
    const body = (req.body || {}) as { rawLogs?: Record<string, unknown>[] };
    const logs = Array.isArray(body.rawLogs) ? body.rawLogs : [];
    const insertStmt = db.prepare(`
      INSERT INTO rf_logs (
        id, scan_time, lat, lon, altitude, mcc, mnc, operator_name, rat, freq, arfcn, pci,
        rsrp, rsrq, sinr, band_hint, matched_tower_id, matched_tower_name, distance_meters,
        altitude_agl, decoded_band, matched_asset_id
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    db.exec('BEGIN;');
    try {
      db.exec('DELETE FROM rf_logs;');
      for (const l of logs) {
        insertStmt.run(
          String(l.id),
          String(l.scan_time || ''),
          Number(l.lat) || 0,
          Number(l.lon) || 0,
          Number(l.altitude) || 0,
          String(l.mcc || ''),
          String(l.mnc || ''),
          String(l.operator_name || ''),
          String(l.rat || 'LTE'),
          String(l.freq || ''),
          Number(l.arfcn) || 0,
          Number(l.pci) || 0,
          Number(l.rsrp) || -95,
          Number(l.rsrq) || -10,
          Number(l.sinr) || 10,
          String(l.bandHint || ''),
          String(l.matchedTowerId || ''),
          String(l.matchedTowerName || ''),
          l.distanceMeters !== undefined ? Number(l.distanceMeters) : null,
          l.altitudeAgl !== undefined ? Number(l.altitudeAgl) : null,
          String(l.decodedBand || ''),
          String(l.matchedAssetId || '')
        );
      }
      db.exec('COMMIT;');
    } catch (err) {
      db.exec('ROLLBACK;');
      return res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to save RF logs' });
    }
    res.json({ ok: true, count: logs.length });
  });

  // Dev Vite middleware or Production Static Build
  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.use((_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Aero Tower full-stack server running at http://localhost:${PORT}`);
  });
}

startServer();
