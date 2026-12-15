import { SplatPointCloud, TowerMediaBundle } from '../types/aerotower';

const DB_NAME = 'aerotower_media_db_v1';
const STORE_NAME = 'tower_media';

interface StoredRecord {
  towerId: string;
  splatPositions?: ArrayBuffer;
  splatColors?: ArrayBuffer;
  splatPointCount?: number;
  splatSource?: SplatPointCloud['source'];
  splatSourceName?: string;
  splatGeneratedAt?: string;
  framePreviews?: Record<number, string>;
  splatPreviewUrl?: string;
  samMaskUrl?: string;
  rfHeatmapUrl?: string;
  thumbnailUrl?: string;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'towerId' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveTowerMedia(bundle: TowerMediaBundle): Promise<void> {
  try {
    const db = await openDb();
    const existing = await loadTowerMedia(bundle.towerId);
    const merged: TowerMediaBundle = {
      ...existing,
      ...bundle,
    };

    const record: StoredRecord = {
      towerId: merged.towerId,
      framePreviews: merged.framePreviews,
      splatPreviewUrl: merged.splatPreviewUrl,
      samMaskUrl: merged.samMaskUrl,
      rfHeatmapUrl: merged.rfHeatmapUrl,
      thumbnailUrl: merged.thumbnailUrl,
    };

    if (merged.splat) {
      record.splatPositions = merged.splat.positions.slice().buffer;
      record.splatColors = merged.splat.colors.slice().buffer;
      record.splatPointCount = merged.splat.pointCount;
      record.splatSource = merged.splat.source;
      record.splatSourceName = merged.splat.sourceName;
      record.splatGeneratedAt = merged.splat.generatedAt;
    }

    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.put(record);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } catch {
    // Fallback gracefully if IndexedDB is blocked in strict private mode
  }
}

export async function loadTowerMedia(towerId: string): Promise<TowerMediaBundle | null> {
  try {
    const db = await openDb();
    const record = await new Promise<StoredRecord | undefined>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(towerId);
      req.onsuccess = () => resolve(req.result as StoredRecord | undefined);
      req.onerror = () => reject(req.error);
    });
    if (!record) return null;

    const bundle: TowerMediaBundle = {
      towerId: record.towerId,
      framePreviews: record.framePreviews,
      splatPreviewUrl: record.splatPreviewUrl,
      samMaskUrl: record.samMaskUrl,
      rfHeatmapUrl: record.rfHeatmapUrl,
      thumbnailUrl: record.thumbnailUrl,
    };

    if (record.splatPositions && record.splatColors && record.splatPointCount) {
      bundle.splat = {
        positions: new Float32Array(record.splatPositions),
        colors: new Float32Array(record.splatColors),
        pointCount: record.splatPointCount,
        source: record.splatSource || 'photogrammetry',
        sourceName: record.splatSourceName || '3DGS Twin',
        generatedAt: record.splatGeneratedAt || '',
      };
    }

    return bundle;
  } catch {
    return null;
  }
}

export async function loadAllTowerMedia(): Promise<Record<string, TowerMediaBundle>> {
  try {
    const db = await openDb();
    const records = await new Promise<StoredRecord[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => resolve((req.result as StoredRecord[]) || []);
      req.onerror = () => reject(req.error);
    });

    const out: Record<string, TowerMediaBundle> = {};
    for (const record of records) {
      const bundle: TowerMediaBundle = {
        towerId: record.towerId,
        framePreviews: record.framePreviews,
        splatPreviewUrl: record.splatPreviewUrl,
        samMaskUrl: record.samMaskUrl,
        rfHeatmapUrl: record.rfHeatmapUrl,
        thumbnailUrl: record.thumbnailUrl,
      };
      if (record.splatPositions && record.splatColors && record.splatPointCount) {
        bundle.splat = {
          positions: new Float32Array(record.splatPositions),
          colors: new Float32Array(record.splatColors),
          pointCount: record.splatPointCount,
          source: record.splatSource || 'photogrammetry',
          sourceName: record.splatSourceName || '3DGS Twin',
          generatedAt: record.splatGeneratedAt || '',
        };
      }
      out[record.towerId] = bundle;
    }
    return out;
  } catch {
    return {};
  }
}

export async function clearAllTowerMedia(): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.clear();
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } catch {
    // Ignore
  }
}
