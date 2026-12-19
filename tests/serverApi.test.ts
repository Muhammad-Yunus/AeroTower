import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

describe('Aero Tower Express SQLite & Media API Integration', () => {
  let tmpDir = '';
  let server: http.Server | null = null;
  let baseUrl = '';
  let authToken = '';

  const isolatedEnvKeys = [
    'DB_HOST',
    'DB_PORT',
    'DB_NAME',
    'DB_USER',
    'DB_PASSWORD',
    'DB_SSL',
    'DB_SCHEMA',
    'DB_POOL_MAX',
    'RUSTFS_ENDPOINT',
    'RUSTFS_ACCESS_KEY',
    'RUSTFS_SECRET_KEY',
    'RUSTFS_BUCKET',
    'RUSTFS_REGION',
    'AEROTOWER_API_KEY',
    'COLAB_API_TOKEN',
    'COLAB_BACKEND_URL',
    'AEROTOWER_SKIP_DOTENV',
  ] as const;
  const savedEnv: Partial<Record<(typeof isolatedEnvKeys)[number], string | undefined>> = {};

  beforeAll(async () => {
    for (const key of isolatedEnvKeys) {
      savedEnv[key] = process.env[key];
      process.env[key] = key === 'AEROTOWER_SKIP_DOTENV' ? '1' : '';
    }

    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'aerotower-api-test-'));
    process.env.AEROTOWER_NO_LISTEN = '1';
    process.env.AEROTOWER_API_ONLY = '1';
    process.env.AEROTOWER_DATA_DIR = tmpDir;
    process.env.AEROTOWER_DB_PATH = path.join(tmpDir, 'test_aerotower.db');

    const { createAeroTowerApp } = await import('../server');
    const app = await createAeroTowerApp();
    await new Promise<void>((resolve) => {
      server = app.listen(0, '127.0.0.1', () => {
        const addr = server?.address();
        if (addr && typeof addr === 'object') {
          baseUrl = `http://127.0.0.1:${addr.port}`;
        }
        resolve();
      });
    });
  });

  afterAll(async () => {
    if (server) {
      await new Promise<void>((resolve) => server?.close(() => resolve()));
    }
    if (tmpDir && fs.existsSync(tmpDir)) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
    for (const key of isolatedEnvKeys) {
      const prev = savedEnv[key];
      if (prev === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = prev;
      }
    }
  });

  it('serves health, auth status, and storage status on an empty isolated database', async () => {
    const [healthRes, authRes, storageRes] = await Promise.all([
      fetch(`${baseUrl}/api/health`),
      fetch(`${baseUrl}/api/auth/status`),
      fetch(`${baseUrl}/api/storage/status`),
    ]);

    expect(healthRes.status).toBe(200);
    const health = (await healthRes.json()) as {
      status: string;
      dbEngine: string;
      towersCount: number;
      maxVideoUploadMb: number;
    };
    expect(health.status).toBe('ok');
    expect(health.dbEngine).toBe('sqlite');
    expect(health.towersCount).toBe(0);
    expect(health.maxVideoUploadMb).toBeGreaterThanOrEqual(1536);

    expect(authRes.status).toBe(200);
    const auth = (await authRes.json()) as { authRequired: boolean; claimed: boolean };
    expect(auth.claimed).toBe(false);
    expect(auth.authRequired).toBe(false);

    expect(storageRes.status).toBe(200);
    const storage = (await storageRes.json()) as { backend: string };
    expect(storage.backend).toBe('local-disk');
  });

  it('claims workspace passcode, blocks unauthenticated mutations, enforces login rate limiting, and issues Bearer session', async () => {
    const claimRes = await fetch(`${baseUrl}/api/auth/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '10.10.10.1' },
      body: JSON.stringify({ passcode: 'StrongTestPass#2026' }),
    });
    expect(claimRes.status).toBe(200);
    const claimBody = (await claimRes.json()) as { ok: boolean; token: string; claimed: boolean };
    expect(claimBody.ok).toBe(true);
    expect(claimBody.claimed).toBe(true);
    expect(typeof claimBody.token).toBe('string');

    // Double-claim must fail with 409 Conflict
    const doubleClaim = await fetch(`${baseUrl}/api/auth/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '10.10.10.2' },
      body: JSON.stringify({ passcode: 'AnotherPass#999' }),
    });
    expect(doubleClaim.status).toBe(409);

    // Protected mutation without token must be rejected with 401
    const unauthPost = await fetch(`${baseUrl}/api/towers`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: 'tw-fail', name: 'No Auth', lat: -6.2, lon: 106.8 }),
    });
    expect(unauthPost.status).toBe(401);

    // Rate limit brute-force attempts from a single IP (12 max in window, 13th triggers 429)
    let got429 = false;
    for (let i = 0; i < 14; i++) {
      const badLogin = await fetch(`${baseUrl}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '192.0.2.77' },
        body: JSON.stringify({ passcode: `wrong-pass-${i}` }),
      });
      if (badLogin.status === 429) {
        got429 = true;
        expect(badLogin.headers.get('retry-after')).toBeTruthy();
        break;
      }
      expect(badLogin.status).toBe(401);
    }
    expect(got429).toBe(true);

    // Valid login from normal client IP succeeds and provides session Bearer token
    const loginRes = await fetch(`${baseUrl}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Forwarded-For': '10.10.10.1' },
      body: JSON.stringify({ passcode: 'StrongTestPass#2026' }),
    });
    expect(loginRes.status).toBe(200);
    const loginBody = (await loginRes.json()) as { ok: boolean; token: string };
    expect(loginBody.ok).toBe(true);
    authToken = loginBody.token;
    expect(authToken.length).toBeGreaterThan(20);
  });

  it('persists tower CRUD, snapshots, multipart media (.splat + JPEG frame + HTTP 206 Range video), and cleans artifacts on delete', async () => {
    const authHeaders = { Authorization: `Bearer ${authToken}` };
    const towerId = 'tw-api-01';

    // 1. Create tower
    const createRes = await fetch(`${baseUrl}/api/towers`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: towerId,
        code: 'API-01',
        name: 'API Integration Tower',
        region: 'Jakarta',
        address: 'Jl. Gatot Subroto',
        lat: -6.22,
        lon: 106.82,
        structureType: 'SST 4-Leg',
        heightMeters: 64,
        ringCount: 16,
        groundElevationMsl: 6,
        lastAuditAt: '2026-12-16T10:00:00Z',
        opnameProgress: 95,
        rfVerifiedProgress: 100,
        assets: [
          {
            id: 'a1',
            towerId,
            type: 'Sectoral Antenna',
            ringNumber: 14,
            heightMeters: 56,
            azimuth: 120,
            mechanicalTilt: 2,
            electricalTilt: 4,
            operatorId: 'op-1',
            rat: '5G NR',
            band: 'n40',
            frequencyLabel: '2300 MHz',
            arfcn: 465210,
            pci: 101,
            peakRsrp: -53.2,
            confidence: 0.96,
            auditStatus: 'Verified',
            mountAngleDeg: 120,
            radialOffset: 2.0,
          },
        ],
        flightFrames: [],
      }),
    });
    expect(createRes.status).toBe(200);

    // 2. Snapshot audit history
    const snapRes = await fetch(`${baseUrl}/api/towers/${towerId}/snapshots`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({ sourceLabel: 'Integration Snapshot' }),
    });
    expect(snapRes.status).toBe(200);
    const snapBody = (await snapRes.json()) as { ok: boolean; snapshots: Array<{ id: string }> };
    expect(snapBody.ok).toBe(true);
    expect(snapBody.snapshots.length).toBe(1);

    // 3. Multipart upload: video + 32-byte .splat + JPEG frame
    const fd = new FormData();
    const fakeVideoBytes = new Uint8Array([0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09]);
    const fakeSplatBytes = new Uint8Array(32);
    fakeSplatBytes[27] = 230;
    fakeSplatBytes[28] = 255;
    fakeSplatBytes[29] = 128;
    fakeSplatBytes[30] = 128;
    fakeSplatBytes[31] = 128;
    const fakeFrameBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xd9]);

    fd.append('video', new Blob([fakeVideoBytes], { type: 'video/mp4' }), 'drone_scan.mp4');
    fd.append('splat', new Blob([fakeSplatBytes], { type: 'application/octet-stream' }), `${towerId}.splat`);
    fd.append('frames', new Blob([fakeFrameBytes], { type: 'image/jpeg' }), 'frame_0.jpg');
    fd.append('frameIndices', JSON.stringify([0]));

    const uploadRes = await fetch(`${baseUrl}/api/towers/${towerId}/media-upload`, {
      method: 'POST',
      headers: authHeaders,
      body: fd,
    });
    expect(uploadRes.status).toBe(200);
    const uploadJson = (await uploadRes.json()) as { ok: boolean; framePreviews: Record<string, string> };
    expect(uploadJson.ok).toBe(true);
    expect(uploadJson.framePreviews['0']).toBe(`/api/towers/${towerId}/frames/0`);

    // 4. Verify .splat binary, frame image, and HTTP 206 Byte-Range streaming on video
    const splatRes = await fetch(`${baseUrl}/api/towers/${towerId}/cloud.splat`);
    expect(splatRes.status).toBe(200);
    expect((await splatRes.arrayBuffer()).byteLength).toBe(32);

    const frameRes = await fetch(`${baseUrl}/api/towers/${towerId}/frames/0`);
    expect(frameRes.status).toBe(200);
    expect((await frameRes.arrayBuffer()).byteLength).toBe(4);

    const rangeRes = await fetch(`${baseUrl}/api/towers/${towerId}/video`, {
      headers: { Range: 'bytes=2-6' },
    });
    expect(rangeRes.status).toBe(206);
    expect(rangeRes.headers.get('content-range')).toBe('bytes 2-6/10');
    const slice = new Uint8Array(await rangeRes.arrayBuffer());
    expect(Array.from(slice)).toEqual([0x02, 0x03, 0x04, 0x05, 0x06]);

    // 5. Malformed JSON, unexpected Multer field, .webm video MIME & non-numeric payload sanitization
    const badJsonRes = await fetch(`${baseUrl}/api/bands`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: '{"broken": ',
    });
    expect(badJsonRes.status).toBe(400);
    const badJsonBody = (await badJsonRes.json()) as { error: string };
    expect(badJsonBody.error).toContain('Malformed JSON');

    const badFd = new FormData();
    badFd.append('unexpected_field', new Blob([fakeFrameBytes], { type: 'image/jpeg' }), 'x.jpg');
    const badUploadRes = await fetch(`${baseUrl}/api/towers/${towerId}/media-upload`, {
      method: 'POST',
      headers: authHeaders,
      body: badFd,
    });
    expect(badUploadRes.status).toBe(400);
    const badUploadJson = (await badUploadRes.json()) as { error: string };
    expect(badUploadJson.error).toContain('Upload rejected');

    const webmFd = new FormData();
    webmFd.append('video', new Blob([fakeVideoBytes], { type: 'video/webm' }), 'orbit.webm');
    const webmUpRes = await fetch(`${baseUrl}/api/towers/${towerId}/media-upload`, {
      method: 'POST',
      headers: authHeaders,
      body: webmFd,
    });
    expect(webmUpRes.status).toBe(200);

    const webmGetRes = await fetch(`${baseUrl}/api/towers/${towerId}/video`);
    expect(webmGetRes.status).toBe(200);
    expect(webmGetRes.headers.get('content-type')).toContain('video/webm');

    // Stale .mp4 video file should be replaced when .webm is uploaded, and tmp_uploads must remain clean
    const mediaDirFiles = fs.readdirSync(path.join(tmpDir, 'media'));
    expect(mediaDirFiles).toContain(`${towerId}_video.webm`);
    expect(mediaDirFiles).not.toContain(`${towerId}_video.mp4`);
    expect(fs.readdirSync(path.join(tmpDir, 'tmp_uploads'))).toEqual([]);

    // Path traversal / non-video filename extension must be sanitized safely to .mp4
    const evilFd = new FormData();
    evilFd.append('video', new Blob([fakeVideoBytes], { type: 'video/mp4' }), '../../evil.exe');
    const evilUpRes = await fetch(`${baseUrl}/api/towers/${towerId}/media-upload`, {
      method: 'POST',
      headers: authHeaders,
      body: evilFd,
    });
    expect(evilUpRes.status).toBe(200);
    const afterEvilMediaFiles = fs.readdirSync(path.join(tmpDir, 'media'));
    expect(afterEvilMediaFiles).toContain(`${towerId}_video.mp4`);
    expect(afterEvilMediaFiles).not.toContain(`${towerId}_video.webm`);
    expect(fs.readdirSync(path.join(tmpDir, 'tmp_uploads'))).toEqual([]);

    const bandRes = await fetch(`${baseUrl}/api/bands`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'b-nan-test',
        operatorId: 'op-1',
        rat: 'LTE',
        band: 'B3',
        frequencyLabel: '1800 MHz',
        arfcnMin: 'not-a-number',
        arfcnMax: null,
        bandwidthMhz: 'bad',
        spectrumOffsetPct: undefined,
        spectrumWidthPct: 'bad',
      }),
    });
    expect(bandRes.status).toBe(200);

    const snapNanRes = await fetch(`${baseUrl}/api/towers/${towerId}/snapshots`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sourceLabel: 'Non-Numeric Guard Snapshot',
        opnameProgress: 'NaN',
        rfVerifiedProgress: 'invalid',
        splatPointCount: 'bad',
      }),
    });
    expect(snapNanRes.status).toBe(200);

    // 5b. Out-of-range coordinates rejected cleanly with 400, idempotent PUT /api/rf-logs, and 0-byte video -> 404
    const badCoordRes = await fetch(`${baseUrl}/api/towers`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'tw-bad-coord',
        code: 'BAD-COORD',
        name: 'Out of bounds tower',
        lat: 120.5,
        lon: -210.0,
      }),
    });
    expect(badCoordRes.status).toBe(400);

    // Compact 1,235-frame tower payload (shared served URLs, zero base64 data URIs) must save cleanly
    const manyFrames = Array.from({ length: 1235 }, (_, idx) => ({
      index: idx,
      scanTime: '09:00:00',
      elapsedSec: idx * 0.1,
      lat: -6.22,
      lon: 106.82,
      altitudeAgl: 40,
      orbitAngleDeg: (idx * 3) % 360,
      orbitRadiusM: 12,
      rfMatched: false,
      mcc: '--',
      mnc: '--',
      operatorName: 'No RF Lock',
      rat: 'LTE',
      band: 'N/A',
      arfcn: 0,
      pci: 0,
      rsrp: -120,
      rsrq: -20,
      sinr: 0,
      targetAssetId: '',
      framePreviewUrl: `/api/towers/${towerId}/frames/${Math.floor(idx / 32) * 32}`,
    }));
    const manyFramesRes = await fetch(`${baseUrl}/api/towers`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: towerId,
        code: 'API-01',
        name: 'API Integration Tower',
        lat: -6.22,
        lon: 106.82,
        flightFrames: manyFrames,
      }),
    });
    expect(manyFramesRes.status).toBe(200);

    // Oversized JSON (>16 MB) must return HTTP 413 instead of HTTP 500
    const oversizedBody = JSON.stringify({ id: 'tw-huge', name: 'Huge', lat: -6.2, lon: 106.8, pad: 'x'.repeat(17 * 1024 * 1024) });
    const oversizedRes = await fetch(`${baseUrl}/api/towers`, {
      method: 'POST',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: oversizedBody,
    });
    expect(oversizedRes.status).toBe(413);

    const rfSyncRes = await fetch(`${baseUrl}/api/rf-logs`, {
      method: 'PUT',
      headers: { ...authHeaders, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        rawLogs: [
          { scan_time: '2026-12-16T10:00:00Z', lat: -6.2, lon: 106.8, altitude: 45, mcc: '510', mnc: '10', operator_name: 'Telkomsel', rat: '5G NR', freq: '2300 MHz', arfcn: 465210, pci: 304, rsrp: -55, rsrq: -8, sinr: 20 },
          { id: 'rf-fixed-id', scan_time: '2026-12-16T10:00:02Z', lat: -6.2, lon: 106.8, altitude: 46, mcc: '510', mnc: '10', operator_name: 'Telkomsel', rat: '5G NR', freq: '2300 MHz', arfcn: 465210, pci: 304, rsrp: -54, rsrq: -8, sinr: 21 },
          { id: 'rf-fixed-id', scan_time: '2026-12-16T10:00:04Z', lat: -6.2, lon: 106.8, altitude: 47, mcc: '510', mnc: '10', operator_name: 'Telkomsel', rat: '5G NR', freq: '2300 MHz', arfcn: 465210, pci: 304, rsrp: -53, rsrq: -8, sinr: 22 },
        ],
      }),
    });
    expect(rfSyncRes.status).toBe(200);
    const rfSyncBody = (await rfSyncRes.json()) as { ok: boolean; count: number };
    expect(rfSyncBody.ok).toBe(true);
    expect(rfSyncBody.count).toBe(3);

    const zeroFd = new FormData();
    zeroFd.append('video', new Blob([], { type: 'video/mp4' }), 'empty_track.mp4');
    await fetch(`${baseUrl}/api/towers/${towerId}/media-upload`, {
      method: 'POST',
      headers: authHeaders,
      body: zeroFd,
    });
    const zeroVidRes = await fetch(`${baseUrl}/api/towers/${towerId}/video`);
    expect(zeroVidRes.status).toBe(404);

    // 6. Delete tower and verify media files are cleaned from disk and endpoints return 404
    const delRes = await fetch(`${baseUrl}/api/towers/${towerId}`, {
      method: 'DELETE',
      headers: authHeaders,
    });
    expect(delRes.status).toBe(200);

    const missingVideo = await fetch(`${baseUrl}/api/towers/${towerId}/video`);
    expect(missingVideo.status).toBe(404);

    // 7. Workspace clear confirmation header enforcement + clear verification
    const clearNoHdr = await fetch(`${baseUrl}/api/workspace/clear`, {
      method: 'POST',
      headers: authHeaders,
    });
    expect(clearNoHdr.status).toBe(400);

    const clearOk = await fetch(`${baseUrl}/api/workspace/clear`, {
      method: 'POST',
      headers: { ...authHeaders, 'X-Confirm-Clear': 'true' },
    });
    expect(clearOk.status).toBe(200);
  });

  it('proxies /colab-gpu/* to COLAB_LOCAL_URL and accepts /colab-gpu in /api/config while rejecting non-http schemes', async () => {
    const authHeaders = { Authorization: `Bearer ${authToken}` };

    const mockColab = http.createServer((req, res) => {
      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok', device: 'cuda:0', authEcho: req.headers.authorization || '' }));
        return;
      }
      res.writeHead(404, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ detail: 'not found' }));
    });

    await new Promise<void>((resolve) => mockColab.listen(0, '127.0.0.1', resolve));
    const addr = mockColab.address();
    const prevColabLocal = process.env.COLAB_LOCAL_URL;
    if (addr && typeof addr === 'object') {
      process.env.COLAB_LOCAL_URL = `http://127.0.0.1:${addr.port}`;
    }

    try {
      const proxyRes = await fetch(`${baseUrl}/colab-gpu/health`, {
        headers: { Authorization: 'Bearer colab-secret-token' },
      });
      expect(proxyRes.status).toBe(200);
      const proxyJson = (await proxyRes.json()) as { status: string; device: string; authEcho: string };
      expect(proxyJson.status).toBe('ok');
      expect(proxyJson.device).toBe('cuda:0');
      expect(proxyJson.authEcho).toBe('Bearer colab-secret-token');

      const cfgValid = await fetch(`${baseUrl}/api/config`, {
        method: 'PUT',
        headers: { ...authHeaders, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pipelineConfig: { useColabBackend: true, colabBackendUrl: '/colab-gpu' },
        }),
      });
      expect(cfgValid.status).toBe(200);

      const cfgInvalid = await fetch(`${baseUrl}/api/config`, {
        method: 'PUT',
        headers: { ...authHeaders, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pipelineConfig: { useColabBackend: true, colabBackendUrl: 'ftp://bad.example.com' },
        }),
      });
      expect(cfgInvalid.status).toBe(400);
    } finally {
      if (prevColabLocal === undefined) {
        delete process.env.COLAB_LOCAL_URL;
      } else {
        process.env.COLAB_LOCAL_URL = prevColabLocal;
      }
      await new Promise<void>((resolve) => mockColab.close(() => resolve()));
    }
  });
});
