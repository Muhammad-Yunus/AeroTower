import { describe, expect, it } from 'vitest';
import {
  encodePlyText,
  encodeSplatBinary,
  formatVideoSizeLabel,
  generateReal3DGaussianSplat,
  haversineMeters,
  parseDroneSrt,
  parsePointCloudFile,
  parseRfCsvOrJson,
  runSam31AutoSegmentationAndFusion,
  validateVideoUploadFile,
} from '../src/utils/fusionEngine';
import { computeAuditDiff } from '../src/utils/auditDiff';
import { buildTowerAuditHtml } from '../src/utils/reportGenerator';
import {
  renderDataDrivenOrbitSvg,
  renderDataDrivenRfHeatmapSvg,
  renderDataDrivenSamSvg,
  renderDataDrivenSplatSvg,
} from '../src/utils/previewRenderer';
import { AuditSnapshot, TelcoOperator, TowerAsset, TowerSite } from '../src/types/aerotower';

const SAMPLE_OPERATORS: TelcoOperator[] = [
  { id: 'op-tsel', name: 'Telkomsel', mcc: '510', mnc: '10', color: '#EF4444', shortCode: 'TSEL' },
  { id: 'op-ioh', name: 'Indosat Ooredoo', mcc: '510', mnc: '01', color: '#F59E0B', shortCode: 'IOH' },
];

describe('Aero Tower Geospatial, Telemetry & 3DGS Fusion Engine', () => {
  it('computes accurate Haversine distance between two coordinates', () => {
    // Same coordinate = 0m
    expect(haversineMeters(-6.15838, 106.90529, -6.15838, 106.90529)).toBeCloseTo(0, 3);
    // ~111.1m north (~0.001 deg lat)
    const dist = haversineMeters(-6.15838, 106.90529, -6.15738, 106.90529);
    expect(dist).toBeGreaterThan(108);
    expect(dist).toBeLessThan(114);
  });

  it('parses DJI bracket .SRT telemetry including gimbal yaw/pitch and focal length', () => {
    const srt = `1
00:00:00,000 --> 00:00:02,000
<font size="28">SrtCnt : 1, DiffTime : 2000ms
2026-12-14 09:41:12
[iso : 100] [focal_len : 28.0] [latitude: -6.158380] [longitude: 106.905390] [rel_alt: 48.5 abs_alt: 54.5] [gb_yaw: 175.5 gb_pitch: -14.2]</font>

2
00:00:02,000 --> 00:00:04,000
GPS(106.905410, -6.158420, 52.0) 2026-12-14T09:41:14Z`;

    const pts = parseDroneSrt(srt);
    expect(pts).toHaveLength(2);
    expect(pts[0].lat).toBeCloseTo(-6.15838, 5);
    expect(pts[0].lon).toBeCloseTo(106.90539, 5);
    expect(pts[0].relAltM).toBeCloseTo(48.5, 1);
    expect(pts[0].altitudeMsl).toBeCloseTo(54.5, 1);
    expect(pts[0].gimbalYawDeg).toBeCloseTo(175.5, 1);
    expect(pts[0].gimbalPitchDeg).toBeCloseTo(-14.2, 1);
    expect(pts[0].focalLenMm).toBeCloseTo(28.0, 1);

    expect(pts[1].lat).toBeCloseTo(-6.15842, 5);
    expect(pts[1].lon).toBeCloseTo(106.90541, 5);
    expect(pts[1].relAltM).toBeCloseTo(52.0, 1);
  });

  it('parses Airborne RF Scanner CSV and skips malformed rows cleanly', () => {
    const csv = `scan_time;latitude;longitude;alt_msl;mcc;mnc;operator;tech;band;nrarfcn;pci;ss_rsrp;sinr
2026-12-14T09:41:12Z;-6.15838;106.90539;54.5;510;10;Telkomsel;5G NR;n40;465210;304;-51.4;24.2
2026-12-14T09:41:14Z;INVALID;106.90540;55.0;510;1;Indosat;LTE;B3;1850;112;-62.1;17.0
2026-12-14T09:41:16Z;-6.15845;106.90542;56.0;510;1;Indosat;LTE;B3;1850;112;-60.2;18.4`;

    const res = parseRfCsvOrJson(csv, 'flight_scan.csv');
    expect(res.entries).toHaveLength(2);
    expect(res.warnings).toHaveLength(1);
    expect(res.entries[0].rat).toBe('5G NR');
    expect(res.entries[0].rsrp).toBeCloseTo(-51.4, 1);
    expect(res.entries[1].mnc).toBe('01');
    expect(res.entries[1].bandHint).toBe('B3');
  });

  it('encodes 32-byte binary .splat and ASCII .ply and round-trips through parsePointCloudFile', () => {
    const srtPts = parseDroneSrt(`1
00:00:00,000 --> 00:00:02,000
[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 45.0 abs_alt: 51.0] [gb_yaw: 180.0 gb_pitch: -10.0]`);

    const splat = generateReal3DGaussianSplat({
      srtPoints: srtPts,
      videoFrames: [],
      towerLat: -6.15838,
      towerLon: 106.90529,
      heightMeters: 64,
      structureType: 'SST 4-Leg',
      datumM: 6,
      sourceName: 'unit-test.srt',
    });

    const count = splat.pointCount;
    const customQuats = new Float32Array(count * 4);
    const customOpacities = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      // Normalized 45-deg Y-axis rotation quaternion (w=cos(22.5°), y=sin(22.5°))
      customQuats[i * 4] = 0.9239;
      customQuats[i * 4 + 1] = 0;
      customQuats[i * 4 + 2] = 0.3827;
      customQuats[i * 4 + 3] = 0;
      customOpacities[i] = i % 2 === 0 ? 0.8 : 0.45;
    }
    splat.quats = customQuats;
    splat.opacities = customOpacities;

    expect(splat.pointCount).toBeGreaterThan(500);
    expect(splat.scales?.length).toBe(splat.pointCount * 3);

    const bin = encodeSplatBinary(splat);
    expect(bin.byteLength).toBe(splat.pointCount * 32);

    const parsed = parsePointCloudFile(bin.buffer as ArrayBuffer, 'test.splat', 64);
    expect(parsed).not.toBeNull();
    expect(parsed!.positions.length / 3).toBe(splat.pointCount);
    expect(parsed!.scales?.length).toBe(splat.pointCount * 3);
    expect(parsed!.quats?.length).toBe(splat.pointCount * 4);
    expect(parsed!.opacities?.length).toBe(splat.pointCount);
    expect(parsed!.quats![0]).toBeCloseTo(0.9239, 1);
    expect(parsed!.quats![2]).toBeCloseTo(0.3827, 1);
    expect(parsed!.opacities![0]).toBeCloseTo(0.8, 1);
    expect(parsed!.opacities![1]).toBeCloseTo(0.45, 1);

    const ply = encodePlyText(splat);
    expect(ply).toContain('format ascii 1.0');
    expect(ply).toContain(`element vertex ${splat.pointCount}`);
  });

  it('renders data-driven SVG diagnostic previews from real tower metadata', () => {
    const tower: TowerSite = {
      id: 'tw-test',
      code: 'JKT-01',
      name: 'Test Tower Alpha',
      region: 'DKI Jakarta',
      address: 'Test St',
      lat: -6.15838,
      lon: 106.90529,
      structureType: 'SST 4-Leg',
      heightMeters: 60,
      ringCount: 15,
      groundElevationMsl: 6,
      lastAuditAt: '2026-12-14T10:00:00Z',
      opnameProgress: 95,
      rfVerifiedProgress: 100,
      summary: 'Test summary',
      thumbnailUrl: '',
      splatPreviewUrl: '',
      samMaskUrl: '',
      rfHeatmapUrl: '',
      splatPointCount: 2400,
      assets: [
        {
          id: 'tw-test-ANT-01',
          towerId: 'tw-test',
          type: 'Sectoral Antenna',
          ringNumber: 13,
          heightMeters: 52,
          azimuth: 45,
          mechanicalTilt: 2,
          electricalTilt: 4,
          operatorId: 'op-tsel',
          rat: '5G NR',
          band: 'n40',
          frequencyLabel: '2300 MHz',
          arfcn: 465210,
          pci: 304,
          peakRsrp: -51.4,
          confidence: 0.96,
          auditStatus: 'Verified',
          mountAngleDeg: 45,
          radialOffset: 2.0,
        },
      ],
      flightFrames: [
        {
          index: 0,
          scanTime: '09:41:12',
          elapsedSec: 0,
          lat: -6.1583,
          lon: 106.9053,
          altitudeAgl: 52,
          orbitAngleDeg: 45,
          orbitRadiusM: 10,
          mcc: '510',
          mnc: '10',
          operatorName: 'Telkomsel',
          rat: '5G NR',
          band: 'n40',
          arfcn: 465210,
          pci: 304,
          rsrp: -51.4,
          rsrq: -7.1,
          sinr: 22.0,
          targetAssetId: 'tw-test-ANT-01',
        },
      ],
    };

    const splatSvg = decodeURIComponent(renderDataDrivenSplatSvg(tower, SAMPLE_OPERATORS));
    const orbitSvg = decodeURIComponent(renderDataDrivenOrbitSvg(tower, SAMPLE_OPERATORS));
    const samSvg = decodeURIComponent(renderDataDrivenSamSvg(tower, SAMPLE_OPERATORS));
    const rfSvg = decodeURIComponent(renderDataDrivenRfHeatmapSvg(tower));

    expect(splatSvg).toContain('2,400 SPLATS');
    expect(orbitSvg).toContain('1 FRAMES');
    expect(samSvg).toContain('1 OBJECTS');
    expect(rfSvg).toContain('1 SAMPLES');
  });

  it('computes multi-survey audit diff with wrapped azimuth & tilt/RSRP deltas', () => {
    const baseAsset: TowerAsset = {
      id: 'asset-1',
      towerId: 'tw-1',
      type: 'Sectoral Antenna',
      ringNumber: 12,
      heightMeters: 48,
      azimuth: 355,
      mechanicalTilt: 2.0,
      electricalTilt: 4.0,
      operatorId: 'op-tsel',
      rat: '5G NR',
      band: 'n40',
      frequencyLabel: '2300 MHz',
      arfcn: 465210,
      pci: 304,
      peakRsrp: -55.0,
      confidence: 0.94,
      auditStatus: 'Verified',
      mountAngleDeg: 355,
      radialOffset: 2.0,
    };
    const nextAssetChanged: TowerAsset = {
      ...baseAsset,
      azimuth: 5, // +10 deg wrapped delta
      mechanicalTilt: 3.5, // +1.5 deg tilt delta
      peakRsrp: -52.0, // +3.0 dB RSRP gain
    };
    const addedDish: TowerAsset = {
      ...baseAsset,
      id: 'asset-2',
      type: 'MW Dish',
      ringNumber: 9,
      heightMeters: 36,
      azimuth: 180,
      pci: 0,
      band: '15 GHz',
    };

    const baseline: AuditSnapshot = {
      id: 'snap-1',
      towerId: 'tw-1',
      capturedAt: '2026-11-01T08:00:00Z',
      sourceLabel: 'Q4 Baseline',
      opnameProgress: 95,
      rfVerifiedProgress: 100,
      splatPointCount: 3000,
      assetCount: 1,
      verifiedCount: 1,
      assets: [baseAsset],
      summary: 'Baseline',
    };
    const current: AuditSnapshot = {
      ...baseline,
      id: 'snap-2',
      capturedAt: '2026-12-14T08:00:00Z',
      sourceLabel: 'Q4 Re-Survey',
      assetCount: 2,
      assets: [nextAssetChanged, addedDish],
    };

    const diff = computeAuditDiff(baseline, current);
    expect(diff.addedCount).toBe(1);
    expect(diff.removedCount).toBe(0);
    expect(diff.changedCount).toBe(1);
    expect(diff.avgRsrpDeltaDbm).toBeCloseTo(3.0, 1);

    const changedItem = diff.items.find((i) => i.status === 'changed');
    expect(changedItem?.azimuthDeltaDeg).toBeCloseTo(10, 1);
    expect(changedItem?.tiltDeltaDeg).toBeCloseTo(1.5, 1);
    expect(changedItem?.rsrpDeltaDbm).toBeCloseTo(3.0, 1);
  });

  it('preserves 0m coastal altitude in CSV, handles malformed RF JSON gracefully, and filters NaN .splat vertices', () => {
    const coastalCsv = `scan_time,lat,lon,altitude,mcc,mnc,operator_name,rat,band,arfcn,pci,rsrp,sinr
2026-12-14T09:41:12Z,-6.10000,106.80000,0,510,10,Telkomsel,LTE,B3,1850,0,-58.0,20.0`;
    const csvRes = parseRfCsvOrJson(coastalCsv, 'coastal.csv');
    expect(csvRes.entries).toHaveLength(1);
    expect(csvRes.entries[0].altitude).toBe(0);
    expect(csvRes.entries[0].pci).toBe(0);

    const badJsonRes = parseRfCsvOrJson('{"not": "valid-json', 'broken.json');
    expect(badJsonRes.entries).toHaveLength(0);
    expect(badJsonRes.warnings.length).toBeGreaterThan(0);

    // Build 2-vertex .splat where vertex 0 has NaN position and vertex 1 is valid
    const buf = new ArrayBuffer(64);
    const view = new DataView(buf);
    view.setFloat32(0, Number.NaN, true);
    view.setFloat32(4, 1.0, true);
    view.setFloat32(8, 2.0, true);

    view.setFloat32(32, 1.5, true);
    view.setFloat32(36, 4.0, true);
    view.setFloat32(40, -1.5, true);
    view.setFloat32(44, 0.1, true);
    view.setFloat32(48, 0.1, true);
    view.setFloat32(52, 0.1, true);
    view.setUint8(56, 200);
    view.setUint8(57, 220);
    view.setUint8(58, 240);
    view.setUint8(59, 255);
    view.setUint8(60, 255);
    view.setUint8(61, 128);
    view.setUint8(62, 128);
    view.setUint8(63, 128);

    const parsed = parsePointCloudFile(buf, 'partial_nan.splat', 40);
    expect(parsed).not.toBeNull();
    expect(parsed!.positions.length).toBe(3);
    expect(Number.isFinite(parsed!.positions[0])).toBe(true);
    expect(Number.isFinite(parsed!.positions[1])).toBe(true);
    expect(Number.isFinite(parsed!.positions[2])).toBe(true);
  });

  it('marks SRT-only flight frames as No RF Lock instead of fabricating hardcoded Telkomsel PCI telemetry', () => {
    const srtPts = parseDroneSrt(`1
00:00:00,000 --> 00:00:02,000
[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 46.0 abs_alt: 52.0]`);

    const splat = generateReal3DGaussianSplat({
      srtPoints: srtPts,
      videoFrames: [],
      towerLat: -6.15838,
      towerLon: 106.90529,
      heightMeters: 60,
      structureType: 'SST 4-Leg',
      datumM: 6,
      sourceName: 'pose-only.srt',
    });

    const tower: TowerSite = {
      id: 'tw-pose-only',
      code: 'POSE-01',
      name: 'Pose Only Site',
      region: 'Test',
      address: 'Test',
      lat: -6.15838,
      lon: 106.90529,
      structureType: 'SST 4-Leg',
      heightMeters: 60,
      ringCount: 15,
      groundElevationMsl: 6,
      lastAuditAt: 'Pending',
      opnameProgress: 0,
      rfVerifiedProgress: 0,
      summary: '',
      thumbnailUrl: '',
      splatPreviewUrl: '',
      samMaskUrl: '',
      rfHeatmapUrl: '',
      assets: [],
      flightFrames: [],
    };

    const res = runSam31AutoSegmentationAndFusion({
      tower,
      srtPoints: srtPts,
      rfLogs: [],
      videoFrames: [],
      splat,
      timeDriftSec: 0,
      datumM: 6,
      operators: SAMPLE_OPERATORS,
      bands: [],
    });

    expect(res.assets).toHaveLength(0);
    expect(res.flightFrames).toHaveLength(1);
    expect(res.flightFrames[0].rfMatched).toBe(false);
    expect(res.flightFrames[0].operatorName).toBe('No RF Lock');
    expect(res.flightFrames[0].mcc).toBe('--');
    expect(res.flightFrames[0].mnc).toBe('--');
    expect(res.flightFrames[0].band).toBe('N/A');
  });

  it('validates 0.5GB–1GB drone video uploads cleanly and rejects empty, unsupported, or oversized files', () => {
    expect(formatVideoSizeLabel(750 * 1024 * 1024)).toBe('750.0 MB');
    expect(formatVideoSizeLabel(1024 * 1024 * 1024)).toBe('1.00 GB');

    const ok800Mb = { name: 'flight_orbit.mp4', size: 800 * 1024 * 1024, type: 'video/mp4' } as File;
    const ok1GbMov = { name: 'drone_4k.MOV', size: 1024 * 1024 * 1024, type: '' } as File;
    const emptyFile = { name: 'empty.mp4', size: 0, type: 'video/mp4' } as File;
    const badExt = { name: 'payload.exe', size: 50 * 1024 * 1024, type: 'application/octet-stream' } as File;
    const tooBig = { name: 'prores_flight.mov', size: 1800 * 1024 * 1024, type: 'video/quicktime' } as File;

    expect(validateVideoUploadFile(ok800Mb)).toBeNull();
    expect(validateVideoUploadFile(ok1GbMov)).toBeNull();
    expect(validateVideoUploadFile(emptyFile)).toContain('empty');
    expect(validateVideoUploadFile(badExt)).toContain('Unsupported');
    expect(validateVideoUploadFile(tooBig)).toContain('exceeds');
  });

  it('uniformly strides .splat clouds exceeding 48,000 points instead of truncating the top tower rings', () => {
    const totalPoints = 60000;
    const buf = new ArrayBuffer(totalPoints * 32);
    const view = new DataView(buf);
    for (let i = 0; i < totalPoints; i++) {
      const off = i * 32;
      view.setFloat32(off, 0, true);
      view.setFloat32(off + 4, (i / (totalPoints - 1)) * 12, true); // Y spans 0m -> 12m
      view.setFloat32(off + 8, 0, true);
      view.setFloat32(off + 12, 0.05, true);
      view.setFloat32(off + 16, 0.05, true);
      view.setFloat32(off + 20, 0.05, true);
      view.setUint8(off + 24, 200);
      view.setUint8(off + 25, 200);
      view.setUint8(off + 26, 200);
      view.setUint8(off + 27, 255);
      view.setUint8(off + 28, 255);
      view.setUint8(off + 29, 128);
      view.setUint8(off + 30, 128);
      view.setUint8(off + 31, 128);
    }

    const parsed = parsePointCloudFile(buf, 'dense_60k.splat', 60);
    expect(parsed).not.toBeNull();
    const parsedCount = parsed!.positions.length / 3;
    expect(parsedCount).toBeLessThanOrEqual(48000);
    expect(parsedCount).toBeGreaterThan(20000);
    let maxY = 0;
    for (let i = 1; i < parsed!.positions.length; i += 3) {
      if (parsed!.positions[i] > maxY) maxY = parsed!.positions[i];
    }
    expect(maxY).toBeGreaterThan(11.5);
  });

  it('detects Pending RF visual assemblies when drone video keyframes are fused with 3DGS without RF logs', () => {
    const srtPts = parseDroneSrt(`1
00:00:00,000 --> 00:00:02,000
[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 46.0 abs_alt: 52.0]`);

    const splat = generateReal3DGaussianSplat({
      srtPoints: srtPts,
      videoFrames: [],
      towerLat: -6.15838,
      towerLon: 106.90529,
      heightMeters: 60,
      structureType: 'SST 4-Leg',
      datumM: 6,
      sourceName: 'video-no-rf.mp4',
    });

    const tower: TowerSite = {
      id: 'tw-vid-no-rf',
      code: 'VID-01',
      name: 'Video No RF Site',
      region: 'Test',
      address: 'Test',
      lat: -6.15838,
      lon: 106.90529,
      structureType: 'SST 4-Leg',
      heightMeters: 60,
      ringCount: 15,
      groundElevationMsl: 6,
      lastAuditAt: 'Pending',
      opnameProgress: 0,
      rfVerifiedProgress: 0,
      summary: '',
      thumbnailUrl: '',
      splatPreviewUrl: '',
      samMaskUrl: '',
      rfHeatmapUrl: '',
      assets: [],
      flightFrames: [],
    };

    const res = runSam31AutoSegmentationAndFusion({
      tower,
      srtPoints: srtPts,
      rfLogs: [],
      videoFrames: [
        {
          index: 0,
          timeSec: 0,
          previewUrl: 'data:image/jpeg;base64,test',
          features: [{ u: 0.1, v: -0.2, strength: 0.85, r: 0.72, g: 0.76, b: 0.81 }],
        },
      ],
      splat,
      timeDriftSec: 0,
      datumM: 6,
      operators: SAMPLE_OPERATORS,
      bands: [],
    });

    expect(res.assets.length).toBeGreaterThan(0);
    expect(res.assets.every((a) => a.auditStatus === 'Pending RF')).toBe(true);
    expect(res.flightFrames.every((f) => f.rfMatched === false && f.operatorName === 'No RF Lock')).toBe(true);
  });

  it('strips UTF-8 BOM, rejects (0,0) GPS loss & impossible RSRP, and honors monotonic >300s time penalties', () => {
    const bomCsv = `\uFEFFscan_time,lat,lon,altitude,mcc,mnc,operator_name,rat,band,arfcn,pci,rsrp,sinr
2026-12-14T09:41:12Z,0,0,50,510,10,Telkomsel,5G NR,n40,465210,101,-52.0,20.0
2026-12-14T09:41:14Z,-6.15830,106.90535,52,510,10,Telkomsel,LTE,B3,1850,102,42.0,15.0
2026-12-14T09:41:15Z,-6.15830,106.90535,52,510,10,Telkomsel,5G NR,n40,465210,304,-53.0,22.0
2026-12-14T09:48:30Z,-6.15830,106.90535,52,510,10,Telkomsel,LTE,B3,1850,999,-51.0,21.0`;

    const parsedRf = parseRfCsvOrJson(bomCsv, 'bom_mixed.csv');
    expect(parsedRf.entries).toHaveLength(2);
    expect(parsedRf.warnings).toHaveLength(2);

    const srtPts = parseDroneSrt(`\uFEFF1
00:00:00,000 --> 00:00:02,000
2026-12-14 09:41:14
[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 46.0 abs_alt: 52.0]`);

    const splat = generateReal3DGaussianSplat({
      srtPoints: srtPts,
      videoFrames: [],
      towerLat: -6.15838,
      towerLon: 106.90529,
      heightMeters: 60,
      structureType: 'SST 4-Leg',
      datumM: 6,
      sourceName: 'drift.srt',
    });

    const tower: TowerSite = {
      id: 'tw-edge',
      code: 'EDGE-01',
      name: 'Edge Case Site',
      region: 'Test',
      address: 'Test',
      lat: -6.15838,
      lon: 106.90529,
      structureType: 'SST 4-Leg',
      heightMeters: 60,
      ringCount: 15,
      groundElevationMsl: 6,
      lastAuditAt: 'Pending',
      opnameProgress: 0,
      rfVerifiedProgress: 0,
      summary: '',
      thumbnailUrl: '',
      splatPreviewUrl: '',
      samMaskUrl: '',
      rfHeatmapUrl: '',
      assets: [],
      flightFrames: [],
    };

    const res = runSam31AutoSegmentationAndFusion({
      tower,
      srtPoints: srtPts,
      rfLogs: parsedRf.entries,
      videoFrames: [],
      splat,
      timeDriftSec: 0,
      datumM: 6,
      operators: SAMPLE_OPERATORS,
      bands: [],
    });

    // Must lock onto the 09:41:15 entry (PCI 304, dt=1s), NOT the 09:48:30 entry (PCI 999, dt=436s)
    expect(res.flightFrames).toHaveLength(1);
    expect(res.flightFrames[0].rfMatched).toBe(true);
    expect(res.flightFrames[0].pci).toBe(304);

    // RF-CSV-only scan (no .SRT) must synthesize chronological flightFrames rather than empty []
    const rfOnlyRes = runSam31AutoSegmentationAndFusion({
      tower,
      srtPoints: [],
      rfLogs: parsedRf.entries,
      videoFrames: [],
      splat,
      timeDriftSec: 0,
      datumM: 6,
      operators: SAMPLE_OPERATORS,
      bands: [],
    });
    expect(rfOnlyRes.flightFrames).toHaveLength(2);
    expect(rfOnlyRes.assets).toHaveLength(2);
  });

  it('parses binary_little_endian 3DGS .ply with f_dc, opacity, scale, and rot properties cleanly', () => {
    const header = [
      'ply',
      'format binary_little_endian 1.0',
      'element vertex 2',
      'property float x',
      'property float y',
      'property float z',
      'property float f_dc_0',
      'property float f_dc_1',
      'property float f_dc_2',
      'property float opacity',
      'property float scale_0',
      'property float scale_1',
      'property float scale_2',
      'property float rot_0',
      'property float rot_1',
      'property float rot_2',
      'property float rot_3',
      'end_header\n',
    ].join('\n');
    const headerBytes = new TextEncoder().encode(header);
    const floatsPerVertex = 14;
    const buf = new ArrayBuffer(headerBytes.byteLength + 2 * floatsPerVertex * 4);
    new Uint8Array(buf, 0, headerBytes.byteLength).set(headerBytes);
    const view = new DataView(buf, headerBytes.byteLength);

    const verts = [
      [0.0, 2.0, 0.0, 1.0, -1.0, 0.5, 2.0, -2.5, -2.5, -2.5, 1.0, 0.0, 0.0, 0.0],
      [1.0, 8.0, 1.0, -0.5, 1.2, -1.0, 0.0, -3.0, -3.0, -3.0, 0.9239, 0.0, 0.3827, 0.0],
    ];
    verts.forEach((row, vIdx) => {
      row.forEach((val, fIdx) => {
        view.setFloat32((vIdx * floatsPerVertex + fIdx) * 4, val, true);
      });
    });

    const parsed = parsePointCloudFile(buf, 'gaussian_3dgs.ply', 24);
    expect(parsed).not.toBeNull();
    expect(parsed!.positions.length).toBe(6);
    expect(parsed!.scales?.length).toBe(6);
    expect(parsed!.quats?.length).toBe(8);
    expect(parsed!.opacities?.length).toBe(2);
    expect(parsed!.opacities![0]).toBeGreaterThan(0.8);
    expect(parsed!.opacities![1]).toBeCloseTo(0.5, 1);
  });

  it('guards NaN and nullish numeric fields in buildTowerAuditHtml and clusters lobes on short 24m towers', () => {
    const dirtyTower = {
      id: 'tw-nan',
      code: 'NAN-01',
      name: 'Malformed Report Site',
      region: 'Test',
      address: 'Test',
      lat: Number.NaN,
      lon: undefined as unknown as number,
      structureType: 'Monopole' as const,
      heightMeters: 24,
      ringCount: 6,
      groundElevationMsl: Number.NaN,
      lastAuditAt: 'Test',
      opnameProgress: Number.NaN,
      rfVerifiedProgress: undefined as unknown as number,
      summary: '',
      thumbnailUrl: '',
      splatPreviewUrl: '',
      samMaskUrl: '',
      rfHeatmapUrl: '',
      assets: [
        {
          id: 'a-nan',
          towerId: 'tw-nan',
          type: 'RRU' as const,
          ringNumber: 2,
          heightMeters: Number.NaN,
          azimuth: Number.NaN,
          mechanicalTilt: undefined as unknown as number,
          electricalTilt: Number.NaN,
          operatorId: '',
          rat: 'LTE' as const,
          band: 'B3',
          frequencyLabel: '1800 MHz',
          arfcn: Number.NaN,
          pci: 0,
          peakRsrp: Number.NaN,
          confidence: Number.NaN,
          auditStatus: 'Pending RF' as const,
          mountAngleDeg: 0,
          radialOffset: 1.5,
        },
      ],
      flightFrames: [
        {
          index: 0,
          scanTime: '09:00:00',
          elapsedSec: 0,
          lat: Number.NaN,
          lon: Number.NaN,
          altitudeAgl: Number.NaN,
          orbitAngleDeg: Number.NaN,
          orbitRadiusM: 10,
          mcc: '--',
          mnc: '--',
          operatorName: 'No RF Lock',
          rat: 'LTE' as const,
          band: 'N/A',
          arfcn: 0,
          pci: 0,
          rsrp: Number.NaN,
          rsrq: Number.NaN,
          sinr: Number.NaN,
          targetAssetId: '',
          rfMatched: false,
        },
      ],
    };

    const html = buildTowerAuditHtml(dirtyTower, SAMPLE_OPERATORS);
    expect(html).toContain('NAN-01');
    expect(html).not.toContain('NaN');

    // Short 24m tower with outer lobe at 6m AGL (world Y = 1.5) must be detected when videoFrames are present
    const pointCount = 60;
    const pos = new Float32Array(pointCount * 3);
    const col = new Float32Array(pointCount * 3).fill(0.8);
    for (let i = 0; i < pointCount; i++) {
      pos[i * 3] = (1.6 + (i % 5) * 0.1) * 0.25; // radM ~ 1.6..2.0m >= 1.15m
      pos[i * 3 + 1] = 6.0 * 0.25; // altM = 6.0m (< 10m, above 24 * 0.18 = 4.32m)
      pos[i * 3 + 2] = 0.0;
    }
    const res = runSam31AutoSegmentationAndFusion({
      tower: { ...dirtyTower, assets: [], flightFrames: [] },
      srtPoints: parseDroneSrt('1\n00:00:00,000 --> 00:00:02,000\n[latitude: -6.15830] [longitude: 106.90535] [rel_alt: 8.0]'),
      rfLogs: [],
      videoFrames: [
        {
          index: 0,
          timeSec: 0,
          previewUrl: 'data:image/jpeg;base64,test',
          features: [{ u: 0, v: 0, strength: 0.9, r: 0.8, g: 0.8, b: 0.8 }],
        },
      ],
      splat: {
        positions: pos,
        colors: col,
        pointCount,
        source: 'video-3dgs',
        sourceName: 'short.mp4',
        generatedAt: new Date().toISOString(),
      },
      timeDriftSec: 0,
      datumM: 0,
      operators: SAMPLE_OPERATORS,
      bands: [],
    });
    expect(res.assets.length).toBeGreaterThan(0);
    expect(res.assets[0].ringNumber).toBeLessThanOrEqual(2);
  });
});


