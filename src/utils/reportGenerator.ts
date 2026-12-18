import {
  FusionExecutionReport,
  SplatPointCloud,
  TelcoOperator,
  TowerMediaBundle,
  TowerSite,
} from '../types/aerotower';
import {
  encodePlyText,
  encodeSplatBinary,
  generateReal3DGaussianSplat,
} from './fusionEngine';

export function downloadBlobFile(
  content: BlobPart,
  filename: string,
  mimeType: string
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function escapeCsvCell(value: unknown): string {
  const str = String(value ?? '');
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeNum(value: unknown, fallback = 0): number {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function downloadTowerAuditCsv(
  tower: TowerSite,
  operators: TelcoOperator[],
  report?: FusionExecutionReport | null
): void {
  const rows: string[][] = [
    ['Aero Tower Engineering Audit & RF Opname Report'],
    ['Generated At', new Date().toISOString()],
    ['Tower Code', tower.code, 'Tower Name', tower.name, 'Region', tower.region],
    [
      'Coordinates',
      `${safeNum(tower.lat).toFixed(6)}, ${safeNum(tower.lon).toFixed(6)}`,
      'Structure',
      tower.structureType || 'Unknown',
      'Height (m)',
      String(safeNum(tower.heightMeters)),
    ],
    [
      'Ground Elevation (m MSL)',
      String(safeNum(tower.groundElevationMsl)),
      'Opname Progress (%)',
      String(safeNum(tower.opnameProgress)),
      'RF Verified (%)',
      String(safeNum(tower.rfVerifiedProgress)),
    ],
  ];

  if (report) {
    rows.push([
      'Fusion Job ID',
      report.jobId || 'local-browser',
      '3DGS Mode',
      report.gsplatMode || 'webgl-3dgs',
      'SAM Mode',
      report.samMode || 'spatial-3dgs-clustering',
    ]);
  }

  rows.push([]);
  rows.push([
    'Asset ID',
    'Hardware Type',
    'Ring',
    'Height AGL (m)',
    'Azimuth (deg)',
    'Mech Tilt (deg)',
    'Elec Tilt (deg)',
    'Operator',
    'MCC-MNC',
    'RAT',
    'Band',
    'Frequency',
    'ARFCN',
    'PCI',
    'Peak RSRP (dBm)',
    'SAM Confidence',
    'Audit Status',
  ]);

  tower.assets.forEach((asset) => {
    const op = operators.find((o) => o.id === asset.operatorId);
    rows.push([
      asset.id,
      asset.type,
      String(safeNum(asset.ringNumber, 1)),
      safeNum(asset.heightMeters).toFixed(1),
      String(safeNum(asset.azimuth)),
      safeNum(asset.mechanicalTilt).toFixed(1),
      safeNum(asset.electricalTilt).toFixed(1),
      op?.name || asset.operatorId || 'Unassigned',
      op ? `${op.mcc}-${op.mnc}` : '-',
      asset.rat || 'LTE',
      asset.band || 'N/A',
      asset.frequencyLabel || '--',
      String(safeNum(asset.arfcn)),
      String(safeNum(asset.pci)),
      safeNum(asset.peakRsrp, -120).toFixed(1),
      `${Math.round(safeNum(asset.confidence) * 100)}%`,
      asset.auditStatus || 'Pending RF',
    ]);
  });

  if (tower.flightFrames.length > 0) {
    rows.push([]);
    rows.push([
      'Frame #',
      'Scan Time',
      'Lat',
      'Lon',
      'Altitude AGL (m)',
      'Orbit Angle (deg)',
      'Operator',
      'RAT',
      'Band',
      'ARFCN',
      'PCI',
      'RSRP (dBm)',
      'RSRQ (dB)',
      'SINR (dB)',
      'Target Asset ID',
    ]);

    tower.flightFrames.forEach((f) => {
      const noRf = f.rfMatched === false;
      rows.push([
        String(safeNum(f.index) + 1),
        f.scanTime || '--:--:--',
        safeNum(f.lat).toFixed(6),
        safeNum(f.lon).toFixed(6),
        safeNum(f.altitudeAgl).toFixed(1),
        safeNum(f.orbitAngleDeg).toFixed(1),
        f.operatorName || 'No RF Lock',
        noRf ? '--' : f.rat || '--',
        noRf ? 'N/A' : f.band || 'N/A',
        noRf ? '--' : String(safeNum(f.arfcn)),
        noRf ? '--' : String(safeNum(f.pci)),
        noRf ? '--' : safeNum(f.rsrp, -120).toFixed(1),
        noRf ? '--' : safeNum(f.rsrq, -20).toFixed(1),
        noRf ? '--' : safeNum(f.sinr, 0).toFixed(1),
        f.targetAssetId || '',
      ]);
    });
  }

  const csvBody = rows.map((r) => r.map(escapeCsvCell).join(',')).join('\r\n');
  const safeCode = tower.code.toLowerCase().replace(/[^a-z0-9_-]+/g, '-');
  downloadBlobFile(csvBody, `${safeCode}_rf_audit_report.csv`, 'text/csv;charset=utf-8');
}

export function buildTowerAuditHtml(
  tower: TowerSite,
  operators: TelcoOperator[],
  mediaBundle?: TowerMediaBundle,
  report?: FusionExecutionReport | null
): string {
  const splatUrl = mediaBundle?.splatPreviewUrl || tower.splatPreviewUrl;
  const samUrl = mediaBundle?.samMaskUrl || tower.samMaskUrl;
  const rfUrl = mediaBundle?.rfHeatmapUrl || tower.rfHeatmapUrl;
  const splatCount = mediaBundle?.splat?.pointCount ?? tower.splatPointCount ?? 0;

  const assetRows = tower.assets
    .map((a) => {
      const op = operators.find((o) => o.id === a.operatorId);
      const statusCls =
        a.auditStatus === 'Verified'
          ? 'badge-ok'
          : a.auditStatus === 'Pending RF'
          ? 'badge-warn'
          : 'badge-err';
      return `<tr>
        <td class="mono">${escapeHtml(a.id)}</td>
        <td>${escapeHtml(a.type)}</td>
        <td class="mono">R${safeNum(a.ringNumber, 1)} · ${safeNum(a.heightMeters).toFixed(1)}m</td>
        <td class="mono">${safeNum(a.azimuth)}&deg; (${safeNum(a.mechanicalTilt).toFixed(1)}&deg;/${safeNum(a.electricalTilt).toFixed(1)}&deg;)</td>
        <td>${escapeHtml(op?.name || a.operatorId || 'Unassigned')}</td>
        <td class="mono">${escapeHtml(a.rat || 'LTE')} ${escapeHtml(a.band || 'N/A')}</td>
        <td class="mono">${safeNum(a.arfcn)} / ${safeNum(a.pci)}</td>
        <td class="mono">${safeNum(a.peakRsrp, -120).toFixed(1)} dBm</td>
        <td class="mono">${Math.round(safeNum(a.confidence) * 100)}%</td>
        <td><span class="badge ${statusCls}">${escapeHtml(a.auditStatus || 'Pending RF')}</span></td>
      </tr>`;
    })
    .join('\n');

  const frameRows = tower.flightFrames
    .slice(0, 40)
    .map(
      (f) => `<tr>
        <td class="mono">${safeNum(f.index) + 1}</td>
        <td class="mono">${escapeHtml(f.scanTime || '--:--:--')}</td>
        <td class="mono">${safeNum(f.lat).toFixed(5)}, ${safeNum(f.lon).toFixed(5)}</td>
        <td class="mono">${safeNum(f.altitudeAgl).toFixed(1)}m</td>
        <td>${escapeHtml(f.operatorName || 'No RF Lock')}</td>
        <td class="mono">${f.rfMatched === false ? 'No RF Lock' : `${escapeHtml(f.rat || '--')} ${escapeHtml(f.band || 'N/A')}`}</td>
        <td class="mono">${f.rfMatched === false ? '--' : `${safeNum(f.rsrp, -120).toFixed(1)} dBm / ${safeNum(f.sinr, 0).toFixed(1)} dB`}</td>
        <td class="mono">${escapeHtml(f.targetAssetId || '')}</td>
      </tr>`
    )
    .join('\n');

  const cards = [
    { label: '3D Gaussian Splat Reconstruction', url: splatUrl },
    { label: 'SAM 3.1 Hardware Segmentation', url: samUrl },
    { label: 'Airborne RF RSRP Heatmap', url: rfUrl },
  ]
    .filter((c) => Boolean(c.url))
    .map(
      (c) => `<figure>
        <img src="${escapeHtml(c.url)}" alt="${escapeHtml(c.label)}" />
        <figcaption>${escapeHtml(c.label)}</figcaption>
      </figure>`
    )
    .join('\n');

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Aero Tower Audit Report — ${escapeHtml(tower.code)} ${escapeHtml(tower.name)}</title>
  <style>
    @page { size: A4 landscape; margin: 14mm; }
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; margin: 24px; background: #fff; }
    .hdr { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0f172a; padding-bottom: 12px; margin-bottom: 16px; }
    h1 { margin: 0; font-size: 20px; letter-spacing: -0.02em; }
    .sub { font-size: 12px; color: #475569; margin-top: 4px; }
    .meta-r { text-align: right; font-size: 11px; color: #475569; line-height: 1.5; }
    .kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 16px; }
    .kpi { border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }
    .kpi span { display: block; font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }
    .kpi strong { font-size: 16px; color: #0f172a; }
    .grid-img { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px; }
    figure { margin: 0; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; background: #0f172a; }
    img { width: 100%; height: 170px; object-fit: cover; display: block; }
    figcaption { padding: 6px 10px; font-size: 11px; color: #334155; background: #f8fafc; border-top: 1px solid #e2e8f0; }
    h2 { font-size: 13px; margin: 18px 0 8px; color: #0f172a; }
    table { width: 100%; border-collapse: collapse; font-size: 11px; margin-bottom: 14px; }
    th, td { border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }
    th { background: #f1f5f9; color: #334155; font-weight: 600; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .badge { padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 600; }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-warn { background: #fef3c7; color: #92400e; }
    .badge-err { background: #fee2e2; color: #991b1b; }
    @media print { body { margin: 0; } }
  </style>
</head>
<body>
  <div class="hdr">
    <div>
      <h1>Aero Tower — 3D Digital Twin &amp; RF Opname Audit Report</h1>
      <div class="sub">${escapeHtml(tower.code)} · ${escapeHtml(tower.name)} · ${escapeHtml(tower.structureType)} (${safeNum(tower.heightMeters)}m / ${safeNum(tower.ringCount, 1)} Rings)</div>
    </div>
    <div class="meta-r">
      <div>Generated: ${escapeHtml(new Date().toLocaleString())}</div>
      <div>GPS: ${safeNum(tower.lat).toFixed(5)}, ${safeNum(tower.lon).toFixed(5)} · Datum ${safeNum(tower.groundElevationMsl)}m MSL</div>
      ${report?.jobId ? `<div>Colab Job: ${escapeHtml(report.jobId)} · ${escapeHtml(report.samMode || '')} · ${escapeHtml(report.gsplatMode || '')}</div>` : ''}
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><span>3DGS Splat Count</span><strong>${splatCount > 0 ? splatCount.toLocaleString() : 'Telemetry Twin'}</strong></div>
    <div class="kpi"><span>SAM Segmented Assets</span><strong>${tower.assets.length}</strong></div>
    <div class="kpi"><span>RF Verified Rate</span><strong>${safeNum(tower.rfVerifiedProgress)}%</strong></div>
    <div class="kpi"><span>Opname Completion</span><strong>${safeNum(tower.opnameProgress)}%</strong></div>
    <div class="kpi"><span>Synced Flight Frames</span><strong>${tower.flightFrames.length}</strong></div>
  </div>

  ${cards ? `<div class="grid-img">${cards}</div>` : ''}

  <h2>SAM 3.1 Segmented Hardware &amp; RF Verification Inventory (${tower.assets.length} Items)</h2>
  <table>
    <thead>
      <tr>
        <th>Asset ID</th><th>Hardware</th><th>Ring / Height</th><th>Azimuth (Tilt M/E)</th>
        <th>Operator</th><th>RAT / Band</th><th>ARFCN / PCI</th><th>Peak RSRP</th><th>Conf</th><th>Status</th>
      </tr>
    </thead>
    <tbody>${assetRows || '<tr><td colspan="10">No segmented assets recorded.</td></tr>'}</tbody>
  </table>

  ${
    tower.flightFrames.length > 0
      ? `<h2>Synchronized Drone &amp; Airborne RF Frames (Showing ${Math.min(40, tower.flightFrames.length)} of ${tower.flightFrames.length})</h2>
  <table>
    <thead>
      <tr><th>#</th><th>Time</th><th>Coordinates</th><th>Alt AGL</th><th>Operator</th><th>RAT / Band</th><th>RSRP / SINR</th><th>Boresight Target</th></tr>
    </thead>
    <tbody>${frameRows}</tbody>
  </table>`
      : ''
  }
</body>
</html>`;
}

export function printOrSaveTowerAuditReport(
  tower: TowerSite,
  operators: TelcoOperator[],
  mediaBundle: TowerMediaBundle | undefined,
  mode: 'print' | 'html',
  report?: FusionExecutionReport | null
): void {
  const htmlDoc = buildTowerAuditHtml(tower, operators, mediaBundle, report);
  const safeCode = tower.code.toLowerCase().replace(/[^a-z0-9_-]+/g, '-');

  if (mode === 'html') {
    downloadBlobFile(htmlDoc, `${safeCode}_audit_report.html`, 'text/html;charset=utf-8');
    return;
  }

  // Print using a sandboxed hidden iframe to avoid window.open pop-ups inside iframe runtime
  const iframe = document.createElement('iframe');
  iframe.style.position = 'fixed';
  iframe.style.right = '0';
  iframe.style.bottom = '0';
  iframe.style.width = '0';
  iframe.style.height = '0';
  iframe.style.border = '0';
  iframe.setAttribute('aria-hidden', 'true');
  document.body.appendChild(iframe);

  const cleanup = () => {
    window.setTimeout(() => {
      if (iframe.parentNode) iframe.parentNode.removeChild(iframe);
    }, 1000);
  };

  iframe.onload = () => {
    try {
      const win = iframe.contentWindow;
      if (win) {
        win.onafterprint = cleanup;
        win.focus();
        win.print();
        window.setTimeout(cleanup, 4000);
        return;
      }
    } catch {
      // Fallback to direct HTML download if print context is blocked
      downloadBlobFile(htmlDoc, `${safeCode}_audit_report.html`, 'text/html;charset=utf-8');
    }
    cleanup();
  };

  iframe.srcdoc = htmlDoc;
}

export function downloadTowerSplatFile(
  tower: TowerSite,
  existingSplat: SplatPointCloud | undefined,
  format: 'splat' | 'ply'
): void {
  const splat: SplatPointCloud =
    existingSplat && existingSplat.pointCount > 0
      ? existingSplat
      : generateReal3DGaussianSplat({
      srtPoints: tower.flightFrames.map((f) => ({
        index: f.index,
        startTimeSec: f.elapsedSec,
        endTimeSec: f.elapsedSec + 2,
        scanTimeIso: `${new Date().toISOString().slice(0, 10)}T${f.scanTime}Z`,
        epochMs: f.elapsedSec * 1000,
        lat: f.lat,
        lon: f.lon,
        altitudeMsl: f.altitudeAgl + tower.groundElevationMsl,
        relAltM: f.altitudeAgl,
      })),
      videoFrames: [],
      towerLat: tower.lat,
      towerLon: tower.lon,
      heightMeters: tower.heightMeters,
      structureType: tower.structureType,
      datumM: tower.groundElevationMsl,
      sourceName: `${tower.code} Twin`,
    });

  const safeCode = tower.code.toLowerCase().replace(/[^a-z0-9_-]+/g, '-');
  if (format === 'splat') {
    const bytes = encodeSplatBinary(splat);
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    downloadBlobFile(copy.buffer, `${safeCode}_3dgs.splat`, 'application/octet-stream');
  } else {
    const plyText = encodePlyText(splat);
    downloadBlobFile(plyText, `${safeCode}_3dgs.ply`, 'text/plain;charset=utf-8');
  }
}
