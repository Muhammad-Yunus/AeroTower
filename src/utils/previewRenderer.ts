import { TelcoOperator, TowerSite } from '../types/aerotower';

function escapeXml(str: string): string {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function toDataUri(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

/**
 * Generates a data-driven 3D structural + asset elevation preview directly from TowerSite & assets
 * (used when no uploaded 3DGS .splat PNG render is present yet).
 */
export function renderDataDrivenSplatSvg(
  tower: Pick<TowerSite, 'code' | 'name' | 'structureType' | 'heightMeters' | 'ringCount' | 'assets' | 'splatPointCount'>,
  operators: TelcoOperator[]
): string {
  const w = 640;
  const h = 480;
  const topY = 58;
  const botY = 432;
  const spanY = botY - topY;
  const baseHalfW = tower.structureType === 'Monopole' ? 18 : tower.structureType === 'SST 3-Leg' ? 56 : 74;
  const topHalfW = tower.structureType === 'Monopole' ? 9 : 22;

  const gridLines: string[] = [];
  for (let x = 32; x < w; x += 32) {
    gridLines.push(`<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>`);
  }
  for (let y = 32; y < h; y += 32) {
    gridLines.push(`<line x1="0" y1="${y}" x2="${w}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>`);
  }

  // Structural legs & lattice rings from ringCount
  const cx = w / 2;
  const structureParts: string[] = [];
  if (tower.structureType === 'Monopole') {
    structureParts.push(
      `<polygon points="${cx - topHalfW},${topY} ${cx + topHalfW},${topY} ${cx + baseHalfW},${botY} ${cx - baseHalfW},${botY}" fill="rgba(148,163,184,0.22)" stroke="#94a3b8" stroke-width="2"/>`
    );
  } else {
    structureParts.push(
      `<line x1="${cx - topHalfW}" y1="${topY}" x2="${cx - baseHalfW}" y2="${botY}" stroke="#cbd5e1" stroke-width="2.5"/>`,
      `<line x1="${cx + topHalfW}" y1="${topY}" x2="${cx + baseHalfW}" y2="${botY}" stroke="#cbd5e1" stroke-width="2.5"/>`
    );
    if (tower.structureType === 'SST 3-Leg') {
      structureParts.push(
        `<line x1="${cx}" y1="${topY}" x2="${cx}" y2="${botY}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4 3"/>`
      );
    } else {
      structureParts.push(
        `<line x1="${cx - topHalfW * 0.45}" y1="${topY}" x2="${cx - baseHalfW * 0.45}" y2="${botY}" stroke="#64748b" stroke-width="1.4"/>`,
        `<line x1="${cx + topHalfW * 0.45}" y1="${topY}" x2="${cx + baseHalfW * 0.45}" y2="${botY}" stroke="#64748b" stroke-width="1.4"/>`
      );
    }
  }

  const rings = Math.max(4, tower.ringCount || 12);
  for (let r = 0; r <= rings; r++) {
    const f = r / rings;
    const y = botY - f * spanY;
    const hw = baseHalfW + (topHalfW - baseHalfW) * f;
    structureParts.push(
      `<line x1="${(cx - hw).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(cx + hw).toFixed(1)}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.45)" stroke-width="1"/>`
    );
    if (r < rings && tower.structureType !== 'Monopole') {
      const fNext = (r + 1) / rings;
      const yNext = botY - fNext * spanY;
      const hwNext = baseHalfW + (topHalfW - baseHalfW) * fNext;
      structureParts.push(
        `<line x1="${(cx - hw).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(cx + hwNext).toFixed(1)}" y2="${yNext.toFixed(1)}" stroke="rgba(100,116,139,0.42)" stroke-width="1"/>`,
        `<line x1="${(cx + hw).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(cx - hwNext).toFixed(1)}" y2="${yNext.toFixed(1)}" stroke="rgba(100,116,139,0.42)" stroke-width="1"/>`
      );
    }
  }

  // Ground foundation pad
  structureParts.push(
    `<ellipse cx="${cx}" cy="${botY + 6}" rx="120" ry="14" fill="rgba(56,189,248,0.10)" stroke="rgba(148,163,184,0.45)" stroke-width="1.2"/>`
  );

  // Plot actual tower assets at true height & mount angle projection
  const maxH = Math.max(20, tower.heightMeters || 60);
  const assetNodes = tower.assets.map((a) => {
    const hFrac = Math.min(1, Math.max(0, a.heightMeters / maxH));
    const y = botY - hFrac * spanY;
    const hw = baseHalfW + (topHalfW - baseHalfW) * hFrac;
    const rad = (a.mountAngleDeg * Math.PI) / 180;
    const xOff = Math.sin(rad) * (hw + 22);
    const x = cx + xOff;
    const op = operators.find((o) => o.id === a.operatorId);
    const color = op?.color || '#38bdf8';

    if (a.type === 'MW Dish') {
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="11" fill="${color}33" stroke="${color}" stroke-width="2"/><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3" fill="${color}"/>`;
    }
    const bw = a.type === 'Sectoral Antenna' ? 12 : 10;
    const bh = a.type === 'Sectoral Antenna' ? 24 : 13;
    return `<rect x="${(x - bw / 2).toFixed(1)}" y="${(y - bh / 2).toFixed(1)}" width="${bw}" height="${bh}" rx="2" fill="${color}44" stroke="${color}" stroke-width="1.8"/>`;
  });

  const labelText = tower.splatPointCount
    ? `3DGS MODEL · ${tower.splatPointCount.toLocaleString()} SPLATS`
    : `${tower.structureType.toUpperCase()} TWIN · ${tower.heightMeters}M / ${tower.ringCount}R · ${tower.assets.length} ASSETS`;

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
    <rect width="${w}" height="${h}" fill="#0f172a"/>
    ${gridLines.join('')}
    ${structureParts.join('')}
    ${assetNodes.join('')}
    <text x="18" y="28" fill="#d9f99d" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="13" font-weight="700">${escapeXml(labelText)}</text>
    <text x="18" y="46" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">${escapeXml(tower.code)} · ${escapeXml(tower.name)}</text>
  </svg>`;

  return toDataUri(svg);
}

/**
 * Generates a data-driven Drone Orbit & Telemetry Sightline snapshot directly from flightFrames & tower geometry
 * (used when no uploaded video frame bitmap exists).
 */
export function renderDataDrivenOrbitSvg(
  tower: Pick<TowerSite, 'code' | 'name' | 'structureType' | 'heightMeters' | 'assets' | 'flightFrames'>,
  operators: TelcoOperator[]
): string {
  const w = 480;
  const h = 360;
  const cx = w / 2;
  const cy = h / 2 + 12;
  const maxR = 128;

  const rings = [38, 76, 114].map(
    (r) => `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="rgba(148,163,184,0.18)" stroke-dasharray="4 4"/>`
  );

  // Asset azimuth vectors
  const sectorRays = tower.assets
    .filter((a) => a.type !== 'RRU')
    .map((a) => {
      const op = operators.find((o) => o.id === a.operatorId);
      const color = op?.color || '#38bdf8';
      const az = ((a.azimuth - 90) * Math.PI) / 180;
      const spread = a.type === 'MW Dish' ? 0.1 : 0.42;
      const len = a.type === 'MW Dish' ? 116 : 92;
      const x1 = cx + Math.cos(az - spread) * len;
      const y1 = cy + Math.sin(az - spread) * len;
      const x2 = cx + Math.cos(az + spread) * len;
      const y2 = cy + Math.sin(az + spread) * len;
      return `<polygon points="${cx},${cy} ${x1.toFixed(1)},${y1.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}" fill="${color}26" stroke="${color}" stroke-width="1.2"/>`;
    });

  // Orbit trajectory from real flightFrames
  const orbitPts = tower.flightFrames.map((f) => {
    const ang = ((f.orbitAngleDeg - 90) * Math.PI) / 180;
    const r = Math.max(42, Math.min(maxR, (f.orbitRadiusM / 14) * maxR));
    return {
      x: cx + Math.cos(ang) * r,
      y: cy + Math.sin(ang) * r,
      rsrp: f.rsrp,
    };
  });

  const polyline =
    orbitPts.length > 1
      ? `<polyline points="${orbitPts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.75"/>`
      : '';

  const dots = orbitPts
    .filter((_, idx) => idx % Math.max(1, Math.floor(orbitPts.length / 20)) === 0)
    .map((p) => {
      const c = p.rsrp >= -60 ? '#10b981' : p.rsrp >= -75 ? '#38bdf8' : '#f59e0b';
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.6" fill="${c}" stroke="#0f172a" stroke-width="1"/>`;
    });

  // Tower core
  const core =
    tower.structureType === 'Monopole'
      ? `<circle cx="${cx}" cy="${cy}" r="8" fill="#e2e8f0" stroke="#0078d4" stroke-width="2.5"/>`
      : `<rect x="${cx - 10}" y="${cy - 10}" width="20" height="20" rx="3" fill="#1e293b" stroke="#e2e8f0" stroke-width="2"/>`;

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
    <rect width="${w}" height="${h}" fill="#0b1322"/>
    ${rings.join('')}
    <line x1="${cx}" y1="42" x2="${cx}" y2="${h - 20}" stroke="rgba(148,163,184,0.14)"/>
    <line x1="40" y1="${cy}" x2="${w - 40}" y2="${cy}" stroke="rgba(148,163,184,0.14)"/>
    ${sectorRays.join('')}
    ${polyline}
    ${dots.join('')}
    ${core}
    <text x="16" y="24" fill="#38bdf8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="700">DRONE ORBIT TELEMETRY · ${tower.flightFrames.length} FRAMES</text>
    <text x="16" y="40" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">${escapeXml(tower.code)} · ${escapeXml(tower.structureType)} · ${tower.heightMeters}m</text>
  </svg>`;

  return toDataUri(svg);
}

/**
 * Generates a data-driven SAM 3.1 bounding-box segmentation diagram directly from tower.assets.
 */
export function renderDataDrivenSamSvg(
  tower: Pick<TowerSite, 'code' | 'structureType' | 'heightMeters' | 'ringCount' | 'assets'>,
  operators: TelcoOperator[]
): string {
  const w = 480;
  const h = 360;
  const cx = w / 2;
  const topY = 48;
  const botY = 330;
  const spanY = botY - topY;
  const maxH = Math.max(20, tower.heightMeters || 60);

  const spine = `<line x1="${cx}" y1="${topY}" x2="${cx}" y2="${botY}" stroke="rgba(148,163,184,0.35)" stroke-width="4"/>`;
  const boxes = tower.assets.map((a) => {
    const hFrac = Math.min(1, Math.max(0, a.heightMeters / maxH));
    const y = botY - hFrac * spanY;
    const rad = (a.mountAngleDeg * Math.PI) / 180;
    const x = cx + Math.sin(rad) * (a.radialOffset * 24);
    const op = operators.find((o) => o.id === a.operatorId);
    const color = op?.color || '#84cc16';
    const bw = a.type === 'MW Dish' ? 28 : 18;
    const bh = a.type === 'Sectoral Antenna' ? 32 : 18;
    const shortId = a.id.split('-').slice(-2).join('-');
    return `<rect x="${(x - bw / 2).toFixed(1)}" y="${(y - bh / 2).toFixed(1)}" width="${bw}" height="${bh}" fill="${color}38" stroke="${color}" stroke-width="2"/><text x="${(x + bw / 2 + 4).toFixed(1)}" y="${(y + 3).toFixed(1)}" fill="#e2e8f0" font-family="ui-monospace,monospace" font-size="9">${escapeXml(shortId)}</text>`;
  });

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
    <rect width="${w}" height="${h}" fill="#090d16"/>
    ${spine}
    ${boxes.join('')}
    <text x="14" y="24" fill="#d9f99d" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="700">SAM 3.1 SEGMENTATION · ${tower.assets.length} OBJECTS</text>
  </svg>`;

  return toDataUri(svg);
}

/**
 * Generates a data-driven Airborne RF Azimuth x Altitude RSRP Heatmap from flightFrames & assets.
 */
export function renderDataDrivenRfHeatmapSvg(
  tower: Pick<TowerSite, 'heightMeters' | 'assets' | 'flightFrames'>
): string {
  const w = 480;
  const h = 360;
  const maxAlt = Math.max(30, tower.heightMeters + 5);

  const blobs = tower.flightFrames.map((f) => {
    const x = 36 + (f.orbitAngleDeg / 360) * 408;
    const y = 322 - (f.altitudeAgl / maxAlt) * 268;
    const norm = Math.min(1, Math.max(0, (f.rsrp + 105) / 60));
    const hue = Math.round((1 - norm) * 220);
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="20" fill="hsla(${hue},95%,56%,0.38)"/>`;
  });

  const assetMarkers = tower.assets.map((a) => {
    const x = 36 + (a.azimuth / 360) * 408;
    const y = 322 - (a.heightMeters / maxAlt) * 268;
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="#ffffff" stroke="#0f172a" stroke-width="1.2"/>`;
  });

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
    <rect width="${w}" height="${h}" fill="#0b1322"/>
    <line x1="36" y1="322" x2="444" y2="322" stroke="rgba(148,163,184,0.28)"/>
    <line x1="36" y1="50" x2="36" y2="322" stroke="rgba(148,163,184,0.28)"/>
    ${blobs.join('')}
    ${assetMarkers.join('')}
    <text x="14" y="24" fill="#38bdf8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="700">AIRBORNE RF RSRP MAP · ${tower.flightFrames.length} SAMPLES</text>
    <text x="36" y="344" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10">0° Azimuth</text>
    <text x="396" y="344" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10">360°</text>
  </svg>`;

  return toDataUri(svg);
}
