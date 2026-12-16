import { AssetDiffItem, AuditDiffSummary, AuditSnapshot, TowerAsset } from '../types/aerotower';

function wrappedAngleDelta(prevDeg: number, nextDeg: number): number {
  let d = ((nextDeg - prevDeg + 540) % 360) - 180;
  if (d < -180) d += 360;
  return Number(d.toFixed(1));
}

function assetMatchScore(a: TowerAsset, b: TowerAsset): number {
  if (a.type !== b.type) return -1;
  let score = 0;
  if (a.id === b.id) score += 100;
  if (a.ringNumber === b.ringNumber) score += 40;
  if (a.pci === b.pci && a.pci > 0) score += 30;
  if (a.band === b.band) score += 20;
  const azDiff = Math.abs(wrappedAngleDelta(a.azimuth, b.azimuth));
  if (azDiff <= 25) score += 25 - azDiff;
  return score;
}

export function computeAuditDiff(
  baseline: AuditSnapshot,
  current: AuditSnapshot
): AuditDiffSummary {
  const usedCurrent = new Set<number>();
  const items: AssetDiffItem[] = [];

  baseline.assets.forEach((baseAsset, bIdx) => {
    let bestIdx = -1;
    let bestScore = 20;
    current.assets.forEach((curAsset, cIdx) => {
      if (usedCurrent.has(cIdx)) return;
      const sc = assetMatchScore(baseAsset, curAsset);
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = cIdx;
      }
    });

    if (bestIdx === -1) {
      items.push({
        key: `rem-${baseAsset.id}-${bIdx}`,
        status: 'removed',
        type: baseAsset.type,
        ringNumber: baseAsset.ringNumber,
        band: baseAsset.band,
        pci: baseAsset.pci,
        baseline: baseAsset,
        azimuthDeltaDeg: 0,
        tiltDeltaDeg: 0,
        rsrpDeltaDbm: 0,
      });
      return;
    }

    usedCurrent.add(bestIdx);
    const curAsset = current.assets[bestIdx];
    const azDelta = wrappedAngleDelta(baseAsset.azimuth, curAsset.azimuth);
    const baseTilt = baseAsset.mechanicalTilt + baseAsset.electricalTilt;
    const curTilt = curAsset.mechanicalTilt + curAsset.electricalTilt;
    const tiltDelta = Number((curTilt - baseTilt).toFixed(1));
    const rsrpDelta = Number((curAsset.peakRsrp - baseAsset.peakRsrp).toFixed(1));

    const isChanged =
      Math.abs(azDelta) >= 2.0 ||
      Math.abs(tiltDelta) >= 0.5 ||
      Math.abs(rsrpDelta) >= 1.5 ||
      baseAsset.pci !== curAsset.pci ||
      baseAsset.auditStatus !== curAsset.auditStatus;

    items.push({
      key: `cmp-${curAsset.id}-${bIdx}`,
      status: isChanged ? 'changed' : 'unchanged',
      type: curAsset.type,
      ringNumber: curAsset.ringNumber,
      band: curAsset.band,
      pci: curAsset.pci,
      baseline: baseAsset,
      current: curAsset,
      azimuthDeltaDeg: azDelta,
      tiltDeltaDeg: tiltDelta,
      rsrpDeltaDbm: rsrpDelta,
    });
  });

  current.assets.forEach((curAsset, cIdx) => {
    if (usedCurrent.has(cIdx)) return;
    items.push({
      key: `add-${curAsset.id}-${cIdx}`,
      status: 'added',
      type: curAsset.type,
      ringNumber: curAsset.ringNumber,
      band: curAsset.band,
      pci: curAsset.pci,
      current: curAsset,
      azimuthDeltaDeg: 0,
      tiltDeltaDeg: 0,
      rsrpDeltaDbm: 0,
    });
  });

  const matchedWithRsrp = items.filter((i) => i.baseline && i.current);
  const avgRsrpDeltaDbm =
    matchedWithRsrp.length > 0
      ? Number(
          (
            matchedWithRsrp.reduce((s, i) => s + i.rsrpDeltaDbm, 0) / matchedWithRsrp.length
          ).toFixed(1)
        )
      : 0;

  return {
    baselineId: baseline.id,
    currentId: current.id,
    baselineDate: baseline.capturedAt,
    currentDate: current.capturedAt,
    addedCount: items.filter((i) => i.status === 'added').length,
    removedCount: items.filter((i) => i.status === 'removed').length,
    changedCount: items.filter((i) => i.status === 'changed').length,
    unchangedCount: items.filter((i) => i.status === 'unchanged').length,
    avgRsrpDeltaDbm,
    items,
  };
}
