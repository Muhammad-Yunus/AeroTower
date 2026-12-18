import React, { useMemo, useState } from 'react';
import { ArrowRight, X } from 'lucide-react';
import { VectorGisMap } from '../components/map/VectorGisMap';
import { useAeroTower } from '../context/AeroTowerContext';
import {
  renderDataDrivenOrbitSvg,
  renderDataDrivenRfHeatmapSvg,
  renderDataDrivenSamSvg,
  renderDataDrivenSplatSvg,
} from '../utils/previewRenderer';

export const GisDashboardPage: React.FC = () => {
  const { towers, selectedTower, setSelectedTowerId, operators, navigate, towerMedia, isHydrated } =
    useAeroTower();
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);
  const activeMedia = selectedTower ? towerMedia[selectedTower.id] : undefined;

  const dataPreviews = useMemo(() => {
    if (!selectedTower) return { splat: '', thumb: '', sam: '', rf: '' };
    return {
      splat: renderDataDrivenSplatSvg(selectedTower, operators),
      thumb: renderDataDrivenOrbitSvg(selectedTower, operators),
      sam: renderDataDrivenSamSvg(selectedTower, operators),
      rf: renderDataDrivenRfHeatmapSvg(selectedTower),
    };
  }, [selectedTower, operators]);

  const splatImg =
    activeMedia?.splatPreviewUrl ||
    (selectedTower?.splatPreviewUrl?.startsWith('data:') ? selectedTower.splatPreviewUrl : '') ||
    dataPreviews.splat;
  const thumbImg =
    activeMedia?.thumbnailUrl ||
    (selectedTower?.thumbnailUrl?.startsWith('data:') ? selectedTower.thumbnailUrl : '') ||
    dataPreviews.thumb;
  const samImg =
    activeMedia?.samMaskUrl ||
    (selectedTower?.samMaskUrl?.startsWith('data:') ? selectedTower.samMaskUrl : '') ||
    dataPreviews.sam;
  const rfImg =
    activeMedia?.rfHeatmapUrl ||
    (selectedTower?.rfHeatmapUrl?.startsWith('data:') ? selectedTower.rfHeatmapUrl : '') ||
    dataPreviews.rf;

  const metrics = useMemo(() => {
    const totalTowers = towers.length;
    const totalAssets = towers.reduce((acc, t) => acc + t.assets.length, 0);
    const verifiedAssets = towers.reduce(
      (acc, t) => acc + t.assets.filter((a) => a.auditStatus === 'Verified').length,
      0
    );
    const avgOpname = Math.round(
      towers.reduce((acc, t) => acc + t.opnameProgress, 0) / (totalTowers || 1)
    );
    const rfVerifiedPct =
      totalAssets > 0 ? ((verifiedAssets / totalAssets) * 100).toFixed(1) : '0.0';
    const opnameCount = Math.round((totalAssets * avgOpname) / 100);

    return {
      totalTowers,
      totalAssets,
      activeOperators: operators.length,
      opnamePct: `${avgOpname}.0%`,
      opnameCount,
      rfVerifiedPct: `${rfVerifiedPct}%`,
      verifiedAssets,
    };
  }, [towers, operators]);

  const towerOperators = useMemo(() => {
    if (!selectedTower) return [];
    const opIds = Array.from(new Set(selectedTower.assets.map((a) => a.operatorId)));
    return opIds
      .map((id) => operators.find((o) => o.id === id))
      .filter((o): o is NonNullable<typeof o> => Boolean(o));
  }, [selectedTower, operators]);

  const hasProcessedScan = Boolean(
    selectedTower &&
      (activeMedia?.splat ||
        activeMedia?.splatPreviewUrl ||
        selectedTower.videoSourceName ||
        selectedTower.srtSourceName ||
        selectedTower.rfCsvSourceName ||
        selectedTower.splatPointCount)
  );

  return (
    <div className="relative w-full h-full">
      {/* FULL-BLEED LIGHT VECTOR GIS MAP */}
      <VectorGisMap
        towers={towers}
        selectedTowerId={selectedTower?.id || ''}
        operators={operators}
        onSelectTower={setSelectedTowerId}
      />

      {/* TOP FLOATING KPI AGGREGATION BAR */}
      <div className="hidden lg:flex absolute top-4 left-48 right-64 z-20 items-center justify-start">
        <div className="fluent-acrylic rounded-2xl px-5 py-2.5 flex items-center gap-6">
          <div>
            <p className="text-[11px] font-medium text-slate-500">Total Towers</p>
            <p className="text-lg font-semibold text-slate-900 tabular-nums leading-tight">
              {metrics.totalTowers}
            </p>
          </div>
          <div className="h-7 w-px bg-black/[0.06]" />
          <div>
            <p className="text-[11px] font-medium text-slate-500">Total Physical Assets</p>
            <p className="text-lg font-semibold text-slate-900 tabular-nums leading-tight">
              {metrics.totalAssets.toLocaleString()}
            </p>
          </div>
          <div className="h-7 w-px bg-black/[0.06]" />
          <div>
            <p className="text-[11px] font-medium text-slate-500">Active Operators</p>
            <p className="text-lg font-semibold text-slate-900 tabular-nums leading-tight">
              {metrics.activeOperators}
            </p>
          </div>
          <div className="h-7 w-px bg-black/[0.06]" />
          <div>
            <p className="text-[11px] font-medium text-slate-500">Assets Teropname (3DGS)</p>
            <p className="text-lg font-semibold text-slate-900 tabular-nums leading-tight">
              {selectedTower ? `${selectedTower.opnameProgress}%` : '0%'}
            </p>
          </div>
          <div className="h-7 w-px bg-black/[0.06]" />
          <div>
            <p className="text-[11px] font-medium text-slate-500">RF Verified Assets</p>
            <p className="text-lg font-semibold text-[#0078D4] tabular-nums leading-tight">
              {metrics.rfVerifiedPct}
            </p>
          </div>
        </div>
      </div>

      {/* LEFT FLOATING EDITORIAL & BENTO PREVIEW PANEL */}
      {selectedTower ? (
        <aside className="absolute left-20 top-20 bottom-5 w-[340px] sm:w-[370px] z-20 flex flex-col justify-between pointer-events-none">
          <div className="fluent-acrylic rounded-[24px] p-5 flex flex-col gap-3.5 pointer-events-auto max-h-full overflow-y-auto">
            {/* Editorial Display Title & Metadata */}
            <div>
              <div className="flex items-center justify-between gap-2 mb-1">
                <span
                  className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md text-[10px] font-semibold ${
                    hasProcessedScan
                      ? 'bg-[#D9F99D] text-slate-900'
                      : 'bg-slate-100 text-slate-600 border border-black/[0.06]'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      hasProcessedScan ? 'bg-emerald-600' : 'bg-amber-500'
                    }`}
                  />
                  {hasProcessedScan ? 'Verified 3DGS Backend Scan' : 'Registered Site · Awaiting Scan'}
                </span>
                {!hasProcessedScan && (
                  <button
                    type="button"
                    onClick={() =>
                      navigate('sync-pipeline', {
                        towerId: selectedTower.id,
                        pipelineTab: 'pipeline',
                      })
                    }
                    className="text-[10px] font-semibold text-[#0078D4] hover:underline cursor-pointer"
                  >
                    Upload Video + SRT + CSV →
                  </button>
                )}
              </div>
              <h1 className="text-[26px] font-light tracking-tight text-slate-900 leading-tight">
                {selectedTower.name}
              </h1>
              <p className="mt-1.5 text-xs text-slate-500 tabular-nums">
                {selectedTower.code} ·{' '}
                {(Number.isFinite(selectedTower.lat) ? selectedTower.lat : 0).toFixed(4)},{' '}
                {(Number.isFinite(selectedTower.lon) ? selectedTower.lon : 0).toFixed(4)} ·{' '}
                {selectedTower.structureType} · {selectedTower.heightMeters}m /{' '}
                {selectedTower.ringCount} Rings
              </p>
            </div>

          {/* Asymmetric 4-Image Bento Collage */}
          <div className="grid grid-cols-3 gap-2 h-[176px] shrink-0 overflow-hidden">
            <button
              type="button"
              onClick={() =>
                setLightbox({
                  src: splatImg,
                  title: `${selectedTower.name} — 3D Gaussian Splatting Twin`,
                })
              }
              className="col-span-2 h-full min-h-0 rounded-xl overflow-hidden bg-slate-100 border border-black/[0.06] group relative cursor-pointer"
            >
              <img
                src={splatImg}
                alt={`${selectedTower.name} 3DGS Preview`}
                referrerPolicy="no-referrer"
                className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
              />
              <span className="absolute bottom-2 left-2 px-2 py-0.5 rounded-md bg-white/90 text-[10px] font-medium text-slate-800 shadow-sm">
                3DGS Splat
              </span>
            </button>

            <div className="col-span-1 grid grid-rows-3 gap-2 h-full min-h-0">
              <button
                type="button"
                onClick={() =>
                  setLightbox({
                    src: thumbImg,
                    title: `${selectedTower.name} — Drone Orbit Capture`,
                  })
                }
                className="min-h-0 rounded-xl overflow-hidden bg-slate-100 border border-black/[0.06] group relative cursor-pointer"
              >
                <img
                  src={thumbImg}
                  alt="Drone Orbit Capture"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                />
              </button>
              <button
                type="button"
                onClick={() =>
                  setLightbox({
                    src: samImg,
                    title: `${selectedTower.name} — SAM 3.1 Segmentation Mask`,
                  })
                }
                className="min-h-0 rounded-xl overflow-hidden bg-slate-100 border border-black/[0.06] group relative cursor-pointer"
              >
                <img
                  src={samImg}
                  alt="SAM 3.1 Segmentation Mask"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                />
              </button>
              <button
                type="button"
                onClick={() =>
                  setLightbox({
                    src: rfImg,
                    title: `${selectedTower.name} — Airborne RF Heatmap`,
                  })
                }
                className="min-h-0 rounded-xl overflow-hidden bg-slate-100 border border-black/[0.06] group relative cursor-pointer"
              >
                <img
                  src={rfImg}
                  alt="Airborne RF Heatmap"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                />
              </button>
            </div>
          </div>

          {/* Technical Summary */}
          <p className="text-[13px] leading-relaxed text-slate-600">
            {selectedTower.summary}
          </p>

          {/* Docked Bottom Notched Action Card */}
          <div className="relative mt-2 pt-3">
            {/* Circular floating badge in top-center notch */}
            <div
              className="absolute -top-0.5 left-1/2 -translate-x-1/2 z-10 w-8 h-8 rounded-full bg-white border border-black/[0.08] shadow-md flex items-center justify-center text-xs font-semibold text-slate-900 tabular-nums"
              title="Active Telco Tenants"
            >
              {towerOperators.length}
            </div>

            <div className="bg-white rounded-2xl shadow-lg border border-black/[0.06] p-4 pt-5 flex items-center justify-between gap-3">
              <div className="min-w-0 flex-1">
                <p className="text-xs font-semibold text-slate-900 truncate">
                  {selectedTower.address}
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5 truncate">
                  Last Audit: {selectedTower.lastAuditAt}
                </p>
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 mt-2">
                  {towerOperators.map((op) => (
                    <span
                      key={op.id}
                      className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-700"
                    >
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: op.color }}
                      />
                      {op.name}
                    </span>
                  ))}
                </div>
              </div>

              <button
                type="button"
                onClick={() => navigate('tower-twin', { towerId: selectedTower.id })}
                className="shrink-0 px-3.5 py-3 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-semibold tracking-wide flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
              >
                <span>3D TWIN</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      </aside>
      ) : (
        <aside className="absolute left-20 top-20 w-[340px] sm:w-[370px] z-20">
          <div className="fluent-acrylic rounded-[24px] p-6 space-y-4">
            <div>
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-md text-[10px] font-semibold bg-[#D9F99D] text-slate-900">
                {isHydrated ? 'Backend SQLite Ready · 0 Towers' : 'Loading Backend SQLite...'}
              </span>
              <h1 className="mt-2 text-2xl font-light tracking-tight text-slate-900">
                Ready for Field Scan Ingestion
              </h1>
              <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">
                Upload Drone Video (.MP4/.MOV), flight metadata (.SRT), and airborne RF scanner (.CSV) to auto-create your first 3D Gaussian Splatting Digital Twin and SAM 3.1 site.
              </p>
            </div>
            <div className="flex flex-col gap-2">
              <button
                type="button"
                onClick={() => navigate('sync-pipeline', { pipelineTab: 'pipeline' })}
                className="w-full py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-semibold flex items-center justify-center gap-2 transition-colors cursor-pointer"
              >
                <span>Upload Video + .SRT + RF .CSV</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => navigate('towers')}
                className="w-full py-2 px-4 rounded-xl bg-white border border-black/[0.08] text-slate-700 hover:text-slate-900 text-xs font-medium cursor-pointer"
              >
                Or Register Tower Coordinates Manually
              </button>
            </div>
          </div>
        </aside>
      )}

      {/* BOTTOM-RIGHT 2x2 KPI BENTO GRID */}
      <div className="hidden md:grid grid-cols-2 gap-3 w-[320px] absolute bottom-5 right-5 z-20">
        {/* 1. Acrylic White Card: Total Assets */}
        <div className="fluent-acrylic rounded-2xl p-4 flex flex-col justify-between min-h-[96px]">
          <p className="text-xs font-medium text-slate-500">Total Assets</p>
          <div className="flex items-baseline justify-between mt-2">
            <span className="text-2xl font-semibold text-slate-900 tabular-nums">
              {metrics.totalAssets}
            </span>
            <span className="text-[11px] text-slate-500 tabular-nums">
              {selectedTower ? selectedTower.assets.length : 0} on site
            </span>
          </div>
        </div>

        {/* 2. Fluent Lime Card: RF Verified */}
        <div className="rounded-2xl p-4 bg-[#D9F99D] border border-black/[0.06] shadow-[0_8px_24px_rgba(0,0,0,0.06)] flex flex-col justify-between min-h-[96px]">
          <p className="text-xs font-medium text-slate-700">RF Verified</p>
          <div className="flex items-baseline justify-between mt-2">
            <span className="text-2xl font-semibold text-slate-900 tabular-nums">
              {metrics.rfVerifiedPct}
            </span>
            <span className="text-[11px] text-slate-700 tabular-nums">
              {metrics.verifiedAssets}/{metrics.totalAssets}
            </span>
          </div>
        </div>

        {/* 3. Pure White Card: Active Operators */}
        <div className="rounded-2xl p-4 bg-white border border-black/[0.08] shadow-[0_8px_24px_rgba(0,0,0,0.06)] flex flex-col justify-between min-h-[96px]">
          <p className="text-xs font-medium text-slate-500">Active Operators</p>
          <div className="flex items-baseline justify-between mt-2">
            <span className="text-2xl font-semibold text-slate-900 tabular-nums">
              {metrics.activeOperators} Telcos
            </span>
            <span className="text-[11px] text-[#0078D4] font-medium truncate max-w-[92px]">
              {operators.length > 0
                ? `MCC ${Array.from(new Set(operators.map((o) => o.mcc).filter(Boolean))).join(', ') || '--'}`
                : 'No MCC'}
            </span>
          </div>
        </div>

        {/* 4. Soft Cool Grey Card: Opname Status */}
        <div className="rounded-2xl p-4 bg-[#E2E8F0] border border-black/[0.06] shadow-[0_8px_24px_rgba(0,0,0,0.06)] flex flex-col justify-between min-h-[96px]">
          <p className="text-xs font-medium text-slate-600">Opname Status</p>
          <div className="flex items-baseline justify-between mt-2">
            <span className="text-2xl font-semibold text-slate-900 tabular-nums">
              {metrics.opnamePct}
            </span>
            <span className="text-[11px] text-slate-600 tabular-nums">3DGS Scan</span>
          </div>
        </div>
      </div>

      {/* Lightbox Preview Modal */}
      {lightbox && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-sm flex items-center justify-center p-6"
          onClick={() => setLightbox(null)}
        >
          <div
            className="bg-white rounded-2xl max-w-2xl w-full overflow-hidden shadow-2xl border border-black/[0.08]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-black/[0.06]">
              <h3 className="text-sm font-semibold text-slate-900">{lightbox.title}</h3>
              <button
                type="button"
                onClick={() => setLightbox(null)}
                aria-label="Close preview"
                className="p-1.5 rounded-lg text-slate-500 hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="bg-slate-100 aspect-[4/3] w-full overflow-hidden">
              <img
                src={lightbox.src}
                alt={lightbox.title}
                referrerPolicy="no-referrer"
                className="w-full h-full object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
