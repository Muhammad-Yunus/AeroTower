import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookmarkPlus,
  CheckCircle2,
  Download,
  Eye,
  FileText,
  Film,
  Focus,
  GitCompare,
  Layers,
  Orbit,
  Pause,
  Play,
  Printer,
  Radio,
  RotateCcw,
  Scan,
  Trash2,
  Upload,
  Video,
  Wifi,
  X,
} from 'lucide-react';
import { TowerThreeViewport } from '../components/twin/TowerThreeViewport';
import { useAeroTower } from '../context/AeroTowerContext';
import { AuditSnapshot, AuditStatus, RatType } from '../types/aerotower';
import { computeAuditDiff } from '../utils/auditDiff';
import { parsePointCloudFile } from '../utils/fusionEngine';
import {
  downloadTowerAuditCsv,
  downloadTowerSplatFile,
  printOrSaveTowerAuditReport,
} from '../utils/reportGenerator';

export const TowerTwinPage: React.FC = () => {
  const {
    towers,
    selectedTower,
    setSelectedTowerId,
    operators,
    bands,
    updateTowerAsset,
    towerMedia,
    saveTowerSplat,
    navigate,
    pendingFocusAssetId,
    clearPendingFocusAsset,
    auditSnapshots,
    loadSnapshotsForTower,
    createAuditSnapshot,
    deleteAuditSnapshot,
  } = useAeroTower();

  const [selectedAssetId, setSelectedAssetId] = useState<string>(
    selectedTower?.assets[0]?.id || ''
  );
  const [samEnabled, setSamEnabled] = useState(true);
  const [splatVisible, setSplatVisible] = useState(true);
  const [orbitVisible, setOrbitVisible] = useState(true);
  const [rfBeamsVisible, setRfBeamsVisible] = useState(true);
  const [videoFrustumVisible, setVideoFrustumVisible] = useState(true);
  const [frameIndex, setFrameIndex] = useState(14);
  const [isPlaying, setIsPlaying] = useState(false);
  const [tableCollapsed, setTableCollapsed] = useState(false);
  const [presetSeq, setPresetSeq] = useState<{
    mode: 'overview' | 'top' | 'focus' | 'drone';
    seq: number;
  }>({ mode: 'overview', seq: 0 });
  const [diffOpen, setDiffOpen] = useState(false);
  const [baselineSnapId, setBaselineSnapId] = useState<string>('');
  const [compareSnapId, setCompareSnapId] = useState<string>('LIVE');
  const [savingSnap, setSavingSnap] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [videoModalOpen, setVideoModalOpen] = useState(false);
  const [videoStreamError, setVideoStreamError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const lastLoadedTowerIdRef = useRef<string>('');
  const activeMedia = selectedTower ? towerMedia[selectedTower.id] : undefined;
  const towerSnapshots = useMemo(
    () => (selectedTower ? auditSnapshots[selectedTower.id] || [] : []),
    [auditSnapshots, selectedTower]
  );

  // Sync selected asset and fetch audit snapshots ONLY when switching tower ID
  useEffect(() => {
    const nextId = selectedTower?.id || '';
    if (!selectedTower) {
      lastLoadedTowerIdRef.current = '';
      setSelectedAssetId('');
      setFrameIndex(0);
      setIsPlaying(false);
      setBaselineSnapId('');
      setCompareSnapId('LIVE');
      return;
    }

    if (nextId !== lastLoadedTowerIdRef.current) {
      lastLoadedTowerIdRef.current = nextId;
      setSelectedAssetId(selectedTower.assets[0]?.id || '');
      setFrameIndex(Math.min(14, Math.max(0, selectedTower.flightFrames.length - 1)));
      setIsPlaying(false);
      setActionError(null);
      setVideoModalOpen(false);
      setVideoStreamError(null);
      void loadSnapshotsForTower(nextId);
      return;
    }

    setSelectedAssetId((prev) =>
      prev && selectedTower.assets.some((a) => a.id === prev)
        ? prev
        : selectedTower.assets[0]?.id || ''
    );
    setFrameIndex((prev) =>
      selectedTower.flightFrames.length === 0
        ? 0
        : Math.min(prev, selectedTower.flightFrames.length - 1)
    );
  }, [selectedTower, loadSnapshotsForTower]);

  // Honor asset deep-link selection from Global Search modal
  useEffect(() => {
    if (!selectedTower || !pendingFocusAssetId) return;
    if (!selectedTower.assets.some((a) => a.id === pendingFocusAssetId)) return;
    setSelectedAssetId(pendingFocusAssetId);
    const idx = selectedTower.flightFrames.findIndex((f) => f.targetAssetId === pendingFocusAssetId);
    if (idx !== -1) setFrameIndex(idx);
    setPresetSeq((p) => ({ mode: 'focus', seq: p.seq + 1 }));
    clearPendingFocusAsset();
  }, [selectedTower, pendingFocusAssetId, clearPendingFocusAsset]);

  // Keep baseline/compare snapshot selectors valid when snapshot list updates
  useEffect(() => {
    if (towerSnapshots.length === 0) {
      setBaselineSnapId('');
      setCompareSnapId('LIVE');
      return;
    }
    if (!baselineSnapId || !towerSnapshots.some((s) => s.id === baselineSnapId)) {
      setBaselineSnapId(towerSnapshots[towerSnapshots.length - 1].id);
    }
    if (
      compareSnapId !== 'LIVE' &&
      !towerSnapshots.some((s) => s.id === compareSnapId)
    ) {
      setCompareSnapId(towerSnapshots.length > 1 ? towerSnapshots[0].id : 'LIVE');
    }
  }, [towerSnapshots, baselineSnapId, compareSnapId]);

  const diffSummary = useMemo(() => {
    if (!selectedTower || towerSnapshots.length === 0) return null;
    const baseSnap =
      towerSnapshots.find((s) => s.id === baselineSnapId) ||
      towerSnapshots[towerSnapshots.length - 1];
    const liveSnapshot: AuditSnapshot = {
      id: 'LIVE',
      towerId: selectedTower.id,
      capturedAt: new Date().toISOString(),
      sourceLabel: 'Live Tower State',
      opnameProgress: selectedTower.opnameProgress,
      rfVerifiedProgress: selectedTower.rfVerifiedProgress,
      splatPointCount: selectedTower.splatPointCount || activeMedia?.splat?.pointCount || 0,
      assetCount: selectedTower.assets.length,
      verifiedCount: selectedTower.assets.filter((a) => a.auditStatus === 'Verified').length,
      assets: selectedTower.assets,
      summary: selectedTower.summary,
    };
    const compSnap =
      compareSnapId === 'LIVE'
        ? liveSnapshot
        : towerSnapshots.find((s) => s.id === compareSnapId) || liveSnapshot;
    return computeAuditDiff(baseSnap, compSnap);
  }, [selectedTower, towerSnapshots, baselineSnapId, compareSnapId, activeMedia]);

  // 4D Flight Playback loop
  const frameCount = selectedTower?.flightFrames.length ?? 0;
  useEffect(() => {
    if (!isPlaying || !selectedTower?.id || frameCount === 0) return;
    const timer = window.setInterval(() => {
      setFrameIndex((prev) => (prev + 1) % frameCount);
    }, 180);
    return () => window.clearInterval(timer);
  }, [isPlaying, selectedTower?.id, frameCount]);

  const activeAsset = useMemo(
    () =>
      selectedTower?.assets.find((a) => a.id === selectedAssetId) ||
      selectedTower?.assets[0],
    [selectedTower, selectedAssetId]
  );

  const activeOperator = useMemo(
    () => operators.find((o) => o.id === activeAsset?.operatorId),
    [operators, activeAsset]
  );

  const activeOpBands = useMemo(
    () => bands.filter((b) => b.operatorId === activeAsset?.operatorId),
    [bands, activeAsset]
  );

  if (!selectedTower) {
    return (
      <div className="w-full h-full bg-[#F4F6F9] flex items-center justify-center p-6 pl-24">
        <div className="max-w-md w-full rounded-2xl bg-white border border-black/[0.08] shadow-lg p-7 text-center space-y-4">
          <div className="w-12 h-12 mx-auto rounded-2xl bg-[#D9F99D]/70 text-slate-900 flex items-center justify-center">
            <Scan className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-slate-900">No Tower Twin Selected</h1>
            <p className="text-xs text-slate-500 mt-1.5 leading-relaxed">
              Upload Drone Video (.MP4/.MOV), flight metadata (.SRT), and RF scanner (.CSV) to generate a real 3D Gaussian Splatting Digital Twin and SAM 3.1 segmentation.
            </p>
          </div>
          <div className="flex flex-col gap-2">
            <button
              type="button"
              onClick={() => navigate('sync-pipeline', { pipelineTab: 'pipeline' })}
              className="w-full py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-semibold cursor-pointer"
            >
              Open Scan & 3DGS Fusion Pipeline
            </button>
            <button
              type="button"
              onClick={() => navigate('towers')}
              className="w-full py-2 px-4 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium cursor-pointer"
            >
              Register Tower Site
            </button>
          </div>
        </div>
      </div>
    );
  }

  const currentFrame =
    selectedTower.flightFrames[frameIndex] || selectedTower.flightFrames[0];
  const currentFramePreview =
    activeMedia?.framePreviews?.[frameIndex] || currentFrame?.framePreviewUrl;

  const handleSplatUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setActionError(null);
    if (file.size > 256 * 1024 * 1024) {
      setActionError(
        `Point cloud "${file.name}" (${Math.round(file.size / 1048576)} MB) exceeds the 256 MB browser memory limit.`
      );
      e.target.value = '';
      return;
    }
    try {
      const buffer = await file.arrayBuffer();
      const parsed = parsePointCloudFile(buffer, file.name, selectedTower.heightMeters);
      if (!parsed || parsed.positions.length === 0) {
        setActionError(`Unable to parse valid 3D Gaussian vertices from "${file.name}".`);
        return;
      }
      await saveTowerSplat(selectedTower.id, {
        positions: parsed.positions,
        colors: parsed.colors,
        ...(parsed.scales ? { scales: parsed.scales } : {}),
        ...(parsed.quats ? { quats: parsed.quats } : {}),
        ...(parsed.opacities ? { opacities: parsed.opacities } : {}),
        pointCount: parsed.positions.length / 3,
        source: 'uploaded-file',
        sourceName: file.name,
        generatedAt: new Date().toISOString(),
      });
      setSplatVisible(true);
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : `Failed to upload point cloud "${file.name}".`
      );
    } finally {
      e.target.value = '';
    }
  };

  const handleSelectAssetAndFocus = (assetId: string) => {
    setSelectedAssetId(assetId);
    // Sync timeline frame closest to that asset
    const idx = selectedTower.flightFrames.findIndex((f) => f.targetAssetId === assetId);
    if (idx !== -1) setFrameIndex(idx);
    setPresetSeq((p) => ({ mode: 'focus', seq: p.seq + 1 }));
  };

  return (
    <div className="w-full h-full flex flex-col bg-[#F4F6F9] overflow-hidden">
      {/* UPPER 3D VIEWPORT + RIGHT INSPECTOR SPLIT */}
      <div className="relative flex-1 min-h-0 flex">
        {/* 3D VIEWPORT STAGE */}
        <div className="relative flex-1 min-w-0 h-full">
          {actionError && (
            <div className="absolute top-16 left-1/2 -translate-x-1/2 z-30 max-w-md px-3.5 py-2 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs shadow-md flex items-center gap-2">
              <span className="truncate">{actionError}</span>
              <button
                type="button"
                onClick={() => setActionError(null)}
                aria-label="Dismiss error"
                className="p-0.5 rounded hover:bg-red-100 cursor-pointer shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          <TowerThreeViewport
            tower={selectedTower}
            operators={operators}
            selectedAssetId={selectedAssetId}
            onSelectAsset={handleSelectAssetAndFocus}
            samEnabled={samEnabled}
            splatVisible={splatVisible}
            orbitVisible={orbitVisible}
            rfBeamsVisible={rfBeamsVisible}
            videoFrustumVisible={videoFrustumVisible}
            frameIndex={frameIndex}
            currentFramePreview={currentFramePreview}
            onSelectFrame={(idx) => {
              setFrameIndex(idx);
              const targetId = selectedTower.flightFrames[idx]?.targetAssetId;
              if (targetId) setSelectedAssetId(targetId);
            }}
            uploadedSplatPoints={
              activeMedia?.splat
                ? {
                    positions: activeMedia.splat.positions,
                    colors: activeMedia.splat.colors,
                    scales: activeMedia.splat.scales,
                    quats: activeMedia.splat.quats,
                    opacities: activeMedia.splat.opacities,
                  }
                : null
            }
            splatPreviewUrl={activeMedia?.splatPreviewUrl || selectedTower.splatPreviewUrl}
            cameraPresetTrigger={presetSeq}
          />

          {/* TOP TOWER SELECTOR & 3D LAYER TOOLBAR (Safe offset from top-left brand & top-right cutout) */}
          <div className="absolute top-4 left-44 right-64 z-20 flex flex-wrap items-center gap-2 pointer-events-none">
            <div className="pointer-events-auto fluent-webgl-panel rounded-2xl px-3 py-1.5 flex items-center gap-2">
              <select
                aria-label="Select Tower Site"
                value={selectedTower.id}
                onChange={(e) => setSelectedTowerId(e.target.value)}
                className="text-xs font-semibold text-slate-900 bg-transparent focus:outline-none cursor-pointer pr-2"
              >
                {towers.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.code} · {t.name}
                  </option>
                ))}
              </select>
              <span className="text-[11px] text-slate-500 tabular-nums hidden xl:inline">
                {selectedTower.structureType} · {selectedTower.heightMeters}m
              </span>
            </div>

            {/* 3D Mode Toggles */}
            <div className="pointer-events-auto fluent-webgl-panel rounded-2xl p-1 flex items-center gap-1">
              <button
                type="button"
                onClick={() => setSamEnabled((v) => !v)}
                className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
                  samEnabled
                    ? 'bg-[#D9F99D] text-slate-900'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                <Scan className="w-3.5 h-3.5" />
                SAM 3.1 Boxes
              </button>

              <button
                type="button"
                onClick={() => setSplatVisible((v) => !v)}
                className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
                  splatVisible
                    ? 'bg-[#0078D4] text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                3DGS Cloud
              </button>

              <button
                type="button"
                onClick={() => setOrbitVisible((v) => !v)}
                className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
                  orbitVisible
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                <Orbit className="w-3.5 h-3.5" />
                RF Orbit
              </button>

              <button
                type="button"
                onClick={() => setRfBeamsVisible((v) => !v)}
                title="Toggle 3D RF Sectoral Coverage Cones"
                className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
                  rfBeamsVisible
                    ? 'bg-emerald-600 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                <Wifi className="w-3.5 h-3.5" />
                RF Beams
              </button>

              <button
                type="button"
                onClick={() => setVideoFrustumVisible((v) => !v)}
                title="Toggle 3D Drone Camera Frustum & Video Overlay Plane"
                className={`px-2.5 py-1.5 rounded-xl text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
                  videoFrustumVisible
                    ? 'bg-sky-600 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                <Video className="w-3.5 h-3.5" />
                Video FOV
              </button>

              {(activeMedia?.hasVideoStream || selectedTower.videoSourceName) && (
                <button
                  type="button"
                  onClick={() => {
                    setVideoStreamError(null);
                    setVideoModalOpen(true);
                  }}
                  title={
                    selectedTower.videoSourceName
                      ? `Stream uploaded inspection video (${selectedTower.videoSourceName})`
                      : 'Stream uploaded drone inspection video'
                  }
                  className="px-2.5 py-1.5 rounded-xl text-[11px] font-medium text-slate-700 hover:bg-slate-100 flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap"
                >
                  <Film className="w-3.5 h-3.5" />
                  Watch Video
                </button>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept=".splat,.ply"
                onChange={handleSplatUpload}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="Load custom .splat or .ply Gaussian Splatting file"
                className="px-2.5 py-1.5 rounded-xl text-[11px] font-medium text-slate-700 hover:bg-slate-100 flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Upload className="w-3.5 h-3.5" />
                {activeMedia?.splat
                  ? activeMedia.splat.sourceName.slice(0, 14)
                  : '.splat/.ply'}
              </button>
            </div>

            {/* Camera Presets */}
            <div className="pointer-events-auto fluent-webgl-panel rounded-2xl p-1 hidden md:flex items-center gap-1">
              <button
                type="button"
                onClick={() => setPresetSeq((p) => ({ mode: 'overview', seq: p.seq + 1 }))}
                className="px-2.5 py-1.5 rounded-xl text-[11px] font-medium text-slate-700 hover:bg-slate-100 flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <RotateCcw className="w-3 h-3" />
                Overview
              </button>
              <button
                type="button"
                onClick={() => setPresetSeq((p) => ({ mode: 'top', seq: p.seq + 1 }))}
                className="px-2.5 py-1.5 rounded-xl text-[11px] font-medium text-slate-700 hover:bg-slate-100 flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Eye className="w-3 h-3" />
                Top Ring
              </button>
              <button
                type="button"
                onClick={() => setPresetSeq((p) => ({ mode: 'focus', seq: p.seq + 1 }))}
                className="px-2.5 py-1.5 rounded-xl text-[11px] font-medium text-slate-700 hover:bg-slate-100 flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Focus className="w-3 h-3" />
                Focus Asset
              </button>
              <button
                type="button"
                onClick={() => setPresetSeq((p) => ({ mode: 'drone', seq: p.seq + 1 }))}
                title="Zoom to inspect Drone & Handheld RF Scanner Payload"
                className="px-2.5 py-1.5 rounded-xl text-[11px] font-semibold bg-[#D9F99D]/75 hover:bg-[#D9F99D] text-slate-900 flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Radio className="w-3 h-3" />
                Drone + RF
              </button>
            </div>
          </div>

          {/* 4D FRAME-BY-FRAME DRONE VIDEO + RF SCRUBBER & LIVE HUD (Bottom Dock inside 3D Viewport) */}
          {currentFrame ? (
            <div className="absolute bottom-3 left-20 right-4 z-20">
              <div className="fluent-webgl-panel rounded-2xl px-4 py-2.5 flex items-center gap-3">
                {currentFramePreview && (
                  <div className="hidden sm:block w-24 h-14 rounded-xl overflow-hidden border border-black/[0.1] bg-slate-900 shrink-0">
                    <img
                      src={currentFramePreview}
                      alt={`Drone frame ${frameIndex + 1}`}
                      className="w-full h-full object-cover"
                    />
                  </div>
                )}

                <div className="flex-1 min-w-0 flex flex-col gap-2">
                  {/* Live Airborne Telemetry HUD Row */}
                  <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] font-mono tabular-nums">
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-700">
                      <span className="font-semibold text-slate-900">
                        Scan {currentFrame.scanTime}
                      </span>
                      <span className="text-slate-400">·</span>
                      <span>
                        {(Number.isFinite(currentFrame.lat) ? currentFrame.lat : 0).toFixed(5)},{' '}
                        {(Number.isFinite(currentFrame.lon) ? currentFrame.lon : 0).toFixed(5)}
                      </span>
                      <span className="text-slate-400">·</span>
                      <span>
                        Alt {(Number.isFinite(currentFrame.altitudeAgl) ? currentFrame.altitudeAgl : 0).toFixed(1)}m AGL
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                      {currentFrame.rfMatched === false ? (
                        <span className="inline-flex items-center gap-2 text-sky-700 font-semibold">
                          <span>No RF Lock · Pose Only</span>
                          <span className="text-slate-400">·</span>
                          <span className="text-slate-500 font-normal">PCI -- · ARFCN --</span>
                        </span>
                      ) : (
                        <>
                          <span className="text-slate-600">
                            {currentFrame.mcc}-{currentFrame.mnc} {currentFrame.operatorName}
                          </span>
                          <span className="text-slate-400">·</span>
                          <span className="text-slate-900 font-medium">
                            {currentFrame.rat} {currentFrame.band}
                          </span>
                          <span className="text-slate-400">·</span>
                          <span className="text-slate-600">ARFCN {currentFrame.arfcn}</span>
                          <span className="text-slate-400">·</span>
                          <span className="text-slate-600">PCI {currentFrame.pci}</span>
                          <span className="text-slate-400">·</span>
                          <span
                            className={`font-semibold ${
                              currentFrame.rsrp >= -60
                                ? 'text-emerald-700'
                                : currentFrame.rsrp >= -75
                                ? 'text-[#0078D4]'
                                : 'text-amber-600'
                            }`}
                          >
                            RSRP {currentFrame.rsrp} dBm
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Scrubber Controls Row */}
                  <div className="flex items-center gap-3">
                    <button
                      type="button"
                      onClick={() => setIsPlaying((p) => !p)}
                      aria-label={isPlaying ? 'Pause drone playback' : 'Play drone playback'}
                      className="w-8 h-8 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white flex items-center justify-center shrink-0 transition-colors cursor-pointer"
                    >
                      {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
                    </button>

                    <span className="text-[11px] font-medium text-slate-600 whitespace-nowrap">
                      Drone Flight Timeline
                    </span>

                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, selectedTower.flightFrames.length - 1)}
                      value={frameIndex}
                      onChange={(e) => {
                        const idx = Number(e.target.value);
                        setFrameIndex(idx);
                        const targetId = selectedTower.flightFrames[idx]?.targetAssetId;
                        if (targetId) setSelectedAssetId(targetId);
                      }}
                      aria-label="Drone flight timeline scrubber"
                      className="flex-1 accent-[#0078D4] cursor-pointer h-1.5"
                    />

                    <span className="text-[11px] font-mono text-slate-500 tabular-nums shrink-0">
                      Frame {frameIndex + 1}/{selectedTower.flightFrames.length}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="absolute bottom-3 left-20 right-4 z-20">
              <div className="fluent-webgl-panel rounded-2xl px-4 py-3 flex items-center justify-between gap-4">
                <p className="text-xs text-slate-600">
                  No drone flight telemetry or RF scan uploaded for <span className="font-semibold text-slate-900">{selectedTower.name}</span> yet.
                </p>
                <button
                  type="button"
                  onClick={() => navigate('sync-pipeline', { pipelineTab: 'pipeline', towerId: selectedTower.id })}
                  className="px-3.5 py-2 rounded-xl bg-[#0078D4] text-white text-xs font-semibold hover:bg-[#006abc] cursor-pointer whitespace-nowrap"
                >
                  Upload Video + .SRT + RF .CSV
                </button>
              </div>
            </div>
          )}
        </div>

        {/* RIGHT FLUENT ASSET & RF INSPECTOR PANEL */}
        {activeAsset ? (
          <aside className="hidden lg:flex w-[310px] shrink-0 h-full bg-white border-l border-black/[0.08] pt-20 pb-4 px-4 flex-col justify-between overflow-y-auto z-20">
            <div className="space-y-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="text-[11px] font-mono text-slate-500">{activeAsset.id}</p>
                  <h2 className="text-base font-semibold text-slate-900">
                    Asset & RF Inspector
                  </h2>
                </div>
                <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                  Conf {((Number.isFinite(activeAsset.confidence) ? activeAsset.confidence : 0) * 100).toFixed(0)}%
                </span>
              </div>

              {/* Operator & RAT Summary */}
              <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-500">Operator</span>
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: activeOperator?.color || '#64748B' }}
                    />
                    {activeOperator
                      ? `${activeOperator.name} (${activeOperator.mcc}-${activeOperator.mnc})`
                      : 'Unassigned Carrier'}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-500">Hardware Type</span>
                  <span className="font-medium text-slate-900">{activeAsset.type}</span>
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-500">Elevation</span>
                  <span className="font-mono text-slate-900 tabular-nums">
                    Ring {activeAsset.ringNumber} · {(Number.isFinite(activeAsset.heightMeters) ? activeAsset.heightMeters : 0).toFixed(1)}m
                  </span>
                </div>
              </div>

              {/* Azimuth & Tilt Geometry */}
              <div className="grid grid-cols-3 gap-2">
                <div className="p-2.5 rounded-xl bg-white border border-black/[0.07]">
                  <p className="text-[10px] text-slate-500">Azimuth</p>
                  <p className="text-lg font-semibold text-slate-900 tabular-nums mt-0.5">
                    {activeAsset.azimuth}°
                  </p>
                </div>
                <div className="p-2.5 rounded-xl bg-white border border-black/[0.07]">
                  <p className="text-[10px] text-slate-500">Mech Tilt</p>
                  <p className="text-lg font-semibold text-slate-900 tabular-nums mt-0.5">
                    {(Number.isFinite(activeAsset.mechanicalTilt) ? activeAsset.mechanicalTilt : 0).toFixed(1)}°
                  </p>
                </div>
                <div className="p-2.5 rounded-xl bg-white border border-black/[0.07]">
                  <p className="text-[10px] text-slate-500">Elec Tilt</p>
                  <p className="text-lg font-semibold text-slate-900 tabular-nums mt-0.5">
                    {(Number.isFinite(activeAsset.electricalTilt) ? activeAsset.electricalTilt : 0).toFixed(1)}°
                  </p>
                </div>
              </div>

              {/* Active LTE / 5G NR Frequency Bands */}
              <div>
                <p className="text-xs font-medium text-slate-700 mb-2">
                  Active LTE / 5G NR Frequency Bands
                </p>
                <div className="grid grid-cols-2 gap-2">
                  {activeOpBands.length === 0 ? (
                    <div className="col-span-2 p-2.5 rounded-xl bg-slate-50 border border-dashed border-slate-200 text-[11px] text-slate-500 flex items-center justify-between gap-2">
                      <span>No bands linked to this carrier yet.</span>
                      <button
                        type="button"
                        onClick={() => navigate('operators')}
                        className="text-[#0078D4] font-semibold hover:underline shrink-0 cursor-pointer"
                      >
                        Registry →
                      </button>
                    </div>
                  ) : (
                    activeOpBands.slice(0, 4).map((b) => {
                      const isPrimary = b.band === activeAsset.band;
                      return (
                        <button
                          key={b.id}
                          type="button"
                          onClick={() =>
                            updateTowerAsset(selectedTower.id, activeAsset.id, {
                              band: b.band,
                              rat: b.rat,
                              frequencyLabel: b.frequencyLabel,
                              arfcn: Math.round((b.arfcnMin + b.arfcnMax) / 2),
                            })
                          }
                          className={`p-2.5 rounded-xl border text-left transition-all cursor-pointer ${
                            isPrimary
                              ? 'bg-[#D9F99D]/55 border-[#84CC16] text-slate-900'
                              : 'bg-white border-black/[0.07] hover:border-slate-300 text-slate-700'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-semibold">{b.band}</span>
                            <span className="text-[10px] font-mono text-slate-500">{b.rat}</span>
                          </div>
                          <p className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                            {b.frequencyLabel}
                          </p>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>

              {/* Peak Airborne RSRP */}
              <div className="p-3 rounded-xl bg-slate-900 text-white flex items-center justify-between">
                <div>
                  <p className="text-[11px] text-slate-300">Peak Airborne RSRP</p>
                  <p className="text-lg font-mono font-semibold tabular-nums">
                    {(activeAsset.auditStatus === 'Pending RF' || activeAsset.band === 'N/A' || activeAsset.band === 'Pending RF') &&
                    activeAsset.pci === 0 &&
                    activeAsset.peakRsrp <= -115
                      ? 'No RF Lock'
                      : `${activeAsset.peakRsrp} dBm`}
                  </p>
                </div>
                <div className="text-right font-mono text-[11px] text-slate-300 tabular-nums">
                  <p>
                    PCI{' '}
                    {(activeAsset.auditStatus === 'Pending RF' || activeAsset.band === 'N/A' || activeAsset.band === 'Pending RF') &&
                    activeAsset.pci === 0
                      ? '--'
                      : activeAsset.pci}
                  </p>
                  <p>
                    ARFCN{' '}
                    {(activeAsset.auditStatus === 'Pending RF' || activeAsset.band === 'N/A' || activeAsset.band === 'Pending RF') &&
                    activeAsset.arfcn === 0
                      ? '--'
                      : activeAsset.arfcn}
                  </p>
                </div>
              </div>
            </div>

            {/* Verification & Report Export Actions */}
            <div className="pt-3 border-t border-black/[0.06] space-y-2">
              <button
                type="button"
                onClick={() =>
                  updateTowerAsset(selectedTower.id, activeAsset.id, {
                    auditStatus:
                      activeAsset.auditStatus === 'Verified' ? 'Pending RF' : 'Verified',
                  })
                }
                className={`w-full py-2.5 px-3 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                  activeAsset.auditStatus === 'Verified'
                    ? 'bg-[#D9F99D] text-slate-900'
                    : 'bg-[#0078D4] text-white hover:bg-[#006abc]'
                }`}
              >
                <CheckCircle2 className="w-4 h-4" />
                {activeAsset.auditStatus === 'Verified'
                  ? 'RF Verified'
                  : 'Confirm Verification'}
              </button>

              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => downloadTowerAuditCsv(selectedTower, operators)}
                  title="Download CSV Audit Report"
                  className="py-1.5 px-2 rounded-lg border border-black/[0.08] bg-slate-50 hover:bg-slate-100 text-[11px] font-medium text-slate-700 flex items-center justify-center gap-1 cursor-pointer"
                >
                  <FileText className="w-3 h-3" />
                  CSV
                </button>
                <button
                  type="button"
                  onClick={() =>
                    printOrSaveTowerAuditReport(selectedTower, operators, activeMedia, 'print')
                  }
                  title="Print or Save Engineering PDF Report"
                  className="py-1.5 px-2 rounded-lg border border-black/[0.08] bg-slate-50 hover:bg-slate-100 text-[11px] font-medium text-slate-700 flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Printer className="w-3 h-3" />
                  PDF
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTowerSplatFile(selectedTower, activeMedia?.splat, 'splat')
                  }
                  title="Export 32-byte 3D Gaussian Splat (.splat)"
                  className="py-1.5 px-2 rounded-lg border border-black/[0.08] bg-slate-50 hover:bg-slate-100 text-[11px] font-medium text-slate-700 flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Download className="w-3 h-3" />
                  .SPLAT
                </button>
              </div>
            </div>
          </aside>
        ) : (
          <aside className="hidden lg:flex w-[310px] shrink-0 h-full bg-white border-l border-black/[0.08] pt-20 pb-4 px-5 flex-col justify-center items-center text-center gap-3 z-20">
            <div className="w-11 h-11 rounded-2xl bg-[#D9F99D]/60 text-slate-900 flex items-center justify-center">
              <Scan className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                No SAM 3.1 Assets Segmented Yet
              </h2>
              <p className="text-xs text-slate-500 mt-1 leading-relaxed">
                Upload drone inspection video, .SRT metadata, and RF scanner .CSV to reconstruct 3DGS splats and auto-segment antennas.
              </p>
            </div>
            <button
              type="button"
              onClick={() =>
                navigate('sync-pipeline', { pipelineTab: 'pipeline', towerId: selectedTower.id })
              }
              className="w-full py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-semibold transition-colors cursor-pointer"
            >
              Launch 3DGS + SAM 3.1 Pipeline
            </button>
          </aside>
        )}
      </div>

      {/* BOTTOM ASSET-TO-TELCO MAPPING DATA TABLE */}
      <div
        className={`bg-white border-t border-black/[0.08] flex flex-col transition-all z-20 ${
          tableCollapsed ? 'h-11' : 'h-[230px]'
        }`}
      >
        <div className="h-11 px-5 pl-20 flex items-center justify-between border-b border-black/[0.06] shrink-0">
          <div className="flex items-center gap-3">
            <h3 className="text-xs font-semibold text-slate-900">
              SAM 3.1 Asset-to-Telco Mapping ({selectedTower.assets.length} Segmented Assemblies)
            </h3>
            <span className="text-[11px] text-slate-500 tabular-nums hidden sm:inline">
              Inline edit Operator, Azimuth, RAT, Band & Audit Status
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={async () => {
                setSavingSnap(true);
                setActionError(null);
                try {
                  await createAuditSnapshot(
                    selectedTower.id,
                    `Manual Audit (${selectedTower.assets.length} assets)`
                  );
                } catch (err) {
                  setActionError(
                    err instanceof Error ? err.message : 'Failed to save audit snapshot.'
                  );
                } finally {
                  setSavingSnap(false);
                }
              }}
              disabled={savingSnap}
              title="Save an immutable time-series audit snapshot to SQLite"
              className="hidden md:inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-black/[0.08] hover:bg-slate-50 text-[11px] font-medium text-slate-700 cursor-pointer disabled:opacity-50"
            >
              <BookmarkPlus className="w-3 h-3" />
              {savingSnap ? 'Saving...' : 'Save Snapshot'}
            </button>
            <button
              type="button"
              onClick={() => setDiffOpen(true)}
              title="Compare multi-survey audit snapshots (Azimuth, Tilt, RSRP delta)"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-black/[0.08] bg-[#D9F99D]/40 hover:bg-[#D9F99D]/70 text-[11px] font-semibold text-slate-900 cursor-pointer tabular-nums"
            >
              <GitCompare className="w-3 h-3" />
              Survey Diff ({towerSnapshots.length})
            </button>
            <button
              type="button"
              onClick={() => downloadTowerAuditCsv(selectedTower, operators)}
              className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-black/[0.08] hover:bg-slate-50 text-[11px] font-medium text-slate-700 cursor-pointer"
            >
              <Download className="w-3 h-3" />
              Audit CSV
            </button>
            <button
              type="button"
              onClick={() =>
                printOrSaveTowerAuditReport(selectedTower, operators, activeMedia, 'print')
              }
              className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-black/[0.08] hover:bg-slate-50 text-[11px] font-medium text-slate-700 cursor-pointer"
            >
              <Printer className="w-3 h-3" />
              Print / PDF
            </button>
            <button
              type="button"
              onClick={() => setTableCollapsed((c) => !c)}
              className="text-xs font-medium text-[#0078D4] hover:underline cursor-pointer ml-1"
            >
              {tableCollapsed ? 'Expand Table' : 'Collapse Table'}
            </button>
          </div>
        </div>

        {!tableCollapsed && (
          <div className="flex-1 overflow-auto pl-16 pr-4">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="sticky top-0 bg-slate-50/95 text-slate-500 border-b border-black/[0.06]">
                <tr>
                  <th className="py-2 px-3 font-medium">Asset ID</th>
                  <th className="py-2 px-3 font-medium">Type</th>
                  <th className="py-2 px-3 font-medium">Ring / Height</th>
                  <th className="py-2 px-3 font-medium">Azimuth</th>
                  <th className="py-2 px-3 font-medium">Operator</th>
                  <th className="py-2 px-3 font-medium">RAT</th>
                  <th className="py-2 px-3 font-medium">Band</th>
                  <th className="py-2 px-3 font-medium">ARFCN</th>
                  <th className="py-2 px-3 font-medium">PCI</th>
                  <th className="py-2 px-3 font-medium">Peak RSRP</th>
                  <th className="py-2 px-3 font-medium text-right">Audit Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/[0.05] tabular-nums">
                {selectedTower.assets.length === 0 && (
                  <tr>
                    <td colSpan={11} className="py-6 text-center text-xs text-slate-500">
                      No SAM 3.1 segmented assemblies on this tower yet. Upload Drone Video + .SRT + RF .CSV in the Pipeline to auto-segment assets.
                    </td>
                  </tr>
                )}
                {selectedTower.assets.map((asset) => {
                  const isSelected = asset.id === selectedAssetId;
                  return (
                    <tr
                      key={asset.id}
                      onClick={() => handleSelectAssetAndFocus(asset.id)}
                      className={`transition-colors cursor-pointer ${
                        isSelected ? 'bg-[#D9F99D]/25' : 'hover:bg-slate-50'
                      }`}
                    >
                      <td className="py-2 px-3 font-mono font-medium text-slate-900 whitespace-nowrap">
                        {asset.id.split('-').slice(-2).join('-')}
                      </td>
                      <td className="py-2 px-3 text-slate-700 whitespace-nowrap">
                        {asset.type}
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-600 whitespace-nowrap">
                        R{asset.ringNumber} · {(Number.isFinite(asset.heightMeters) ? asset.heightMeters : 0).toFixed(1)}m
                      </td>
                      <td className="py-2 px-3" onClick={(e) => e.stopPropagation()}>
                        <input
                          type="number"
                          min={0}
                          max={359}
                          value={asset.azimuth}
                          onChange={(e) =>
                            updateTowerAsset(selectedTower.id, asset.id, {
                              azimuth: Math.max(0, Math.min(359, Number(e.target.value) || 0)),
                            })
                          }
                          className="w-14 px-1.5 py-0.5 rounded border border-slate-200 font-mono text-xs bg-white"
                        />
                        °
                      </td>
                      <td className="py-2 px-3" onClick={(e) => e.stopPropagation()}>
                        <select
                          value={asset.operatorId}
                          onChange={(e) => {
                            const nextOpId = e.target.value;
                            const opBand =
                              bands.find((b) => b.operatorId === nextOpId && b.rat === asset.rat) ||
                              bands.find((b) => b.operatorId === nextOpId);
                            updateTowerAsset(selectedTower.id, asset.id, {
                              operatorId: nextOpId,
                              ...(opBand
                                ? {
                                    rat: opBand.rat,
                                    band: opBand.band,
                                    frequencyLabel: opBand.frequencyLabel,
                                    arfcn: Math.round((opBand.arfcnMin + opBand.arfcnMax) / 2),
                                  }
                                : {}),
                            });
                          }}
                          className="px-1.5 py-0.5 rounded border border-slate-200 text-xs bg-white font-medium text-slate-800"
                        >
                          {operators.map((op) => (
                            <option key={op.id} value={op.id}>
                              {op.name}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td className="py-2 px-3" onClick={(e) => e.stopPropagation()}>
                        <select
                          value={asset.rat}
                          onChange={(e) => {
                            const nextRat = e.target.value as RatType;
                            const ratBand =
                              bands.find(
                                (b) => b.operatorId === asset.operatorId && b.rat === nextRat
                              ) || bands.find((b) => b.rat === nextRat);
                            updateTowerAsset(selectedTower.id, asset.id, {
                              rat: nextRat,
                              ...(ratBand
                                ? {
                                    band: ratBand.band,
                                    frequencyLabel: ratBand.frequencyLabel,
                                    arfcn: Math.round((ratBand.arfcnMin + ratBand.arfcnMax) / 2),
                                  }
                                : {}),
                            });
                          }}
                          className="px-1.5 py-0.5 rounded border border-slate-200 text-xs bg-white font-mono"
                        >
                          <option value="LTE">LTE</option>
                          <option value="5G NR">5G NR</option>
                        </select>
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-800 whitespace-nowrap">
                        {asset.band}
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-600">{asset.arfcn}</td>
                      <td className="py-2 px-3 font-mono text-slate-600">{asset.pci}</td>
                      <td className="py-2 px-3 font-mono font-medium text-slate-900">
                        {asset.peakRsrp} dBm
                      </td>
                      <td
                        className="py-2 px-3 text-right"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <select
                          value={asset.auditStatus}
                          onChange={(e) =>
                            updateTowerAsset(selectedTower.id, asset.id, {
                              auditStatus: e.target.value as AuditStatus,
                            })
                          }
                          className={`px-2 py-0.5 rounded-lg text-[11px] font-semibold border cursor-pointer ${
                            asset.auditStatus === 'Verified'
                              ? 'bg-[#D9F99D]/60 border-[#84CC16]/50 text-slate-900'
                              : asset.auditStatus === 'Pending RF'
                              ? 'bg-amber-50 border-amber-300 text-amber-800'
                              : 'bg-red-50 border-red-300 text-red-700'
                          }`}
                        >
                          <option value="Verified">Verified</option>
                          <option value="Pending RF">Pending RF</option>
                          <option value="Mismatch">Mismatch</option>
                        </select>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* MULTI-SURVEY AUDIT SNAPSHOTS & DIFF COMPARISON MODAL */}
      {diffOpen && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/35 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setDiffOpen(false)}
        >
          <div
            className="w-full max-w-3xl max-h-[84vh] rounded-2xl bg-white border border-black/[0.1] shadow-2xl flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-3.5 border-b border-black/[0.07] flex items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Multi-Survey Audit Diff · {selectedTower.code}
                </h2>
                <p className="text-[11px] text-slate-500">
                  Compare SAM 3.1 asset azimuth, mechanical/electrical tilt, PCI & Peak RSRP across saved scans
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    setSavingSnap(true);
                    setActionError(null);
                    try {
                      await createAuditSnapshot(
                        selectedTower.id,
                        `Survey Capture (${selectedTower.assets.length} assets)`
                      );
                    } catch (err) {
                      setActionError(
                        err instanceof Error ? err.message : 'Failed to capture audit snapshot.'
                      );
                    } finally {
                      setSavingSnap(false);
                    }
                  }}
                  disabled={savingSnap}
                  className="px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <BookmarkPlus className="w-3.5 h-3.5" />
                  {savingSnap ? 'Saving...' : 'Capture Snapshot'}
                </button>
                <button
                  type="button"
                  onClick={() => setDiffOpen(false)}
                  aria-label="Close survey diff modal"
                  className="w-8 h-8 rounded-xl border border-black/[0.08] hover:bg-slate-100 flex items-center justify-center text-slate-600 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="p-5 overflow-y-auto space-y-4">
              {towerSnapshots.length === 0 ? (
                <div className="py-10 text-center space-y-3 border border-dashed border-slate-200 rounded-2xl bg-slate-50/70">
                  <p className="text-xs font-medium text-slate-700">
                    No saved audit snapshots for {selectedTower.name} yet.
                  </p>
                  <p className="text-[11px] text-slate-500 max-w-md mx-auto">
                    Capture a baseline snapshot now or run the 3DGS + SAM 3.1 pipeline to record a scan automatically, then compare subsequent surveys against it.
                  </p>
                  <button
                    type="button"
                    onClick={async () => {
                      setSavingSnap(true);
                      setActionError(null);
                      try {
                        await createAuditSnapshot(selectedTower.id, 'Baseline Survey');
                      } catch (err) {
                        setActionError(
                          err instanceof Error ? err.message : 'Failed to save baseline snapshot.'
                        );
                      } finally {
                        setSavingSnap(false);
                      }
                    }}
                    disabled={savingSnap}
                    className="px-4 py-2 rounded-xl bg-[#0078D4] hover:bg-[#006abc] text-white text-xs font-semibold cursor-pointer disabled:opacity-50"
                  >
                    {savingSnap ? 'Saving...' : 'Save Baseline Snapshot Now'}
                  </button>
                </div>
              ) : (
                <>
                  {/* Snapshot Selectors */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label className="text-[11px] font-medium text-slate-600">
                          Baseline Survey (t₀)
                        </label>
                        {baselineSnapId && (
                          <button
                            type="button"
                            onClick={() => deleteAuditSnapshot(selectedTower.id, baselineSnapId)}
                            title="Delete selected baseline snapshot"
                            className="text-[11px] text-slate-400 hover:text-red-600 inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                            Delete
                          </button>
                        )}
                      </div>
                      <select
                        value={baselineSnapId}
                        onChange={(e) => setBaselineSnapId(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-900"
                      >
                        {towerSnapshots.map((snap) => (
                          <option key={snap.id} value={snap.id}>
                            {new Date(snap.capturedAt).toLocaleString()} · {snap.sourceLabel} (
                            {snap.assetCount} assets)
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-1.5">
                      <label className="block text-[11px] font-medium text-slate-600">
                        Comparison Survey (t₁)
                      </label>
                      <select
                        value={compareSnapId}
                        onChange={(e) => setCompareSnapId(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-900"
                      >
                        <option value="LIVE">
                          Live Tower State ({selectedTower.assets.length} assets)
                        </option>
                        {towerSnapshots.map((snap) => (
                          <option key={snap.id} value={snap.id}>
                            {new Date(snap.capturedAt).toLocaleString()} · {snap.sourceLabel} (
                            {snap.assetCount} assets)
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  {/* Diff Summary KPI Strip */}
                  {diffSummary && (
                    <>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 tabular-nums">
                        <div className="p-3 rounded-xl border border-black/[0.07] bg-white">
                          <p className="text-[11px] text-slate-500">Added Assets</p>
                          <p className="text-lg font-semibold text-emerald-700 mt-0.5">
                            +{diffSummary.addedCount}
                          </p>
                        </div>
                        <div className="p-3 rounded-xl border border-black/[0.07] bg-white">
                          <p className="text-[11px] text-slate-500">Removed Assets</p>
                          <p className="text-lg font-semibold text-red-600 mt-0.5">
                            -{diffSummary.removedCount}
                          </p>
                        </div>
                        <div className="p-3 rounded-xl border border-black/[0.07] bg-white">
                          <p className="text-[11px] text-slate-500">Drift / Changed</p>
                          <p className="text-lg font-semibold text-amber-600 mt-0.5">
                            {diffSummary.changedCount}
                          </p>
                        </div>
                        <div className="p-3 rounded-xl border border-black/[0.07] bg-white">
                          <p className="text-[11px] text-slate-500">Avg Δ Peak RSRP</p>
                          <p className="text-lg font-semibold text-slate-900 font-mono mt-0.5">
                            {diffSummary.avgRsrpDeltaDbm > 0
                              ? `+${diffSummary.avgRsrpDeltaDbm}`
                              : diffSummary.avgRsrpDeltaDbm}{' '}
                            dB
                          </p>
                        </div>
                      </div>

                      {/* Asset-Level Diff Table */}
                      <div className="rounded-xl border border-black/[0.08] overflow-auto max-h-72">
                        <table className="w-full text-left border-collapse text-xs">
                          <thead className="sticky top-0 bg-slate-50 text-slate-500 border-b border-black/[0.06]">
                            <tr>
                              <th className="py-2 px-3 font-medium">Diff Status</th>
                              <th className="py-2 px-3 font-medium">Type / Band</th>
                              <th className="py-2 px-3 font-medium">Ring</th>
                              <th className="py-2 px-3 font-medium">Δ Azimuth</th>
                              <th className="py-2 px-3 font-medium">Δ Total Tilt</th>
                              <th className="py-2 px-3 font-medium">Δ Peak RSRP</th>
                              <th className="py-2 px-3 font-medium text-right">PCI / Audit</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-black/[0.05] tabular-nums font-mono">
                            {diffSummary.items.length === 0 ? (
                              <tr>
                                <td colSpan={7} className="py-6 text-center font-sans text-slate-500">
                                  No segmented assets recorded in either snapshot.
                                </td>
                              </tr>
                            ) : (
                              diffSummary.items.map((item) => {
                                const statusColor =
                                  item.status === 'added'
                                    ? 'text-emerald-700'
                                    : item.status === 'removed'
                                    ? 'text-red-600'
                                    : item.status === 'changed'
                                    ? 'text-amber-700'
                                    : 'text-slate-500';
                                return (
                                  <tr key={item.key} className="hover:bg-slate-50">
                                    <td className={`py-2 px-3 font-sans font-semibold capitalize ${statusColor}`}>
                                      {item.status}
                                    </td>
                                    <td className="py-2 px-3 font-sans text-slate-900">
                                      {item.type} · <span className="font-mono text-slate-600">{item.band}</span>
                                    </td>
                                    <td className="py-2 px-3 text-slate-600">R{item.ringNumber}</td>
                                    <td className="py-2 px-3 text-slate-800">
                                      {item.status === 'added' || item.status === 'removed'
                                        ? '—'
                                        : `${item.azimuthDeltaDeg > 0 ? '+' : ''}${item.azimuthDeltaDeg}°`}
                                    </td>
                                    <td className="py-2 px-3 text-slate-800">
                                      {item.status === 'added' || item.status === 'removed'
                                        ? '—'
                                        : `${item.tiltDeltaDeg > 0 ? '+' : ''}${item.tiltDeltaDeg}°`}
                                    </td>
                                    <td className="py-2 px-3 text-slate-800">
                                      {item.status === 'added' || item.status === 'removed'
                                        ? '—'
                                        : `${item.rsrpDeltaDbm > 0 ? '+' : ''}${item.rsrpDeltaDbm} dB`}
                                    </td>
                                    <td className="py-2 px-3 text-right text-slate-600">
                                      PCI {item.pci} · {(item.current || item.baseline)?.auditStatus}
                                    </td>
                                  </tr>
                                );
                              })
                            )}
                          </tbody>
                        </table>
                      </div>
                    </>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {/* DRONE VIDEO STREAM MODAL (HTTP 206 BYTE-RANGE PLAYBACK) */}
      {videoModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/55 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setVideoModalOpen(false)}
        >
          <div
            className="w-full max-w-3xl rounded-2xl bg-white border border-black/[0.1] shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-3.5 border-b border-black/[0.07] flex items-center justify-between gap-3">
              <div className="min-w-0">
                <h2 className="text-sm font-semibold text-slate-900 truncate">
                  Drone Inspection Video · {selectedTower.code}
                </h2>
                <p className="text-[11px] text-slate-500 truncate">
                  {selectedTower.videoSourceName || 'Uploaded flight recording'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setVideoModalOpen(false)}
                aria-label="Close video player"
                className="w-8 h-8 rounded-xl border border-black/[0.08] hover:bg-slate-100 flex items-center justify-center text-slate-600 cursor-pointer shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="bg-slate-950 aspect-video w-full flex items-center justify-center relative">
              {videoStreamError ? (
                <div className="p-6 text-center space-y-2 max-w-md">
                  <p className="text-xs font-semibold text-white">Video Stream Unavailable</p>
                  <p className="text-[11px] text-slate-300 leading-relaxed">{videoStreamError}</p>
                </div>
              ) : (
                <video
                  controls
                  autoPlay
                  playsInline
                  className="w-full h-full object-contain"
                  src={`/api/towers/${encodeURIComponent(selectedTower.id)}/video`}
                  onError={() =>
                    setVideoStreamError(
                      'No persisted video binary was found on the server for this site. Re-upload the .MP4/.MOV file in the Fusion Pipeline to enable HTTP Byte-Range playback.'
                    )
                  }
                />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
