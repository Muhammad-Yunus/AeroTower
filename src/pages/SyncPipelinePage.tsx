import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Box,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Database,
  Download,
  FileSpreadsheet,
  FileText,
  Film,
  GitMerge,
  Info,
  Maximize2,
  Plane,
  Play,
  Printer,
  Radio,
  RotateCcw,
  Scan,
  Sparkles,
  Terminal,
  Trash2,
  Upload,
  X,
  XCircle,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useAeroTower } from '../context/AeroTowerContext';
import {
  ColabLogEntry,
  FusionExecutionReport,
  RawRfLogEntry,
  SrtTelemetryPoint,
  StructureType,
} from '../types/aerotower';
import {
  RF_CSV_SCHEMA,
  formatVideoSizeLabel,
  generateSampleRfCsvForTower,
  generateSampleSrtForTower,
  parseDroneSrt,
  parseRfCsvOrJson,
  validateVideoUploadFile,
} from '../utils/fusionEngine';
import {
  downloadTowerAuditCsv,
  downloadTowerSplatFile,
  printOrSaveTowerAuditReport,
} from '../utils/reportGenerator';

interface PipelineNode {
  id: string;
  title: string;
  subtitle: string;
  x: number;
  y: number;
  icon: 'drone' | 'rf' | 'sync' | 'splat' | 'sam' | 'raycast' | 'db';
  description: string;
}

const INITIAL_NODES: PipelineNode[] = [
  {
    id: 'node-drone',
    title: 'Drone Flight Video + .SRT',
    subtitle: '.MP4 / .MOV + .SRT RTK GPS',
    x: 60,
    y: 44,
    icon: 'drone',
    description:
      'Extracts real RGB keyframes & Sobel edge features from drone video synchronized with .SRT latitude, longitude, and altitude blocks.',
  },
  {
    id: 'node-rf',
    title: 'Airborne RF Scanner .CSV',
    subtitle: 'MCC, MNC, PCI, ARFCN, RSRP',
    x: 340,
    y: 44,
    icon: 'rf',
    description:
      'Parses and validates LTE/5G NR scanner CSV logs against the Operators & Frequency Bands Registry.',
  },
  {
    id: 'node-sync',
    title: 'Time & Altitude AGL Sync',
    subtitle: 'Δt Drift + MSL-to-AGL Datum',
    x: 200,
    y: 158,
    icon: 'sync',
    description:
      'Aligns RF scanner timestamps by Δt seconds against .SRT flight telemetry and normalizes MSL altitudes to tower AGL.',
  },
  {
    id: 'node-splat',
    title: '3D Gaussian Splatting',
    subtitle: 'Volumetric 3DGS Point Cloud',
    x: 200,
    y: 268,
    icon: 'splat',
    description:
      'Projects extracted video RGB edge features along .SRT camera poses into a persistent 3DGS point-cloud twin.',
  },
  {
    id: 'node-sam',
    title: 'SAM 3.1 Auto Segmentation',
    subtitle: 'Sectorals, RRUs, MW Dishes',
    x: 200,
    y: 378,
    icon: 'sam',
    description:
      'Clusters 3DGS energy and spatial elevations into physical hardware assemblies with 3D oriented bounding boxes.',
  },
  {
    id: 'node-raycast',
    title: 'Boresight Raycast & Peak-RSRP',
    subtitle: 'Camera Ray -> Telco PCI Lock',
    x: 200,
    y: 488,
    icon: 'raycast',
    description:
      'Matches drone boresight vectors and peak airborne RSRP lobes to MCC-MNC operators and EARFCN/NR-ARFCN bands.',
  },
  {
    id: 'node-db',
    title: 'Verified Digital Twin Database',
    subtitle: 'SQLite DB + Media Registry',
    x: 200,
    y: 598,
    icon: 'db',
    description:
      'Commits generated 3DGS point clouds, video keyframes, SAM masks, and RF-verified assets across all 5 pages.',
  },
];

const EDGES: [string, string][] = [
  ['node-drone', 'node-sync'],
  ['node-rf', 'node-sync'],
  ['node-sync', 'node-splat'],
  ['node-splat', 'node-sam'],
  ['node-sam', 'node-raycast'],
  ['node-raycast', 'node-db'],
];

const NODE_W = 240;
const NODE_H = 68;

export const SyncPipelinePage: React.FC = () => {
  const {
    pipelineTab,
    setPipelineTab,
    towers,
    operators,
    selectedTowerId,
    rawLogs,
    setRawLogs,
    autoTagRawLogs,
    applyTaggedLogsToTowers,
    pipelineConfig,
    towerMedia,
    executeFullFusionPipeline,
    cancelColabFusionJob,
    colabApiToken,
    maxVideoUploadMb,
    navigate,
  } = useAeroTower();

  interface ColabHealthSummary {
    device?: string;
    cuda?: boolean;
    gsplatInstalled?: boolean;
    gsplatNotice?: string | null;
    samStatus?: {
      modelId?: string;
      backendKind?: string;
      hfTokenConfigured?: boolean;
      samLoaded?: boolean;
      samNotice?: string | null;
      mode?: string;
    };
    rustfs?: { connected?: boolean; bucket?: string };
  }
  const [colabHealth, setColabHealth] = useState<ColabHealthSummary | null>(null);
  const [colabAuthError, setColabAuthError] = useState(false);

  useEffect(() => {
    const url = pipelineConfig.colabBackendUrl?.trim().replace(/\/+$/, '');
    if (!pipelineConfig.useColabBackend || !url) {
      setColabHealth(null);
      setColabAuthError(false);
      return;
    }
    let active = true;
    setColabAuthError(false);
    const headers: Record<string, string> = {};
    if (colabApiToken.trim()) headers.Authorization = `Bearer ${colabApiToken.trim()}`;
    fetch(`${url}/health`, { headers })
      .then((r) => {
        if (active && (r.status === 401 || r.status === 403)) {
          setColabAuthError(true);
          return null;
        }
        return r.ok ? r.json() : null;
      })
      .then((d) => {
        if (active && d) setColabHealth(d);
      })
      .catch(() => {
        if (active) setColabHealth(null);
      });
    return () => {
      active = false;
    };
  }, [pipelineConfig.useColabBackend, pipelineConfig.colabBackendUrl, colabApiToken]);

  // Shared Uploaded Media & Telemetry Inputs (used across Sub-Tab A & Sub-Tab B)
  const rfFileRef = useRef<HTMLInputElement>(null);
  const srtFileRef = useRef<HTMLInputElement>(null);
  const videoFileRef = useRef<HTMLInputElement>(null);

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [srtName, setSrtName] = useState<string | null>(null);
  const [srtPoints, setSrtPoints] = useState<SrtTelemetryPoint[]>([]);
  const [rfFileName, setRfFileName] = useState<string | null>(null);
  const [uploadedRfEntries, setUploadedRfEntries] = useState<RawRfLogEntry[] | null>(null);
  const [showCsvSchema, setShowCsvSchema] = useState(false);
  const [tagNotice, setTagNotice] = useState<string | null>(null);

  // Sub-Tab B state (Draggable Visual DAG + Calibration)
  const [nodes, setNodes] = useState<PipelineNode[]>(INITIAL_NODES);
  const [selectedNodeId, setSelectedNodeId] = useState<string>('node-drone');
  const [timeDrift, setTimeDrift] = useState<number>(pipelineConfig.timeDriftOffsetSec);
  const [datumM, setDatumM] = useState<number>(pipelineConfig.groundElevationDatumM);
  const [targetTowerId, setTargetTowerId] = useState<string>(
    towers.length > 0 ? selectedTowerId || pipelineConfig.targetTowerId : 'NEW_FROM_SCAN'
  );
  const didAutoSelectTargetRef = useRef(towers.length > 0);

  useEffect(() => {
    if (towers.length === 0) {
      didAutoSelectTargetRef.current = false;
      if (targetTowerId !== 'NEW_FROM_SCAN') {
        setTargetTowerId('NEW_FROM_SCAN');
      }
      return;
    }
    if (!didAutoSelectTargetRef.current) {
      didAutoSelectTargetRef.current = true;
      setTargetTowerId(
        selectedTowerId && towers.some((t) => t.id === selectedTowerId)
          ? selectedTowerId
          : towers[0].id
      );
      return;
    }
    if (targetTowerId !== 'NEW_FROM_SCAN' && !towers.some((t) => t.id === targetTowerId)) {
      setTargetTowerId(
        selectedTowerId && towers.some((t) => t.id === selectedTowerId)
          ? selectedTowerId
          : towers[0].id
      );
    }
  }, [towers, selectedTowerId, targetTowerId]);

  useEffect(() => {
    setTimeDrift(pipelineConfig.timeDriftOffsetSec);
  }, [pipelineConfig.timeDriftOffsetSec]);

  useEffect(() => {
    setDatumM(pipelineConfig.groundElevationDatumM);
  }, [pipelineConfig.groundElevationDatumM]);
  const [newTowerCode, setNewTowerCode] = useState('SCAN-009');
  const [newTowerName, setNewTowerName] = useState('');
  const [newTowerType, setNewTowerType] = useState<StructureType>('SST 4-Leg');
  const [newTowerHeight, setNewTowerHeight] = useState(60);

  const [runningStep, setRunningStep] = useState<number>(-1);
  const [stageDetail, setStageDetail] = useState<string>('');
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [fusionReport, setFusionReport] = useState<FusionExecutionReport | null>(null);
  const [fusionError, setFusionError] = useState<string | null>(null);
  const [fusionErrorLogs, setFusionErrorLogs] = useState<ColabLogEntry[]>([]);
  const [showDiagLogs, setShowDiagLogs] = useState(false);

  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [zoom, setZoom] = useState<number>(1);
  const [isPanning, setIsPanning] = useState(false);

  const panRef = useRef(pan);
  panRef.current = pan;
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;

  const abortControllerRef = useRef<AbortController | null>(null);
  const canvasRef = useRef<HTMLDivElement>(null);
  const dragState = useRef<
    | {
        mode: 'node';
        nodeId: string;
        startClientX: number;
        startClientY: number;
        startNodeX: number;
        startNodeY: number;
      }
    | {
        mode: 'pan';
        startClientX: number;
        startClientY: number;
        startPanX: number;
        startPanY: number;
      }
    | null
  >(null);

  const selectedNode = useMemo(
    () => nodes.find((n) => n.id === selectedNodeId) || nodes[0],
    [nodes, selectedNodeId]
  );

  const clusteredSummary = useMemo(() => {
    const map = new Map<string, { towerName: string; count: number; bestRsrp: number }>();
    rawLogs.forEach((l) => {
      if (!l.matchedTowerId) return;
      const cur = map.get(l.matchedTowerId) || {
        towerName: l.matchedTowerName || l.matchedTowerId,
        count: 0,
        bestRsrp: -120,
      };
      cur.count++;
      cur.bestRsrp = Math.max(cur.bestRsrp, l.rsrp);
      map.set(l.matchedTowerId, cur);
    });
    return Array.from(map.entries());
  }, [rawLogs]);

  const handleUploadVideoFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const err = validateVideoUploadFile(file, maxVideoUploadMb);
    if (err) {
      setFusionError(err);
      setTagNotice(err);
      e.target.value = '';
      return;
    }
    setFusionError(null);
    setVideoFile(file);
    setTagNotice(
      `Loaded drone inspection video "${file.name}" (${formatVideoSizeLabel(file.size)}) for 3DGS frame extraction.`
    );
    e.target.value = '';
  };

  const clearVideoFile = () => {
    setVideoFile(null);
    if (videoFileRef.current) videoFileRef.current.value = '';
  };

  const clearSrtFile = () => {
    setSrtName(null);
    setSrtPoints([]);
    if (srtFileRef.current) srtFileRef.current.value = '';
  };

  const clearRfFile = () => {
    setRfFileName(null);
    setUploadedRfEntries(null);
    if (rfFileRef.current) rfFileRef.current.value = '';
  };

  const handleUploadSrtFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseDroneSrt(text);
      setSrtName(file.name);
      setSrtPoints(parsed);
      if (parsed.length > 0) {
        const alts = parsed.map((p) => p.relAltM ?? p.altitudeMsl);
        setTagNotice(
          `Parsed ${parsed.length} GPS telemetry poses from ${file.name} (Alt ${Math.min(...alts).toFixed(
            1
          )}m – ${Math.max(...alts).toFixed(1)}m).`
        );
      } else {
        setTagNotice(
          `No valid GPS/altitude subtitle blocks found in ${file.name}. Please verify DJI .SRT telemetry format.`
        );
      }
    } catch (err) {
      setTagNotice(
        `Failed to read telemetry file "${file.name}": ${
          err instanceof Error ? err.message : 'Unknown error'
        }`
      );
    } finally {
      e.target.value = '';
    }
  };

  const handleUploadRfFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const { entries, warnings } = parseRfCsvOrJson(text, file.name);
      if (entries.length > 0) {
        setRfFileName(file.name);
        setUploadedRfEntries(entries);
        setRawLogs((prev) => [...entries, ...prev]);
        setTagNotice(
          `Parsed ${entries.length} RF scanner records from ${file.name}${
            warnings.length > 0 ? ` (${warnings.length} skipped)` : ''
          }.`
        );
      } else {
        setTagNotice(warnings[0] || `No valid RF rows found in ${file.name}. Check CSV columns.`);
      }
    } catch {
      setTagNotice(`Failed to parse ${file.name}. Verify valid CSV or JSON syntax.`);
    }
    e.target.value = '';
  };

  const recordedTelemetryTower = useMemo(
    () =>
      towers.find((t) => t.id === targetTowerId && t.flightFrames.length > 0) ||
      towers.find((t) => t.flightFrames.length > 0) ||
      null,
    [towers, targetTowerId]
  );

  const handleExportRecordedCsv = () => {
    if (!recordedTelemetryTower) return;
    const csv = generateSampleRfCsvForTower(recordedTelemetryTower, operators);
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${recordedTelemetryTower.code.toLowerCase()}_rf_scanner.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleExportRecordedSrt = () => {
    if (!recordedTelemetryTower) return;
    const srt = generateSampleSrtForTower(recordedTelemetryTower);
    const blob = new Blob([srt], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${recordedTelemetryTower.code.toLowerCase()}_drone_telemetry.srt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleRunFusion = async () => {
    if (runningStep >= 0) return;
    setFusionReport(null);
    setFusionError(null);
    setFusionErrorLogs([]);
    setShowDiagLogs(false);

    const existingTarget = towers.find((t) => t.id === targetTowerId);
    if (
      targetTowerId === 'NEW_FROM_SCAN' &&
      !videoFile &&
      srtPoints.length === 0 &&
      (!uploadedRfEntries || uploadedRfEntries.length === 0)
    ) {
      setFusionError(
        'Upload a Drone Video (.MP4/.MOV), .SRT telemetry file, or Airborne RF .CSV file first before running reconstruction.'
      );
      return;
    }

    if (
      existingTarget &&
      existingTarget.flightFrames.length === 0 &&
      srtPoints.length === 0 &&
      !videoFile &&
      (!uploadedRfEntries || uploadedRfEntries.length === 0)
    ) {
      setFusionError(
        `${existingTarget.name} has no scan data yet. Attach Drone Video, .SRT metadata, or RF .CSV before executing the pipeline.`
      );
      return;
    }

    const ac = new AbortController();
    abortControllerRef.current = ac;
    setRunningStep(0);
    setStageDetail('Initializing ingestion pipeline...');
    setUploadPct(null);
    setActiveJobId(null);

    try {
      const report = await executeFullFusionPipeline({
        targetTowerId,
        newTowerMeta:
          targetTowerId === 'NEW_FROM_SCAN'
            ? {
                code: newTowerCode,
                name: newTowerName || `Drone Scanned Site ${newTowerCode}`,
                region: 'Field Scan Upload',
                structureType: newTowerType,
                heightMeters: newTowerHeight,
              }
            : undefined,
        videoFile,
        srtPoints,
        srtFileName: srtName || undefined,
        rfLogsOverride: uploadedRfEntries || undefined,
        rfFileName: rfFileName || undefined,
        timeDriftSec: timeDrift,
        datumM,
        signal: ac.signal,
        onUploadProgress: (pct) => setUploadPct(pct),
        onJobCreated: (jid) => setActiveJobId(jid),
        onStageProgress: (stepIdx, detail) => {
          setRunningStep(stepIdx);
          setStageDetail(detail);
        },
      });
      setFusionReport(report);
      if (targetTowerId === 'NEW_FROM_SCAN') {
        setTargetTowerId(report.towerId);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setFusionError('Pipeline execution cancelled by operator.');
      } else {
        setFusionError(err instanceof Error ? err.message : 'Pipeline processing failed.');
        const maybeLogs = (err as Error & { colabLogs?: ColabLogEntry[] })?.colabLogs;
        if (Array.isArray(maybeLogs) && maybeLogs.length > 0) {
          setFusionErrorLogs(maybeLogs);
          setShowDiagLogs(true);
        }
      }
    } finally {
      abortControllerRef.current = null;
      setRunningStep(-1);
      setStageDetail('');
      setUploadPct(null);
      setActiveJobId(null);
    }
  };

  const handleCancelFusion = () => {
    abortControllerRef.current?.abort();
    if (activeJobId) {
      void cancelColabFusionJob(activeJobId);
    }
  };

  useEffect(() => {
    const el = canvasRef.current;
    if (!el || pipelineTab !== 'pipeline') return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const curZoom = zoomRef.current;
      const curPan = panRef.current;
      const factor = e.deltaY < 0 ? 1.1 : 1 / 1.1;
      const nextZoom = Math.min(2.0, Math.max(0.45, Number((curZoom * factor).toFixed(3))));
      if (nextZoom === curZoom) return;
      const scaleRatio = nextZoom / curZoom;
      const cursorX = e.clientX - rect.left;
      const cursorY = e.clientY - rect.top;
      setZoom(nextZoom);
      setPan({
        x: cursorX - (cursorX - curPan.x) * scaleRatio,
        y: cursorY - (cursorY - curPan.y) * scaleRatio,
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [pipelineTab]);

  const applyButtonZoom = (factor: number) => {
    const el = canvasRef.current;
    const curZoom = zoomRef.current;
    const curPan = panRef.current;
    const nextZoom = Math.min(2.0, Math.max(0.45, Number((curZoom * factor).toFixed(2))));
    if (nextZoom === curZoom) return;
    const rect = el?.getBoundingClientRect();
    const cx = rect ? rect.width / 2 : 360;
    const cy = rect ? rect.height / 2 : 300;
    const scaleRatio = nextZoom / curZoom;
    setZoom(nextZoom);
    setPan({
      x: cx - (cx - curPan.x) * scaleRatio,
      y: cy - (cy - curPan.y) * scaleRatio,
    });
  };

  const handleFitFlowView = () => {
    const el = canvasRef.current;
    if (!el || nodes.length === 0) {
      setZoom(1);
      setPan({ x: 0, y: 0 });
      return;
    }
    const rect = el.getBoundingClientRect();
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (const n of nodes) {
      if (n.x < minX) minX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.x + NODE_W > maxX) maxX = n.x + NODE_W;
      if (n.y + NODE_H > maxY) maxY = n.y + NODE_H;
    }
    const pad = 48;
    const contentW = Math.max(120, maxX - minX);
    const contentH = Math.max(120, maxY - minY);
    const fitZoom = Math.min(
      1.25,
      Math.max(
        0.45,
        Number(
          Math.min((rect.width - pad * 2) / contentW, (rect.height - pad * 2) / contentH).toFixed(2)
        )
      )
    );
    const nextX = (rect.width - contentW * fitZoom) / 2 - minX * fitZoom;
    const nextY = (rect.height - contentH * fitZoom) / 2 - minY * fitZoom;
    setZoom(fitZoom);
    setPan({ x: nextX, y: nextY });
  };

  const handleResetFlowLayout = () => {
    setNodes(INITIAL_NODES);
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.button !== 1) return;
    if (e.button === 1) e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    setIsPanning(true);
    dragState.current = {
      mode: 'pan',
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPanX: panRef.current.x,
      startPanY: panRef.current.y,
    };
  };

  const handleNodePointerDown = (e: React.PointerEvent, node: PipelineNode) => {
    if (e.button === 1) {
      // Allow middle-mouse drag anywhere (even over nodes) to pan the canvas
      return;
    }
    e.stopPropagation();
    try {
      canvasRef.current?.setPointerCapture?.(e.pointerId);
    } catch {
      // ignore if pointer capture is unavailable
    }
    setSelectedNodeId(node.id);
    dragState.current = {
      mode: 'node',
      nodeId: node.id,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startNodeX: node.x,
      startNodeY: node.y,
    };
  };

  const handleCanvasPointerMove = (e: React.PointerEvent) => {
    const drag = dragState.current;
    if (!drag) return;
    if (drag.mode === 'pan') {
      setPan({
        x: drag.startPanX + (e.clientX - drag.startClientX),
        y: drag.startPanY + (e.clientY - drag.startClientY),
      });
      return;
    }
    const z = zoomRef.current || 1;
    const nx = drag.startNodeX + (e.clientX - drag.startClientX) / z;
    const ny = drag.startNodeY + (e.clientY - drag.startClientY) / z;
    setNodes((prev) =>
      prev.map((n) => (n.id === drag.nodeId ? { ...n, x: nx, y: ny } : n))
    );
  };

  const handleCanvasPointerUp = (e?: React.PointerEvent<HTMLDivElement>) => {
    if (e) {
      try {
        if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore pointer release errors
      }
    }
    dragState.current = null;
    setIsPanning(false);
  };

  const renderNodeIcon = (icon: PipelineNode['icon']) => {
    switch (icon) {
      case 'drone':
        return <Plane className="w-4 h-4" />;
      case 'rf':
        return <Radio className="w-4 h-4" />;
      case 'sync':
        return <GitMerge className="w-4 h-4" />;
      case 'splat':
        return <Box className="w-4 h-4" />;
      case 'sam':
        return <Scan className="w-4 h-4" />;
      case 'raycast':
        return <Sparkles className="w-4 h-4" />;
      case 'db':
        return <Database className="w-4 h-4" />;
    }
  };

  return (
    <div className="w-full h-full bg-[#FAFAFB] flex flex-col overflow-hidden pt-20 pb-6 pl-24 pr-6 sm:pr-8">
      {/* Hidden Shared File Inputs */}
      <input
        ref={videoFileRef}
        type="file"
        accept="video/*,.mp4,.mov,.webm,.mkv,.m4v,.avi"
        onChange={handleUploadVideoFile}
        className="hidden"
      />
      <input
        ref={srtFileRef}
        type="file"
        accept=".srt,.txt"
        onChange={handleUploadSrtFile}
        className="hidden"
      />
      <input
        ref={rfFileRef}
        type="file"
        accept=".csv,.json"
        onChange={handleUploadRfFile}
        className="hidden"
      />

      {/* Header + Sub-Tab Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-5 shrink-0">
        <div>
          <h1 className="text-2xl font-light tracking-tight text-slate-900">
            Sync, Drone Scan Ingestion & 3DGS Pipeline
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Upload real Drone Video (.MP4/.MOV), flight telemetry (.SRT), and RF scanner (.CSV) to generate 3DGS Twins & SAM 3.1 auto-segmentation
          </p>
        </div>

        <div className="inline-flex items-center p-1 rounded-xl bg-white border border-black/[0.08] shadow-sm self-start">
          <button
            type="button"
            onClick={() => setPipelineTab('logs')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
              pipelineTab === 'logs'
                ? 'bg-[#D9F99D] text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Bulk RF CSV & .SRT Ingestion
          </button>
          <button
            type="button"
            onClick={() => setPipelineTab('pipeline')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
              pipelineTab === 'pipeline'
                ? 'bg-[#D9F99D] text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            3DGS + SAM 3.1 Fusion Pipeline
          </button>
        </div>
      </div>

      {/* SUB-TAB A: BULK RF LOG AUTO-TAGGING & SCHEMA */}
      {pipelineTab === 'logs' && (
        <div className="flex-1 min-h-0 flex flex-col gap-3 overflow-hidden">
          {/* Action Toolbar */}
          <div className="rounded-2xl bg-white border border-black/[0.08] p-4 flex flex-wrap items-center justify-between gap-3 shrink-0">
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => videoFileRef.current?.click()}
                  className={`px-3 py-2 rounded-xl text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
                    videoFile
                      ? 'bg-[#D9F99D]/70 text-slate-900'
                      : 'bg-slate-100 hover:bg-slate-200 text-slate-800'
                  }`}
                >
                  <Film className="w-3.5 h-3.5" />
                  {videoFile ? `Video: ${videoFile.name.slice(0, 16)}` : 'Upload Drone Video'}
                </button>
                {videoFile && (
                  <button
                    type="button"
                    onClick={clearVideoFile}
                    aria-label="Clear staged drone video"
                    className="p-1.5 rounded-lg text-slate-500 hover:text-red-600 hover:bg-red-50 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => srtFileRef.current?.click()}
                  className={`px-3 py-2 rounded-xl text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
                    srtPoints.length > 0
                      ? 'bg-[#D9F99D]/70 text-slate-900'
                      : 'bg-slate-100 hover:bg-slate-200 text-slate-800'
                  }`}
                >
                  <FileSpreadsheet className="w-3.5 h-3.5" />
                  {srtPoints.length > 0 ? `.SRT (${srtPoints.length} poses)` : 'Upload Drone .SRT'}
                </button>
                {srtPoints.length > 0 && (
                  <button
                    type="button"
                    onClick={clearSrtFile}
                    aria-label="Clear staged SRT telemetry"
                    className="p-1.5 rounded-lg text-slate-500 hover:text-red-600 hover:bg-red-50 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => rfFileRef.current?.click()}
                  className={`px-3 py-2 rounded-xl text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
                    rfFileName
                      ? 'bg-[#D9F99D]/70 text-slate-900'
                      : 'bg-slate-100 hover:bg-slate-200 text-slate-800'
                  }`}
                >
                  <Upload className="w-3.5 h-3.5" />
                  {rfFileName ? `CSV: ${rfFileName.slice(0, 14)}` : 'Upload RF Log (.CSV/.JSON)'}
                </button>
                {rfFileName && (
                  <button
                    type="button"
                    onClick={clearRfFile}
                    aria-label="Clear staged RF log"
                    className="p-1.5 rounded-lg text-slate-500 hover:text-red-600 hover:bg-red-50 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              {recordedTelemetryTower && (
                <>
                  <button
                    type="button"
                    onClick={handleExportRecordedSrt}
                    className="px-2.5 py-2 rounded-xl border border-black/[0.08] hover:bg-slate-50 text-slate-700 text-xs font-medium flex items-center gap-1 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export .SRT
                  </button>

                  <button
                    type="button"
                    onClick={handleExportRecordedCsv}
                    className="px-2.5 py-2 rounded-xl border border-black/[0.08] hover:bg-slate-50 text-slate-700 text-xs font-medium flex items-center gap-1 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export RF .CSV
                  </button>
                </>
              )}

              <button
                type="button"
                onClick={() => setShowCsvSchema((v) => !v)}
                className="px-2.5 py-2 rounded-xl border border-black/[0.08] hover:bg-slate-50 text-[#0078D4] text-xs font-medium flex items-center gap-1 cursor-pointer"
              >
                <Info className="w-3.5 h-3.5" />
                RF CSV Columns
              </button>

              {rawLogs.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setRawLogs([]);
                    setUploadedRfEntries(null);
                    setRfFileName(null);
                    setTagNotice('Cleared all RF logs. Upload your real scanner .CSV/.JSON.');
                  }}
                  className="px-2.5 py-2 rounded-xl border border-black/[0.08] hover:bg-red-50 text-slate-600 hover:text-red-700 text-xs font-medium flex items-center gap-1 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear Logs
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  const matched = autoTagRawLogs(datumM);
                  setTagNotice(
                    `3D Geo-Altitude clustering complete: ${matched} of ${rawLogs.length} scanner records matched to Tower IDs & ARFCN bands.`
                  );
                }}
                disabled={rawLogs.length === 0}
                className="px-3.5 py-2 rounded-xl bg-[#0078D4] hover:bg-[#006abc] disabled:bg-slate-300 text-white text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Auto-Tag by 3D Geo-Altitude
              </button>

              {clusteredSummary.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    const updated = applyTaggedLogsToTowers();
                    setTagNotice(
                      `Committed tagged telemetry to ${updated} SAM-segmented tower assets.`
                    );
                  }}
                  className="px-3.5 py-2 rounded-xl bg-[#D9F99D] hover:bg-[#bef264] text-slate-900 text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Commit Tags to Twins
                </button>
              )}
            </div>
          </div>

          {/* Defined RF CSV Column Schema Drawer */}
          {showCsvSchema && (
            <div className="rounded-2xl bg-white border border-[#0078D4]/30 p-4 shrink-0">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-xs font-semibold text-slate-900">
                  Defined Airborne RF Scanner CSV Schema (Required & Optional Columns)
                </h3>
                <button
                  type="button"
                  onClick={() => setShowCsvSchema(false)}
                  className="text-xs text-slate-500 hover:text-slate-900 cursor-pointer"
                >
                  Hide
                </button>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
                {RF_CSV_SCHEMA.map((col) => (
                  <div
                    key={col.name}
                    className="p-2 rounded-xl bg-slate-50 border border-black/[0.06]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-slate-900">{col.name}</span>
                      <span
                        className={`font-medium ${
                          col.required ? 'text-[#0078D4]' : 'text-slate-400'
                        }`}
                      >
                        {col.required ? 'Required' : 'Optional'}
                      </span>
                    </div>
                    <p className="text-slate-500 mt-0.5">{col.desc}</p>
                    <p className="font-mono text-[10px] text-slate-400 mt-0.5 truncate">
                      e.g. {col.example}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {tagNotice && (
            <div className="rounded-xl bg-[#D9F99D]/45 border border-[#84CC16]/40 px-4 py-2.5 text-xs font-medium text-slate-900 flex items-center justify-between shrink-0">
              <span>{tagNotice}</span>
              <button
                type="button"
                onClick={() => setTagNotice(null)}
                className="text-slate-600 hover:text-slate-900 cursor-pointer"
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Clustered Tower Cards Strip (when tagged) */}
          {clusteredSummary.length > 0 && (
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 shrink-0">
              {clusteredSummary.map(([towerId, info]) => (
                <button
                  key={towerId}
                  type="button"
                  onClick={() => navigate('tower-twin', { towerId })}
                  className="p-3 rounded-xl bg-white border border-black/[0.08] hover:border-[#0078D4]/50 text-left flex items-center justify-between gap-2 transition-colors cursor-pointer"
                >
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-slate-900 truncate">
                      {info.towerName}
                    </p>
                    <p className="text-[11px] text-slate-500 tabular-nums mt-0.5">
                      {info.count} logs · Peak {info.bestRsrp} dBm
                    </p>
                  </div>
                  <ArrowRight className="w-4 h-4 text-[#0078D4] shrink-0" />
                </button>
              ))}
            </div>
          )}

          {/* Raw Scanner Logs Table */}
          <div className="flex-1 min-h-0 rounded-2xl bg-white border border-black/[0.08] overflow-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="sticky top-0 bg-slate-50 text-slate-500 border-b border-black/[0.06]">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Scan Time</th>
                  <th className="py-2.5 px-3 font-medium">Lat / Lon</th>
                  <th className="py-2.5 px-3 font-medium">Alt MSL / AGL</th>
                  <th className="py-2.5 px-3 font-medium">Operator (MCC-MNC)</th>
                  <th className="py-2.5 px-3 font-medium">RAT / Band</th>
                  <th className="py-2.5 px-3 font-medium">ARFCN / PCI</th>
                  <th className="py-2.5 px-3 font-medium">RSRP / SINR</th>
                  <th className="py-2.5 px-4 font-medium text-right">Clustered Tower</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/[0.05] tabular-nums">
                {rawLogs.length === 0 && (
                  <tr>
                    <td colSpan={8} className="py-10 text-center text-xs text-slate-500">
                      No RF scanner logs loaded. Upload your real <span className="font-mono">.CSV / .JSON</span> scanner log using <span className="font-semibold text-slate-700">Upload RF Log (.CSV/.JSON)</span> above, or inspect columns via <span className="font-semibold text-[#0078D4]">RF CSV Columns</span>.
                    </td>
                  </tr>
                )}
                {rawLogs.map((log) => (
                  <tr key={log.id} className="hover:bg-slate-50">
                    <td className="py-2.5 px-4 font-mono text-slate-700 whitespace-nowrap">
                      {log.scan_time.replace('T', ' ').replace('Z', '')}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-600 whitespace-nowrap">
                      {log.lat.toFixed(5)}, {log.lon.toFixed(5)}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-700 whitespace-nowrap">
                      {log.altitude.toFixed(1)}m
                      {log.altitudeAgl !== undefined && (
                        <span className="text-[#0078D4] ml-1.5">({log.altitudeAgl}m AGL)</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span className="font-medium text-slate-900">{log.operator_name}</span>
                      <span className="font-mono text-slate-500 ml-1.5">
                        {log.mcc}-{log.mnc}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-800 whitespace-nowrap">
                      {log.rat} · {log.decodedBand || log.freq}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-600 whitespace-nowrap">
                      {log.arfcn} · PCI {log.pci}
                    </td>
                    <td className="py-2.5 px-3 font-mono whitespace-nowrap">
                      <span className="font-semibold text-slate-900">{log.rsrp} dBm</span>
                      <span className="text-slate-500 ml-1.5">({log.sinr} dB)</span>
                    </td>
                    <td className="py-2.5 px-4 text-right whitespace-nowrap">
                      {log.matchedTowerName ? (
                        <button
                          type="button"
                          onClick={() =>
                            navigate('tower-twin', { towerId: log.matchedTowerId })
                          }
                          className="text-xs font-semibold text-[#0078D4] hover:underline cursor-pointer"
                        >
                          {log.matchedTowerName} ({log.distanceMeters}m)
                        </button>
                      ) : (
                        <span className="text-slate-400">Unclustered</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SUB-TAB B: INTERACTIVE VISUAL DATA-FUSION FLOW PIPELINE */}
      {pipelineTab === 'pipeline' && (
        <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Interactive Pan & Zoom DAG Canvas */}
          <div
            ref={canvasRef}
            onPointerDown={handleCanvasPointerDown}
            onPointerMove={handleCanvasPointerMove}
            onPointerUp={handleCanvasPointerUp}
            onPointerCancel={handleCanvasPointerUp}
            onPointerLeave={handleCanvasPointerUp}
            className={`lg:col-span-7 xl:col-span-8 min-h-[400px] lg:min-h-0 relative rounded-2xl bg-white border border-black/[0.08] overflow-hidden select-none touch-none ${
              isPanning ? 'cursor-grabbing' : 'cursor-grab'
            }`}
            style={{
              backgroundImage:
                'radial-gradient(rgba(15, 23, 42, 0.12) 1px, transparent 1px)',
              backgroundSize: `${20 * zoom}px ${20 * zoom}px`,
              backgroundPosition: `${pan.x}px ${pan.y}px`,
            }}
          >
            {/* Pan/Zoom Floating Controls */}
            <div
              onPointerDown={(e) => e.stopPropagation()}
              className="absolute top-3 right-3 z-20 flex items-center gap-1 p-1 rounded-xl bg-white/95 border border-black/[0.08] shadow-sm"
            >
              <button
                type="button"
                onClick={() => applyButtonZoom(1 / 1.15)}
                title="Zoom out"
                aria-label="Zoom out flow canvas"
                className="w-7 h-7 rounded-lg hover:bg-slate-100 text-slate-700 flex items-center justify-center transition-colors cursor-pointer"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <span className="px-1.5 text-[11px] font-mono font-medium text-slate-700 tabular-nums select-none">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                onClick={() => applyButtonZoom(1.15)}
                title="Zoom in"
                aria-label="Zoom in flow canvas"
                className="w-7 h-7 rounded-lg hover:bg-slate-100 text-slate-700 flex items-center justify-center transition-colors cursor-pointer"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
              <div className="w-px h-4 bg-slate-200 mx-0.5" />
              <button
                type="button"
                onClick={handleFitFlowView}
                title="Fit flow diagram to view"
                className="px-2 h-7 rounded-lg hover:bg-slate-100 text-slate-700 text-[11px] font-medium inline-flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Maximize2 className="w-3 h-3" />
                Fit
              </button>
              <button
                type="button"
                onClick={handleResetFlowLayout}
                title="Reset node positions and zoom"
                className="px-2 h-7 rounded-lg hover:bg-slate-100 text-slate-600 text-[11px] font-medium inline-flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>

            <div
              className="absolute top-0 left-0 origin-top-left"
              style={{
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                width: 1200,
                height: 900,
              }}
            >
              {/* SVG Bezier Connectors */}
              <svg className="absolute top-0 left-0 w-full h-full overflow-visible pointer-events-none">
                {EDGES.map(([fromId, toId], edgeIdx) => {
                  const from = nodes.find((n) => n.id === fromId);
                  const to = nodes.find((n) => n.id === toId);
                  if (!from || !to) return null;

                  const x1 = from.x + NODE_W / 2;
                  const y1 = from.y + NODE_H;
                  const x2 = to.x + NODE_W / 2;
                  const y2 = to.y;
                  const midY = (y1 + y2) / 2;
                  const d = `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;

                  const isActiveEdge = runningStep >= edgeIdx;
                  return (
                    <g key={`${fromId}-${toId}`}>
                      <path
                        d={d}
                        fill="none"
                        stroke={isActiveEdge ? '#0078D4' : '#CBD5E1'}
                        strokeWidth={isActiveEdge ? 2.5 : 1.75}
                        strokeDasharray="6 6"
                        className="animate-flow-dash"
                      />
                      <circle
                        cx={x2}
                        cy={y2}
                        r={3.5}
                        fill={isActiveEdge ? '#84CC16' : '#94A3B8'}
                      />
                    </g>
                  );
                })}
              </svg>

              {/* Draggable Fluent Node Cards */}
              {nodes.map((node, idx) => {
                const isSelected = node.id === selectedNodeId;
                const isProcessing = runningStep === idx;
                const isCompleted = runningStep > idx;

                return (
                  <div
                    key={node.id}
                    onPointerDown={(e) => handleNodePointerDown(e, node)}
                    style={{
                      transform: `translate(${node.x}px, ${node.y}px)`,
                      width: NODE_W,
                      height: NODE_H,
                    }}
                    className={`absolute top-0 left-0 rounded-2xl p-3 flex items-center gap-3 transition-shadow cursor-grab active:cursor-grabbing ${
                      isProcessing
                        ? 'bg-[#D9F99D] border-2 border-[#84CC16] shadow-lg'
                        : isCompleted
                        ? 'bg-white border-2 border-[#0078D4] shadow-md'
                        : isSelected
                        ? 'bg-white border-2 border-slate-900 shadow-md'
                        : 'bg-white/95 border border-black/[0.09] shadow-sm hover:shadow-md'
                    }`}
                  >
                    <div
                      className={`w-9 h-9 rounded-xl flex items-center justify-center shrink-0 ${
                        isProcessing
                          ? 'bg-slate-900 text-white'
                          : isCompleted
                          ? 'bg-[#0078D4] text-white'
                          : 'bg-slate-100 text-slate-700'
                      }`}
                    >
                      {renderNodeIcon(node.icon)}
                    </div>
                    <div className="min-w-0">
                      <p className="text-xs font-semibold text-slate-900 truncate">
                        {node.title}
                      </p>
                      <p className="text-[11px] text-slate-500 truncate mt-0.5">
                        {node.subtitle}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* RIGHT REAL INGESTION & PIPELINE CONFIGURATION PANEL */}
          <aside className="lg:col-span-5 xl:col-span-4 rounded-2xl bg-white border border-black/[0.08] p-5 flex flex-col justify-between gap-4 overflow-y-auto">
            <div className="space-y-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Real Scan Inputs & Calibration
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Attach drone video, .SRT metadata & RF .CSV to generate 3DGS + SAM 3.1 Digital Twin.
                  </p>
                </div>
                <span
                  className={`px-2 py-1 rounded-lg text-[10px] font-mono font-semibold shrink-0 ${
                    colabAuthError
                      ? 'bg-red-100 text-red-700'
                      : pipelineConfig.useColabBackend && pipelineConfig.colabBackendUrl
                      ? 'bg-[#D9F99D] text-slate-900'
                      : 'bg-slate-100 text-slate-600'
                  }`}
                >
                  {colabAuthError
                    ? 'GPU 401 Auth Required'
                    : pipelineConfig.useColabBackend && pipelineConfig.colabBackendUrl
                    ? colabHealth?.cuda
                      ? `GPU: ${colabHealth.device || 'CUDA'}`
                      : 'Integrated GPU'
                    : 'Browser WebGL'}
                </span>
              </div>

              {pipelineConfig.useColabBackend && colabAuthError && (
                <div className="px-3 py-2 rounded-xl bg-red-50 border border-red-200 text-[11px] text-red-700">
                  Integrated GPU engine requires <span className="font-mono font-semibold">COLAB_API_TOKEN</span> — configure the Bearer token via the top-right Settings menu.
                </div>
              )}

              {pipelineConfig.useColabBackend && colabHealth && (
                <div className="px-3 py-2 rounded-xl bg-slate-50 border border-black/[0.06] text-[10px] font-mono text-slate-600 flex flex-wrap gap-x-3 gap-y-1">
                  <span>
                    SAM:{' '}
                    {colabHealth.samStatus?.samLoaded
                      ? colabHealth.samStatus.backendKind === 'sam3-pcs'
                        ? 'SAM3 PCS Loaded'
                        : 'SAM Loaded'
                      : colabHealth.samStatus?.hfTokenConfigured
                      ? 'HF Ready'
                      : '3DGS Cluster'}
                  </span>
                  <span>
                    3DGS: {colabHealth.gsplatInstalled ? 'gsplat CUDA' : 'PyTorch 3DGS'}
                  </span>
                  <span>
                    RustFS: {colabHealth.rustfs?.connected ? colabHealth.rustfs.bucket : 'SQLite Local'}
                  </span>
                </div>
              )}

              {/* 1. Staged Real Media & Telemetry Inputs */}
              <div className="p-3.5 rounded-xl bg-slate-50 border border-black/[0.07] space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-800">1. Upload Field Scan Files</span>
                  <button
                    type="button"
                    onClick={() => setPipelineTab('logs')}
                    className="text-[11px] text-[#0078D4] hover:underline cursor-pointer"
                  >
                    CSV Schema
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-1.5">
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => videoFileRef.current?.click()}
                      className={`flex-1 min-w-0 px-3 py-2 rounded-xl border text-left text-xs flex items-center justify-between transition-colors cursor-pointer ${
                        videoFile
                          ? 'bg-[#D9F99D]/45 border-[#84CC16] text-slate-900 font-medium'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <Film className="w-3.5 h-3.5 shrink-0" />
                        {videoFile ? videoFile.name : 'Drone Video (.MP4 / .MOV / .WEBM)'}
                      </span>
                      <span className="text-[10px] font-mono text-slate-500 shrink-0 ml-2">
                        {videoFile
                          ? formatVideoSizeLabel(videoFile.size)
                          : `Max ${formatVideoSizeLabel(maxVideoUploadMb * 1024 * 1024)}`}
                      </span>
                    </button>
                    {videoFile && (
                      <button
                        type="button"
                        onClick={clearVideoFile}
                        aria-label="Remove staged video file"
                        className="p-2 rounded-xl border border-slate-200 bg-white text-slate-500 hover:text-red-600 hover:bg-red-50 cursor-pointer shrink-0"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => srtFileRef.current?.click()}
                      className={`flex-1 min-w-0 px-3 py-2 rounded-xl border text-left text-xs flex items-center justify-between transition-colors cursor-pointer ${
                        srtPoints.length > 0
                          ? 'bg-[#D9F99D]/45 border-[#84CC16] text-slate-900 font-medium'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <FileSpreadsheet className="w-3.5 h-3.5 shrink-0" />
                        {srtName ? srtName : 'Drone Telemetry Metadata (.SRT)'}
                      </span>
                      <span className="text-[10px] font-mono text-slate-500 shrink-0 ml-2">
                        {srtPoints.length > 0 ? `${srtPoints.length} poses` : 'Select'}
                      </span>
                    </button>
                    {srtPoints.length > 0 && (
                      <button
                        type="button"
                        onClick={clearSrtFile}
                        aria-label="Remove staged SRT file"
                        className="p-2 rounded-xl border border-slate-200 bg-white text-slate-500 hover:text-red-600 hover:bg-red-50 cursor-pointer shrink-0"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => rfFileRef.current?.click()}
                      className={`flex-1 min-w-0 px-3 py-2 rounded-xl border text-left text-xs flex items-center justify-between transition-colors cursor-pointer ${
                        rfFileName
                          ? 'bg-[#D9F99D]/45 border-[#84CC16] text-slate-900 font-medium'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <Radio className="w-3.5 h-3.5 shrink-0" />
                        {rfFileName ? rfFileName : 'Airborne RF Scanner (.CSV / .JSON)'}
                      </span>
                      <span className="text-[10px] font-mono text-slate-500 shrink-0 ml-2">
                        {uploadedRfEntries
                          ? `${uploadedRfEntries.length} rows`
                          : `${rawLogs.length} active`}
                      </span>
                    </button>
                    {rfFileName && (
                      <button
                        type="button"
                        onClick={clearRfFile}
                        aria-label="Remove staged RF log file"
                        className="p-2 rounded-xl border border-slate-200 bg-white text-slate-500 hover:text-red-600 hover:bg-red-50 cursor-pointer shrink-0"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                {recordedTelemetryTower && (
                  <div className="flex items-center justify-between pt-1 text-[11px]">
                    <button
                      type="button"
                      onClick={handleExportRecordedSrt}
                      className="text-slate-500 hover:text-[#0078D4] flex items-center gap-1 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      Export .SRT
                    </button>
                    <button
                      type="button"
                      onClick={handleExportRecordedCsv}
                      className="text-slate-500 hover:text-[#0078D4] flex items-center gap-1 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      Export RF .CSV
                    </button>
                  </div>
                )}
              </div>

              {/* 2. Target Tower Selector (or Create New from Scan GPS) */}
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1.5">
                  Target Tower Digital Twin
                </label>
                <select
                  value={targetTowerId}
                  onChange={(e) => setTargetTowerId(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl border border-black/[0.08] bg-slate-50 text-xs font-medium text-slate-900 focus:outline-none"
                >
                  <option value="NEW_FROM_SCAN">
                    + Auto-Create New Tower from .SRT / .CSV GPS
                  </option>
                  {towers.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.code} · {t.name}
                    </option>
                  ))}
                </select>

                {targetTowerId === 'NEW_FROM_SCAN' && (
                  <div className="mt-2 p-3 rounded-xl bg-slate-50 border border-black/[0.06] grid grid-cols-2 gap-2 text-xs">
                    <input
                      value={newTowerCode}
                      onChange={(e) => setNewTowerCode(e.target.value)}
                      placeholder="Tower ID (e.g. SCAN-009)"
                      className="px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white font-mono"
                    />
                    <input
                      value={newTowerName}
                      onChange={(e) => setNewTowerName(e.target.value)}
                      placeholder="Site Name"
                      className="px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white"
                    />
                    <select
                      value={newTowerType}
                      onChange={(e) => setNewTowerType(e.target.value as StructureType)}
                      className="px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white"
                    >
                      <option value="SST 4-Leg">SST 4-Leg</option>
                      <option value="SST 3-Leg">SST 3-Leg</option>
                      <option value="Monopole">Monopole</option>
                    </select>
                    <input
                      type="number"
                      min={20}
                      max={120}
                      value={newTowerHeight}
                      onChange={(e) => setNewTowerHeight(Number(e.target.value) || 60)}
                      aria-label="Tower Height meters"
                      className="px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white font-mono"
                    />
                  </div>
                )}
              </div>

              {/* 3. Time Drift Offset & Ground Elevation Datum Sliders */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2.5">
                <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-700">Time Drift (Δt)</span>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">
                      {timeDrift >= 0 ? `+${timeDrift.toFixed(1)}` : timeDrift.toFixed(1)} s
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-5}
                    max={5}
                    step={0.1}
                    value={timeDrift}
                    onChange={(e) => setTimeDrift(Number(e.target.value))}
                    aria-label="Time Drift Offset seconds"
                    className="w-full accent-[#0078D4] cursor-pointer"
                  />
                </div>

                <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-700">Ground Datum (MSL→AGL)</span>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">
                      {datumM} m
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={60}
                    step={1}
                    value={datumM}
                    onChange={(e) => setDatumM(Number(e.target.value))}
                    aria-label="Ground Elevation Datum meters"
                    className="w-full accent-[#0078D4] cursor-pointer"
                  />
                </div>
              </div>

              {/* Selected Pipeline Node Details */}
              <div className="p-3 rounded-xl border border-black/[0.07] bg-white space-y-1">
                <p className="text-[11px] font-medium text-[#0078D4]">Selected Stage</p>
                <p className="text-xs font-semibold text-slate-900">{selectedNode.title}</p>
                <p className="text-[11px] text-slate-600 leading-relaxed">
                  {selectedNode.description}
                </p>
              </div>

              {fusionError && (
                <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700 space-y-2">
                  <p>{fusionError}</p>
                  {fusionErrorLogs.length > 0 && (
                    <div className="space-y-1.5">
                      <button
                        type="button"
                        onClick={() => setShowDiagLogs((v) => !v)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-red-800 hover:underline cursor-pointer"
                      >
                        <Terminal className="w-3 h-3" />
                        Colab Job Logs ({fusionErrorLogs.length})
                        {showDiagLogs ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                      </button>
                      {showDiagLogs && (
                        <div className="max-h-40 overflow-y-auto rounded-lg bg-slate-900 text-slate-100 p-2 font-mono text-[10px] space-y-1">
                          {fusionErrorLogs.map((entry, idx) => (
                            <div key={`${entry.timestamp}-${idx}`} className="leading-snug break-words">
                              <span className="text-slate-400">{entry.timestamp.slice(11, 19)}</span>{' '}
                              <span className={entry.level === 'ERROR' ? 'text-red-400' : entry.level === 'WARNING' ? 'text-amber-300' : 'text-lime-300'}>
                                [{entry.level}]
                              </span>{' '}
                              <span>{entry.message}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {fusionReport && (
                <div className="p-3.5 rounded-xl bg-[#D9F99D]/55 border border-[#84CC16] text-xs text-slate-900 space-y-2.5">
                  <div>
                    <p className="font-semibold">
                      3DGS + SAM 3.1 Twin Generated: {fusionReport.towerName}
                    </p>
                    <p className="text-[11px] text-slate-700 font-mono tabular-nums mt-0.5">
                      {fusionReport.splatPointCount.toLocaleString()} splats ·{' '}
                      {fusionReport.segmentedAssetCount} SAM objects ·{' '}
                      {fusionReport.verifiedAssetCount} RF verified ·{' '}
                      {fusionReport.videoFrameCount > 0
                        ? `${fusionReport.videoFrameCount} video keyframes`
                        : `${fusionReport.syncedFrameCount} orbit poses`}
                    </p>
                    {(fusionReport.samMode || fusionReport.gsplatMode || fusionReport.rustfsBucket) && (
                      <p className="text-[10px] font-mono text-slate-600 mt-0.5">
                        {fusionReport.gsplatMode || '3DGS'} · {fusionReport.samMode || 'SAM'}
                        {fusionReport.rustfsBucket ? ` · RustFS: ${fusionReport.rustfsBucket}` : ''}
                      </p>
                    )}
                    {(fusionReport.samNotice || fusionReport.gsplatNotice) && (
                      <div className="mt-1.5 space-y-1">
                        {fusionReport.gsplatNotice && fusionReport.gsplatMode === 'colmap-gsplat-cuda' && (
                          <p className="p-2 rounded-lg bg-emerald-50/90 border border-emerald-200 text-[10px] text-emerald-900 flex items-start gap-1">
                            <CheckCircle2 className="w-3 h-3 shrink-0 mt-0.5 text-emerald-700" />
                            <span>{fusionReport.gsplatNotice}</span>
                          </p>
                        )}
                        {(fusionReport.samNotice ||
                          (fusionReport.gsplatNotice && fusionReport.gsplatMode !== 'colmap-gsplat-cuda')) && (
                          <div className="p-2 rounded-lg bg-amber-50/90 border border-amber-200 text-[10px] text-amber-900 space-y-0.5">
                            {fusionReport.gsplatNotice && fusionReport.gsplatMode !== 'colmap-gsplat-cuda' && (
                              <p className="flex items-start gap-1">
                                <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5 text-amber-700" />
                                <span>{fusionReport.gsplatNotice}</span>
                              </p>
                            )}
                            {fusionReport.samNotice && (
                              <p className="flex items-start gap-1">
                                <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5 text-amber-700" />
                                <span>{fusionReport.samNotice}</span>
                              </p>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {(fusionReport.stageTimingsMs || (fusionReport.logs && fusionReport.logs.length > 0)) && (
                    <div className="space-y-1.5">
                      <button
                        type="button"
                        onClick={() => setShowDiagLogs((v) => !v)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-700 hover:text-slate-950 cursor-pointer"
                      >
                        <Terminal className="w-3 h-3" />
                        Colab Pipeline Diagnostics
                        {fusionReport.stageTimingsMs?.totalMs
                          ? ` (${(fusionReport.stageTimingsMs.totalMs / 1000).toFixed(1)}s)`
                          : ''}
                        {showDiagLogs ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                      </button>

                      {showDiagLogs && (
                        <div className="space-y-1.5">
                          {fusionReport.stageTimingsMs && (
                            <div className="grid grid-cols-2 gap-1 text-[10px] font-mono bg-white/80 rounded-lg p-2 border border-black/[0.06] text-slate-700 tabular-nums">
                              <span>Video/Flow: {fusionReport.stageTimingsMs.videoOpticalFlowMs ?? 0}ms</span>
                              <span>3DGS Opt: {fusionReport.stageTimingsMs.gaussianSplattingMs ?? 0}ms</span>
                              <span>SAM+RF: {fusionReport.stageTimingsMs.samAndRfFusionMs ?? 0}ms</span>
                              <span>Persist: {fusionReport.stageTimingsMs.persistAndStoreMs ?? 0}ms</span>
                            </div>
                          )}
                          {fusionReport.logs && fusionReport.logs.length > 0 && (
                            <div className="max-h-36 overflow-y-auto rounded-lg bg-slate-900 text-slate-100 p-2 font-mono text-[10px] space-y-1">
                              {fusionReport.logs.map((entry, idx) => (
                                <div key={`${entry.timestamp}-${idx}`} className="leading-snug break-words">
                                  <span className="text-slate-400">{entry.timestamp.slice(11, 19)}</span>{' '}
                                  <span className={entry.level === 'ERROR' ? 'text-red-400' : entry.level === 'WARNING' ? 'text-amber-300' : 'text-lime-300'}>
                                    [{entry.level}]
                                  </span>{' '}
                                  <span>{entry.message}</span>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        const t = towers.find((x) => x.id === fusionReport.towerId);
                        if (t) downloadTowerAuditCsv(t, operators, fusionReport);
                      }}
                      className="px-2.5 py-1 rounded-lg bg-white/90 hover:bg-white border border-black/[0.08] text-[11px] font-medium text-slate-800 inline-flex items-center gap-1 cursor-pointer"
                    >
                      <FileText className="w-3 h-3" />
                      Audit CSV
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const t = towers.find((x) => x.id === fusionReport.towerId);
                        if (t) {
                          printOrSaveTowerAuditReport(
                            t,
                            operators,
                            towerMedia[t.id],
                            'print',
                            fusionReport
                          );
                        }
                      }}
                      className="px-2.5 py-1 rounded-lg bg-white/90 hover:bg-white border border-black/[0.08] text-[11px] font-medium text-slate-800 inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Printer className="w-3 h-3" />
                      PDF Report
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const t = towers.find((x) => x.id === fusionReport.towerId);
                        if (t) downloadTowerSplatFile(t, towerMedia[t.id]?.splat, 'splat');
                      }}
                      className="px-2.5 py-1 rounded-lg bg-white/90 hover:bg-white border border-black/[0.08] text-[11px] font-medium text-slate-800 inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      .SPLAT
                    </button>
                  </div>

                  <button
                    type="button"
                    onClick={() =>
                      navigate('tower-twin', { towerId: fusionReport.towerId })
                    }
                    className="inline-flex items-center gap-1.5 font-semibold text-[#0078D4] hover:underline cursor-pointer"
                  >
                    Open Generated 3D Digital Twin
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </div>

            {runningStep >= 0 && uploadPct !== null && (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[10px] font-mono text-slate-600 tabular-nums">
                  <span>Media Upload Stream</span>
                  <span>{uploadPct}%</span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full bg-[#0078D4] transition-all duration-150"
                    style={{ width: `${uploadPct}%` }}
                  />
                </div>
              </div>
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleRunFusion}
                disabled={runningStep >= 0}
                className="flex-1 min-w-0 py-3 px-4 rounded-xl bg-slate-900 hover:bg-[#0078D4] disabled:bg-slate-500 text-white text-xs font-semibold flex items-center justify-center gap-2 transition-colors cursor-pointer"
              >
                <Play className="w-4 h-4 shrink-0" />
                <span className="truncate">
                  {runningStep >= 0
                    ? stageDetail || `Executing Stage ${runningStep + 1}/7...`
                    : 'Generate 3DGS + SAM 3.1 Twin'}
                </span>
              </button>

              {runningStep >= 0 && (
                <button
                  type="button"
                  onClick={handleCancelFusion}
                  title="Cancel active upload or Colab GPU job"
                  className="py-3 px-3 rounded-xl bg-red-600 hover:bg-red-700 text-white text-xs font-semibold flex items-center gap-1.5 shrink-0 transition-colors cursor-pointer"
                >
                  <XCircle className="w-4 h-4" />
                  Cancel
                </button>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
};
