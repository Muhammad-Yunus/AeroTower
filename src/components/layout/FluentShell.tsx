import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  Box,
  Cpu,
  Database,
  Download,
  KeyRound,
  LayoutGrid,
  Lock,
  Network,
  RadioTower,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  Trash2,
  Unlock,
  UserCheck,
  X,
} from 'lucide-react';
import { useAeroTower } from '../../context/AeroTowerContext';
import { AppRoute } from '../../types/aerotower';
import { GlobalSearchModal } from './GlobalSearchModal';

interface FluentShellProps {
  children: React.ReactNode;
}

const NAV_ITEMS: { id: AppRoute; label: string; icon: React.ComponentType<{ className?: string }> }[] =
  [
    { id: 'dashboard', label: 'GIS Dashboard', icon: LayoutGrid },
    { id: 'tower-twin', label: '3D Twin & SAM 3.1 Inspector', icon: Box },
    { id: 'towers', label: 'Tower Management', icon: RadioTower },
    { id: 'operators', label: 'Operators & Frequency Bands', icon: Network },
    { id: 'sync-pipeline', label: 'RF Sync & Data-Fusion Pipeline', icon: RefreshCw },
  ];

/* Smooth concave quarter-circle SVG fillet for inverted cutout corners */
const ConcaveFillet: React.FC<{
  className?: string;
  corner: 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right';
}> = ({ className = '', corner }) => {
  const paths: Record<typeof corner, string> = {
    'top-right': 'M 0 0 L 24 0 L 24 24 A 24 24 0 0 0 0 0 Z',
    'top-left': 'M 0 0 L 24 0 A 24 24 0 0 0 0 24 Z',
    'bottom-left': 'M 0 0 A 24 24 0 0 0 24 24 L 0 24 Z',
    'bottom-right': 'M 24 0 L 24 24 L 0 24 A 24 24 0 0 0 24 0 Z',
  };

  return (
    <svg
      width="24"
      height="24"
      viewBox="0 0 24 24"
      className={`pointer-events-none select-none ${className}`}
      aria-hidden="true"
    >
      <path d={paths[corner]} fill="#F3F3F3" />
    </svg>
  );
};

export const FluentShell: React.FC<FluentShellProps> = ({ children }) => {
  const {
    route,
    navigate,
    towers,
    rawLogs,
    towerMedia,
    selectedTower,
    setSearchOpen,
    pipelineConfig,
    setPipelineConfig,
    profile,
    setProfile,
    syncFromColabBackend,
    clearToEmptyWorkspace,
    exportWorkspaceBackup,
    authStatus,
    authModalOpen,
    setAuthModalOpen,
    claimWorkspacePasscode,
    loginWorkspacePasscode,
    logoutWorkspaceSession,
    storageStatus,
    refreshStorageStatus,
    colabApiToken,
    setColabApiToken,
  } = useAeroTower();

  const [profileOpen, setProfileOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [passcodeInput, setPasscodeInput] = useState('');
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [healthResult, setHealthResult] = useState<{
    status: 'idle' | 'checking' | 'ok' | 'error';
    detail: string;
  }>({ status: 'idle', detail: '' });
  const [clearingDb, setClearingDb] = useState(false);
  const [clearError, setClearError] = useState<string | null>(null);

  const topRightMenuRef = useRef<HTMLDivElement>(null);

  const initials = useMemo(() => {
    const parts = profile.displayName.trim().split(/\s+/).filter(Boolean);
    if (parts.length === 0) return 'RF';
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
  }, [profile.displayName]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSettingsOpen(false);
        setProfileOpen(false);
        setSearchOpen(true);
      } else if (e.key === 'Escape') {
        setSettingsOpen(false);
        setProfileOpen(false);
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      if (
        topRightMenuRef.current &&
        !topRightMenuRef.current.contains(e.target as Node)
      ) {
        setSettingsOpen(false);
        setProfileOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('pointerdown', onPointerDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('pointerdown', onPointerDown);
    };
  }, [setSearchOpen]);

  const isWebGlRoute = route === 'tower-twin';
  const surfaceClass = isWebGlRoute ? 'fluent-webgl-panel' : 'fluent-acrylic';

  const handleBackReset = () => {
    if (route !== 'dashboard') {
      navigate('dashboard');
    } else if (selectedTower) {
      navigate('tower-twin', { towerId: selectedTower.id });
    } else {
      navigate('sync-pipeline', { pipelineTab: 'pipeline' });
    }
  };

  const handlePingColabHealth = async () => {
    const base = (pipelineConfig.colabBackendUrl || '').trim().replace(/\/+$/, '');
    if (!base) {
      setHealthResult({
        status: 'error',
        detail: 'Enter a GPU engine URL first (e.g. /colab-gpu for integrated Colab runtime).',
      });
      return;
    }
    setHealthResult({ status: 'checking', detail: `Checking ${base}/health...` });
    try {
      const headers: Record<string, string> = {};
      if (colabApiToken.trim()) {
        headers.Authorization = `Bearer ${colabApiToken.trim()}`;
      }
      const res = await fetch(`${base}/health`, { method: 'GET', headers });
      if (!res.ok) {
        setHealthResult({ status: 'error', detail: `HTTP ${res.status} ${res.statusText}` });
        return;
      }
      const data = await res.json();
      const syncedCount = await syncFromColabBackend(base).catch(() => 0);
      setHealthResult({
        status: 'ok',
        detail: `Online · Device: ${data.device || 'CPU'} · OpenCV ${data.opencv || ''} · Synced ${syncedCount} DB towers`,
      });
    } catch (err) {
      setHealthResult({
        status: 'error',
        detail: err instanceof Error ? err.message : 'Unable to reach GPU engine.',
      });
    }
  };

  return (
    <div className="h-screen w-screen bg-[#F3F3F3] p-2.5 sm:p-4 overflow-hidden flex flex-col">
      {/* Main Rounded Viewport Container */}
      <div className="relative flex-1 w-full h-full rounded-[28px] overflow-hidden bg-white border border-black/[0.08] shadow-[0_8px_32px_rgba(0,0,0,0.06)]">
        {/* Active Page Canvas */}
        <main className="w-full h-full relative">{children}</main>

        {/* TOP-LEFT BRAND HEADER + BACK/RESET BUTTON */}
        <div className="absolute top-4 left-4 sm:top-5 sm:left-6 z-30 flex flex-col items-start gap-2.5 pointer-events-none">
          <button
            type="button"
            onClick={() => navigate('dashboard')}
            className="pointer-events-auto text-left group focus:outline-none focus-visible:ring-2 focus-visible:ring-[#84CC16] rounded-lg px-1"
            title="Aero Tower Home"
          >
            <span className="text-[22px] sm:text-[24px] font-bold tracking-tight text-slate-900 leading-none select-none">
              Aero <span className="text-[#84CC16]">Tower</span>
            </span>
          </button>

          <button
            type="button"
            onClick={handleBackReset}
            title={
              route === 'dashboard'
                ? selectedTower
                  ? `Inspect ${selectedTower.name} in 3D`
                  : 'Upload Drone Scan'
                : 'Back to GIS Dashboard'
            }
            aria-label={route === 'dashboard' ? 'Open 3D Twin' : 'Back to GIS Dashboard'}
            className={`pointer-events-auto w-10 h-10 rounded-xl ${surfaceClass} flex items-center justify-center text-slate-700 hover:text-slate-900 hover:scale-[1.03] active:scale-[0.97] transition-all cursor-pointer`}
          >
            <ArrowLeft className="w-4 h-4" />
          </button>
        </div>

        {/* TOP-RIGHT INVERTED NOTCHED CUTOUT (SEARCH + SETTINGS + PROFILE) */}
        <div ref={topRightMenuRef} className="absolute top-0 right-0 z-30 pointer-events-none">
          <div className="relative bg-[#F3F3F3] pl-3 pb-3 pt-1 pr-1 rounded-bl-[24px]">
            {/* Left Concave Corner Fillet */}
            <ConcaveFillet corner="top-right" className="absolute top-0 -left-6" />
            {/* Bottom Concave Corner Fillet */}
            <ConcaveFillet corner="top-right" className="absolute -bottom-6 right-0" />

            {/* Floating Fluent Utility Pill Bar */}
            <div
              className={`pointer-events-auto flex items-center gap-1 p-1.5 rounded-2xl ${surfaceClass}`}
            >
              <button
                type="button"
                onClick={() => {
                  setSettingsOpen(false);
                  setProfileOpen(false);
                  setSearchOpen(true);
                }}
                title="Global Search (Ctrl+K)"
                aria-label="Global Search"
                className="w-9 h-9 rounded-xl flex items-center justify-center text-slate-600 hover:bg-slate-900/5 hover:text-slate-900 transition-colors cursor-pointer"
              >
                <Search className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={() => {
                  setProfileOpen(false);
                  setSettingsOpen((v) => !v);
                }}
                title="Workspace & Engine Settings"
                aria-label="Workspace Settings"
                aria-expanded={settingsOpen}
                className={`w-9 h-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer ${
                  settingsOpen
                    ? 'bg-[#D9F99D] text-slate-900'
                    : 'text-slate-600 hover:bg-slate-900/5 hover:text-slate-900'
                }`}
              >
                <Settings className="w-4 h-4" />
              </button>

              <div className="w-px h-5 bg-slate-200 mx-0.5" aria-hidden="true" />

              <button
                type="button"
                onClick={() => {
                  setSettingsOpen(false);
                  setProfileOpen((v) => !v);
                }}
                title={`${profile.displayName} — Engineer Workspace Profile`}
                aria-label="Workspace Profile"
                aria-expanded={profileOpen}
                className={`w-9 h-9 rounded-xl flex items-center justify-center transition-all cursor-pointer ${
                  profileOpen
                    ? 'bg-[#D9F99D] ring-2 ring-[#0078D4]'
                    : 'hover:bg-slate-900/5'
                }`}
              >
                <div className="w-7 h-7 rounded-full bg-slate-900 text-white text-[11px] font-semibold flex items-center justify-center tracking-tight">
                  {initials}
                </div>
              </button>
            </div>

            {/* SETTINGS POPOVER */}
            {settingsOpen && (
              <div
                className={`pointer-events-auto absolute top-14 right-2 w-80 sm:w-96 rounded-2xl p-4 ${surfaceClass} text-left shadow-xl border border-black/[0.08] space-y-3.5 max-h-[82vh] overflow-y-auto`}
              >
                <div className="flex items-center justify-between pb-2.5 border-b border-black/[0.06]">
                  <div className="flex items-center gap-2">
                    <div className="w-8 h-8 rounded-xl bg-slate-900 text-white flex items-center justify-center">
                      <Settings className="w-4 h-4" />
                    </div>
                    <div>
                      <p className="text-sm font-semibold text-slate-900">Workspace Settings</p>
                      <p className="text-[11px] text-slate-500">
                        Engine, calibration & backup persistence
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSettingsOpen(false)}
                    aria-label="Close Settings"
                    className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                {/* Integrated GPU Engine URL */}
                <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-2.5">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                        <Cpu className="w-3.5 h-3.5 text-[#0078D4]" />
                        Integrated GPU Engine
                      </span>
                      <button
                        type="button"
                        role="switch"
                        aria-checked={Boolean(pipelineConfig.useColabBackend)}
                        onClick={() =>
                          setPipelineConfig((prev) => ({
                            ...prev,
                            useColabBackend: !prev.useColabBackend,
                          }))
                        }
                        className={`px-2.5 py-0.5 rounded-lg text-[11px] font-semibold transition-colors cursor-pointer ${
                          pipelineConfig.useColabBackend
                            ? 'bg-[#D9F99D] text-slate-900 border border-[#84CC16]'
                            : 'bg-white text-slate-600 border border-slate-200'
                        }`}
                      >
                        {pipelineConfig.useColabBackend ? 'GPU Engine ON' : 'Browser WebGL'}
                      </button>
                    </div>
                    <p className="text-[10px] leading-snug text-slate-500">
                      Runs alongside the app in Colab via <span className="font-mono">/colab-gpu</span> (or optional remote GPU URL).
                    </p>
                  </div>

                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={pipelineConfig.colabBackendUrl || ''}
                      onChange={(e) => {
                        setHealthResult({ status: 'idle', detail: '' });
                        setPipelineConfig((prev) => ({
                          ...prev,
                          colabBackendUrl: e.target.value,
                        }));
                      }}
                      placeholder="/colab-gpu (integrated) or remote URL"
                      aria-label="GPU Engine URL"
                      className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-mono text-slate-800 focus:outline-none focus:border-[#0078D4]"
                    />
                    <button
                      type="button"
                      onClick={handlePingColabHealth}
                      className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-[#0078D4] text-white text-[11px] font-medium flex items-center gap-1 shrink-0 transition-colors cursor-pointer"
                    >
                      <Activity className="w-3 h-3" />
                      Ping
                    </button>
                  </div>

                  {pipelineConfig.colabBackendUrl?.trim() && (
                    <div className="space-y-1">
                      <label className="block text-[11px] font-medium text-slate-600">
                        GPU Engine Bearer Token (Session Only)
                      </label>
                      <input
                        type="password"
                        value={colabApiToken}
                        onChange={(e) => setColabApiToken(e.target.value)}
                        placeholder="Optional COLAB_API_TOKEN"
                        aria-label="GPU Engine Bearer Token"
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-mono text-slate-800 focus:outline-none focus:border-[#0078D4]"
                      />
                    </div>
                  )}

                  {healthResult.status !== 'idle' && (
                    <p
                      className={`text-[11px] leading-snug ${
                        healthResult.status === 'ok'
                          ? 'text-emerald-700 font-medium'
                          : healthResult.status === 'error'
                          ? 'text-red-600'
                          : 'text-slate-500'
                      }`}
                    >
                      {healthResult.detail}
                    </p>
                  )}
                </div>

                {/* Object Storage & API Security */}
                <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-700 flex items-center gap-1.5">
                      <Database className="w-3.5 h-3.5 text-[#0078D4]" />
                      Media Storage
                    </span>
                    <button
                      type="button"
                      onClick={() => void refreshStorageStatus()}
                      className="text-[11px] font-mono font-medium text-slate-800 hover:text-[#0078D4] cursor-pointer"
                    >
                      {storageStatus?.backend === 'rustfs-s3'
                        ? `RustFS (${storageStatus.bucket})`
                        : 'Local Disk (data/media)'}
                    </button>
                  </div>
                  <div className="flex items-center justify-between pt-1 border-t border-black/[0.05]">
                    <span className="font-medium text-slate-700 flex items-center gap-1.5">
                      {authStatus.authRequired ? (
                        <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                      ) : (
                        <Unlock className="w-3.5 h-3.5 text-amber-600" />
                      )}
                      API Auth
                    </span>
                    {authStatus.authRequired ? (
                      authStatus.authenticated ? (
                        <button
                          type="button"
                          onClick={() => void logoutWorkspaceSession()}
                          className="text-[11px] font-medium text-slate-700 hover:text-red-600 cursor-pointer"
                        >
                          Signed In · Lock
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => {
                            setSettingsOpen(false);
                            setAuthModalOpen(true);
                          }}
                          className="text-[11px] font-semibold text-[#0078D4] hover:underline cursor-pointer"
                        >
                          Sign In Required
                        </button>
                      )
                    ) : (
                      <button
                        type="button"
                        onClick={() => {
                          setSettingsOpen(false);
                          setAuthModalOpen(true);
                        }}
                        className="text-[11px] font-semibold text-[#0078D4] hover:underline cursor-pointer"
                      >
                        Claim Passcode
                      </button>
                    )}
                  </div>
                </div>

                {/* Global Pipeline Calibration Defaults */}
                <div className="p-3 rounded-xl bg-slate-50 border border-black/[0.06] space-y-2.5">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700">Default Time Drift (Δt)</span>
                      <span className="font-mono font-semibold text-slate-900 tabular-nums">
                        {pipelineConfig.timeDriftOffsetSec >= 0
                          ? `+${pipelineConfig.timeDriftOffsetSec.toFixed(1)}`
                          : pipelineConfig.timeDriftOffsetSec.toFixed(1)}{' '}
                        s
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-5}
                      max={5}
                      step={0.1}
                      value={pipelineConfig.timeDriftOffsetSec}
                      onChange={(e) =>
                        setPipelineConfig((prev) => ({
                          ...prev,
                          timeDriftOffsetSec: Number(e.target.value),
                        }))
                      }
                      aria-label="Default Time Drift seconds"
                      className="w-full accent-[#0078D4] cursor-pointer"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700">Ground Datum (MSL→AGL)</span>
                      <span className="font-mono font-semibold text-slate-900 tabular-nums">
                        {pipelineConfig.groundElevationDatumM} m
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={60}
                      step={1}
                      value={pipelineConfig.groundElevationDatumM}
                      onChange={(e) =>
                        setPipelineConfig((prev) => ({
                          ...prev,
                          groundElevationDatumM: Number(e.target.value),
                        }))
                      }
                      aria-label="Default Ground Datum meters"
                      className="w-full accent-[#0078D4] cursor-pointer"
                    />
                  </div>
                </div>

                {/* Backend Database Actions */}
                <div className="space-y-1.5 pt-0.5 text-xs">
                  <button
                    type="button"
                    onClick={exportWorkspaceBackup}
                    className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white font-medium transition-colors cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export Workspace Backup (.JSON)
                  </button>
                  {pipelineConfig.colabBackendUrl?.trim() && (
                    <button
                      type="button"
                      onClick={() => {
                        void handlePingColabHealth();
                      }}
                      className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 font-medium transition-colors cursor-pointer"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      Sync Towers from Colab DB
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={clearingDb}
                    onClick={async () => {
                      setClearingDb(true);
                      setClearError(null);
                      try {
                        await clearToEmptyWorkspace();
                        setSettingsOpen(false);
                        navigate('sync-pipeline', { pipelineTab: 'pipeline' });
                      } catch (err) {
                        const msg =
                          err instanceof Error ? err.message : 'Failed to clear workspace database.';
                        if (/auth|401|passcode/i.test(msg)) {
                          setSettingsOpen(false);
                          setAuthModalOpen(true);
                        } else {
                          setClearError(msg);
                        }
                      } finally {
                        setClearingDb(false);
                      }
                    }}
                    className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-900 font-medium transition-colors cursor-pointer disabled:opacity-50"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    {clearingDb ? 'Clearing Database...' : 'Clear Database Records'}
                  </button>
                  {clearError && (
                    <p className="text-[11px] text-red-600 leading-snug pt-0.5">{clearError}</p>
                  )}
                </div>
              </div>
            )}

            {/* PROFILE POPOVER */}
            {profileOpen && (
              <div
                className={`pointer-events-auto absolute top-14 right-2 w-80 rounded-2xl p-4 ${surfaceClass} text-left shadow-xl border border-black/[0.08]`}
              >
                <div className="flex items-center justify-between pb-3 border-b border-black/[0.06]">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="w-9 h-9 rounded-full bg-slate-900 text-white text-xs font-semibold flex items-center justify-center shrink-0">
                      {initials}
                    </div>
                    <div className="min-w-0">
                      <p className="text-sm font-semibold text-slate-900 truncate">
                        {profile.displayName || 'RF Lead'}
                      </p>
                      <p className="text-[11px] text-slate-500 truncate">
                        {profile.roleTitle} · {profile.unitCode}
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setProfileOpen(false)}
                    aria-label="Close Profile"
                    className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                {/* Persisted Engineer Identity Inputs */}
                <div className="pt-3 space-y-2 text-xs">
                  <div>
                    <label className="block text-[11px] font-medium text-slate-500 mb-1">
                      Engineer Name
                    </label>
                    <input
                      type="text"
                      value={profile.displayName}
                      onChange={(e) =>
                        setProfile((prev) => ({ ...prev, displayName: e.target.value }))
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-slate-900 font-medium focus:outline-none focus:border-[#0078D4]"
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-[11px] font-medium text-slate-500 mb-1">
                        Role
                      </label>
                      <input
                        type="text"
                        value={profile.roleTitle}
                        onChange={(e) =>
                          setProfile((prev) => ({ ...prev, roleTitle: e.target.value }))
                        }
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-slate-800 focus:outline-none focus:border-[#0078D4]"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-slate-500 mb-1">
                        Unit Callsign
                      </label>
                      <input
                        type="text"
                        value={profile.unitCode}
                        onChange={(e) =>
                          setProfile((prev) => ({ ...prev, unitCode: e.target.value }))
                        }
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white font-mono text-slate-800 focus:outline-none focus:border-[#0078D4]"
                      />
                    </div>
                  </div>
                </div>

                {/* Live Workspace Telemetry */}
                <div className="mt-3 pt-3 border-t border-black/[0.06] space-y-1.5 text-xs text-slate-600">
                  <div className="flex items-center justify-between">
                    <span>Tower Sites</span>
                    <span className="font-mono font-medium text-slate-900">{towers.length}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>Backend .splat Media</span>
                    <span className="font-mono font-medium text-slate-900">
                      {Object.keys(towerMedia).length}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>RF Scanner Samples</span>
                    <span className="font-mono font-medium text-slate-900">{rawLogs.length}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>Active Twin</span>
                    <span className="font-mono text-slate-900">
                      {selectedTower ? selectedTower.code : 'Empty'}
                    </span>
                  </div>
                </div>

                <div className="pt-3 flex items-center gap-2 text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setProfileOpen(false);
                      navigate('sync-pipeline', { pipelineTab: 'pipeline' });
                    }}
                    className="flex-1 px-3 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white font-medium transition-colors cursor-pointer"
                  >
                    Open Fusion Pipeline
                  </button>
                  <button
                    type="button"
                    onClick={() => setProfileOpen(false)}
                    className="px-3 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium flex items-center gap-1 cursor-pointer"
                  >
                    <UserCheck className="w-3.5 h-3.5" />
                    Done
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* MIDDLE-LEFT INVERTED NOTCHED CUTOUT (VERTICAL NAVIGATION RAIL) */}
        <div className="absolute left-0 top-1/2 -translate-y-1/2 z-30 pointer-events-none">
          <div className="relative bg-[#F3F3F3] py-3 pr-3 pl-1 rounded-r-[24px]">
            {/* Top Concave Corner Fillet */}
            <ConcaveFillet corner="bottom-left" className="absolute -top-6 left-0" />
            {/* Bottom Concave Corner Fillet */}
            <ConcaveFillet corner="top-left" className="absolute -bottom-6 left-0" />

            <nav
              aria-label="Primary Navigation"
              className={`pointer-events-auto flex flex-col items-center gap-1.5 p-1.5 rounded-2xl ${surfaceClass}`}
            >
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = route === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => navigate(item.id)}
                    title={item.label}
                    aria-label={item.label}
                    aria-current={active ? 'page' : undefined}
                    className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all cursor-pointer ${
                      active
                        ? 'bg-[#D9F99D] text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:bg-slate-900/5 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="w-[18px] h-[18px]" />
                  </button>
                );
              })}
            </nav>
          </div>
        </div>
      </div>

      {/* Global Search Overlay */}
      <GlobalSearchModal />

      {/* Workspace Passcode Claim / Sign-In Modal */}
      {authModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/45 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Workspace Authentication"
        >
          <div className="w-full max-w-sm rounded-2xl bg-white border border-black/[0.08] shadow-2xl p-6 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="w-9 h-9 rounded-xl bg-slate-900 text-white flex items-center justify-center shrink-0">
                  {authStatus.authRequired ? (
                    <Lock className="w-4 h-4" />
                  ) : (
                    <KeyRound className="w-4 h-4" />
                  )}
                </div>
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    {authStatus.authRequired
                      ? 'Workspace Sign In Required'
                      : 'Protect Workspace Passcode'}
                  </h2>
                  <p className="text-[11px] text-slate-500">
                    {authStatus.authRequired
                      ? 'Enter the workspace passcode or API key to authorize backend changes.'
                      : 'Set an admin passcode (hashed with scrypt on the server) to lock API mutations.'}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setAuthModalOpen(false);
                  setAuthError(null);
                }}
                aria-label="Close Authentication Dialog"
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form
              onSubmit={async (e) => {
                e.preventDefault();
                setAuthError(null);
                setAuthSubmitting(true);
                try {
                  if (authStatus.authRequired) {
                    await loginWorkspacePasscode(passcodeInput);
                  } else {
                    await claimWorkspacePasscode(passcodeInput);
                  }
                  setPasscodeInput('');
                } catch (err) {
                  setAuthError(err instanceof Error ? err.message : 'Authentication failed');
                } finally {
                  setAuthSubmitting(false);
                }
              }}
              className="space-y-3"
            >
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">
                  {authStatus.authRequired ? 'Workspace Passcode / API Key' : 'New Admin Passcode (min 6 chars)'}
                </label>
                <input
                  type="password"
                  value={passcodeInput}
                  onChange={(e) => setPasscodeInput(e.target.value)}
                  required
                  minLength={authStatus.authRequired ? 1 : 6}
                  autoFocus
                  placeholder={authStatus.authRequired ? 'Enter passcode...' : 'Choose admin passcode...'}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white text-xs text-slate-900 focus:outline-none focus:border-[#0078D4]"
                />
              </div>

              {authError && (
                <p className="text-[11px] text-red-600 bg-red-50 border border-red-200 rounded-lg px-2.5 py-1.5">
                  {authError}
                </p>
              )}

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    setAuthModalOpen(false);
                    setAuthError(null);
                  }}
                  className="px-3.5 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={authSubmitting}
                  className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] disabled:opacity-50 text-white text-xs font-semibold cursor-pointer"
                >
                  {authSubmitting
                    ? 'Verifying...'
                    : authStatus.authRequired
                    ? 'Sign In'
                    : 'Claim & Lock API'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};
