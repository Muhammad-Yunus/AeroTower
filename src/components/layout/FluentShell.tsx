import React, { useEffect, useState } from 'react';
import {
  ArrowLeft,
  Box,
  GitMerge,
  Home,
  LayoutGrid,
  Network,
  Radio,
  RadioTower,
  RefreshCw,
  RotateCcw,
  Search,
  Trash2,
  UserCheck,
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
    // Curve fills outer top-right corner of inner content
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
    towerMedia,
    selectedTower,
    setSearchOpen,
    clearToEmptyWorkspace,
    resetDemoData,
    pipelineTab,
  } = useAeroTower();
  const [profileOpen, setProfileOpen] = useState(false);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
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
            className="pointer-events-auto text-left group focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0078D4] rounded-lg px-1"
            title="AeroTower. Home"
          >
            <span className="text-[22px] sm:text-[24px] font-bold tracking-tight text-slate-900 leading-none select-none">
              AeroTower<span className="text-[#0078D4]">.</span>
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

        {/* TOP-RIGHT INVERTED NOTCHED CUTOUT */}
        <div className="absolute top-0 right-0 z-30 pointer-events-none">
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
                onClick={() => navigate('dashboard')}
                title="Home — GIS Dashboard"
                aria-label="Home — GIS Dashboard"
                className={`w-9 h-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer ${
                  route === 'dashboard'
                    ? 'bg-[#D9F99D] text-slate-900'
                    : 'text-slate-600 hover:bg-slate-900/5 hover:text-slate-900'
                }`}
              >
                <Home className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={() => navigate('sync-pipeline', { pipelineTab: 'logs' })}
                title="Quick RF Sync & Auto-Tagging"
                aria-label="Quick RF Sync & Auto-Tagging"
                className={`w-9 h-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer ${
                  route === 'sync-pipeline' && pipelineTab === 'logs'
                    ? 'bg-[#D9F99D] text-slate-900'
                    : 'text-slate-600 hover:bg-slate-900/5 hover:text-slate-900'
                }`}
              >
                <Radio className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={() => navigate('sync-pipeline', { pipelineTab: 'pipeline' })}
                title="Visual Data-Fusion Pipeline"
                aria-label="Visual Data-Fusion Pipeline"
                className={`w-9 h-9 rounded-xl flex items-center justify-center transition-colors cursor-pointer ${
                  route === 'sync-pipeline' && pipelineTab === 'pipeline'
                    ? 'bg-[#D9F99D] text-slate-900'
                    : 'text-slate-600 hover:bg-slate-900/5 hover:text-slate-900'
                }`}
              >
                <GitMerge className="w-4 h-4" />
              </button>

              <div className="w-px h-5 bg-slate-200 mx-0.5" aria-hidden="true" />

              <button
                type="button"
                onClick={() => setSearchOpen(true)}
                title="Global Search (Ctrl+K)"
                aria-label="Global Search"
                className="w-9 h-9 rounded-xl flex items-center justify-center text-slate-600 hover:bg-slate-900/5 hover:text-slate-900 transition-colors cursor-pointer"
              >
                <Search className="w-4 h-4" />
              </button>
            </div>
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

        {/* BOTTOM-LEFT USER PROFILE AVATAR */}
        <div className="absolute bottom-4 left-4 sm:bottom-5 sm:left-5 z-30">
          <div className="relative">
            <button
              type="button"
              onClick={() => setProfileOpen((v) => !v)}
              title="RF Engineering Workspace Profile"
              aria-label="Workspace Profile"
              className={`w-10 h-10 rounded-full ${surfaceClass} p-0.5 flex items-center justify-center overflow-hidden hover:ring-2 hover:ring-[#0078D4] transition-all cursor-pointer`}
            >
              <div className="w-full h-full rounded-full bg-slate-900 text-white text-xs font-semibold flex items-center justify-center tracking-tight">
                RF
              </div>
            </button>

            {profileOpen && (
              <div
                className={`absolute bottom-12 left-0 w-72 rounded-2xl p-4 ${surfaceClass} text-left`}
              >
                <div className="flex items-center gap-3 pb-3 border-b border-black/[0.06]">
                  <div className="w-9 h-9 rounded-full bg-slate-900 text-white text-xs font-semibold flex items-center justify-center shrink-0">
                    RF
                  </div>
                  <div className="min-w-0">
                    <p className="text-sm font-semibold text-slate-900 truncate">
                      AeroTower Workspace
                    </p>
                    <p className="text-xs text-slate-500 truncate">
                      3DGS + SAM 3.1 + RF Storage
                    </p>
                  </div>
                </div>
                <div className="pt-3 space-y-2 text-xs text-slate-600">
                  <div className="flex items-center justify-between">
                    <span>Tower Sites</span>
                    <span className="font-mono font-medium text-slate-900">{towers.length}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>IndexedDB 3DGS Clouds</span>
                    <span className="font-mono font-medium text-slate-900">
                      {Object.keys(towerMedia).length}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>Active Twin</span>
                    <span className="font-mono text-slate-900">
                      {selectedTower ? selectedTower.code : 'Empty'}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      clearToEmptyWorkspace();
                      setProfileOpen(false);
                      navigate('sync-pipeline', { pipelineTab: 'pipeline' });
                    }}
                    className="mt-2 w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-900 font-medium transition-colors cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Clear Seed Data (Start Empty)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      resetDemoData();
                      setProfileOpen(false);
                    }}
                    className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 font-medium transition-colors cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Restore Sample Baseline
                  </button>
                  <button
                    type="button"
                    onClick={() => setProfileOpen(false)}
                    className="w-full flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-xl text-slate-500 hover:text-slate-800 transition-colors cursor-pointer"
                  >
                    <UserCheck className="w-3.5 h-3.5" />
                    Close
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Global Search Overlay */}
      <GlobalSearchModal />
    </div>
  );
};
