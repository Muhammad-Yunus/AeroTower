import React, { useMemo, useState } from 'react';
import { ArrowUpRight, Plus, Search, Trash2, X } from 'lucide-react';
import { useAeroTower } from '../context/AeroTowerContext';
import { StructureType, TowerSite } from '../types/aerotower';
import {
  renderDataDrivenOrbitSvg,
  renderDataDrivenRfHeatmapSvg,
  renderDataDrivenSamSvg,
  renderDataDrivenSplatSvg,
} from '../utils/previewRenderer';

const FILTERS: ('All' | StructureType)[] = ['All', 'SST 4-Leg', 'SST 3-Leg', 'Monopole'];

export const TowerManagementPage: React.FC = () => {
  const { towers, operators, navigate, addTower, deleteTower, towerMedia } = useAeroTower();
  const [search, setSearch] = useState('');
  const [structureFilter, setStructureFilter] = useState<'All' | StructureType>('All');
  const [modalOpen, setModalOpen] = useState(false);

  const [newName, setNewName] = useState('');
  const [newCode, setNewCode] = useState('');
  const [newRegion, setNewRegion] = useState('Jakarta Pusat');
  const [newType, setNewType] = useState<StructureType>('SST 4-Leg');
  const [newHeight, setNewHeight] = useState(56);
  const [newLat, setNewLat] = useState(-6.1944);
  const [newLon, setNewLon] = useState(106.8229);
  const [newDatum, setNewDatum] = useState(12);
  const [formError, setFormError] = useState<string | null>(null);

  const filteredTowers = useMemo(() => {
    const q = search.trim().toLowerCase();
    return towers.filter((t) => {
      const matchesType = structureFilter === 'All' || t.structureType === structureFilter;
      if (!matchesType) return false;
      if (!q) return true;
      const opNames = t.assets
        .map((a) => operators.find((o) => o.id === a.operatorId)?.name || '')
        .join(' ')
        .toLowerCase();
      return (
        t.name.toLowerCase().includes(q) ||
        t.code.toLowerCase().includes(q) ||
        t.region.toLowerCase().includes(q) ||
        opNames.includes(q)
      );
    });
  }, [towers, operators, search, structureFilter]);

  const handleCreateTower = (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    if (!newName.trim() || !newCode.trim()) {
      setFormError('Tower ID Code and Site Name are required.');
      return;
    }
    const latNum = Number(newLat);
    const lonNum = Number(newLon);
    const heightNum = Number(newHeight);
    const datumNum = Number(newDatum);
    if (!Number.isFinite(latNum) || latNum < -90 || latNum > 90) {
      setFormError('Latitude must be between -90 and 90 degrees.');
      return;
    }
    if (!Number.isFinite(lonNum) || lonNum < -180 || lonNum > 180) {
      setFormError('Longitude must be between -180 and 180 degrees.');
      return;
    }
    if (!Number.isFinite(heightNum) || heightNum < 12 || heightNum > 300) {
      setFormError('Tower height must be between 12m and 300m.');
      return;
    }

    const id = `tower-${Date.now()}`;
    const ringCount = Math.max(4, Math.round(heightNum / 4));
    const baseTower = {
      id,
      code: newCode.trim().toUpperCase(),
      name: newName.trim(),
      region: newRegion.trim() || 'Jakarta Pusat',
      address: `${newRegion.trim() || 'Jakarta Pusat'} Telecom Corridor`,
      lat: latNum,
      lon: lonNum,
      structureType: newType,
      heightMeters: heightNum,
      ringCount,
      groundElevationMsl: Number.isFinite(datumNum) ? datumNum : 0,
      lastAuditAt: 'Awaiting Drone Video + RF CSV Scan',
      opnameProgress: 0,
      rfVerifiedProgress: 0,
      summary: `Registered ${newType} (${heightNum}m, ${ringCount} rings) awaiting airborne 3DGS reconstruction & SAM 3.1 RF auto-segmentation.`,
      assets: [],
      flightFrames: [],
    };

    const newTower: TowerSite = {
      ...baseTower,
      thumbnailUrl: renderDataDrivenOrbitSvg(baseTower, operators),
      splatPreviewUrl: renderDataDrivenSplatSvg(baseTower, operators),
      samMaskUrl: renderDataDrivenSamSvg(baseTower, operators),
      rfHeatmapUrl: renderDataDrivenRfHeatmapSvg(baseTower),
    };

    addTower(newTower);
    setNewName('');
    setNewCode('');
    setFormError(null);
    setModalOpen(false);
    navigate('sync-pipeline', { pipelineTab: 'pipeline', towerId: newTower.id });
  };

  return (
    <div className="w-full h-full bg-[#FAFAFB] overflow-y-auto pt-20 pb-8 pl-24 pr-6 sm:pr-8">
      {/* Header & Search Bar */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-6">
        <div>
          <h1 className="text-2xl font-light tracking-tight text-slate-900">
            Tower Asset Directory
          </h1>
          <p className="text-xs text-slate-500 mt-1 tabular-nums">
            {filteredTowers.length} of {towers.length} audited telecom structures · Click any card to launch 3D Twin & SAM 3.1 Inspector
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative w-64 sm:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search Tower ID, Operator, Region..."
              className="w-full pl-10 pr-3.5 py-2 text-xs rounded-xl bg-white border border-black/[0.08] text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
            />
          </div>

          <button
            type="button"
            onClick={() => setModalOpen(true)}
            className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
          >
            <Plus className="w-3.5 h-3.5" />
            Register Tower
          </button>
        </div>
      </div>

      {/* Filter Pills */}
      <div className="flex flex-wrap items-center gap-2 mb-6">
        {FILTERS.map((filter) => {
          const active = structureFilter === filter;
          return (
            <button
              key={filter}
              type="button"
              onClick={() => setStructureFilter(filter)}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-medium transition-all cursor-pointer whitespace-nowrap ${
                active
                  ? 'bg-[#D9F99D] text-slate-900 shadow-sm'
                  : 'bg-white text-slate-600 border border-black/[0.07] hover:text-slate-900'
              }`}
            >
              {filter}
            </button>
          );
        })}
      </div>

      {/* Bento Tower Grid */}
      {filteredTowers.length === 0 ? (
        <div className="rounded-2xl bg-white border border-black/[0.08] p-12 text-center space-y-3">
          <p className="text-sm font-medium text-slate-700">
            {towers.length === 0
              ? 'No telecom towers in workspace yet.'
              : 'No towers match your filter.'}
          </p>
          {towers.length === 0 ? (
            <div className="flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => navigate('sync-pipeline', { pipelineTab: 'pipeline' })}
                className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-semibold cursor-pointer"
              >
                Upload Video + .SRT + RF .CSV
              </button>
              <button
                type="button"
                onClick={() => setModalOpen(true)}
                className="px-4 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-xs font-medium text-slate-800 cursor-pointer"
              >
                Register Tower Manually
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => {
                setSearch('');
                setStructureFilter('All');
              }}
              className="px-4 py-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-xs font-medium text-slate-800 cursor-pointer"
            >
              Clear Filters
            </button>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          {filteredTowers.map((tower) => {
            const siteOps = Array.from(new Set(tower.assets.map((a) => a.operatorId)))
              .map((id) => operators.find((o) => o.id === id))
              .filter((o): o is NonNullable<typeof o> => Boolean(o));

            const isProcessed = Boolean(
              towerMedia[tower.id]?.splat ||
                tower.splatPointCount ||
                tower.videoSourceName ||
                tower.srtSourceName ||
                tower.rfCsvSourceName
            );

            return (
              <div
                key={tower.id}
                role="button"
                tabIndex={0}
                onClick={() => navigate('tower-twin', { towerId: tower.id })}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    navigate('tower-twin', { towerId: tower.id });
                  }
                }}
                className="group text-left rounded-2xl bg-white border border-black/[0.08] shadow-[0_4px_20px_rgba(0,0,0,0.03)] hover:shadow-[0_12px_32px_rgba(0,0,0,0.08)] hover:border-[#0078D4]/40 transition-all overflow-hidden flex flex-col cursor-pointer"
              >
                {/* Drone / 3D Thumbnail */}
                <div className="relative h-40 w-full bg-slate-100 overflow-hidden">
                  <img
                    src={
                      towerMedia[tower.id]?.thumbnailUrl ||
                      (tower.thumbnailUrl?.startsWith('data:')
                        ? tower.thumbnailUrl
                        : renderDataDrivenOrbitSvg(tower, operators))
                    }
                    alt={tower.name}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                  />
                  <span
                    className={`absolute top-2.5 left-2.5 px-2 py-0.5 rounded-md text-[10px] font-semibold shadow-sm ${
                      isProcessed
                        ? 'bg-[#D9F99D] text-slate-900'
                        : 'bg-white/90 text-slate-600'
                    }`}
                  >
                    {isProcessed ? '3DGS Scanned' : 'Registered'}
                  </span>
                  <div className="absolute top-2.5 right-2.5 flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                    <button
                      type="button"
                      title="Delete Tower"
                      aria-label={`Delete ${tower.name}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteTower(tower.id);
                      }}
                      className="w-7 h-7 rounded-lg bg-white/95 text-slate-500 hover:text-red-600 flex items-center justify-center shadow-sm cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                    <div className="w-7 h-7 rounded-lg bg-white/95 text-slate-700 flex items-center justify-center shadow-sm">
                      <ArrowUpRight className="w-4 h-4" />
                    </div>
                  </div>
                </div>

                {/* Card Content */}
                <div className="p-4 flex-1 flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-slate-500 tabular-nums">
                      <span>{tower.code}</span>
                      <span>{tower.structureType}</span>
                    </div>
                    <h2 className="mt-1 text-sm font-semibold text-slate-900 truncate">
                      {tower.name}
                    </h2>
                    <p className="mt-0.5 text-xs text-slate-500 tabular-nums">
                      {tower.region} · {tower.heightMeters}m · {tower.ringCount} Rings
                    </p>

                    {/* Operators clean inline list */}
                    <div className="mt-2.5 flex flex-wrap items-center gap-x-2.5 gap-y-1">
                      {siteOps.map((op) => (
                        <span
                          key={op.id}
                          className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-700"
                        >
                          <span
                            className="w-2 h-2 rounded-full"
                            style={{ backgroundColor: op.color }}
                          />
                          {op.shortCode}
                        </span>
                      ))}
                    </div>
                  </div>

                  {/* Dual Progress Bars */}
                  <div className="pt-2.5 border-t border-black/[0.06] space-y-2">
                    <div>
                      <div className="flex items-center justify-between text-[11px] mb-1">
                        <span className="text-slate-500">3DGS Opname</span>
                        <span className="font-mono font-medium text-slate-900 tabular-nums">
                          {tower.opnameProgress}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-[#0078D4]"
                          style={{ width: `${tower.opnameProgress}%` }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex items-center justify-between text-[11px] mb-1">
                        <span className="text-slate-500">RF Verified</span>
                        <span className="font-mono font-medium text-slate-900 tabular-nums">
                          {tower.rfVerifiedProgress}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-[#84CC16]"
                          style={{ width: `${tower.rfVerifiedProgress}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Register Tower Modal */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/35 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setModalOpen(false)}
        >
          <form
            onSubmit={handleCreateTower}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md rounded-2xl bg-white border border-black/[0.08] shadow-2xl p-5 space-y-4"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-slate-900">Register New Tower Site</h2>
              <button
                type="button"
                onClick={() => {
                  setFormError(null);
                  setModalOpen(false);
                }}
                className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {formError && (
              <div className="px-3 py-2 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs">
                {formError}
              </div>
            )}

            <div className="space-y-3 text-xs">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Tower ID Code</label>
                <input
                  required
                  value={newCode}
                  onChange={(e) => setNewCode(e.target.value)}
                  placeholder="e.g. JKT-TH-088"
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Site Name</label>
                <input
                  required
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="e.g. SST Thamrin City Hub"
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Region</label>
                  <input
                    value={newRegion}
                    onChange={(e) => setNewRegion(e.target.value)}
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Height (m)</label>
                  <input
                    type="number"
                    min={24}
                    max={120}
                    value={newHeight}
                    onChange={(e) => setNewHeight(Number(e.target.value))}
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                  />
                </div>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Latitude</label>
                  <input
                    type="number"
                    step="0.000001"
                    required
                    value={newLat}
                    onChange={(e) => setNewLat(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded-xl border border-slate-200 font-mono focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Longitude</label>
                  <input
                    type="number"
                    step="0.000001"
                    required
                    value={newLon}
                    onChange={(e) => setNewLon(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded-xl border border-slate-200 font-mono focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Ground MSL (m)</label>
                  <input
                    type="number"
                    min={0}
                    max={2000}
                    value={newDatum}
                    onChange={(e) => setNewDatum(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded-xl border border-slate-200 font-mono focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                  />
                </div>
              </div>
              <div>
                <label className="block font-medium text-slate-700 mb-1">Structure Type</label>
                <select
                  value={newType}
                  onChange={(e) => setNewType(e.target.value as StructureType)}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white focus:outline-none focus:ring-2 focus:ring-[#0078D4]/30"
                >
                  <option value="SST 4-Leg">SST 4-Leg</option>
                  <option value="SST 3-Leg">SST 3-Leg</option>
                  <option value="Monopole">Monopole</option>
                </select>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="px-4 py-2 rounded-xl text-xs font-medium text-slate-600 hover:bg-slate-100 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-slate-900 hover:bg-[#0078D4] text-white cursor-pointer"
              >
                Create & Upload Scan
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
