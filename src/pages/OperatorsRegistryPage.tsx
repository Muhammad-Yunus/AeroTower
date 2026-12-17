import React, { useMemo, useState } from 'react';
import { Pencil, Plus, Trash2, X } from 'lucide-react';
import { useAeroTower } from '../context/AeroTowerContext';
import { FrequencyBand, RatType, TelcoOperator } from '../types/aerotower';

export const OperatorsRegistryPage: React.FC = () => {
  const {
    operators,
    bands,
    towers,
    addOperator,
    updateOperator,
    deleteOperator,
    addBand,
    updateBand,
    deleteBand,
    mutationError,
    clearMutationError,
  } = useAeroTower();

  const [selectedOpFilter, setSelectedOpFilter] = useState<string>('all');
  const [opModal, setOpModal] = useState<TelcoOperator | null>(null);
  const [isNewOp, setIsNewOp] = useState(false);

  const [bandModal, setBandModal] = useState<FrequencyBand | null>(null);
  const [isNewBand, setIsNewBand] = useState(false);
  const [bandFormError, setBandFormError] = useState<string | null>(null);

  const operatorStats = useMemo(() => {
    const map = new Map<string, { sites: number; antennas: number }>();
    operators.forEach((op) => {
      let sites = 0;
      let antennas = 0;
      towers.forEach((t) => {
        const count = t.assets.filter((a) => a.operatorId === op.id).length;
        if (count > 0) sites++;
        antennas += count;
      });
      map.set(op.id, { sites, antennas });
    });
    return map;
  }, [operators, towers]);

  const filteredBands = useMemo(
    () =>
      selectedOpFilter === 'all'
        ? bands
        : bands.filter((b) => b.operatorId === selectedOpFilter),
    [bands, selectedOpFilter]
  );

  const openCreateOp = () => {
    setIsNewOp(true);
    setOpModal({
      id: `op-${Date.now()}`,
      name: '',
      mcc: '510',
      mnc: '',
      color: '#0078D4',
      shortCode: '',
    });
  };

  const openEditOp = (op: TelcoOperator) => {
    setIsNewOp(false);
    setOpModal({ ...op });
  };

  const saveOp = (e: React.FormEvent) => {
    e.preventDefault();
    if (!opModal || !opModal.name.trim() || !opModal.mnc.trim()) return;
    const clean: TelcoOperator = {
      ...opModal,
      shortCode:
        opModal.shortCode.trim() || opModal.name.trim().slice(0, 4).toUpperCase(),
    };
    if (isNewOp) addOperator(clean);
    else updateOperator(clean.id, clean);
    setOpModal(null);
  };

  const openCreateBand = () => {
    if (operators.length === 0) return;
    setBandFormError(null);
    setIsNewBand(true);
    setBandModal({
      id: `band-${Date.now()}`,
      operatorId: operators[0].id,
      rat: 'LTE',
      band: 'B3',
      frequencyLabel: '1800 MHz',
      arfcnMin: 1200,
      arfcnMax: 1949,
      bandwidthMhz: 20,
      spectrumOffsetPct: 35,
      spectrumWidthPct: 16,
    });
  };

  const openEditBand = (b: FrequencyBand) => {
    setBandFormError(null);
    setIsNewBand(false);
    setBandModal({ ...b });
  };

  const computeSpectrumLayout = (frequencyLabel: string, bandwidthMhz: number) => {
    const mhzMatch = frequencyLabel.match(/(\d+(?:\.\d+)?)/);
    const freqMhz = mhzMatch ? Number(mhzMatch[1]) : 1800;
    const normOffset = Math.max(4, Math.min(82, Math.round(((freqMhz - 700) / 2900) * 80)));
    const normWidth = Math.max(7, Math.min(28, Math.round((bandwidthMhz / 100) * 40 + 6)));
    return { spectrumOffsetPct: normOffset, spectrumWidthPct: normWidth };
  };

  const saveBand = (e: React.FormEvent) => {
    e.preventDefault();
    if (!bandModal || !bandModal.band.trim() || !bandModal.operatorId) return;
    if (bandModal.arfcnMin > bandModal.arfcnMax) {
      setBandFormError('ARFCN Min must be less than or equal to ARFCN Max.');
      return;
    }
    setBandFormError(null);
    const layout = computeSpectrumLayout(bandModal.frequencyLabel, bandModal.bandwidthMhz);
    const updatedBand: FrequencyBand = { ...bandModal, ...layout };
    if (isNewBand) addBand(updatedBand);
    else updateBand(updatedBand.id, updatedBand);
    setBandModal(null);
  };

  return (
    <div className="w-full h-full bg-[#FAFAFB] overflow-y-auto pt-20 pb-8 pl-24 pr-6 sm:pr-8">
      <div className="mb-6">
        <h1 className="text-2xl font-light tracking-tight text-slate-900">
          Operators & Frequency Band Registry
        </h1>
        <p className="text-xs text-slate-500 mt-1">
          MCC-MNC tenant master and EARFCN / NR-ARFCN spectrum dictionary used to decode airborne RF scanner logs
        </p>
      </div>

      {mutationError && (
        <div className="mb-4 px-4 py-2.5 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs flex items-center justify-between gap-3">
          <span>{mutationError}</span>
          <button
            type="button"
            onClick={clearMutationError}
            aria-label="Dismiss error"
            className="p-0.5 rounded hover:bg-red-100 cursor-pointer shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* TWO-COLUMN FLUENT MANAGEMENT LAYOUT */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* LEFT TABLE: TELCO OPERATORS MASTER */}
        <section className="xl:col-span-5 rounded-2xl bg-white border border-black/[0.08] shadow-[0_6px_24px_rgba(0,0,0,0.03)] overflow-hidden">
          <div className="px-5 py-4 border-b border-black/[0.06] flex items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Telco Operators Master
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                {operators.length} registered cellular carriers
              </p>
            </div>
            <button
              type="button"
              onClick={openCreateOp}
              className="px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
            >
              <Plus className="w-3.5 h-3.5" />
              Add Operator
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-slate-50 text-slate-500 border-b border-black/[0.06]">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Telco</th>
                  <th className="py-2.5 px-3 font-medium">MCC-MNC</th>
                  <th className="py-2.5 px-3 font-medium text-right">Sites</th>
                  <th className="py-2.5 px-3 font-medium text-right">Assets</th>
                  <th className="py-2.5 px-4 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/[0.05] tabular-nums">
                {operators.length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-8 px-4 text-center text-xs text-slate-500">
                      No operators registered yet. Add one manually or upload an RF scanner .CSV/.JSON to auto-discover MCC-MNC carriers.
                    </td>
                  </tr>
                )}
                {operators.map((op) => {
                  const stats = operatorStats.get(op.id) || { sites: 0, antennas: 0 };
                  const isFiltered = selectedOpFilter === op.id;
                  return (
                    <tr
                      key={op.id}
                      onClick={() =>
                        setSelectedOpFilter((cur) => (cur === op.id ? 'all' : op.id))
                      }
                      className={`transition-colors cursor-pointer ${
                        isFiltered ? 'bg-[#D9F99D]/30' : 'hover:bg-slate-50'
                      }`}
                    >
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2.5">
                          <span
                            className="w-3.5 h-3.5 rounded-full shrink-0 border border-black/10"
                            style={{ backgroundColor: op.color }}
                          />
                          <div>
                            <p className="font-semibold text-slate-900">{op.name}</p>
                            <p className="text-[11px] text-slate-500">{op.shortCode}</p>
                          </div>
                        </div>
                      </td>
                      <td className="py-3 px-3 font-mono text-slate-700">
                        {op.mcc}-{op.mnc}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-slate-800">
                        {stats.sites}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-slate-800">
                        {stats.antennas}
                      </td>
                      <td
                        className="py-3 px-4 text-right"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => openEditOp(op)}
                            title="Edit Operator"
                            className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 hover:bg-slate-100 cursor-pointer"
                          >
                            <Pencil className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => deleteOperator(op.id)}
                            title="Delete Operator"
                            className="p-1.5 rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* RIGHT TABLE: LICENSED FREQUENCY BANDS REGISTRY */}
        <section className="xl:col-span-7 rounded-2xl bg-white border border-black/[0.08] shadow-[0_6px_24px_rgba(0,0,0,0.03)] overflow-hidden">
          <div className="px-5 py-4 border-b border-black/[0.06] flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Frequency Band Spectrum Registry
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                {filteredBands.length} active LTE / 5G NR allocations
              </p>
            </div>

            <div className="flex items-center gap-2">
              <select
                value={selectedOpFilter}
                onChange={(e) => setSelectedOpFilter(e.target.value)}
                aria-label="Filter bands by operator"
                className="px-3 py-1.5 rounded-xl border border-black/[0.08] bg-slate-50 text-xs font-medium text-slate-700 focus:outline-none"
              >
                <option value="all">All Operators</option>
                {operators.map((op) => (
                  <option key={op.id} value={op.id}>
                    {op.name}
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={openCreateBand}
                disabled={operators.length === 0}
                title={
                  operators.length === 0
                    ? 'Register at least one Telco Operator before adding bands'
                    : 'Add frequency band'
                }
                className="px-3 py-1.5 rounded-xl bg-slate-900 hover:bg-[#0078D4] disabled:bg-slate-300 disabled:cursor-not-allowed text-white text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Plus className="w-3.5 h-3.5" />
                Add Band
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-slate-50 text-slate-500 border-b border-black/[0.06]">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Operator</th>
                  <th className="py-2.5 px-3 font-medium">RAT</th>
                  <th className="py-2.5 px-3 font-medium">Band</th>
                  <th className="py-2.5 px-3 font-medium">EARFCN / NR-ARFCN</th>
                  <th className="py-2.5 px-3 font-medium">BW</th>
                  <th className="py-2.5 px-3 font-medium w-36">Spectrum Occupancy</th>
                  <th className="py-2.5 px-4 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/[0.05] tabular-nums">
                {filteredBands.length === 0 && (
                  <tr>
                    <td colSpan={7} className="py-8 px-4 text-center text-xs text-slate-500">
                      {operators.length === 0
                        ? 'Register a cellular carrier on the left first, then map its EARFCN / NR-ARFCN bands here.'
                        : 'No frequency bands registered for this filter yet.'}
                    </td>
                  </tr>
                )}
                {filteredBands.map((b) => {
                  const op = operators.find((o) => o.id === b.operatorId);
                  return (
                    <tr key={b.id} className="hover:bg-slate-50 transition-colors">
                      <td className="py-3 px-4 font-medium text-slate-900 whitespace-nowrap">
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="w-2 h-2 rounded-full"
                            style={{ backgroundColor: op?.color || '#0078D4' }}
                          />
                          {op?.name || 'Unknown'}
                        </span>
                      </td>
                      <td className="py-3 px-3 font-mono text-slate-700 whitespace-nowrap">
                        {b.rat}
                      </td>
                      <td className="py-3 px-3 whitespace-nowrap">
                        <span className="font-semibold text-slate-900">{b.band}</span>
                        <span className="text-slate-500 ml-1.5">{b.frequencyLabel}</span>
                      </td>
                      <td className="py-3 px-3 font-mono text-slate-600 whitespace-nowrap">
                        {b.arfcnMin.toLocaleString()} – {b.arfcnMax.toLocaleString()}
                      </td>
                      <td className="py-3 px-3 font-mono text-slate-800 whitespace-nowrap">
                        {b.bandwidthMhz} MHz
                      </td>
                      <td className="py-3 px-3">
                        <div className="h-2.5 w-full rounded-full bg-slate-100 relative overflow-hidden">
                          <div
                            className="absolute top-0 bottom-0 rounded-full"
                            style={{
                              left: `${Math.min(82, b.spectrumOffsetPct)}%`,
                              width: `${Math.max(8, b.spectrumWidthPct)}%`,
                              backgroundColor: op?.color || '#0078D4',
                            }}
                          />
                        </div>
                      </td>
                      <td className="py-3 px-4 text-right">
                        <div className="inline-flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => openEditBand(b)}
                            title="Edit Band"
                            className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 hover:bg-slate-100 cursor-pointer"
                          >
                            <Pencil className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => deleteBand(b.id)}
                            title="Delete Band"
                            className="p-1.5 rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Operator CRUD Modal */}
      {opModal && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/35 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setOpModal(null)}
        >
          <form
            onSubmit={saveOp}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm rounded-2xl bg-white border border-black/[0.08] shadow-2xl p-5 space-y-4 text-xs"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                {isNewOp ? 'Add Telco Operator' : 'Edit Telco Operator'}
              </h3>
              <button
                type="button"
                onClick={() => setOpModal(null)}
                className="p-1 rounded-lg text-slate-400 hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-3">
              <div className="grid grid-cols-3 gap-2">
                <div className="col-span-2">
                  <label className="block font-medium text-slate-700 mb-1">Operator Name</label>
                  <input
                    required
                    value={opModal.name}
                    onChange={(e) => setOpModal({ ...opModal, name: e.target.value })}
                    placeholder="e.g. Hutchison 3"
                    className="w-full px-3 py-2 rounded-xl border border-slate-200"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Short Code</label>
                  <input
                    value={opModal.shortCode}
                    onChange={(e) => setOpModal({ ...opModal, shortCode: e.target.value })}
                    placeholder="TRI"
                    maxLength={8}
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono uppercase"
                  />
                </div>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">MCC</label>
                  <input
                    required
                    value={opModal.mcc}
                    onChange={(e) => setOpModal({ ...opModal, mcc: e.target.value })}
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">MNC</label>
                  <input
                    required
                    value={opModal.mnc}
                    onChange={(e) => setOpModal({ ...opModal, mnc: e.target.value })}
                    placeholder="89"
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Color</label>
                  <input
                    type="color"
                    value={opModal.color}
                    onChange={(e) => setOpModal({ ...opModal, color: e.target.value })}
                    className="w-full h-9 rounded-xl border border-slate-200 cursor-pointer"
                  />
                </div>
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setOpModal(null)}
                className="px-3.5 py-2 rounded-xl text-slate-600 hover:bg-slate-100 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white font-semibold cursor-pointer"
              >
                Save Operator
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Frequency Band CRUD Modal */}
      {bandModal && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/35 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setBandModal(null)}
        >
          <form
            onSubmit={saveBand}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md rounded-2xl bg-white border border-black/[0.08] shadow-2xl p-5 space-y-4 text-xs"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                {isNewBand ? 'Add Licensed Frequency Band' : 'Edit Frequency Band'}
              </h3>
              <button
                type="button"
                onClick={() => setBandModal(null)}
                className="p-1 rounded-lg text-slate-400 hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Operator</label>
                  <select
                    value={bandModal.operatorId}
                    onChange={(e) =>
                      setBandModal({ ...bandModal, operatorId: e.target.value })
                    }
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white"
                  >
                    {operators.map((op) => (
                      <option key={op.id} value={op.id}>
                        {op.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">RAT</label>
                  <select
                    value={bandModal.rat}
                    onChange={(e) =>
                      setBandModal({ ...bandModal, rat: e.target.value as RatType })
                    }
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 bg-white"
                  >
                    <option value="LTE">LTE</option>
                    <option value="5G NR">5G NR</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Band</label>
                  <input
                    required
                    value={bandModal.band}
                    onChange={(e) => setBandModal({ ...bandModal, band: e.target.value })}
                    placeholder="B40 / n40"
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Frequency</label>
                  <input
                    required
                    value={bandModal.frequencyLabel}
                    onChange={(e) =>
                      setBandModal({ ...bandModal, frequencyLabel: e.target.value })
                    }
                    placeholder="2300 MHz"
                    className="w-full px-3 py-2 rounded-xl border border-slate-200"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">BW (MHz)</label>
                  <input
                    type="number"
                    min={5}
                    max={100}
                    value={bandModal.bandwidthMhz}
                    onChange={(e) =>
                      setBandModal({
                        ...bandModal,
                        bandwidthMhz: Number(e.target.value) || 10,
                      })
                    }
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">ARFCN Min</label>
                  <input
                    type="number"
                    value={bandModal.arfcnMin}
                    onChange={(e) =>
                      setBandModal({ ...bandModal, arfcnMin: Number(e.target.value) || 0 })
                    }
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">ARFCN Max</label>
                  <input
                    type="number"
                    value={bandModal.arfcnMax}
                    onChange={(e) =>
                      setBandModal({ ...bandModal, arfcnMax: Number(e.target.value) || 0 })
                    }
                    className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono"
                  />
                </div>
              </div>

              {bandFormError && (
                <p className="text-[11px] font-medium text-red-600">{bandFormError}</p>
              )}
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setBandModal(null)}
                className="px-3.5 py-2 rounded-xl text-slate-600 hover:bg-slate-100 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-[#0078D4] text-white font-semibold cursor-pointer"
              >
                Save Band
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
