import React, { useMemo, useState } from 'react';
import { Box, Network, RadioTower, Search, X } from 'lucide-react';
import { useAeroTower } from '../../context/AeroTowerContext';

export const GlobalSearchModal: React.FC = () => {
  const { searchOpen, setSearchOpen, towers, operators, bands, navigate } = useAeroTower();
  const [query, setQuery] = useState('');

  const results = useMemo(() => {
    const q = query.trim().toLowerCase();
    const matchedTowers = towers
      .filter(
        (t) =>
          !q ||
          t.name.toLowerCase().includes(q) ||
          t.code.toLowerCase().includes(q) ||
          t.region.toLowerCase().includes(q) ||
          t.structureType.toLowerCase().includes(q)
      )
      .slice(0, 5);

    const matchedAssets = q
      ? towers
          .flatMap((t) =>
            t.assets.map((a) => ({
              asset: a,
              tower: t,
            }))
          )
          .filter(
            ({ asset }) =>
              asset.id.toLowerCase().includes(q) ||
              asset.band.toLowerCase().includes(q) ||
              String(asset.pci).includes(q) ||
              String(asset.arfcn).includes(q)
          )
          .slice(0, 4)
      : [];

    const matchedOps = operators
      .filter(
        (o) =>
          !q ||
          o.name.toLowerCase().includes(q) ||
          `${o.mcc}-${o.mnc}`.includes(q)
      )
      .slice(0, 4);

    return { matchedTowers, matchedAssets, matchedOps, bandCount: bands.length };
  }, [query, towers, operators, bands]);

  if (!searchOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-900/25 backdrop-blur-sm flex items-start justify-center pt-20 px-4"
      onClick={() => setSearchOpen(false)}
    >
      <div
        className="w-full max-w-xl rounded-2xl bg-white border border-black/[0.08] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 px-4 py-3.5 border-b border-black/[0.06]">
          <Search className="w-4 h-4 text-slate-400 shrink-0" />
          <input
            type="text"
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search Tower ID, site name, PCI, ARFCN, band, or operator..."
            className="w-full text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => setSearchOpen(false)}
            aria-label="Close search"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="max-h-[420px] overflow-y-auto p-3 space-y-4">
          {results.matchedTowers.length > 0 && (
            <div>
              <p className="px-2 pb-1.5 text-[11px] font-semibold text-slate-400">
                Tower Sites
              </p>
              <div className="space-y-1">
                {results.matchedTowers.map((tower) => (
                  <button
                    key={tower.id}
                    type="button"
                    onClick={() => {
                      navigate('tower-twin', { towerId: tower.id });
                      setSearchOpen(false);
                    }}
                    className="w-full flex items-center justify-between px-3 py-2 rounded-xl hover:bg-slate-100 text-left transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="w-8 h-8 rounded-lg bg-[#D9F99D]/60 text-slate-900 flex items-center justify-center shrink-0">
                        <RadioTower className="w-4 h-4" />
                      </div>
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-slate-900 truncate">
                          {tower.name}
                        </p>
                        <p className="text-xs text-slate-500 truncate">
                          {tower.code} · {tower.region} · {tower.structureType}
                        </p>
                      </div>
                    </div>
                    <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
                      {tower.heightMeters}m
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {results.matchedAssets.length > 0 && (
            <div>
              <p className="px-2 pb-1.5 text-[11px] font-semibold text-slate-400">
                SAM 3.1 Segmented RF Hardware
              </p>
              <div className="space-y-1">
                {results.matchedAssets.map(({ asset, tower }) => (
                  <button
                    key={asset.id}
                    type="button"
                    onClick={() => {
                      navigate('tower-twin', { towerId: tower.id, assetId: asset.id });
                      setSearchOpen(false);
                    }}
                    className="w-full flex items-center justify-between px-3 py-2 rounded-xl hover:bg-slate-100 text-left transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="w-8 h-8 rounded-lg bg-[#0078D4]/10 text-[#0078D4] flex items-center justify-center shrink-0">
                        <Box className="w-4 h-4" />
                      </div>
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-slate-900 truncate">
                          {asset.id} · {asset.type}
                        </p>
                        <p className="text-xs text-slate-500 truncate">
                          {tower.name} · {asset.rat} {asset.band} · PCI {asset.pci}
                        </p>
                      </div>
                    </div>
                    <span className="text-xs font-mono text-slate-600 tabular-nums">
                      {asset.peakRsrp} dBm
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {results.matchedOps.length > 0 && (
            <div>
              <p className="px-2 pb-1.5 text-[11px] font-semibold text-slate-400">
                Telco Operators ({results.bandCount} Licensed Bands)
              </p>
              <div className="space-y-1">
                {results.matchedOps.map((op) => (
                  <button
                    key={op.id}
                    type="button"
                    onClick={() => {
                      navigate('operators');
                      setSearchOpen(false);
                    }}
                    className="w-full flex items-center justify-between px-3 py-2 rounded-xl hover:bg-slate-100 text-left transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-3">
                      <span
                        className="w-3 h-3 rounded-full shrink-0"
                        style={{ backgroundColor: op.color }}
                      />
                      <span className="text-sm font-medium text-slate-900">
                        {op.name}
                      </span>
                    </div>
                    <span className="text-xs font-mono text-slate-500 tabular-nums flex items-center gap-1.5">
                      <Network className="w-3.5 h-3.5" />
                      {op.mcc}-{op.mnc}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {results.matchedTowers.length === 0 &&
            results.matchedAssets.length === 0 &&
            results.matchedOps.length === 0 && (
              <div className="py-8 text-center text-sm text-slate-500">
                No matching towers, assets, or operators found for "{query}".
              </div>
            )}
        </div>
      </div>
    </div>
  );
};
