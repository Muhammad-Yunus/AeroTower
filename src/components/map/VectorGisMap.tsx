/// <reference types="google.maps" />
import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AdvancedMarker,
  APILoadingStatus,
  APIProvider,
  CollisionBehavior,
  Map as GoogleMap,
  useApiLoadingStatus,
  useMap,
} from '@vis.gl/react-google-maps';
import { Layers, LocateFixed, Minus, Plus } from 'lucide-react';
import { TelcoOperator, TowerSite } from '../../types/aerotower';

interface VectorGisMapProps {
  towers: TowerSite[];
  selectedTowerId: string;
  operators: TelcoOperator[];
  onSelectTower: (towerId: string) => void;
}

const DEFAULT_CENTER = { lat: -6.205, lng: 106.825 };
const DEFAULT_ZOOM = 12;

function hasValidCoords(lat: unknown, lon: unknown): lat is number {
  return (
    typeof lat === 'number' &&
    typeof lon === 'number' &&
    Number.isFinite(lat) &&
    Number.isFinite(lon) &&
    Math.abs(lat) <= 90 &&
    Math.abs(lon) <= 180
  );
}

function escapeHtml(val: unknown): string {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function destinationPoint(
  lat: number,
  lng: number,
  bearingDeg: number,
  distanceMeters: number
): google.maps.LatLngLiteral {
  const R = 6371000;
  const brng = (bearingDeg * Math.PI) / 180;
  const lat1 = (lat * Math.PI) / 180;
  const lon1 = (lng * Math.PI) / 180;
  const angDist = distanceMeters / R;

  const lat2 = Math.asin(
    Math.sin(lat1) * Math.cos(angDist) +
      Math.cos(lat1) * Math.sin(angDist) * Math.cos(brng)
  );
  const lon2 =
    lon1 +
    Math.atan2(
      Math.sin(brng) * Math.sin(angDist) * Math.cos(lat1),
      Math.cos(angDist) - Math.sin(lat1) * Math.sin(lat2)
    );

  return {
    lat: (lat2 * 180) / Math.PI,
    lng: (lon2 * 180) / Math.PI,
  };
}

function buildSectorPath(
  lat: number,
  lng: number,
  azimuthDeg: number,
  beamwidthDeg: number,
  radiusMeters: number
): google.maps.LatLngLiteral[] {
  const pts: google.maps.LatLngLiteral[] = [{ lat, lng }];
  const start = azimuthDeg - beamwidthDeg / 2;
  const end = azimuthDeg + beamwidthDeg / 2;
  const steps = 16;
  for (let i = 0; i <= steps; i++) {
    const bearing = start + ((end - start) * i) / steps;
    pts.push(destinationPoint(lat, lng, bearing, radiusMeters));
  }
  return pts;
}

interface TowerMapOverlayProps {
  towers: TowerSite[];
  selectedTowerId: string;
  operators: TelcoOperator[];
  onSelectTower: (towerId: string) => void;
  mapTypeId: 'roadmap' | 'hybrid';
  onToggleMapType: () => void;
}

const TowerMapOverlay: React.FC<TowerMapOverlayProps> = ({
  towers,
  selectedTowerId,
  operators,
  onSelectTower,
  mapTypeId,
  onToggleMapType,
}) => {
  const map = useMap();
  const status = useApiLoadingStatus();
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  // Store imperative sector polygons, drone flight track, RSRP dots & footprint circle in refs (never useState)
  const sectorPolygonsRef = useRef<google.maps.Polygon[]>([]);
  const footprintCircleRef = useRef<google.maps.Circle | null>(null);
  const flightPathRef = useRef<google.maps.Polyline | null>(null);
  const rsrpDotsRef = useRef<google.maps.Circle[]>([]);

  const selectedTower = useMemo(
    () => towers.find((t) => t.id === selectedTowerId) || towers[0],
    [towers, selectedTowerId]
  );

  // Sort markers south-last for natural overlap depth
  const sortedTowers = useMemo(
    () =>
      [...towers]
        .filter((t) => hasValidCoords(t.lat, t.lon))
        .sort((a, b) => b.lat - a.lat),
    [towers]
  );

  // Pan smoothly to active tower
  useEffect(() => {
    if (!map || !selectedTower || !hasValidCoords(selectedTower.lat, selectedTower.lon)) return;
    map.panTo({ lat: selectedTower.lat, lng: selectedTower.lon });
  }, [map, selectedTower?.id, selectedTower?.lat, selectedTower?.lon]);

  const infoWindowRef = useRef<google.maps.InfoWindow | null>(null);

  // Draw RF Sector Cones, Physics-Based Coverage Ring & Real Drone .SRT + RF Trajectory on Map
  useEffect(() => {
    if (
      !map ||
      !selectedTower ||
      !hasValidCoords(selectedTower.lat, selectedTower.lon) ||
      typeof google === 'undefined' ||
      !google.maps
    ) {
      return;
    }

    sectorPolygonsRef.current.forEach((p) => p.setMap(null));
    sectorPolygonsRef.current = [];
    rsrpDotsRef.current.forEach((d) => {
      google.maps.event.clearInstanceListeners(d);
      d.setMap(null);
    });
    rsrpDotsRef.current = [];
    if (footprintCircleRef.current) {
      footprintCircleRef.current.setMap(null);
      footprintCircleRef.current = null;
    }
    if (flightPathRef.current) {
      flightPathRef.current.setMap(null);
      flightPathRef.current = null;
    }
    if (infoWindowRef.current) {
      infoWindowRef.current.close();
    } else {
      infoWindowRef.current = new google.maps.InfoWindow();
    }

    const sectorAssets = selectedTower.assets.filter((a) => a.type !== 'RRU');
    const polygons: google.maps.Polygon[] = [];
    let maxFootprintM = Math.max(250, selectedTower.heightMeters * 12);

    sectorAssets.forEach((asset) => {
      const op = operators.find((o) => o.id === asset.operatorId);
      const color = op?.color || '#0078D4';
      const isDish = asset.type === 'MW Dish';

      // Derive horizontal HPBW from antenna type & carrier frequency
      const freqMHz = parseInt(asset.frequencyLabel.replace(/[^0-9]/g, ''), 10) || 1800;
      const beamWidth = isDish
        ? 10
        : freqMHz <= 1000
        ? 68
        : freqMHz <= 1900
        ? 60
        : freqMHz <= 2150
        ? 56
        : 48;

      // Ground boresight impact from antenna height (m) & total downtilt (mech + elec)
      const totalTiltDeg = Math.max(1.5, (asset.mechanicalTilt || 0) + (asset.electricalTilt || 0));
      const tiltRad = (totalTiltDeg * Math.PI) / 180;
      const boresightGroundM = (asset.heightMeters || selectedTower.heightMeters) / Math.tan(tiltRad);
      const rsrpAtten = Math.min(1.25, Math.max(0.45, (asset.peakRsrp + 100) / 42));

      const outerRadiusM = isDish
        ? Math.round(Math.max(550, Math.min(2200, (asset.heightMeters || 40) * 22 * rsrpAtten)))
        : Math.round(Math.max(220, Math.min(1800, boresightGroundM * 1.15 * rsrpAtten)));

      maxFootprintM = Math.max(maxFootprintM, outerRadiusM);

      // Outer -10 dB sector footprint
      polygons.push(
        new google.maps.Polygon({
          paths: buildSectorPath(selectedTower.lat, selectedTower.lon, asset.azimuth, beamWidth, outerRadiusM),
          strokeColor: color,
          strokeOpacity: asset.auditStatus === 'Verified' ? 0.72 : 0.42,
          strokeWeight: isDish ? 1.8 : 1.2,
          fillColor: color,
          fillOpacity: isDish ? 0.14 : 0.1 + rsrpAtten * 0.08,
          clickable: false,
          map,
        })
      );

      // Inner -3 dB boresight main lobe
      if (!isDish) {
        const innerRadiusM = Math.round(outerRadiusM * 0.56);
        polygons.push(
          new google.maps.Polygon({
            paths: buildSectorPath(
              selectedTower.lat,
              selectedTower.lon,
              asset.azimuth,
              beamWidth * 0.62,
              innerRadiusM
            ),
            strokeColor: color,
            strokeOpacity: asset.auditStatus === 'Verified' ? 0.5 : 0.25,
            strokeWeight: 0.9,
            fillColor: color,
            fillOpacity: 0.16,
            clickable: false,
            map,
          })
        );
      }
    });

    sectorPolygonsRef.current = polygons;

    // Plot Drone GPS (.SRT) + RF RSRP merged flight path when telemetry frames exist
    const validFrames = selectedTower.flightFrames.filter((f) => hasValidCoords(f.lat, f.lon));
    if (validFrames.length > 1) {
      const pathCoords = validFrames.map((f) => ({ lat: f.lat, lng: f.lon }));
      flightPathRef.current = new google.maps.Polyline({
        path: pathCoords,
        strokeColor: '#0F172A',
        strokeOpacity: 0.82,
        strokeWeight: 2,
        clickable: false,
        map,
      });

      const step = Math.max(1, Math.floor(validFrames.length / 24));
      const dots: google.maps.Circle[] = [];
      for (let i = 0; i < validFrames.length; i += step) {
        const f = validFrames[i];
        const safeRsrp = Number.isFinite(f.rsrp) ? f.rsrp : -120;
        const safeAlt = Number.isFinite(f.altitudeAgl) ? f.altitudeAgl : 0;
        const rsrpColor =
          safeRsrp >= -60 ? '#10B981' : safeRsrp >= -75 ? '#0078D4' : '#F59E0B';
        const dot = new google.maps.Circle({
          center: { lat: f.lat, lng: f.lon },
          radius: 6,
          strokeColor: '#FFFFFF',
          strokeOpacity: 0.95,
          strokeWeight: 1.2,
          fillColor: rsrpColor,
          fillOpacity: 0.95,
          clickable: true,
          map,
        });
        dot.addListener('click', () => {
          if (!infoWindowRef.current) return;
          infoWindowRef.current.setPosition({ lat: f.lat, lng: f.lon });
          infoWindowRef.current.setContent(
            `<div style="font-family:system-ui,sans-serif;font-size:11px;line-height:1.45;color:#0f172a;padding:2px 4px">` +
              `<strong>${escapeHtml(f.operatorName)} · ${escapeHtml(f.rat)} ${escapeHtml(f.band)}</strong><br/>` +
              `RSRP: <b>${safeRsrp.toFixed(1)} dBm</b> · PCI ${escapeHtml(f.pci)}<br/>` +
              `Alt: ${safeAlt.toFixed(1)}m AGL · ${escapeHtml(f.scanTime)}` +
            `</div>`
          );
          infoWindowRef.current.open(map);
        });
        dots.push(dot);
      }
      rsrpDotsRef.current = dots;
    }

    footprintCircleRef.current = new google.maps.Circle({
      center: { lat: selectedTower.lat, lng: selectedTower.lon },
      radius: maxFootprintM,
      strokeColor: '#0078D4',
      strokeOpacity: 0.28,
      strokeWeight: 1,
      fillColor: '#0078D4',
      fillOpacity: 0.03,
      clickable: false,
      map,
    });

    return () => {
      sectorPolygonsRef.current.forEach((p) => p.setMap(null));
      sectorPolygonsRef.current = [];
      rsrpDotsRef.current.forEach((d) => {
        google.maps.event.clearInstanceListeners(d);
        d.setMap(null);
      });
      rsrpDotsRef.current = [];
      if (footprintCircleRef.current) {
        footprintCircleRef.current.setMap(null);
        footprintCircleRef.current = null;
      }
      if (flightPathRef.current) {
        flightPathRef.current.setMap(null);
        flightPathRef.current = null;
      }
      if (infoWindowRef.current) {
        infoWindowRef.current.close();
      }
    };
  }, [map, selectedTower, operators]);

  const getPinStyle = (tower: TowerSite, isSelected: boolean) => {
    if (isSelected) return 'bg-[#0078D4] text-white ring-4 ring-[#D9F99D]';
    if (tower.rfVerifiedProgress >= 90)
      return 'bg-white text-emerald-700 border border-emerald-500/40';
    if (tower.rfVerifiedProgress >= 85)
      return 'bg-white text-[#0078D4] border border-[#0078D4]/40';
    return 'bg-white text-amber-600 border border-amber-500/40';
  };

  return (
    <>
      {sortedTowers.map((tower, idx) => {
        const isSelected = tower.id === selectedTowerId;
        const isHovered = tower.id === hoveredId;
        const zIndex = isSelected ? 1000 : isHovered ? 999 : idx;

        return (
          <AdvancedMarker
            key={tower.id}
            position={{ lat: tower.lat, lng: tower.lon }}
            zIndex={zIndex}
            collisionBehavior={CollisionBehavior.OPTIONAL_AND_HIDES_LOWER_PRIORITY}
            onClick={() => onSelectTower(tower.id)}
          >
            <div
              className="relative flex flex-col items-center cursor-pointer"
              onMouseEnter={() => setHoveredId(tower.id)}
              onMouseLeave={() => setHoveredId(null)}
            >
              {(isSelected || isHovered) && (
                <div className="mb-2 whitespace-nowrap pointer-events-none px-3 py-1.5 rounded-full bg-white shadow-[0_6px_20px_rgba(0,0,0,0.14)] border border-black/[0.06] flex items-center gap-2">
                  <span className="text-xs font-semibold text-slate-900">
                    {tower.name}
                  </span>
                  <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                    {tower.code}
                  </span>
                </div>
              )}

              <div
                className={`w-9 h-9 rounded-full shadow-md flex items-center justify-center transition-transform ${
                  isSelected ? 'scale-110' : 'hover:scale-110'
                } ${getPinStyle(tower, isSelected)}`}
              >
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="w-4 h-4"
                >
                  <path d="M12 2v20" />
                  <path d="M8 22l4-16 4 16" />
                  <path d="M9.5 14h5" />
                  <path d="M10.5 10h3" />
                  <circle cx="12" cy="4" r="1.5" />
                </svg>
              </div>
            </div>
          </AdvancedMarker>
        );
      })}

      {/* Map Zoom, Recenter & Map Type Controls */}
      <div className="absolute right-5 top-24 z-20 flex flex-col gap-1.5 fluent-acrylic p-1.5 rounded-2xl">
        <button
          type="button"
          onClick={() => {
            if (!map) return;
            const cur = map.getZoom() ?? DEFAULT_ZOOM;
            map.setZoom(Math.min(18, cur + 1));
          }}
          title="Zoom In"
          aria-label="Zoom In"
          className="w-8 h-8 rounded-xl flex items-center justify-center text-slate-700 hover:bg-slate-900/5 cursor-pointer"
        >
          <Plus className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            if (!map) return;
            const cur = map.getZoom() ?? DEFAULT_ZOOM;
            map.setZoom(Math.max(8, cur - 1));
          }}
          title="Zoom Out"
          aria-label="Zoom Out"
          className="w-8 h-8 rounded-xl flex items-center justify-center text-slate-700 hover:bg-slate-900/5 cursor-pointer"
        >
          <Minus className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            if (!map || !selectedTower || !hasValidCoords(selectedTower.lat, selectedTower.lon)) return;
            map.panTo({ lat: selectedTower.lat, lng: selectedTower.lon });
            map.setZoom(13);
          }}
          title="Center on Selected Tower"
          aria-label="Center on Selected Tower"
          className="w-8 h-8 rounded-xl flex items-center justify-center text-slate-700 hover:bg-slate-900/5 cursor-pointer"
        >
          <LocateFixed className="w-4 h-4" />
        </button>
        <div className="h-px bg-black/[0.06] mx-1" />
        <button
          type="button"
          onClick={onToggleMapType}
          title={mapTypeId === 'roadmap' ? 'Switch to Satellite View' : 'Switch to Roadmap View'}
          aria-label="Toggle Satellite View"
          className={`w-8 h-8 rounded-xl flex items-center justify-center transition-colors cursor-pointer ${
            mapTypeId === 'hybrid'
              ? 'bg-[#D9F99D] text-slate-900'
              : 'text-slate-700 hover:bg-slate-900/5'
          }`}
        >
          <Layers className="w-4 h-4" />
        </button>
      </div>

      {/* Standard Auth / Network Failure Notice */}
      {(status === APILoadingStatus.AUTH_FAILURE || status === APILoadingStatus.FAILED) && (
        <div className="absolute top-20 right-20 z-30 max-w-sm rounded-2xl bg-white border border-red-200 shadow-lg p-4 text-xs text-slate-700">
          <p className="font-semibold text-red-700">Unable to load Google Maps</p>
          <p className="mt-1 text-slate-600">
            Please verify that <span className="font-mono">GMAPS_API_KEY</span> is valid, has Maps JavaScript API enabled, and allows this referrer.
          </p>
        </div>
      )}
    </>
  );
};

export const VectorGisMap: React.FC<VectorGisMapProps> = ({
  towers,
  selectedTowerId,
  operators,
  onSelectTower,
}) => {
  const [mapTypeId, setMapTypeId] = useState<'roadmap' | 'hybrid'>('roadmap');

  const apiKey = (import.meta.env.VITE_GMAPS_API_KEY || '').trim();
  const isKeyConfigured = Boolean(apiKey && apiKey !== 'MY_GOOGLE_MAPS_API_KEY');

  if (!isKeyConfigured) {
    return (
      <div className="relative w-full h-full bg-[#F2F4F7] flex items-center justify-center p-6">
        <div className="max-w-md rounded-2xl bg-white border border-black/[0.08] shadow-lg p-6 text-center space-y-2">
          <h2 className="text-base font-semibold text-slate-900">
            Google Maps API Key Required
          </h2>
          <p className="text-xs text-slate-600 leading-relaxed">
            Set <span className="font-mono font-medium text-slate-900">GMAPS_API_KEY</span> in your environment or AI Studio Secrets panel, then reload the preview to render the live Google Map.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full overflow-hidden">
      <APIProvider
        apiKey={apiKey}
        libraries={['marker']}
        language="en"
        region="ID"
      >
        <GoogleMap
          mapId="DEMO_MAP_ID"
          defaultCenter={DEFAULT_CENTER}
          defaultZoom={DEFAULT_ZOOM}
          mapTypeId={mapTypeId}
          colorScheme="LIGHT"
          gestureHandling="greedy"
          disableDefaultUI={true}
          internalUsageAttributionIds={['gmp_mcp_codeassist_v1_aistudio']}
          style={{ width: '100%', height: '100%' }}
        >
          <TowerMapOverlay
            towers={towers}
            selectedTowerId={selectedTowerId}
            operators={operators}
            onSelectTower={onSelectTower}
            mapTypeId={mapTypeId}
            onToggleMapType={() =>
              setMapTypeId((prev) => (prev === 'roadmap' ? 'hybrid' : 'roadmap'))
            }
          />
        </GoogleMap>
      </APIProvider>
    </div>
  );
};
