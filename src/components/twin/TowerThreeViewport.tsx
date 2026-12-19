import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { DroneFlightFrame, TelcoOperator, TowerSite } from '../../types/aerotower';
import { generateReal3DGaussianSplat } from '../../utils/fusionEngine';
import { createDronePayloadModel, updateDroneRfScreen } from './createDronePayloadModel';

interface TowerThreeViewportProps {
  tower: TowerSite;
  operators: TelcoOperator[];
  selectedAssetId: string;
  onSelectAsset: (assetId: string) => void;
  samEnabled: boolean;
  splatVisible: boolean;
  orbitVisible: boolean;
  rfBeamsVisible: boolean;
  videoFrustumVisible: boolean;
  frameIndex: number;
  currentFramePreview?: string;
  onSelectFrame: (index: number) => void;
  uploadedSplatPoints: {
    positions: Float32Array;
    colors: Float32Array;
    scales?: Float32Array;
    quats?: Float32Array;
    opacities?: Float32Array;
  } | null;
  splatPreviewUrl?: string;
  cameraPresetTrigger: { mode: 'overview' | 'top' | 'focus' | 'drone'; seq: number };
}

interface RingTagScreen {
  ring: number;
  heightMeters: number;
  x: number;
  y: number;
  visible: boolean;
}

// Module-level reusable math helpers (zero GC inside animation loop)
const _vec3A = new THREE.Vector3();
const _vec3B = new THREE.Vector3();
const _vec3Dir = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _up = new THREE.Vector3(0, 1, 0);

const SCALE = 0.25; // 1m real = 0.25 Three.js world units (68m tower = 17 units tall)

function rsrpToColor(rsrp: number, out: THREE.Color) {
  // -45 dBm (hot red/amber) -> -72 dBm (lime/green) -> -105 dBm (cool blue)
  const norm = THREE.MathUtils.clamp((rsrp + 105) / 60, 0, 1);
  if (norm > 0.6) {
    // Lime -> Amber -> Red
    const t = (norm - 0.6) / 0.4;
    out.setRGB(0.95, 0.72 - t * 0.48, 0.14 - t * 0.06);
  } else if (norm > 0.3) {
    const t = (norm - 0.3) / 0.3;
    out.setRGB(0.15 + t * 0.7, 0.78, 0.42 - t * 0.24);
  } else {
    const t = norm / 0.3;
    out.setRGB(0.05 + t * 0.1, 0.45 + t * 0.3, 0.88 - t * 0.3);
  }
}

function createSplatTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d')!;
  const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.45, 'rgba(255,255,255,0.75)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function disposeObject3D(obj: THREE.Object3D) {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.geometry) mesh.geometry.dispose();
    if (mesh.material) {
      if (Array.isArray(mesh.material)) {
        mesh.material.forEach((m) => m.dispose());
      } else {
        mesh.material.dispose();
      }
    }
  });
}

export const TowerThreeViewport: React.FC<TowerThreeViewportProps> = ({
  tower,
  operators,
  selectedAssetId,
  onSelectAsset,
  samEnabled,
  splatVisible,
  orbitVisible,
  rfBeamsVisible,
  videoFrustumVisible,
  frameIndex,
  currentFramePreview,
  onSelectFrame,
  uploadedSplatPoints,
  splatPreviewUrl,
  cameraPresetTrigger,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [ringTags, setRingTags] = useState<RingTagScreen[]>([]);
  const [webglError, setWebglError] = useState(false);

  // Refs synced to latest props so Three.js scene stays alive without teardown
  const callbacksRef = useRef({ onSelectAsset, onSelectFrame });
  callbacksRef.current = { onSelectAsset, onSelectFrame };

  const stateRef = useRef({
    tower,
    operators,
    selectedAssetId,
    samEnabled,
    splatVisible,
    orbitVisible,
    rfBeamsVisible,
    videoFrustumVisible,
    frameIndex,
    currentFramePreview,
    uploadedSplatPoints,
  });
  stateRef.current = {
    tower,
    operators,
    selectedAssetId,
    samEnabled,
    splatVisible,
    orbitVisible,
    rfBeamsVisible,
    videoFrustumVisible,
    frameIndex,
    currentFramePreview,
    uploadedSplatPoints,
  };

  // Internal scene handles
  const sceneHandlesRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    towerGroup: THREE.Group;
    splatGroup: THREE.Group;
    orbitGroup: THREE.Group;
    rfBeamsGroup: THREE.Group;
    frustumGroup: THREE.Group;
    droneGroup: THREE.Group;
    rotors: THREE.Object3D[];
    laserOriginLocal: THREE.Vector3;
    laserMesh: THREE.Mesh;
    targetReticle: THREE.Mesh;
    assetEntries: Map<
      string,
      {
        worldPos: THREE.Vector3;
        bbox: THREE.LineSegments;
        hitMesh: THREE.Mesh;
        beamMat?: THREE.MeshBasicMaterial;
        beamEdgeMat?: THREE.LineBasicMaterial;
        baseBeamOpacity: number;
        accentColor: number;
      }
    >;
    ringAnchors: { ring: number; heightMeters: number; pos: THREE.Vector3 }[];
    hitMeshes: THREE.Object3D[];
    waypointMeshes: THREE.Object3D[];
    camAnim: { active: boolean; pos: THREE.Vector3; target: THREE.Vector3 };
    requestRender: () => void;
    rebuildTower: () => void;
    rebuildSplat: () => void;
    updateDynamicFrame: () => void;
  } | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // 1. Software WebGL Guard
    const isSoftwareGl = (() => {
      try {
        const probe = document.createElement('canvas').getContext('webgl2');
        if (!probe) return true;
        const ext = probe.getExtension('WEBGL_debug_renderer_info');
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : probe.RENDERER;
        const gpu = String(probe.getParameter(param));
        probe.getExtension('WEBGL_lose_context')?.loseContext();
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        return true;
      }
    })();

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglError(true);
      return;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const width = container.clientWidth || 900;
    const height = container.clientHeight || 600;
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      disposed = true;
      window.clearTimeout(frameId);
      cancelAnimationFrame(frameId);
      setWebglError(true);
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);

    // 2. Scene, Camera, Fog & Studio Environment
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf4f6f9);
    scene.fog = new THREE.FogExp2(0xf4f6f9, 0.0085);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmremGenerator.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    roomEnv.dispose();
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 250);
    camera.position.set(14.5, 13.5, 16.5);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 1.2;
    controls.maxDistance = 48;
    controls.target.set(0, 10, 0);

    // 3. 3-Point Studio Lighting + Contact Grounding
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x94a3b8, 0.9);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.8);
    keyLight.position.set(18, 32, 16);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 2;
    keyLight.shadow.camera.far = 70;
    keyLight.shadow.camera.left = -16;
    keyLight.shadow.camera.right = 16;
    keyLight.shadow.camera.top = 24;
    keyLight.shadow.camera.bottom = -4;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.75);
    rimLight.position.set(-16, 18, -14);
    scene.add(rimLight);

    // Ground platform & engineering grid
    const groundMat = new THREE.MeshStandardMaterial({
      color: 0xeef2f6,
      roughness: 0.92,
      metalness: 0.02,
    });
    const ground = new THREE.Mesh(new THREE.CircleGeometry(65, 64), groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);

    const gridHelper = new THREE.GridHelper(48, 32, 0xcbd5e1, 0xe2e8f0);
    gridHelper.position.y = 0.015;
    scene.add(gridHelper);

    // Soft radial contact shadow under tower pad
    const contactCanvas = document.createElement('canvas');
    contactCanvas.width = 128;
    contactCanvas.height = 128;
    const cctx = contactCanvas.getContext('2d')!;
    const cgrad = cctx.createRadialGradient(64, 64, 6, 64, 64, 62);
    cgrad.addColorStop(0, 'rgba(15, 23, 42, 0.35)');
    cgrad.addColorStop(1, 'rgba(15, 23, 42, 0)');
    cctx.fillStyle = cgrad;
    cctx.fillRect(0, 0, 128, 128);
    const contactTex = new THREE.CanvasTexture(contactCanvas);
    contactTex.colorSpace = THREE.SRGBColorSpace;
    const contactPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(7.5, 7.5),
      new THREE.MeshBasicMaterial({
        map: contactTex,
        transparent: true,
        depthWrite: false,
      })
    );
    contactPlane.rotation.x = -Math.PI / 2;
    contactPlane.position.y = 0.025;
    scene.add(contactPlane);

    // 4. Groups for Modular Rebuilds
    const towerGroup = new THREE.Group();
    const splatGroup = new THREE.Group();
    const orbitGroup = new THREE.Group();
    const rfBeamsGroup = new THREE.Group();
    const frustumGroup = new THREE.Group();
    scene.add(towerGroup, splatGroup, orbitGroup, rfBeamsGroup, frustumGroup);

    // 4b. 3D Drone Camera Frustum + Projected Video Frame Plane (oriented along +Z in local frustum space)
    const videoCanvas = document.createElement('canvas');
    videoCanvas.width = 320;
    videoCanvas.height = 180;
    const videoCtx = videoCanvas.getContext('2d')!;
    const videoTex = new THREE.CanvasTexture(videoCanvas);
    videoTex.colorSpace = THREE.SRGBColorSpace;
    let lastLoadedPreviewUrl = '';
    let previewLoadSeq = 0;
    let disposed = false;

    const drawHudPlaceholderFrame = (frame?: DroneFlightFrame) => {
      videoCtx.fillStyle = '#091526';
      videoCtx.fillRect(0, 0, 320, 180);
      videoCtx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
      videoCtx.lineWidth = 1;
      for (let gx = 40; gx < 320; gx += 40) {
        videoCtx.beginPath();
        videoCtx.moveTo(gx, 0);
        videoCtx.lineTo(gx, 180);
        videoCtx.stroke();
      }
      for (let gy = 30; gy < 180; gy += 30) {
        videoCtx.beginPath();
        videoCtx.moveTo(0, gy);
        videoCtx.lineTo(320, gy);
        videoCtx.stroke();
      }
      videoCtx.strokeStyle = '#84cc16';
      videoCtx.lineWidth = 2;
      videoCtx.strokeRect(18, 18, 284, 144);
      videoCtx.fillStyle = '#d9f99d';
      videoCtx.font = 'bold 13px monospace';
      videoCtx.fillText('DRONE CAM POSE · NO VIDEO BITMAP', 26, 44);
      videoCtx.fillStyle = '#e2e8f0';
      videoCtx.font = '12px monospace';
      if (frame) {
        if (frame.rfMatched === false) {
          videoCtx.fillStyle = '#38bdf8';
          videoCtx.fillText('NO RF LOCK · TELEMETRY POSE ONLY', 26, 76);
          videoCtx.fillStyle = '#e2e8f0';
          videoCtx.fillText('PCI -- · ARFCN -- · NO RF CSV MATCH', 26, 98);
        } else {
          videoCtx.fillText(`${frame.operatorName} · ${frame.rat} ${frame.band}`, 26, 76);
          videoCtx.fillText(`PCI ${frame.pci} · RSRP ${frame.rsrp.toFixed(1)} dBm`, 26, 98);
        }
        videoCtx.fillText(
          `ALT ${frame.altitudeAgl.toFixed(1)}m · ORBIT ${frame.orbitAngleDeg.toFixed(0)}°`,
          26,
          120
        );
        videoCtx.fillStyle = '#38bdf8';
        videoCtx.fillText(
          `GIMBAL YAW ${frame.gimbalYawDeg !== undefined ? `${frame.gimbalYawDeg.toFixed(1)}°` : 'TRACK'}`,
          26,
          144
        );
      }
      videoTex.needsUpdate = true;
    };

    const frustumDepth = 2.2;
    const frustumHalfW = 1.12;
    const frustumHalfH = 0.63;
    const frustumPts = new Float32Array([
      0, 0, 0, -frustumHalfW, frustumHalfH, frustumDepth,
      0, 0, 0, frustumHalfW, frustumHalfH, frustumDepth,
      0, 0, 0, frustumHalfW, -frustumHalfH, frustumDepth,
      0, 0, 0, -frustumHalfW, -frustumHalfH, frustumDepth,
      -frustumHalfW, frustumHalfH, frustumDepth, frustumHalfW, frustumHalfH, frustumDepth,
      frustumHalfW, frustumHalfH, frustumDepth, frustumHalfW, -frustumHalfH, frustumDepth,
      frustumHalfW, -frustumHalfH, frustumDepth, -frustumHalfW, -frustumHalfH, frustumDepth,
      -frustumHalfW, -frustumHalfH, frustumDepth, -frustumHalfW, frustumHalfH, frustumDepth,
    ]);
    const frustumLinesGeom = new THREE.BufferGeometry();
    frustumLinesGeom.setAttribute('position', new THREE.BufferAttribute(frustumPts, 3));
    const frustumLines = new THREE.LineSegments(
      frustumLinesGeom,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 })
    );
    frustumGroup.add(frustumLines);

    const videoPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(frustumHalfW * 2, frustumHalfH * 2),
      new THREE.MeshBasicMaterial({
        map: videoTex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.88,
        depthWrite: false,
      })
    );
    videoPlane.position.z = frustumDepth;
    // Flip horizontal orientation so projected video faces outward from drone lens naturally
    videoPlane.scale.x = -1;
    frustumGroup.add(videoPlane);

    // 5. Composite Industrial Inspection Drone + Slung Handheld RF Scanner Payload
    const droneModel = createDronePayloadModel(renderer.capabilities.getMaxAnisotropy());
    const droneGroup = droneModel.root;
    const rotors = droneModel.rotors;

    const droneHitMesh = new THREE.Mesh(
      new THREE.BoxGeometry(1.5, 0.85, 1.5),
      new THREE.MeshBasicMaterial({ visible: false })
    );
    droneHitMesh.userData.isDrone = true;
    droneGroup.add(droneHitMesh);
    scene.add(droneGroup);

    // 6. Boresight Laser Raycast Cylinder & Target Reticle
    const laserMat = new THREE.MeshBasicMaterial({
      color: 0x0078d4,
      transparent: true,
      opacity: 0.72,
    });
    const laserGeom = new THREE.CylinderGeometry(0.022, 0.045, 1, 10);
    const laserMesh = new THREE.Mesh(laserGeom, laserMat);
    scene.add(laserMesh);

    const reticleMat = new THREE.MeshBasicMaterial({
      color: 0x84cc16,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
    });
    const targetReticle = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.3, 24), reticleMat);
    scene.add(targetReticle);

    const splatTexture = createSplatTexture();
    const assetEntries = new Map<
      string,
      {
        worldPos: THREE.Vector3;
        bbox: THREE.LineSegments;
        hitMesh: THREE.Mesh;
        beamMat?: THREE.MeshBasicMaterial;
        beamEdgeMat?: THREE.LineBasicMaterial;
        baseBeamOpacity: number;
        accentColor: number;
      }
    >();
    let ringAnchors: { ring: number; heightMeters: number; pos: THREE.Vector3 }[] = [];
    let hitMeshes: THREE.Object3D[] = [];
    let waypointMeshes: THREE.Object3D[] = [];

    const camAnim = {
      active: false,
      pos: camera.position.clone(),
      target: controls.target.clone(),
    };

    controls.addEventListener('start', () => {
      camAnim.active = false;
    });

    // Rebuild Parametric Tower + Assets + Flight Trajectory
    const rebuildTower = () => {
      const { tower: curTower, operators: curOps } = stateRef.current;

      // Clear previous geometries cleanly
      while (towerGroup.children.length > 0) {
        const child = towerGroup.children[0];
        towerGroup.remove(child);
        disposeObject3D(child);
      }
      while (orbitGroup.children.length > 0) {
        const child = orbitGroup.children[0];
        orbitGroup.remove(child);
        disposeObject3D(child);
      }
      while (rfBeamsGroup.children.length > 0) {
        const child = rfBeamsGroup.children[0];
        rfBeamsGroup.remove(child);
        disposeObject3D(child);
      }
      assetEntries.clear();
      ringAnchors = [];
      hitMeshes = [];
      waypointMeshes = [];

      const totalH = curTower.heightMeters * SCALE;
      const steelMat = new THREE.MeshStandardMaterial({
        color: 0x94a3b8,
        roughness: 0.36,
        metalness: 0.78,
      });
      const darkSteelMat = new THREE.MeshStandardMaterial({
        color: 0x475569,
        roughness: 0.52,
        metalness: 0.68,
      });
      const concreteMat = new THREE.MeshStandardMaterial({
        color: 0xdbe1e8,
        roughness: 0.88,
        metalness: 0.05,
      });

      // Foundation pad
      const pad = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.32, 3.2), concreteMat);
      pad.position.y = 0.16;
      pad.castShadow = true;
      pad.receiveShadow = true;
      towerGroup.add(pad);

      const baseRadius = curTower.structureType === 'Monopole' ? 0.55 : 1.35;
      const topRadius = curTower.structureType === 'Monopole' ? 0.24 : 0.48;

      if (curTower.structureType === 'Monopole') {
        // Tapered tubular steel monopole
        const pole = new THREE.Mesh(
          new THREE.CylinderGeometry(topRadius, baseRadius, totalH, 24),
          steelMat
        );
        pole.position.y = totalH / 2 + 0.3;
        pole.castShadow = true;
        towerGroup.add(pole);
      } else {
        const legCount = curTower.structureType === 'SST 3-Leg' ? 3 : 4;
        const legAngles = Array.from(
          { length: legCount },
          (_, i) => (i * Math.PI * 2) / legCount + (legCount === 4 ? Math.PI / 4 : 0)
        );

        // Main corner legs
        const legCoords: { base: THREE.Vector3; top: THREE.Vector3 }[] = [];
        legAngles.forEach((ang) => {
          const base = new THREE.Vector3(
            Math.cos(ang) * baseRadius,
            0.3,
            Math.sin(ang) * baseRadius
          );
          const top = new THREE.Vector3(
            Math.cos(ang) * topRadius,
            totalH + 0.3,
            Math.sin(ang) * topRadius
          );
          legCoords.push({ base, top });

          const len = base.distanceTo(top);
          const legMesh = new THREE.Mesh(
            new THREE.CylinderGeometry(0.055, 0.085, len, 8),
            steelMat
          );
          legMesh.position.copy(base).add(top).multiplyScalar(0.5);
          _vec3Dir.copy(top).sub(base).normalize();
          legMesh.quaternion.setFromUnitVectors(_up, _vec3Dir);
          legMesh.castShadow = true;
          towerGroup.add(legMesh);
        });

        // Diagonal cross-bracing via InstancedMesh for performance
        const rings = curTower.ringCount;
        const braceCount = rings * legCount * 2;
        const braceGeom = new THREE.CylinderGeometry(0.022, 0.022, 1, 6);
        const braceInst = new THREE.InstancedMesh(braceGeom, darkSteelMat, braceCount);
        const dummy = new THREE.Object3D();
        let bIdx = 0;

        for (let r = 0; r < rings; r++) {
          const t0 = r / rings;
          const t1 = (r + 1) / rings;
          for (let l = 0; l < legCount; l++) {
            const nextL = (l + 1) % legCount;
            const p00 = new THREE.Vector3().lerpVectors(legCoords[l].base, legCoords[l].top, t0);
            const p01 = new THREE.Vector3().lerpVectors(
              legCoords[nextL].base,
              legCoords[nextL].top,
              t0
            );
            const p10 = new THREE.Vector3().lerpVectors(legCoords[l].base, legCoords[l].top, t1);
            const p11 = new THREE.Vector3().lerpVectors(
              legCoords[nextL].base,
              legCoords[nextL].top,
              t1
            );

            // Diagonal 1: p00 -> p11
            const len1 = p00.distanceTo(p11);
            dummy.position.copy(p00).add(p11).multiplyScalar(0.5);
            _vec3Dir.copy(p11).sub(p00).normalize();
            dummy.quaternion.setFromUnitVectors(_up, _vec3Dir);
            dummy.scale.set(1, len1, 1);
            dummy.updateMatrix();
            braceInst.setMatrixAt(bIdx++, dummy.matrix);

            // Diagonal 2: p01 -> p10
            const len2 = p01.distanceTo(p10);
            dummy.position.copy(p01).add(p10).multiplyScalar(0.5);
            _vec3Dir.copy(p10).sub(p01).normalize();
            dummy.quaternion.setFromUnitVectors(_up, _vec3Dir);
            dummy.scale.set(1, len2, 1);
            dummy.updateMatrix();
            braceInst.setMatrixAt(bIdx++, dummy.matrix);
          }
        }
        braceInst.instanceMatrix.needsUpdate = true;
        braceInst.computeBoundingSphere();
        towerGroup.add(braceInst);

        // Coaxial vertical cable ladder
        const ladder = new THREE.Mesh(
          new THREE.BoxGeometry(0.18, totalH * 0.94, 0.08),
          darkSteelMat
        );
        ladder.position.set(0, totalH * 0.48 + 0.3, 0);
        towerGroup.add(ladder);
      }

      // Horizontal Mounting Rings at Asset Elevations
      const uniqueRings = Array.from(
        new Map(curTower.assets.map((a) => [a.ringNumber, a.heightMeters])).entries()
      ).sort((a, b) => b[1] - a[1]);

      uniqueRings.forEach(([ringNum, heightM]) => {
        const y = heightM * SCALE;
        const frac = THREE.MathUtils.clamp(heightM / curTower.heightMeters, 0, 1);
        const rad = THREE.MathUtils.lerp(baseRadius, topRadius, frac) + 0.36;
        const ringCollar = new THREE.Mesh(
          new THREE.TorusGeometry(rad, 0.042, 8, 28),
          darkSteelMat
        );
        ringCollar.rotation.x = Math.PI / 2;
        ringCollar.position.y = y;
        towerGroup.add(ringCollar);

        ringAnchors.push({
          ring: ringNum,
          heightMeters: heightM,
          pos: new THREE.Vector3(rad + 0.65, y, 0),
        });
      });

      // Top Lightning Rod + Aviation Obstruction Beacon
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.035, 1.4, 8), steelMat);
      rod.position.y = totalH + 1.0;
      towerGroup.add(rod);

      const beacon = new THREE.Mesh(
        new THREE.SphereGeometry(0.09, 12, 12),
        new THREE.MeshStandardMaterial({
          color: 0xef4444,
          emissive: 0xdc2626,
          emissiveIntensity: 0.9,
        })
      );
      beacon.position.y = totalH + 1.7;
      towerGroup.add(beacon);

      // SAM 3.1 Segmented Hardware Assets
      const panelMat = new THREE.MeshStandardMaterial({
        color: 0xf8fafc,
        roughness: 0.38,
        metalness: 0.12,
      });
      const rruMat = new THREE.MeshStandardMaterial({
        color: 0x64748b,
        roughness: 0.45,
        metalness: 0.72,
      });
      const dishMat = new THREE.MeshPhysicalMaterial({
        color: 0xf1f5f9,
        roughness: 0.28,
        metalness: 0.18,
        clearcoat: 0.4,
      });

      curTower.assets.forEach((asset) => {
        const op = curOps.find((o) => o.id === asset.operatorId);
        const accentColor = op ? parseInt(op.color.replace('#', ''), 16) : 0x0078d4;
        const y = asset.heightMeters * SCALE;
        const mountRad = (asset.radialOffset || 1.8) * SCALE * 1.45;
        const mountAngle = THREE.MathUtils.degToRad(asset.mountAngleDeg);

        const assetGroup = new THREE.Group();
        const wx = Math.sin(mountAngle) * mountRad;
        const wz = Math.cos(mountAngle) * mountRad;
        assetGroup.position.set(wx, y, wz);
        assetGroup.rotation.y = THREE.MathUtils.degToRad(asset.azimuth);

        // Mounting strut back to ring
        const strut = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, 0.48), darkSteelMat);
        strut.position.z = -0.24;
        assetGroup.add(strut);

        let boxSize = new THREE.Vector3(0.32, 0.85, 0.22);

        if (asset.type === 'Sectoral Antenna') {
          const panel = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.78, 0.12), panelMat);
          panel.rotation.x = THREE.MathUtils.degToRad(asset.mechanicalTilt);
          panel.castShadow = true;
          assetGroup.add(panel);

          const backPlate = new THREE.Mesh(
            new THREE.BoxGeometry(0.18, 0.64, 0.04),
            darkSteelMat
          );
          backPlate.position.z = -0.08;
          backPlate.rotation.x = THREE.MathUtils.degToRad(asset.mechanicalTilt);
          assetGroup.add(backPlate);
          boxSize.set(0.34, 0.88, 0.24);
        } else if (asset.type === 'RRU') {
          const rruBody = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.34, 0.16), rruMat);
          rruBody.castShadow = true;
          assetGroup.add(rruBody);
          const heatsink = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.26, 0.04), darkSteelMat);
          heatsink.position.z = -0.09;
          assetGroup.add(heatsink);
          boxSize.set(0.32, 0.42, 0.26);
        } else {
          // MW Parabolic Dish
          const dish = new THREE.Mesh(
            new THREE.CylinderGeometry(0.34, 0.08, 0.18, 24),
            dishMat
          );
          dish.rotation.x = Math.PI / 2;
          dish.castShadow = true;
          assetGroup.add(dish);

          const rim = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.025, 8, 24), darkSteelMat);
          rim.position.z = 0.08;
          assetGroup.add(rim);

          const feedHorn = new THREE.Mesh(
            new THREE.CylinderGeometry(0.02, 0.04, 0.18, 8),
            darkSteelMat
          );
          feedHorn.rotation.x = Math.PI / 2;
          feedHorn.position.z = 0.16;
          assetGroup.add(feedHorn);
          boxSize.set(0.76, 0.76, 0.38);
        }

        // SAM 3.1 3D Oriented Bounding Box Wireframe
        const boxGeom = new THREE.BoxGeometry(boxSize.x, boxSize.y, boxSize.z);
        const edges = new THREE.EdgesGeometry(boxGeom);
        boxGeom.dispose();
        const bboxMat = new THREE.LineBasicMaterial({
          color: accentColor,
          transparent: true,
          opacity: 0.85,
        });
        const bbox = new THREE.LineSegments(edges, bboxMat);
        assetGroup.add(bbox);

        // Invisible proxy hit mesh for crisp Raycasting
        const hitMesh = new THREE.Mesh(
          new THREE.BoxGeometry(boxSize.x * 1.35, boxSize.y * 1.25, boxSize.z * 1.6),
          new THREE.MeshBasicMaterial({ visible: false })
        );
        hitMesh.userData.assetId = asset.id;
        assetGroup.add(hitMesh);
        hitMeshes.push(hitMesh);

        assetGroup.userData.isAssetGroup = true;
        towerGroup.add(assetGroup);

        // 3D RF Radiation Beam Cone / Sectoral Lobe oriented by azimuth, total tilt & peakRsrp
        let beamMat: THREE.MeshBasicMaterial | undefined;
        let beamEdgeMat: THREE.LineBasicMaterial | undefined;
        let baseBeamOpacity = 0.14;

        if (asset.type !== 'RRU') {
          const rsrpNorm = THREE.MathUtils.clamp((asset.peakRsrp + 95) / 48, 0.25, 1.0);
          const beamLen = asset.type === 'MW Dish' ? 4.4 : 2.6 + rsrpNorm * 2.2;
          const beamRadius = asset.type === 'MW Dish' ? 0.32 : 1.05 + rsrpNorm * 0.55;
          baseBeamOpacity = asset.type === 'MW Dish' ? 0.18 : 0.12 + rsrpNorm * 0.08;

          const beamHolder = new THREE.Group();
          beamHolder.position.set(wx, y, wz);
          beamHolder.rotation.y = THREE.MathUtils.degToRad(asset.azimuth);
          const totalTiltDeg = asset.mechanicalTilt + asset.electricalTilt;
          beamHolder.rotation.x = THREE.MathUtils.degToRad(totalTiltDeg);

          // Tip of cone sits inside antenna radome (z = 0.08), cone expands outward along +Z
          const coneGeom = new THREE.ConeGeometry(beamRadius, beamLen, 20, 1, true);
          coneGeom.rotateX(-Math.PI / 2);
          coneGeom.translate(0, 0, beamLen / 2 + 0.08);
          beamMat = new THREE.MeshBasicMaterial({
            color: accentColor,
            transparent: true,
            opacity: baseBeamOpacity,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
          const coneMesh = new THREE.Mesh(coneGeom, beamMat);
          beamHolder.add(coneMesh);

          const ringGeom = new THREE.RingGeometry(beamRadius * 0.96, beamRadius, 24);
          ringGeom.translate(0, 0, beamLen + 0.08);
          beamEdgeMat = new THREE.LineBasicMaterial({
            color: accentColor,
            transparent: true,
            opacity: Math.min(0.8, baseBeamOpacity * 3.0),
          });
          const edgeLoop = new THREE.LineLoop(
            new THREE.EdgesGeometry(ringGeom),
            beamEdgeMat
          );
          ringGeom.dispose();
          beamHolder.add(edgeLoop);

          rfBeamsGroup.add(beamHolder);
        }

        assetEntries.set(asset.id, {
          worldPos: new THREE.Vector3(wx, y, wz),
          bbox,
          hitMesh,
          beamMat,
          beamEdgeMat,
          baseBeamOpacity,
          accentColor,
        });
      });

      // 3D Orbital Drone Trajectory Path + Dense Volumetric RSRP Heatmap Trail
      const frames = curTower.flightFrames;
      if (frames.length > 0) {
        const curvePts: THREE.Vector3[] = [];
        const colorsArr: number[] = [];
        const c = new THREE.Color();

        frames.forEach((f, idx) => {
          const rad = THREE.MathUtils.degToRad(f.orbitAngleDeg);
          const r = f.orbitRadiusM * SCALE;
          const pt = new THREE.Vector3(Math.sin(rad) * r, f.altitudeAgl * SCALE, Math.cos(rad) * r);
          curvePts.push(pt);
          if (f.rfMatched === false) {
            c.setHex(0x38bdf8);
          } else {
            rsrpToColor(f.rsrp, c);
          }
          colorsArr.push(c.r, c.g, c.b);

          // Interactive Waypoint Sphere every 3 frames
          if (idx % 3 === 0) {
            const wp = new THREE.Mesh(
              new THREE.SphereGeometry(0.09, 10, 10),
              new THREE.MeshBasicMaterial({ color: c.clone() })
            );
            wp.position.copy(pt);
            wp.userData.frameIndex = idx;
            orbitGroup.add(wp);
            waypointMeshes.push(wp);
          }
        });

        if (curvePts.length > 1) {
          const pathGeom = new THREE.BufferGeometry().setFromPoints(curvePts);
          pathGeom.setAttribute('color', new THREE.Float32BufferAttribute(colorsArr, 3));
          const pathMat = new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.92,
          });
          orbitGroup.add(new THREE.Line(pathGeom, pathMat));
        }

        // Glowing RSRP sample halo cloud at every measured RF frame point
        const rfCloudGeom = new THREE.BufferGeometry().setFromPoints(curvePts);
        rfCloudGeom.setAttribute('color', new THREE.Float32BufferAttribute(colorsArr, 3));
        const rfCloudMat = new THREE.PointsMaterial({
          size: 0.42,
          map: splatTexture,
          vertexColors: true,
          transparent: true,
          opacity: 0.72,
          depthWrite: false,
        });
        orbitGroup.add(new THREE.Points(rfCloudGeom, rfCloudMat));
      }
    };

    let splatSorter: ((force?: boolean) => void) | null = null;

    // Rebuild 3D Gaussian Splatting Point-Cloud Shell (or uploaded .splat/.ply)
    const rebuildSplat = () => {
      splatSorter = null;
      while (splatGroup.children.length > 0) {
        const child = splatGroup.children[0];
        splatGroup.remove(child);
        disposeObject3D(child);
      }

      const { tower: curTower, uploadedSplatPoints: customSplat } = stateRef.current;

      const splatData =
        customSplat ||
        generateReal3DGaussianSplat({
          srtPoints: curTower.flightFrames.map((f, idx) => ({
            index: idx,
            startTimeSec: f.elapsedSec,
            endTimeSec: f.elapsedSec + 2.5,
            scanTimeIso: f.scanTime,
            epochMs: idx * 2500,
            lat: f.lat,
            lon: f.lon,
            altitudeMsl: f.altitudeAgl + curTower.groundElevationMsl,
            relAltM: f.altitudeAgl,
          })),
          videoFrames: [],
          towerLat: curTower.lat,
          towerLon: curTower.lon,
          heightMeters: curTower.heightMeters,
          structureType: curTower.structureType,
          datumM: curTower.groundElevationMsl,
          sourceName: curTower.code,
        });

      const count = Math.floor(splatData.positions.length / 3);
      if (count === 0) return;

      const srcPos = new Float32Array(count * 3);
      const srcCol = new Float32Array(count * 3);
      for (let i = 0; i < count * 3; i++) {
        const p = splatData.positions[i];
        const c = splatData.colors[i];
        srcPos[i] = Number.isFinite(p) ? p : 0;
        srcCol[i] = Number.isFinite(c) ? THREE.MathUtils.clamp(c, 0, 1) : 0.7;
      }
      const srcScale = new Float32Array(count * 3);
      if (splatData.scales && splatData.scales.length >= count * 3) {
        for (let i = 0; i < count * 3; i++) {
          const s = splatData.scales[i];
          srcScale[i] = Number.isFinite(s) ? THREE.MathUtils.clamp(s, 0.03, 0.28) : 0.085;
        }
      } else {
        srcScale.fill(0.085);
      }

      const srcQuat = new Float32Array(count * 4);
      if (splatData.quats && splatData.quats.length >= count * 4) {
        for (let i = 0; i < count; i++) {
          let qw = splatData.quats[i * 4];
          let qx = splatData.quats[i * 4 + 1];
          let qy = splatData.quats[i * 4 + 2];
          let qz = splatData.quats[i * 4 + 3];
          const finiteQ =
            Number.isFinite(qw) && Number.isFinite(qx) && Number.isFinite(qy) && Number.isFinite(qz);
          const qLen = finiteQ ? Math.hypot(qw, qx, qy, qz) : 0;
          if (qLen > 1e-4) {
            qw /= qLen;
            qx /= qLen;
            qy /= qLen;
            qz /= qLen;
          } else {
            qw = 1;
            qx = 0;
            qy = 0;
            qz = 0;
          }
          srcQuat[i * 4] = qw;
          srcQuat[i * 4 + 1] = qx;
          srcQuat[i * 4 + 2] = qy;
          srcQuat[i * 4 + 3] = qz;
        }
      } else {
        for (let i = 0; i < count; i++) {
          srcQuat[i * 4] = 1;
        }
      }

      const srcOpacity = new Float32Array(count);
      if (splatData.opacities && splatData.opacities.length >= count) {
        for (let i = 0; i < count; i++) {
          const o = splatData.opacities[i];
          srcOpacity[i] = Number.isFinite(o) ? THREE.MathUtils.clamp(o, 0.05, 1.0) : 0.92;
        }
      } else {
        srcOpacity.fill(0.92);
      }

      // Destination sorted attribute buffers
      const dstPos = new Float32Array(srcPos);
      const dstCol = new Float32Array(srcCol);
      const dstScale = new Float32Array(srcScale);
      const dstQuat = new Float32Array(srcQuat);
      const dstOpacity = new Float32Array(srcOpacity);

      const instGeom = new THREE.InstancedBufferGeometry();
      const quadPos = new Float32Array([-1, 1, 0, 1, 1, 0, -1, -1, 0, 1, -1, 0]);
      const quadUv = new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]);
      instGeom.setIndex([0, 2, 1, 2, 3, 1]);
      instGeom.setAttribute('position', new THREE.BufferAttribute(quadPos, 3));
      instGeom.setAttribute('uv', new THREE.BufferAttribute(quadUv, 2));

      const offsetAttr = new THREE.InstancedBufferAttribute(dstPos, 3);
      const colorAttr = new THREE.InstancedBufferAttribute(dstCol, 3);
      const scaleAttr = new THREE.InstancedBufferAttribute(dstScale, 3);
      const quatAttr = new THREE.InstancedBufferAttribute(dstQuat, 4);
      const opacityAttr = new THREE.InstancedBufferAttribute(dstOpacity, 1);

      offsetAttr.setUsage(THREE.DynamicDrawUsage);
      colorAttr.setUsage(THREE.DynamicDrawUsage);
      scaleAttr.setUsage(THREE.DynamicDrawUsage);
      quatAttr.setUsage(THREE.DynamicDrawUsage);
      opacityAttr.setUsage(THREE.DynamicDrawUsage);

      instGeom.setAttribute('aOffset', offsetAttr);
      instGeom.setAttribute('aColor', colorAttr);
      instGeom.setAttribute('aScale3', scaleAttr);
      instGeom.setAttribute('aQuat', quatAttr);
      instGeom.setAttribute('aOpacity', opacityAttr);
      instGeom.instanceCount = count;

      const baseAlpha = customSplat ? 0.9 : 0.75;
      const scaleMult = customSplat ? 1.55 : 1.75;
      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uOpacity: { value: baseAlpha },
          uScaleMult: { value: scaleMult },
        },
        vertexShader: `
          attribute vec3 aOffset;
          attribute vec3 aColor;
          attribute vec3 aScale3;
          attribute vec4 aQuat;
          attribute float aOpacity;
          varying vec3 vColor;
          varying vec2 vQuad;
          varying float vOpacity;
          uniform float uScaleMult;

          mat3 quatToMat3(vec4 q) {
            float w = q.x;
            float x = q.y;
            float y = q.z;
            float z = q.w;
            float xx = x * x;
            float yy = y * y;
            float zz = z * z;
            float xy = x * y;
            float xz = x * z;
            float yz = y * z;
            float wx = w * x;
            float wy = w * y;
            float wz = w * z;
            return mat3(
              1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy),
              2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx),
              2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy)
            );
          }

          void main() {
            vColor = aColor;
            vQuad = position.xy;
            vOpacity = aOpacity;

            // Project 3D rotated anisotropic Gaussian ellipsoid into view-space 2D covariance
            vec4 mvCenter = modelViewMatrix * vec4(aOffset, 1.0);
            mat3 rotMat = quatToMat3(aQuat);
            mat3 T = mat3(modelViewMatrix) * rotMat;
            vec3 t0 = T[0] * aScale3.x;
            vec3 t1 = T[1] * aScale3.y;
            vec3 t2 = T[2] * aScale3.z;

            float cxx = t0.x * t0.x + t1.x * t1.x + t2.x * t2.x;
            float cxy = t0.x * t0.y + t1.x * t1.y + t2.x * t2.y;
            float cyy = t0.y * t0.y + t1.y * t1.y + t2.y * t2.y;
            float mid = 0.5 * (cxx + cyy);
            float det = cxx * cyy - cxy * cxy;
            float disc = sqrt(max(1e-6, mid * mid - det));
            float l1 = max(0.0012, mid + disc);
            float l2 = max(0.0012, mid - disc);
            float r1 = max(0.035, sqrt(l1)) * uScaleMult;
            float r2 = max(0.035, sqrt(l2)) * uScaleMult;

            vec2 eigDir = abs(cxy) > 1e-6
              ? normalize(vec2(cxy, l1 - cxx))
              : (cxx >= cyy ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
            vec2 eigPerp = vec2(-eigDir.y, eigDir.x);

            mvCenter.xy += position.x * r1 * eigDir + position.y * r2 * eigPerp;
            gl_Position = projectionMatrix * mvCenter;
          }
        `,
        fragmentShader: `
          varying vec3 vColor;
          varying vec2 vQuad;
          varying float vOpacity;
          uniform float uOpacity;
          void main() {
            float r2 = dot(vQuad, vQuad);
            if (r2 > 1.0) discard;
            float gauss = exp(-r2 * 3.1);
            gl_FragColor = vec4(vColor, gauss * uOpacity * vOpacity);
          }
        `,
        transparent: true,
        depthWrite: false,
      });

      const splatMesh = new THREE.Mesh(instGeom, mat);
      splatMesh.frustumCulled = false;
      splatGroup.add(splatMesh);

      // Pre-allocated camera back-to-front depth sorter (re-sorts when camera moves > 0.5m world)
      const sortOrder = new Int32Array(count);
      const sortDistSq = new Float32Array(count);
      for (let i = 0; i < count; i++) sortOrder[i] = i;
      const lastSortCamPos = new THREE.Vector3(Infinity, Infinity, Infinity);

      splatSorter = (force = false) => {
        if (!stateRef.current.splatVisible) return;
        if (!force && camera.position.distanceToSquared(lastSortCamPos) < 0.25) return;
        lastSortCamPos.copy(camera.position);

        const cx = camera.position.x;
        const cy = camera.position.y;
        const cz = camera.position.z;
        for (let i = 0; i < count; i++) {
          const dx = srcPos[i * 3] - cx;
          const dy = srcPos[i * 3 + 1] - cy;
          const dz = srcPos[i * 3 + 2] - cz;
          sortDistSq[i] = dx * dx + dy * dy + dz * dz;
          sortOrder[i] = i;
        }
        sortOrder.sort((a, b) => sortDistSq[b] - sortDistSq[a]);

        for (let k = 0; k < count; k++) {
          const idx = sortOrder[k];
          const k3 = k * 3;
          const i3 = idx * 3;
          dstPos[k3] = srcPos[i3];
          dstPos[k3 + 1] = srcPos[i3 + 1];
          dstPos[k3 + 2] = srcPos[i3 + 2];

          dstCol[k3] = srcCol[i3];
          dstCol[k3 + 1] = srcCol[i3 + 1];
          dstCol[k3 + 2] = srcCol[i3 + 2];

          dstScale[k3] = srcScale[i3];
          dstScale[k3 + 1] = srcScale[i3 + 1];
          dstScale[k3 + 2] = srcScale[i3 + 2];

          const k4 = k * 4;
          const i4 = idx * 4;
          dstQuat[k4] = srcQuat[i4];
          dstQuat[k4 + 1] = srcQuat[i4 + 1];
          dstQuat[k4 + 2] = srcQuat[i4 + 2];
          dstQuat[k4 + 3] = srcQuat[i4 + 3];

          dstOpacity[k] = srcOpacity[idx];
        }

        offsetAttr.needsUpdate = true;
        colorAttr.needsUpdate = true;
        scaleAttr.needsUpdate = true;
        quatAttr.needsUpdate = true;
        opacityAttr.needsUpdate = true;
      };

      splatSorter(true);
    };

    // Update SAM visibility, RF Beams, Video Frustum, Drone Pose, Boresight Laser & Asset Highlight
    const updateDynamicFrame = () => {
      const {
        tower: curTower,
        selectedAssetId: selId,
        samEnabled: isSam,
        splatVisible: isSplat,
        orbitVisible: isOrbit,
        rfBeamsVisible: isRfBeams,
        videoFrustumVisible: isFrustum,
        frameIndex: fIdx,
        currentFramePreview: previewUrl,
      } = stateRef.current;

      splatGroup.visible = isSplat;
      orbitGroup.visible = isOrbit;
      rfBeamsGroup.visible = isRfBeams;

      const curSplat = stateRef.current.uploadedSplatPoints;
      const hideProceduralSteel = Boolean(
        isSplat && curSplat && Math.floor(curSplat.positions.length / 3) >= 5000
      );
      towerGroup.children.forEach((child) => {
        if (!child.userData.isAssetGroup) {
          child.visible = !hideProceduralSteel;
        }
      });

      assetEntries.forEach((entry, id) => {
        entry.bbox.visible = isSam || id === selId;
        const mat = entry.bbox.material as THREE.LineBasicMaterial;
        if (id === selId) {
          mat.color.setHex(0x84cc16);
          mat.opacity = 1;
        } else {
          mat.color.setHex(entry.accentColor);
          mat.opacity = 0.55;
        }
        if (entry.beamMat) {
          entry.beamMat.opacity =
            id === selId ? Math.min(0.42, entry.baseBeamOpacity * 2.1) : entry.baseBeamOpacity;
        }
        if (entry.beamEdgeMat) {
          entry.beamEdgeMat.opacity = id === selId ? 0.92 : Math.min(0.6, entry.baseBeamOpacity * 2.5);
        }
      });

      const frames = curTower.flightFrames;
      const frame: DroneFlightFrame | undefined = frames[fIdx] || frames[0];
      if (!frame) {
        droneGroup.position.set(2.8, 0.52, 2.8);
        droneGroup.lookAt(0, 0.52, 0);
        laserMesh.visible = false;
        targetReticle.visible = false;
        frustumGroup.visible = false;
        return;
      }

      updateDroneRfScreen(droneModel, {
        operatorName: frame.operatorName,
        rat: frame.rat,
        band: frame.band,
        pci: frame.pci,
        arfcn: frame.arfcn,
        rsrp: frame.rsrp,
        sinr: frame.sinr,
        rfMatched: frame.rfMatched,
      });

      const rad = THREE.MathUtils.degToRad(frame.orbitAngleDeg);
      const r = frame.orbitRadiusM * SCALE;
      _vec3A.set(Math.sin(rad) * r, frame.altitudeAgl * SCALE, Math.cos(rad) * r);
      droneGroup.position.copy(_vec3A);

      // Update projected video bitmap / telemetry HUD on the 3D frustum plane
      const activeUrl = previewUrl || frame.framePreviewUrl || '';
      if (activeUrl && activeUrl !== lastLoadedPreviewUrl) {
        lastLoadedPreviewUrl = activeUrl;
        const seq = ++previewLoadSeq;
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => {
          if (disposed || seq !== previewLoadSeq) return;
          videoCtx.drawImage(img, 0, 0, videoCanvas.width, videoCanvas.height);
          // Burn subtle live RF telemetry strip on bottom of 3D video plane
          videoCtx.fillStyle = 'rgba(15, 23, 42, 0.72)';
          videoCtx.fillRect(0, 152, 320, 28);
          videoCtx.fillStyle = frame.rfMatched === false ? '#38bdf8' : '#d9f99d';
          videoCtx.font = 'bold 11px monospace';
          videoCtx.fillText(
            frame.rfMatched === false
              ? `NO RF LOCK · POSE ONLY | ALT ${frame.altitudeAgl.toFixed(1)}m | YAW ${(frame.gimbalYawDeg ?? frame.orbitAngleDeg).toFixed(0)}°`
              : `${frame.operatorName} ${frame.rat} ${frame.band} | PCI ${frame.pci} | RSRP ${frame.rsrp.toFixed(1)} dBm`,
            8,
            170
          );
          videoTex.needsUpdate = true;
          requestRender();
        };
        img.onerror = () => {
          if (disposed || seq !== previewLoadSeq) return;
          lastLoadedPreviewUrl = '';
          drawHudPlaceholderFrame(frame);
          requestRender();
        };
        img.src = activeUrl;
      } else if (!activeUrl) {
        previewLoadSeq++;
        lastLoadedPreviewUrl = '';
        drawHudPlaceholderFrame(frame);
      }

      const targetEntry = assetEntries.get(frame.targetAssetId) || assetEntries.get(selId);
      const hasSrtGimbal =
        frame.gimbalYawDeg !== undefined && Number.isFinite(frame.gimbalYawDeg);

      if (hasSrtGimbal) {
        const yawRad = THREE.MathUtils.degToRad(frame.gimbalYawDeg!);
        const pitchRad = THREE.MathUtils.degToRad(frame.gimbalPitchDeg ?? -12);
        droneGroup.lookAt(
          droneGroup.position.x + Math.sin(yawRad) * 4,
          droneGroup.position.y,
          droneGroup.position.z + Math.cos(yawRad) * 4
        );
        droneModel.gimbalAssembly.rotation.x = THREE.MathUtils.clamp(-pitchRad, -0.65, 0.65);
        _vec3Dir
          .set(
            Math.sin(yawRad) * Math.cos(pitchRad),
            Math.sin(pitchRad),
            Math.cos(yawRad) * Math.cos(pitchRad)
          )
          .normalize();
      } else if (targetEntry) {
        _vec3B.copy(targetEntry.worldPos);
        droneGroup.lookAt(_vec3B.x, droneGroup.position.y, _vec3B.z);
        const dy = _vec3B.y - droneGroup.position.y;
        const horizDist = Math.max(
          0.05,
          Math.hypot(_vec3B.x - droneGroup.position.x, _vec3B.z - droneGroup.position.z)
        );
        droneModel.gimbalAssembly.rotation.x = THREE.MathUtils.clamp(
          -Math.atan2(dy, horizDist),
          -0.45,
          0.45
        );
        _vec3Dir.copy(_vec3B).sub(droneGroup.position);
        if (_vec3Dir.lengthSq() > 1e-6) _vec3Dir.normalize();
        else _vec3Dir.set(0, 0, 1);
      } else {
        droneGroup.lookAt(0, droneGroup.position.y, 0);
        droneModel.gimbalAssembly.rotation.x = 0.2;
        _vec3Dir.set(-droneGroup.position.x, -0.25, -droneGroup.position.z).normalize();
      }

      droneGroup.updateMatrixWorld(true);

      // Position & orient 3D Video Camera Frustum from gimbal lens along _vec3Dir (upright +Y across 360° yaw)
      frustumGroup.visible = isFrustum;
      if (isFrustum) {
        const focalScale = THREE.MathUtils.clamp(24 / (frame.focalLenMm || 24), 0.45, 1.65);
        frustumGroup.scale.set(focalScale, focalScale, 1);
        const camOrigin = droneModel.laserOriginLocal.clone().applyMatrix4(droneGroup.matrixWorld);
        frustumGroup.position.copy(camOrigin);
        frustumGroup.lookAt(
          camOrigin.x + _vec3Dir.x,
          camOrigin.y + _vec3Dir.y,
          camOrigin.z + _vec3Dir.z
        );
      }

      // Stretch laser cylinder from drone gimbal / RF sniffer nose to scanned antenna
      if (targetEntry) {
        _vec3B.copy(targetEntry.worldPos);
        const startPos = droneModel.laserOriginLocal.clone().applyMatrix4(droneGroup.matrixWorld);
        const dist = startPos.distanceTo(_vec3B);
        if (dist >= 0.05) {
          laserMesh.visible = true;
          laserMesh.position.copy(startPos).add(_vec3B).multiplyScalar(0.5);
          laserMesh.scale.set(1, dist, 1);
          _vec3Dir.copy(_vec3B).sub(startPos).normalize();
          _quat.setFromUnitVectors(_up, _vec3Dir);
          laserMesh.quaternion.copy(_quat);
        } else {
          laserMesh.visible = false;
        }

        targetReticle.visible = true;
        targetReticle.position.copy(_vec3B);
        targetReticle.lookAt(camera.position);
      } else {
        laserMesh.visible = false;
        targetReticle.visible = false;
      }
    };

    // Raycasting on pointer click (select asset or drone orbit waypoint)
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      const moved = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
      if (moved > 5) return; // Ignore orbit drags

      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      const assetHits = raycaster.intersectObjects(hitMeshes, false);
      if (assetHits.length > 0) {
        const assetId = assetHits[0].object.userData.assetId;
        if (assetId) {
          callbacksRef.current.onSelectAsset(assetId);
          return;
        }
      }

      // Click on drone body to zoom in & inspect the drone + handheld RF payload
      const droneHits = raycaster.intersectObject(droneHitMesh, false);
      if (droneHits.length > 0) {
        const dPos = droneGroup.position;
        const outward = new THREE.Vector3(dPos.x, 0, dPos.z).normalize();
        if (outward.lengthSq() < 0.01) outward.set(0, 0, 1);
        const side = new THREE.Vector3(-outward.z, 0, outward.x);
        camAnim.target.set(dPos.x, dPos.y - 0.12, dPos.z);
        camAnim.pos.set(
          dPos.x + outward.x * 1.65 + side.x * 1.45,
          dPos.y - 0.25,
          dPos.z + outward.z * 1.65 + side.z * 1.45
        );
        camAnim.active = true;
        requestRender();
        return;
      }

      if (stateRef.current.orbitVisible) {
        const wpHits = raycaster.intersectObjects(waypointMeshes, false);
        if (wpHits.length > 0) {
          const idx = wpHits[0].object.userData.frameIndex;
          if (typeof idx === 'number') {
            callbacksRef.current.onSelectFrame(idx);
          }
        }
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    // Project Ring Anchors to Screen Coordinates
    const projectRingTags = () => {
      if (!stateRef.current.samEnabled) {
        setRingTags([]);
        return;
      }
      const w = renderer.domElement.clientWidth;
      const h = renderer.domElement.clientHeight;
      if (w <= 0 || h <= 0) return;
      const nextTags: RingTagScreen[] = ringAnchors.map((anchor) => {
        _vec3A.copy(anchor.pos).project(camera);
        return {
          ring: anchor.ring,
          heightMeters: anchor.heightMeters,
          x: ((_vec3A.x + 1) / 2) * w,
          y: (-(_vec3A.y - 1) / 2) * h,
          visible: _vec3A.z < 1 && _vec3A.x > -0.95 && _vec3A.x < 0.95 && _vec3A.y > -0.9 && _vec3A.y < 0.9,
        };
      });
      setRingTags(nextTags);
    };

    // Coalesced render-on-demand + smooth damping loop (Software WebGL Safe)
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let lastTime = performance.now();

    function afterDraw(cb: () => void) {
      if (disposed) return;
      try {
        const gl = renderer.getContext() as WebGL2RenderingContext;
        const sync = gl.fenceSync?.(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!sync) {
          frameId = window.setTimeout(() => {
            if (!disposed) cb();
          }, 80);
          return;
        }
        gl.flush();
        const poll = () => {
          if (disposed || gl.isContextLost?.()) {
            try {
              gl.deleteSync(sync);
            } catch {
              // ignore cleanup errors
            }
            return;
          }
          try {
            const state = gl.getSyncParameter(sync, gl.SYNC_STATUS);
            if (state === gl.UNSIGNALED) {
              frameId = window.setTimeout(poll, 5);
            } else {
              gl.deleteSync(sync);
              frameId = window.setTimeout(() => {
                if (!disposed) cb();
              }, 80);
            }
          } catch {
            try {
              gl.deleteSync(sync);
            } catch {
              // ignore cleanup errors
            }
            frameId = window.setTimeout(() => {
              if (!disposed) cb();
            }, 80);
          }
        };
        frameId = window.setTimeout(poll, 5);
      } catch {
        frameId = window.setTimeout(() => {
          if (!disposed) cb();
        }, 80);
      }
    }

    function requestRender() {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame((now) => {
        if (disposed) {
          renderBusy = false;
          return;
        }
        renderDirty = false;
        const delta = Math.min(0.1, (now - lastTime) / 1000);
        lastTime = now;

        // Spin drone rotors slightly during active renders
        rotors.forEach((r, idx) => {
          r.rotation.y += delta * (idx % 2 === 0 ? 18 : -18);
        });

        // Smooth exponential damping for scripted camera presets
        let stillAnimating = false;
        if (camAnim.active) {
          camera.position.x = THREE.MathUtils.damp(camera.position.x, camAnim.pos.x, 6, delta);
          camera.position.y = THREE.MathUtils.damp(camera.position.y, camAnim.pos.y, 6, delta);
          camera.position.z = THREE.MathUtils.damp(camera.position.z, camAnim.pos.z, 6, delta);
          controls.target.x = THREE.MathUtils.damp(controls.target.x, camAnim.target.x, 6, delta);
          controls.target.y = THREE.MathUtils.damp(controls.target.y, camAnim.target.y, 6, delta);
          controls.target.z = THREE.MathUtils.damp(controls.target.z, camAnim.target.z, 6, delta);

          if (
            camera.position.distanceTo(camAnim.pos) < 0.05 &&
            controls.target.distanceTo(camAnim.target) < 0.05
          ) {
            camAnim.active = false;
          } else {
            stillAnimating = true;
          }
        }

        const controlsChanged = controls.update();
        if (targetReticle.visible) {
          targetReticle.lookAt(camera.position);
        }
        splatSorter?.(false);

        renderer.render(scene, camera);
        projectRingTags();

        const done = () => {
          renderBusy = false;
          if (!disposed && (renderDirty || stillAnimating || controlsChanged)) {
            requestRender();
          }
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    }

    controls.addEventListener('change', requestRender);

    // Initial build
    rebuildTower();
    rebuildSplat();
    updateDynamicFrame();

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    sceneHandlesRef.current = {
      scene,
      camera,
      controls,
      towerGroup,
      splatGroup,
      orbitGroup,
      rfBeamsGroup,
      frustumGroup,
      droneGroup,
      rotors,
      laserOriginLocal: droneModel.laserOriginLocal,
      laserMesh,
      targetReticle,
      assetEntries,
      ringAnchors,
      hitMeshes,
      waypointMeshes,
      camAnim,
      requestRender,
      rebuildTower,
      rebuildSplat,
      updateDynamicFrame,
    };

    requestRender();

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width));
        const h = Math.max(200, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
        requestRender();
      }
    });
    ro.observe(container);

    return () => {
      disposed = true;
      previewLoadSeq++;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      controls.removeEventListener('change', requestRender);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      controls.dispose();
      splatTexture.dispose();
      contactTex.dispose();
      videoTex.dispose();
      droneModel.rfScreenTexture.dispose();
      droneModel.carbonTexture.dispose();
      droneModel.rotorBlurTexture.dispose();
      envTarget.dispose();
      disposeObject3D(scene);
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneHandlesRef.current = null;
    };
  }, []);

  const splatStructSig = `${tower.id}|${tower.heightMeters}|${tower.structureType}|${tower.groundElevationMsl}|${tower.lat}|${tower.lon}|${tower.flightFrames.length}`;

  // Rebuild tower geometry & dynamic overlays when tower data or operators change (without resetting 3DGS cloud)
  useEffect(() => {
    const h = sceneHandlesRef.current;
    if (!h) return;
    h.rebuildTower();
    h.updateDynamicFrame();
    h.requestRender();
  }, [tower, operators]);

  // Rebuild splat cloud only when tower spatial structure changes or user uploads a custom .splat / .ply file
  useEffect(() => {
    const h = sceneHandlesRef.current;
    if (!h) return;
    h.rebuildSplat();
    h.requestRender();
  }, [splatStructSig, uploadedSplatPoints]);

  // Update drone frame, video frustum, RF beams, laser raycast, SAM boxes & visibility toggles
  useEffect(() => {
    const h = sceneHandlesRef.current;
    if (!h) return;
    h.updateDynamicFrame();
    h.requestRender();
  }, [
    selectedAssetId,
    samEnabled,
    splatVisible,
    orbitVisible,
    rfBeamsVisible,
    videoFrustumVisible,
    frameIndex,
    currentFramePreview,
  ]);

  // Smooth camera preset transitions
  useEffect(() => {
    const h = sceneHandlesRef.current;
    if (!h || cameraPresetTrigger.seq === 0) return;

    const totalH = tower.heightMeters * SCALE;
    if (cameraPresetTrigger.mode === 'overview') {
      h.camAnim.pos.set(14.5, totalH * 0.72, 16.5);
      h.camAnim.target.set(0, totalH * 0.56, 0);
      h.camAnim.active = true;
    } else if (cameraPresetTrigger.mode === 'top') {
      h.camAnim.pos.set(6.5, totalH + 3.5, 8.5);
      h.camAnim.target.set(0, totalH * 0.85, 0);
      h.camAnim.active = true;
    } else if (cameraPresetTrigger.mode === 'focus') {
      const entry = h.assetEntries.get(selectedAssetId);
      if (entry) {
        const p = entry.worldPos;
        const dir = new THREE.Vector3(p.x, 0, p.z).normalize();
        if (dir.lengthSq() < 0.01) dir.set(0, 0, 1);
        h.camAnim.target.copy(p);
        h.camAnim.pos.set(p.x + dir.x * 4.8 + 1.8, p.y + 1.1, p.z + dir.z * 4.8 + 1.8);
        h.camAnim.active = true;
      }
    } else if (cameraPresetTrigger.mode === 'drone') {
      const dPos = h.droneGroup.position;
      const outward = new THREE.Vector3(dPos.x, 0, dPos.z).normalize();
      if (outward.lengthSq() < 0.01) outward.set(0, 0, 1);
      const side = new THREE.Vector3(-outward.z, 0, outward.x);
      h.camAnim.target.set(dPos.x, dPos.y - 0.12, dPos.z);
      h.camAnim.pos.set(
        dPos.x + outward.x * 1.65 + side.x * 1.45,
        dPos.y - 0.25,
        dPos.z + outward.z * 1.65 + side.z * 1.45
      );
      h.camAnim.active = true;
    }
    h.requestRender();
  }, [cameraPresetTrigger, selectedAssetId, tower.heightMeters]);

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#F4F6F9]">
      {/* Dedicated Empty WebGL Mount Container */}
      <div ref={mountRef} className="w-full h-full" />

      {/* Ring Elevation HTML Callouts (only when SAM 3.1 mode is active) */}
      {samEnabled &&
        ringTags.map(
          (tag) =>
            tag.visible && (
              <div
                key={tag.ring}
                style={{ transform: `translate(${tag.x}px, ${tag.y}px)` }}
                className="absolute top-0 left-0 -translate-y-1/2 pointer-events-none z-10"
              >
                <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/95 border border-black/[0.08] shadow-sm text-[11px] font-medium text-slate-800 whitespace-nowrap tabular-nums">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#0078D4]" />
                  <span>
                    Ring {tag.ring} · {tag.heightMeters.toFixed(1)}m
                  </span>
                </div>
              </div>
            )
        )}

      {/* WebGL Fallback */}
      {webglError && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-[#F4F6F9] p-6 text-center">
          <img
            src={splatPreviewUrl || tower.splatPreviewUrl}
            alt={tower.name}
            referrerPolicy="no-referrer"
            className="w-64 h-64 rounded-2xl object-cover shadow-md mb-4"
          />
          <p className="text-sm font-semibold text-slate-900">
            3D WebGL Context Unavailable
          </p>
          <p className="text-xs text-slate-500 mt-1 max-w-sm">
            Displaying 3DGS reference preview for {tower.name}. Hardware acceleration is required for interactive orbit inspection.
          </p>
        </div>
      )}
    </div>
  );
};
