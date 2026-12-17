import * as THREE from 'three';

export interface DroneModelHandles {
  root: THREE.Group;
  rotors: THREE.Object3D[];
  gimbalAssembly: THREE.Group;
  laserOriginLocal: THREE.Vector3;
  rfScreenTexture: THREE.CanvasTexture;
  rfScreenCanvas: HTMLCanvasElement;
  carbonTexture: THREE.CanvasTexture;
  rotorBlurTexture: THREE.CanvasTexture;
}

export interface RfScreenTelemetry {
  operatorName: string;
  rat: string;
  band: string;
  pci: number;
  arfcn: number;
  rsrp: number;
  sinr: number;
  rfMatched?: boolean;
}

function drawRfScreenCanvas(canvas: HTMLCanvasElement, data?: RfScreenTelemetry) {
  const ctx = canvas.getContext('2d')!;
  const hasLock = Boolean(data && data.rfMatched !== false);
  const rat = hasLock ? data!.rat || 'LTE' : 'POSE';
  const band = hasLock ? data!.band || 'N/A' : 'N/A';
  const pci = hasLock ? data!.pci : 0;
  const arfcn = hasLock ? data!.arfcn : 0;
  const rsrp = hasLock ? data!.rsrp : -120;
  const sinr = hasLock ? data!.sinr : 0;
  const op = (data?.operatorName || (hasLock ? 'RF SCANNER' : 'NO RF LOCK')).toUpperCase().slice(0, 11);

  ctx.fillStyle = '#07111e';
  ctx.fillRect(0, 0, 256, 320);

  // Top telemetry header bar
  ctx.fillStyle = '#0f2136';
  ctx.fillRect(0, 0, 256, 36);
  ctx.fillStyle = hasLock ? '#d9f99d' : '#94a3b8';
  ctx.font = 'bold 13px monospace';
  ctx.fillText(`${op} · ${rat}`, 12, 23);

  // Carrier info readout
  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 13px monospace';
  ctx.fillText(hasLock ? `PCI ${pci}  ARFCN ${arfcn}` : 'PCI --   ARFCN --', 12, 60);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '12px monospace';
  ctx.fillText(hasLock ? `BAND ${band} · LIVE RF SYNC` : 'NO RF CSV TELEMETRY', 12, 79);

  // RSRP highlight card
  ctx.fillStyle = !hasLock ? '#111827' : rsrp >= -62 ? '#0d2b1f' : '#2a1f0b';
  ctx.fillRect(12, 92, 232, 46);
  ctx.strokeStyle = !hasLock ? '#475569' : rsrp >= -62 ? '#84cc16' : '#f59e0b';
  ctx.lineWidth = 2;
  ctx.strokeRect(12, 92, 232, 46);
  ctx.fillStyle = !hasLock ? '#94a3b8' : rsrp >= -62 ? '#bef264' : '#fde68a';
  ctx.font = 'bold 20px monospace';
  ctx.fillText(hasLock ? `RSRP ${rsrp.toFixed(1)} dBm` : 'RSRP NO LOCK', 18, 122);

  // Live spectrum analyzer grid + peak trace modulated by RSRP/PCI
  ctx.fillStyle = '#09192b';
  ctx.fillRect(12, 152, 232, 112);
  ctx.strokeStyle = '#1e3a5f';
  ctx.lineWidth = 1;
  for (let gx = 12; gx <= 244; gx += 29) {
    ctx.beginPath();
    ctx.moveTo(gx, 152);
    ctx.lineTo(gx, 264);
    ctx.stroke();
  }
  for (let gy = 152; gy <= 264; gy += 28) {
    ctx.beginPath();
    ctx.moveTo(12, gy);
    ctx.lineTo(244, gy);
    ctx.stroke();
  }

  const strengthScale = hasLock ? Math.min(1.05, Math.max(0.35, (rsrp + 105) / 55)) : 0.14;
  const peakIdx = 4 + (pci % 9);
  const bw = 220 / 19;
  for (let i = 0; i < 19; i++) {
    const dist = Math.abs(i - peakIdx);
    const lobe = hasLock ? Math.exp(-(dist * dist) / 6.5) : 0.1;
    const secondary = hasLock ? 0.28 * Math.exp(-Math.pow(i - ((peakIdx + 7) % 19), 2) / 4) : 0.05;
    const h = Math.round((hasLock ? 16 + 84 * (lobe + secondary) : 10) * strengthScale * (hasLock ? 1 : 2));
    const bx = 18 + i * bw;
    const by = 260 - h;
    ctx.fillStyle = !hasLock ? '#334155' : h > 76 ? '#84cc16' : h > 48 ? '#0078d4' : '#38bdf8';
    ctx.fillRect(bx, by, bw - 3, h);
  }

  // Bottom status footer
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '11px monospace';
  ctx.fillText(hasLock ? `SINR ${sinr >= 0 ? '+' : ''}${sinr.toFixed(1)} dB   PPK SYNC` : 'AWAITING RF SCANNER CSV', 12, 296);
}

export function updateDroneRfScreen(
  handles: Pick<DroneModelHandles, 'rfScreenCanvas' | 'rfScreenTexture'>,
  data: RfScreenTelemetry
) {
  drawRfScreenCanvas(handles.rfScreenCanvas, data);
  handles.rfScreenTexture.needsUpdate = true;
}

function createCarbonFiberTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#141a24';
  ctx.fillRect(0, 0, 64, 64);

  const cell = 8;
  for (let y = 0; y < 64; y += cell) {
    for (let x = 0; x < 64; x += cell) {
      const diag = ((x / cell + y / cell) % 2) === 0;
      ctx.fillStyle = diag ? '#1e2736' : '#0f141c';
      ctx.fillRect(x, y, cell - 1, cell - 1);
      ctx.fillStyle = diag ? '#2b364a' : '#18202c';
      ctx.fillRect(x + 1, y + 1, cell / 2, cell / 2);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function createRotorBlurTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;

  const cx = 64;
  const cy = 64;
  const grad = ctx.createRadialGradient(cx, cy, 8, cx, cy, 62);
  grad.addColorStop(0, 'rgba(148, 163, 184, 0.04)');
  grad.addColorStop(0.55, 'rgba(100, 116, 139, 0.16)');
  grad.addColorStop(0.86, 'rgba(51, 65, 85, 0.28)');
  grad.addColorStop(0.95, 'rgba(132, 204, 22, 0.35)');
  grad.addColorStop(1, 'rgba(15, 23, 42, 0)');

  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, 62, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function createHandheldRfScreenTexture(maxAnisotropy: number): {
  canvas: HTMLCanvasElement;
  texture: THREE.CanvasTexture;
} {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 320;
  drawRfScreenCanvas(canvas);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return { canvas, texture: tex };
}

function createExtrudedHullGeometry(
  halfW: number,
  halfL: number,
  chamfer: number,
  thickness: number
): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-halfW + chamfer, -halfL);
  shape.lineTo(halfW - chamfer, -halfL);
  shape.lineTo(halfW, -halfL + chamfer * 1.4);
  shape.lineTo(halfW, halfL - chamfer * 1.6);
  shape.lineTo(halfW - chamfer * 1.3, halfL);
  shape.lineTo(-halfW + chamfer * 1.3, halfL);
  shape.lineTo(-halfW, halfL - chamfer * 1.6);
  shape.lineTo(-halfW, -halfL + chamfer * 1.4);
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: true,
    bevelThickness: 0.022,
    bevelSize: 0.02,
    bevelSegments: 2,
  });
  geom.rotateX(Math.PI / 2);
  geom.center();
  return geom;
}

function createPropellerBladeGeometry(length: number, chord: number): THREE.ExtrudeGeometry {
  const s = new THREE.Shape();
  s.moveTo(0, -chord * 0.35);
  s.quadraticCurveTo(length * 0.45, -chord * 0.55, length, -chord * 0.14);
  s.quadraticCurveTo(length * 1.03, 0, length, chord * 0.18);
  s.quadraticCurveTo(length * 0.4, chord * 0.45, 0, chord * 0.32);
  s.closePath();

  const geom = new THREE.ExtrudeGeometry(s, {
    depth: 0.008,
    bevelEnabled: true,
    bevelThickness: 0.002,
    bevelSize: 0.002,
    bevelSegments: 1,
  });
  geom.rotateX(Math.PI / 2);
  return geom;
}

export function createDronePayloadModel(maxAnisotropy: number): DroneModelHandles {
  const root = new THREE.Group();
  root.name = 'AeroDroneAndRfPayload';

  const carbonTexture = createCarbonFiberTexture(maxAnisotropy);
  const rotorBlurTexture = createRotorBlurTexture(maxAnisotropy);
  const { canvas: rfScreenCanvas, texture: rfScreenTexture } = createHandheldRfScreenTexture(maxAnisotropy);

  // --- Materials (Varied roughness & metalness >= 0.25 contrast) ---
  const carbonMat = new THREE.MeshStandardMaterial({
    color: 0x263040,
    map: carbonTexture,
    roughness: 0.56,
    metalness: 0.18,
  });

  const magnesiumMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.32,
    metalness: 0.78,
  });

  const brushedAlumMat = new THREE.MeshStandardMaterial({
    color: 0xcbd5e1,
    roughness: 0.24,
    metalness: 0.88,
  });

  const whiteRadomeMat = new THREE.MeshStandardMaterial({
    color: 0xf8fafc,
    roughness: 0.38,
    metalness: 0.05,
  });

  const limeAccentMat = new THREE.MeshStandardMaterial({
    color: 0x84cc16,
    roughness: 0.35,
    metalness: 0.12,
    emissive: 0x365314,
    emissiveIntensity: 0.25,
  });

  const rubberMat = new THREE.MeshStandardMaterial({
    color: 0x0f172a,
    roughness: 0.88,
    metalness: 0.04,
  });

  const copperStatorMat = new THREE.MeshStandardMaterial({
    color: 0xd97706,
    roughness: 0.26,
    metalness: 0.9,
  });

  const brassSmaMat = new THREE.MeshStandardMaterial({
    color: 0xeab308,
    roughness: 0.2,
    metalness: 0.94,
  });

  const fluentBlueMat = new THREE.MeshStandardMaterial({
    color: 0x0078d4,
    roughness: 0.28,
    metalness: 0.65,
  });

  const lensMat = new THREE.MeshPhysicalMaterial({
    color: 0x0ea5e9,
    roughness: 0.06,
    metalness: 0.15,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
  });

  const rfScreenMat = new THREE.MeshBasicMaterial({
    map: rfScreenTexture,
  });

  // =========================================================================
  // 1. PRIMARY SILHOUETTE: INDUSTRIAL QUADCOPTER AIRFRAME (DJI Matrice-class)
  // Note: +Z is forward toward the tower asset being inspected
  // =========================================================================
  const lowerHull = new THREE.Mesh(
    createExtrudedHullGeometry(0.24, 0.34, 0.07, 0.09),
    carbonMat
  );
  lowerHull.position.y = 0;
  lowerHull.castShadow = true;
  root.add(lowerHull);

  const upperCanopy = new THREE.Mesh(
    createExtrudedHullGeometry(0.19, 0.26, 0.06, 0.075),
    magnesiumMat
  );
  upperCanopy.position.set(0, 0.085, 0.01);
  upperCanopy.castShadow = true;
  root.add(upperCanopy);

  // High-visibility AeroTower Lime top trim plate & nose status bar
  const topTrim = new THREE.Mesh(
    createExtrudedHullGeometry(0.12, 0.17, 0.04, 0.022),
    limeAccentMat
  );
  topTrim.position.set(0, 0.132, 0.02);
  root.add(topTrim);

  // Forward obstacle-avoidance stereo vision bar
  const noseVisionBar = new THREE.Mesh(
    new THREE.BoxGeometry(0.24, 0.05, 0.045),
    rubberMat
  );
  noseVisionBar.position.set(0, 0.03, 0.345);
  root.add(noseVisionBar);

  [-0.075, 0.075].forEach((ox) => {
    const sensorEye = new THREE.Mesh(
      new THREE.CylinderGeometry(0.016, 0.016, 0.02, 12),
      lensMat
    );
    sensorEye.rotation.x = Math.PI / 2;
    sensorEye.position.set(ox, 0.03, 0.365);
    root.add(sensorEye);
  });

  // Twin Rear Hot-Swap LiPo Batteries with LED charge strips
  [-0.095, 0.095].forEach((bx) => {
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, 0.085, 0.22),
      magnesiumMat
    );
    batt.position.set(bx, 0.065, -0.22);
    batt.castShadow = true;
    root.add(batt);

    const ledStrip = new THREE.Mesh(
      new THREE.BoxGeometry(0.08, 0.012, 0.014),
      limeAccentMat
    );
    ledStrip.position.set(bx, 0.08, -0.332);
    root.add(ledStrip);
  });

  // Dual RTK GNSS Mast & Radome Mushroom Caps (top-rear)
  [-0.14, 0.14].forEach((rx) => {
    const stalk = new THREE.Mesh(
      new THREE.CylinderGeometry(0.014, 0.018, 0.16, 10),
      carbonMat
    );
    stalk.position.set(rx, 0.19, -0.14);
    root.add(stalk);

    const rtkCap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.052, 0.058, 0.038, 18),
      whiteRadomeMat
    );
    rtkCap.position.set(rx, 0.28, -0.14);
    root.add(rtkCap);

    const rtkBaseRing = new THREE.Mesh(
      new THREE.CylinderGeometry(0.054, 0.054, 0.01, 18),
      fluentBlueMat
    );
    rtkBaseRing.position.set(rx, 0.26, -0.14);
    root.add(rtkBaseRing);
  });

  // =========================================================================
  // 2. FOUR CARBON BOOMS, CNC KNUCKLES, BRUSHLESS MOTORS & DUAL-BLADE ROTORS
  // =========================================================================
  const rotors: THREE.Object3D[] = [];
  const motorOffsets: { x: number; z: number; cw: boolean; isFront: boolean }[] = [
    { x: -0.58, z: 0.52, cw: true, isFront: true },   // Front-Left (Port)
    { x: 0.58, z: 0.52, cw: false, isFront: true },   // Front-Right (Starboard)
    { x: -0.58, z: -0.52, cw: false, isFront: false }, // Rear-Left
    { x: 0.58, z: -0.52, cw: true, isFront: false },   // Rear-Right
  ];

  const bladeGeom = createPropellerBladeGeometry(0.28, 0.048);

  motorOffsets.forEach(({ x, z, cw, isFront }) => {
    const rootPos = new THREE.Vector3(Math.sign(x) * 0.18, 0.035, Math.sign(z) * 0.22);
    const tipPos = new THREE.Vector3(x, 0.095, z);
    const armVec = tipPos.clone().sub(rootPos);
    const armLen = armVec.length();

    // Angled carbon-fiber arm boom
    const armMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.024, 0.032, armLen, 12),
      carbonMat
    );
    armMesh.position.copy(rootPos).add(tipPos).multiplyScalar(0.5);
    armMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), armVec.normalize());
    armMesh.castShadow = true;
    root.add(armMesh);

    // CNC Aluminum folding knuckle clamp at root
    const clamp = new THREE.Mesh(
      new THREE.CylinderGeometry(0.04, 0.04, 0.06, 12),
      brushedAlumMat
    );
    clamp.position.copy(rootPos);
    root.add(clamp);

    // Motor pod base & stator + bell housing
    const motorPod = new THREE.Group();
    motorPod.position.copy(tipPos);

    const mountCup = new THREE.Mesh(
      new THREE.CylinderGeometry(0.056, 0.042, 0.045, 16),
      magnesiumMat
    );
    mountCup.position.y = -0.01;
    motorPod.add(mountCup);

    const statorRing = new THREE.Mesh(
      new THREE.CylinderGeometry(0.05, 0.05, 0.022, 16),
      copperStatorMat
    );
    statorRing.position.y = 0.02;
    motorPod.add(statorRing);

    const motorBell = new THREE.Mesh(
      new THREE.CylinderGeometry(0.054, 0.054, 0.024, 16),
      brushedAlumMat
    );
    motorBell.position.y = 0.04;
    motorPod.add(motorBell);

    // Aircraft navigation LED underneath motor pod (Port Red / Starboard Green)
    const navColor = x < 0 ? 0xef4444 : 0x22c55e;
    const navLed = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 10, 10),
      new THREE.MeshBasicMaterial({ color: isFront ? navColor : 0xfbbf24 })
    );
    navLed.position.y = -0.042;
    motorPod.add(navLed);

    // Spinning Rotor Assembly (2 contoured carbon blades + spinner nut + subtle blur disc)
    const rotorHub = new THREE.Group();
    rotorHub.position.y = 0.058;

    const spinner = new THREE.Mesh(
      new THREE.ConeGeometry(0.024, 0.036, 12),
      brushedAlumMat
    );
    spinner.position.y = 0.012;
    rotorHub.add(spinner);

    [0, Math.PI].forEach((rotY) => {
      const blade = new THREE.Mesh(bladeGeom, carbonMat);
      blade.rotation.y = rotY;
      blade.rotation.x = cw ? 0.14 : -0.14;
      rotorHub.add(blade);

      // High-vis yellow/lime safety tip stripe
      const tipStripe = new THREE.Mesh(
        new THREE.BoxGeometry(0.038, 0.008, 0.024),
        limeAccentMat
      );
      tipStripe.position.set(Math.cos(rotY) * 0.255, 0.002, -Math.sin(rotY) * 0.255);
      tipStripe.rotation.y = rotY;
      rotorHub.add(tipStripe);
    });

    const blurDisc = new THREE.Mesh(
      new THREE.CircleGeometry(0.285, 24),
      new THREE.MeshBasicMaterial({
        map: rotorBlurTexture,
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    blurDisc.rotation.x = -Math.PI / 2;
    blurDisc.position.y = 0.004;
    rotorHub.add(blurDisc);

    motorPod.add(rotorHub);
    rotors.push(rotorHub);
    root.add(motorPod);
  });

  // =========================================================================
  // 3. TWIN CARBON T-SKID LANDING GEAR (Clearance for slung RF payload)
  // =========================================================================
  [-0.24, 0.24].forEach((lx) => {
    const legA = new THREE.Mesh(
      new THREE.CylinderGeometry(0.014, 0.014, 0.42, 8),
      carbonMat
    );
    legA.position.set(lx * 1.15, -0.2, 0.08);
    legA.rotation.z = lx > 0 ? 0.22 : -0.22;
    root.add(legA);

    const legB = new THREE.Mesh(
      new THREE.CylinderGeometry(0.014, 0.014, 0.42, 8),
      carbonMat
    );
    legB.position.set(lx * 1.15, -0.2, -0.16);
    legB.rotation.z = lx > 0 ? 0.22 : -0.22;
    root.add(legB);

    const skid = new THREE.Mesh(
      new THREE.CylinderGeometry(0.016, 0.016, 0.56, 10),
      carbonMat
    );
    skid.rotation.x = Math.PI / 2;
    skid.position.set(lx * 1.33, -0.4, -0.04);
    root.add(skid);

    // Rubberized orange/lime skid tips
    [-0.28, 0.28].forEach((sz) => {
      const cap = new THREE.Mesh(
        new THREE.SphereGeometry(0.022, 10, 10),
        rubberMat
      );
      cap.position.set(lx * 1.33, -0.4, -0.04 + sz);
      root.add(cap);
    });
  });

  // =========================================================================
  // 4. FORWARD 3-AXIS PHOTOGRAMMETRY CAMERA GIMBAL (3DGS / SAM 3.1 Sensor)
  // =========================================================================
  const gimbalAssembly = new THREE.Group();
  gimbalAssembly.position.set(0, -0.08, 0.24);

  const damperPlate = new THREE.Mesh(
    new THREE.BoxGeometry(0.14, 0.024, 0.14),
    magnesiumMat
  );
  gimbalAssembly.add(damperPlate);

  // 4 rubber vibration isolator balls
  [
    [-0.05, -0.05],
    [0.05, -0.05],
    [-0.05, 0.05],
    [0.05, 0.05],
  ].forEach(([dx, dz]) => {
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.016, 8, 8), rubberMat);
    ball.position.set(dx, -0.02, dz);
    gimbalAssembly.add(ball);
  });

  const yawMotor = new THREE.Mesh(
    new THREE.CylinderGeometry(0.032, 0.032, 0.034, 14),
    brushedAlumMat
  );
  yawMotor.position.set(0, -0.048, 0);
  gimbalAssembly.add(yawMotor);

  const gimbalArm = new THREE.Mesh(
    new THREE.BoxGeometry(0.13, 0.02, 0.028),
    magnesiumMat
  );
  gimbalArm.position.set(0, -0.07, 0);
  gimbalAssembly.add(gimbalArm);

  const camBody = new THREE.Mesh(
    new THREE.BoxGeometry(0.11, 0.085, 0.11),
    magnesiumMat
  );
  camBody.position.set(0, -0.115, 0.01);
  camBody.castShadow = true;
  gimbalAssembly.add(camBody);

  const lensBarrel = new THREE.Mesh(
    new THREE.CylinderGeometry(0.036, 0.042, 0.055, 18),
    rubberMat
  );
  lensBarrel.rotation.x = Math.PI / 2;
  lensBarrel.position.set(0, -0.115, 0.085);
  gimbalAssembly.add(lensBarrel);

  const lensGlass = new THREE.Mesh(
    new THREE.SphereGeometry(0.031, 16, 16, 0, Math.PI * 2, 0, Math.PI * 0.45),
    lensMat
  );
  lensGlass.rotation.x = Math.PI / 2;
  lensGlass.position.set(0, -0.115, 0.105);
  gimbalAssembly.add(lensGlass);

  root.add(gimbalAssembly);

  // =========================================================================
  // 5. BELLY-SLUNG HANDHELD RF SCANNER PAYLOAD RIG (HERO DETAIL)
  // =========================================================================
  const payloadRig = new THREE.Group();
  // Mounted below CG behind the forward camera gimbal, tilted 22° upward/forward
  // so its spectrum screen & directional RF sniffer face the operator/tower clearly
  payloadRig.position.set(0, -0.18, -0.05);
  payloadRig.rotation.x = -0.22;

  // Quick-release aluminum payload rail + shock cradle
  const mountBracket = new THREE.Mesh(
    new THREE.BoxGeometry(0.18, 0.032, 0.24),
    brushedAlumMat
  );
  mountBracket.position.set(0, 0.09, 0);
  payloadRig.add(mountBracket);

  // Twin anodized Fluent Blue quick-release thumb latches
  [-0.1, 0.1].forEach((lx) => {
    const latch = new THREE.Mesh(
      new THREE.BoxGeometry(0.02, 0.04, 0.07),
      fluentBlueMat
    );
    latch.position.set(lx, 0.075, 0);
    payloadRig.add(latch);
  });

  // Ruggedized Handheld RF Spectrum / Cell Scanner Chassis (Nemo / Keysight style)
  const handheldBody = new THREE.Mesh(
    createExtrudedHullGeometry(0.105, 0.175, 0.025, 0.068),
    rubberMat
  );
  handheldBody.position.set(0, 0, 0);
  handheldBody.castShadow = true;
  payloadRig.add(handheldBody);

  // Upper magnesium face bezel & rubberized protective corner bumpers
  const handheldFace = new THREE.Mesh(
    new THREE.BoxGeometry(0.17, 0.024, 0.305),
    magnesiumMat
  );
  handheldFace.position.set(0, -0.038, 0);
  payloadRig.add(handheldFace);

  // Retention harness straps holding handheld device inside cradle
  [-0.08, 0.08].forEach((sz) => {
    const strap = new THREE.Mesh(
      new THREE.BoxGeometry(0.225, 0.082, 0.022),
      fluentBlueMat
    );
    strap.position.set(0, 0.005, sz);
    payloadRig.add(strap);
  });

  // High-resolution Illuminated Handheld OLED RF Spectrum Display (underside & slight rear-angle readable)
  // Placed on the underside face AND mirrored readout plate on side/rear bezel for easy inspection
  const screenMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(0.145, 0.185),
    rfScreenMat
  );
  screenMesh.rotation.x = Math.PI / 2;
  screenMesh.rotation.z = Math.PI;
  screenMesh.position.set(0, -0.051, 0.03);
  payloadRig.add(screenMesh);

  // Side-mounted secondary status/spectrum telemetry readout on payload housing (visible from horizontal drone view!)
  const sideScreen = new THREE.Mesh(
    new THREE.PlaneGeometry(0.135, 0.055),
    rfScreenMat
  );
  sideScreen.rotation.y = Math.PI / 2;
  sideScreen.position.set(0.108, 0.0, 0.02);
  payloadRig.add(sideScreen);

  const sideScreenLeft = new THREE.Mesh(
    new THREE.PlaneGeometry(0.135, 0.055),
    rfScreenMat
  );
  sideScreenLeft.rotation.y = -Math.PI / 2;
  sideScreenLeft.position.set(-0.108, 0.0, 0.02);
  payloadRig.add(sideScreenLeft);

  // Tactile RF keypad + rotary encoder dial on handheld scanner
  const keypadPlate = new THREE.Mesh(
    new THREE.BoxGeometry(0.14, 0.012, 0.072),
    rubberMat
  );
  keypadPlate.position.set(0, -0.05, -0.105);
  payloadRig.add(keypadPlate);

  const rotaryKnob = new THREE.Mesh(
    new THREE.CylinderGeometry(0.018, 0.02, 0.016, 12),
    limeAccentMat
  );
  rotaryKnob.position.set(-0.042, -0.055, -0.105);
  payloadRig.add(rotaryKnob);

  // Gold Brass SMA RF Ports on front bulkhead of handheld scanner
  [-0.045, 0.045].forEach((px) => {
    const smaJack = new THREE.Mesh(
      new THREE.CylinderGeometry(0.012, 0.012, 0.032, 10),
      brassSmaMat
    );
    smaJack.rotation.x = Math.PI / 2;
    smaJack.position.set(px, 0.0, 0.185);
    payloadRig.add(smaJack);
  });

  // Handheld External Antenna #1: Wideband Omni Whip Antenna (SMA port Left)
  const omniBase = new THREE.Mesh(
    new THREE.CylinderGeometry(0.014, 0.016, 0.04, 10),
    brassSmaMat
  );
  omniBase.position.set(-0.045, -0.03, 0.205);
  omniBase.rotation.x = -0.35;
  payloadRig.add(omniBase);

  const omniWhip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.006, 0.012, 0.24, 10),
    rubberMat
  );
  omniWhip.position.set(-0.045, -0.135, 0.24);
  omniWhip.rotation.x = -0.35;
  payloadRig.add(omniWhip);

  // Handheld External Antenna #2: Forward-Aimed Compact Directional RF Sniffer Patch (SMA port Right)
  const snifferPlate = new THREE.Mesh(
    new THREE.BoxGeometry(0.095, 0.095, 0.022),
    whiteRadomeMat
  );
  snifferPlate.position.set(0.055, -0.03, 0.235);
  snifferPlate.rotation.y = 0.08;
  payloadRig.add(snifferPlate);

  const snifferRim = new THREE.Mesh(
    new THREE.BoxGeometry(0.102, 0.102, 0.012),
    limeAccentMat
  );
  snifferRim.position.set(0.055, -0.03, 0.224);
  snifferRim.rotation.y = 0.08;
  payloadRig.add(snifferRim);

  // Coaxial RG-316 Jumper Cable from Handheld SMA Port to RF Sniffer Patch
  const coaxCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.045, 0.0, 0.195),
    new THREE.Vector3(0.075, 0.02, 0.22),
    new THREE.Vector3(0.065, -0.02, 0.228),
  ]);
  const coaxCable = new THREE.Mesh(
    new THREE.TubeGeometry(coaxCurve, 12, 0.0055, 6, false),
    fluentBlueMat
  );
  payloadRig.add(coaxCable);

  // USB-C / Telemetry Data Sync Cable linking Handheld RF Scanner to Drone Flight Controller
  const syncCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.095, 0.01, -0.04),
    new THREE.Vector3(-0.135, 0.07, -0.03),
    new THREE.Vector3(-0.11, 0.16, 0.01),
  ]);
  const syncCable = new THREE.Mesh(
    new THREE.TubeGeometry(syncCurve, 14, 0.006, 6, false),
    limeAccentMat
  );
  payloadRig.add(syncCable);

  root.add(payloadRig);

  // Slightly scale hero drone+payload so all mechanical & RF details read clearly in 3D space
  root.scale.setScalar(1.25);

  return {
    root,
    rotors,
    gimbalAssembly,
    laserOriginLocal: new THREE.Vector3(0, -0.24, 0.42),
    rfScreenTexture,
    rfScreenCanvas,
    carbonTexture,
    rotorBlurTexture,
  };
}
