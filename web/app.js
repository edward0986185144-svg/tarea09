/**
 * Detector 3D Inmersivo
 * - Webcam + modelo de detección YOLO26n (ONNX Runtime Web, mismas clases que el TFLite local)
 * - Visualización 3D con Three.js: cada detección se vuelve una entidad espacial
 */
(() => {
  'use strict';

  // ------------------------------------------------------------
  // CONFIG: clases objetivo (mismas 7 del proyecto Python)
  // ------------------------------------------------------------
  const TARGET_CLASSES = [
    'person',
    'bottle',
    'chair',
    'laptop',
    'mouse',
    'keyboard',
    'cell phone',
  ];

  const CLASS_INFO = {
    'person':     { label: 'Persona',  color: 0x00f5a0, hex: '#00f5a0', shape: 'humanoid' },
    'bottle':     { label: 'Botella',  color: 0xffa62b, hex: '#ffa62b', shape: 'bottle'   },
    'chair':      { label: 'Silla',    color: 0x38bdf8, hex: '#38bdf8', shape: 'chair'    },
    'laptop':     { label: 'Laptop',   color: 0xff2e88, hex: '#ff2e88', shape: 'laptop'   },
    'mouse':      { label: 'Mouse',    color: 0xb388ff, hex: '#b388ff', shape: 'mouse'    },
    'keyboard':   { label: 'Teclado',  color: 0xffd23f, hex: '#ffd23f', shape: 'keyboard' },
    'cell phone': { label: 'Celular',  color: 0x2ee6c5, hex: '#2ee6c5', shape: 'phone'    },
  };

  // ------------------------------------------------------------
  // STATE
  // ------------------------------------------------------------
  const state = {
    running: false,
    paused: false,
    mirrored: false,
    model: null,
    modelName: '-',
    threshold: 0.35,
    detecting: false,
    lastDetections: [],
    lastInferMs: 0,
    fps: 0,
    frames: 0,
    fpsTimer: performance.now(),
    videoReady: false,
    detectInterval: 90,
    lastDetectAt: 0,
    // Identidades reconocidas recientes, indexadas por posición normalizada.
    identityCache: [],
  };

  // El canvas de inferencia (640x640, letterbox) lo gestiona web/yolo.js.

  // ------------------------------------------------------------
  // FACE RECOGNITION (registro con S / R)
  // ------------------------------------------------------------
  const FACE_MODEL_URL = './vendor/faceapi-models';
  const KNOWN_FACES_KEY = 'detector3d.knownFaces.v1';
  const FACE_MATCH_DISTANCE = 0.52; // distancia euclídea: menor = más parecido

  const faces = {
    netsReady: false,
    modelsReady: false,
    loading: false,
    loadingPromise: null,
    known: [],          // { name, descriptor: Float32Array, thumb, source }
    pending: null,      // { descriptor, thumb }
    busy: false,
    lastRecognizeAt: 0,
    builtinTried: false,
  };

  // ------------------------------------------------------------
  // DOM
  // ------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const dom = {
    scene: $('scene'),
    video: $('webcam'),
    debug: $('debugCanvas'),
    statusPill: $('statusPill'),
    statusDot: $('statusDot'),
    statusText: $('statusText'),
    classList: $('classList'),
    fpsValue: $('fpsValue'),
    inferValue: $('inferValue'),
    countValue: $('countValue'),
    modelValue: $('modelValue'),
    startBtn: $('startBtn'),
    pauseBtn: $('pauseBtn'),
    flipBtn: $('flipBtn'),
    thresholdRange: $('thresholdRange'),
    thresholdLabel: $('thresholdLabel'),
    modelSelect: $('modelSelect'),
    startScreen: $('startScreen'),
    startBtnHero: $('startBtnHero'),
    facePreview: $('facePreview'),
    facePreviewImg: $('facePreviewImg'),
    facePreviewHint: $('facePreviewHint'),
    faceName: $('faceName'),
    faceCaptureBtn: $('faceCaptureBtn'),
    faceSaveBtn: $('faceSaveBtn'),
    faceLoadBtn: $('faceLoadBtn'),
    faceFileInput: $('faceFileInput'),
    faceStatus: $('faceStatus'),
    faceList: $('faceList'),
  };

  // ------------------------------------------------------------
  // UI: status / class list
  // ------------------------------------------------------------
  function setStatus(text, mode) {
    dom.statusText.textContent = text;
    dom.statusDot.className = 'dot ' + (mode || '');
  }

  const classRefs = {};
  let lastCountSig = '';

  function buildClassList() {
    dom.classList.innerHTML = '';
    TARGET_CLASSES.forEach((key) => {
      const info = CLASS_INFO[key];
      const row = document.createElement('div');
      row.className = 'class-row';
      row.dataset.class = key;
      row.style.setProperty('--row-color', info.hex);
      row.innerHTML = `
        <span class="class-swatch" style="background:${info.hex}; color:${info.hex}"></span>
        <span class="class-name">${info.label}</span>
        <span class="class-count">0</span>
      `;
      dom.classList.appendChild(row);
      classRefs[key] = { row, countEl: row.querySelector('.class-count') };
    });
  }

  function updateClassList(detections) {
    const counts = {};
    TARGET_CLASSES.forEach((k) => (counts[k] = 0));
    detections.forEach((d) => { if (counts[d.class] !== undefined) counts[d.class]++; });

    const sig = TARGET_CLASSES.map((k) => counts[k]).join(',') + '|' + detections.length;
    if (sig === lastCountSig) return; // evita tocar el DOM si no cambió nada
    lastCountSig = sig;

    TARGET_CLASSES.forEach((key) => {
      const ref = classRefs[key];
      const n = counts[key];
      ref.countEl.textContent = n;
      ref.row.classList.toggle('active', n > 0);
    });

    dom.countValue.textContent = detections.length;
  }

  // ------------------------------------------------------------
  // THREE.JS SCENE
  // ------------------------------------------------------------
  let renderer, scene, camera;
  let grid, particleSystem, scanRing, energyCore;
  let entitiesGroup;
  const entities = [];
  const clock = new THREE.Clock();
  const orbit = { yaw: 0, pitch: 0.38, radius: 16, targetYaw: 0, targetPitch: 0.38, dragging: false, lastX: 0, lastY: 0 };

  function initThree() {
    const canvas = dom.scene;
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: false,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(getRenderPixelRatio());
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setClearColor(0x04060d, 1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;

    scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x04060d, 0.02);

    camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 200);
    updateCamera();

    // Luces neón: cian, magenta y un toque lima
    scene.add(new THREE.AmbientLight(0x334d80, 0.9));
    const key = new THREE.DirectionalLight(0x7dd3fc, 1.2);
    key.position.set(6, 12, 8);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xf472b6, 0.75);
    fill.position.set(-8, 6, -4);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0xa3e635, 0.45);
    rim.position.set(0, 5, -10);
    scene.add(rim);

    // Rejilla luminosa
    grid = new THREE.GridHelper(44, 44, 0x1e6a8a, 0x0b2536);
    grid.position.y = 0;
    grid.material.transparent = true;
    grid.material.opacity = 0.75;
    scene.add(grid);

    // Suelo oscuro
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(120, 120),
      new THREE.MeshBasicMaterial({ color: 0x040811, transparent: true, opacity: 1 })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.01;
    scene.add(ground);

    // Plataforma central
    const platform = new THREE.Mesh(
      new THREE.CylinderGeometry(2.2, 2.6, 0.25, 48),
      new THREE.MeshStandardMaterial({
        color: 0x0a1a2a, emissive: 0x0e7490, emissiveIntensity: 0.8,
        metalness: 0.55, roughness: 0.3,
      })
    );
    platform.position.y = 0.12;
    scene.add(platform);

    scanRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.3, 0.04, 16, 100),
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending,
      })
    );
    scanRing.rotation.x = Math.PI / 2;
    scanRing.position.y = 0.28;
    scene.add(scanRing);

    const ring2 = new THREE.Mesh(
      new THREE.TorusGeometry(1.4, 0.025, 16, 100),
      new THREE.MeshBasicMaterial({
        color: 0xf472b6, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending,
      })
    );
    ring2.rotation.x = Math.PI / 2;
    ring2.position.y = 0.28;
    scene.add(ring2);
    scanRing.userData.ring2 = ring2;

    // Núcleo de energía (cian con wire magenta)
    energyCore = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.55, 1),
      new THREE.MeshStandardMaterial({
        color: 0x67e8f9, emissive: 0x22d3ee, emissiveIntensity: 1.3,
        metalness: 0.35, roughness: 0.2, transparent: true, opacity: 0.96,
      })
    );
    energyCore.position.y = 1.2;
    scene.add(energyCore);

    const coreWire = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.78, 1),
      new THREE.MeshBasicMaterial({
        color: 0xa78bfa, wireframe: true, transparent: true, opacity: 0.55,
        blending: THREE.AdditiveBlending,
      })
    );
    energyCore.add(coreWire);
    energyCore.userData.wire = coreWire;

    // Haz vertical
    const beam = new THREE.Mesh(
      new THREE.CylinderGeometry(0.06, 0.6, 6, 24, 1, true),
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee, transparent: true, opacity: 0.22,
        side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false,
      })
    );
    beam.position.y = 3.2;
    scene.add(beam);

    // Partículas (cantidad reducida para mantener fluidez)
    particleSystem = createParticles(260);
    scene.add(particleSystem);

    // Nebulosas de color de fondo: dan profundidad y evitan el aspecto apagado
    const nebulae = [
      { hex: '#22d3ee', pos: [-24, 13, -38], scale: 46, opacity: 0.32 },
      { hex: '#f472b6', pos: [26, 16, -42], scale: 52, opacity: 0.26 },
      { hex: '#a78bfa', pos: [0, 24, -52], scale: 60, opacity: 0.2 },
    ];
    for (const n of nebulae) {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: makeGlowTexture(n.hex),
        color: new THREE.Color(n.hex),
        transparent: true,
        opacity: n.opacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }));
      sprite.position.set(n.pos[0], n.pos[1], n.pos[2]);
      sprite.scale.set(n.scale, n.scale, 1);
      scene.add(sprite);
    }

    // Group for detection entities
    entitiesGroup = new THREE.Group();
    scene.add(entitiesGroup);

    // Anillos decorativos
    const ringColors = [0x22d3ee, 0xf472b6];
    for (let i = 0; i < 2; i++) {
      const r = new THREE.Mesh(
        new THREE.TorusGeometry(5 + i * 2.2, 0.015, 8, 96),
        new THREE.MeshBasicMaterial({
          color: ringColors[i], transparent: true, opacity: 0.24 - i * 0.05,
          blending: THREE.AdditiveBlending,
        })
      );
      r.rotation.x = Math.PI / 2;
      r.position.y = 0.02;
      scene.add(r);
    }

    setupOrbitControls(canvas);
    window.addEventListener('resize', onResize);
  }

  function createParticles(count) {
    const geo = new THREE.BufferGeometry();
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const speeds = new Float32Array(count);
    const palette = [
      new THREE.Color(0x22d3ee), new THREE.Color(0xf472b6),
      new THREE.Color(0xa3e635), new THREE.Color(0xa78bfa),
      new THREE.Color(0xfbbf24),
    ];
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const r = 4 + Math.random() * 35;
      const theta = Math.random() * Math.PI * 2;
      positions[i3] = Math.cos(theta) * r;
      positions[i3 + 1] = Math.random() * 18;
      positions[i3 + 2] = Math.sin(theta) * r;
      const c = palette[Math.floor(Math.random() * palette.length)];
      colors[i3] = c.r; colors[i3 + 1] = c.g; colors[i3 + 2] = c.b;
      speeds[i] = 0.15 + Math.random() * 0.4;
    }
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('speed', new THREE.BufferAttribute(speeds, 1));
    const mat = new THREE.PointsMaterial({
      size: 0.1, vertexColors: true, transparent: true, opacity: 0.9,
      blending: THREE.AdditiveBlending, depthWrite: false
    });
    return new THREE.Points(geo, mat);
  }

  function updateCamera() {
    const p = orbit.pitch;
    const y = orbit.yaw;
    const r = orbit.radius;
    const cosP = Math.cos(p);
    camera.position.set(Math.sin(y) * cosP * r, Math.sin(p) * r + 2.5, Math.cos(y) * cosP * r);
    camera.lookAt(0, 1.2, 0);
  }

  function setupOrbitControls(canvas) {
    const onDown = (e) => { orbit.dragging = true; orbit.lastX = e.clientX; orbit.lastY = e.clientY; };
    const onMove = (e) => {
      if (!orbit.dragging) return;
      const dx = e.clientX - orbit.lastX;
      const dy = e.clientY - orbit.lastY;
      orbit.lastX = e.clientX; orbit.lastY = e.clientY;
      orbit.targetYaw -= dx * 0.005;
      orbit.targetPitch += dy * 0.004;
      orbit.targetPitch = Math.max(0.1, Math.min(1.35, orbit.targetPitch));
    };
    const onUp = () => { orbit.dragging = false; };
    canvas.addEventListener('pointerdown', onDown);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      orbit.radius += e.deltaY * 0.01;
      orbit.radius = Math.max(7, Math.min(35, orbit.radius));
    }, { passive: false });

    let lastPinch = null;
    canvas.addEventListener('touchmove', (e) => {
      if (e.touches.length === 2) {
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        const dist = Math.hypot(dx, dy);
        if (lastPinch !== null) {
          orbit.radius -= (dist - lastPinch) * 0.03;
          orbit.radius = Math.max(7, Math.min(35, orbit.radius));
        }
        lastPinch = dist;
      }
    }, { passive: true });
    canvas.addEventListener('touchend', () => { lastPinch = null; }, { passive: true });
  }

  function getRenderPixelRatio() {
    // Limitamos el total de píxeles renderizados: pantallas 4K no necesitan
    // renderizar a resolución nativa para que la escena se vea fluida.
    const maxPixels = 2.4e6;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const area = Math.max(1, window.innerWidth * window.innerHeight);
    return Math.max(1, Math.min(dpr, Math.sqrt(maxPixels / area)));
  }

  function onResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(getRenderPixelRatio());
    renderer.setSize(window.innerWidth, window.innerHeight);
  }
  // ------------------------------------------------------------
  // 3D ENTITIES (one per detection)
  // ------------------------------------------------------------
  const labelTextureCache = new Map();
  const glowTextureCache = new Map();

  function makeGlowTexture(colorHex) {
    if (glowTextureCache.has(colorHex)) return glowTextureCache.get(colorHex);
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const ctx = c.getContext('2d');
    const rgb = new THREE.Color(colorHex);
    const r = Math.round(rgb.r * 255), g = Math.round(rgb.g * 255), b = Math.round(rgb.b * 255);
    const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    grad.addColorStop(0, `rgba(${r},${g},${b},0.85)`);
    grad.addColorStop(0.35, `rgba(${r},${g},${b},0.25)`);
    grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    glowTextureCache.set(colorHex, tex);
    return tex;
  }

  function makeLabelTexture(text, colorHex) {
    const key = text + '|' + colorHex;
    if (labelTextureCache.has(key)) return labelTextureCache.get(key);

    const c = document.createElement('canvas');
    c.width = 256; c.height = 64;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);
    // Reduce la fuente si el texto (p. ej. "Persona: Fernández") es largo.
    let size = 28;
    ctx.font = `bold ${size}px "Orbitron", sans-serif`;
    while (size > 12 && ctx.measureText(text).width > 220) {
      size -= 1;
      ctx.font = `bold ${size}px "Orbitron", sans-serif`;
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(3,8,18,0.88)';
    roundRect(ctx, 8, 10, 240, 44, 8); ctx.fill();
    ctx.strokeStyle = colorHex;
    ctx.lineWidth = 2;
    ctx.shadowColor = colorHex;
    ctx.shadowBlur = 12;
    roundRect(ctx, 8, 10, 240, 44, 8); ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = '#eaffff';
    ctx.fillText(text, 128, 34);
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    labelTextureCache.set(key, tex);
    return tex;
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function buildEntityMesh(classKey) {
    const info = CLASS_INFO[classKey];
    const color = info.color;
    const group = new THREE.Group();

    // Lambert es mucho más barato que Standard para estas piezas
    const mat = new THREE.MeshLambertMaterial({
      color, emissive: new THREE.Color(color), emissiveIntensity: 0.55
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color, wireframe: true, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending
    });
    const glowMat = new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false
    });

    let mesh;
    switch (info.shape) {
      case 'humanoid': {
        mesh = new THREE.Group();
        const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.35, 0.9, 6, 12), mat);
        body.position.y = 1.1;
        const head = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 16), mat);
        head.position.y = 1.95;
        const base = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.7, 0.12, 24), wireMat);
        base.position.y = 0.06;
        const glow = new THREE.Mesh(new THREE.CapsuleGeometry(0.45, 1.0, 6, 12), glowMat);
        glow.position.y = 1.1;
        mesh.add(body, head, base, glow);
        break;
      }
      case 'bottle': {
        mesh = new THREE.Group();
        const body = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.32, 1.1, 20), mat);
        body.position.y = 0.75;
        const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.18, 0.35, 16), mat);
        neck.position.y = 1.45;
        const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.13, 0.1, 16), mat);
        cap.position.y = 1.67;
        mesh.add(body, neck, cap);
        break;
      }
      case 'chair': {
        mesh = new THREE.Group();
        const seat = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.12, 1.0), mat);
        seat.position.y = 0.7;
        const back = new THREE.Mesh(new THREE.BoxGeometry(1.0, 1.0, 0.12), mat);
        back.position.set(0, 1.25, -0.44);
        const legGeo = new THREE.CylinderGeometry(0.05, 0.05, 0.7, 8);
        [[-0.4,-0.4],[0.4,-0.4],[-0.4,0.4],[0.4,0.4]].forEach(([x,z]) => {
          const leg = new THREE.Mesh(legGeo, mat);
          leg.position.set(x, 0.35, z);
          mesh.add(leg);
        });
        mesh.add(seat, back);
        break;
      }
      case 'laptop': {
        mesh = new THREE.Group();
        const base = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.08, 1.0), mat);
        base.position.y = 0.5;
        const screen = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.9, 0.06), mat);
        screen.position.set(0, 1.0, -0.45);
        screen.rotation.x = -0.18;
        const display = new THREE.Mesh(
          new THREE.PlaneGeometry(1.15, 0.72),
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.25, side: THREE.DoubleSide, blending: THREE.AdditiveBlending })
        );
        display.position.set(0, 1.0, -0.41);
        display.rotation.x = -0.18;
        mesh.add(base, screen, display);
        break;
      }
      case 'mouse': {
        mesh = new THREE.Group();
        const body = new THREE.Mesh(new THREE.SphereGeometry(0.38, 20, 16, 0, Math.PI * 2, 0, Math.PI / 2), mat);
        body.scale.set(0.85, 0.55, 1.25);
        body.position.y = 0.25;
        const base = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.34, 0.1, 20), mat);
        base.scale.z = 1.25;
        base.position.y = 0.12;
        mesh.add(base, body);
        break;
      }
      case 'keyboard': {
        mesh = new THREE.Group();
        const base = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.1, 0.7), mat);
        base.position.y = 0.35;
        const keys = new THREE.Mesh(
          new THREE.BoxGeometry(1.6, 0.05, 0.52),
          new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.55 })
        );
        keys.position.y = 0.42;
        mesh.add(base, keys);
        break;
      }
      case 'phone': {
        mesh = new THREE.Group();
        const body = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.9, 0.06), mat);
        body.position.y = 0.85;
        const screen = new THREE.Mesh(
          new THREE.PlaneGeometry(0.36, 0.74),
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.3, side: THREE.DoubleSide, blending: THREE.AdditiveBlending })
        );
        screen.position.set(0, 0.85, 0.035);
        mesh.add(body, screen);
        break;
      }
      default: {
        mesh = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.8, 0.8), mat);
        mesh.position.y = 0.5;
      }
    }

    group.add(mesh);

    // Base ring
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.55, 0.72, 48),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, side: THREE.DoubleSide, blending: THREE.AdditiveBlending })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.03;
    group.add(ring);

    // Label
    const labelTex = makeLabelTexture(info.label, info.hex);
    const labelMat = new THREE.SpriteMaterial({ map: labelTex, transparent: true, depthWrite: false });
    const sprite = new THREE.Sprite(labelMat);
    sprite.scale.set(1.8, 0.45, 1);
    sprite.position.y = 2.6;
    group.add(sprite);

    group.userData = { classKey, ring, sprite, info, floatPhase: Math.random() * Math.PI * 2 };
    return group;
  }

  function spawnEntity(classKey, anchorPos) {
    const mesh = buildEntityMesh(classKey);
    mesh.position.copy(anchorPos);
    mesh.scale.setScalar(0.01);
    entitiesGroup.add(mesh);
    const ent = {
      mesh, classKey,
      life: 1.0, maxLife: 1.0,
      targetPos: anchorPos.clone(), targetScale: 1, age: 0,
      identity: null,
      labelText: CLASS_INFO[classKey] ? CLASS_INFO[classKey].label : classKey,
      width: 0, height: 0,
    };
    entities.push(ent);
    return ent;
  }

  // Cambia la etiqueta flotante de una entidad (p. ej. al reconocer a una persona).
  function setEntityLabel(ent, text) {
    if (ent.labelText === text) return;
    ent.labelText = text;
    const sprite = ent.mesh.userData.sprite;
    if (!sprite) return;
    sprite.material.map = makeLabelTexture(text, ent.mesh.userData.info.hex);
    sprite.material.needsUpdate = true;
  }

  function removeEntity(ent) {
    entitiesGroup.remove(ent.mesh);
    ent.mesh.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        // No liberamos m.map: las texturas de etiqueta son compartidas/cacheadas
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  }

  function detectionToWorld(det, index, total) {
    const vw = det._vw || 640;
    const vh = det._vh || 480;
    const cx = (det.bbox[0] + det.bbox[2] / 2) / vw;
    const cy = (det.bbox[1] + det.bbox[3] / 2) / vh;
    // Mirror X to feel natural (user-facing camera)
    const mirroredCx = state.mirrored ? (1 - cx) : cx;
    const worldX = (mirroredCx - 0.5) * 14;
    const worldZ = (cy - 0.5) * 10;
    const spread = (index - (total - 1) / 2) * 0.4;
    return new THREE.Vector3(worldX + spread * 0.3, 0, worldZ + spread * 0.2);
  }

  function detectionCenterNorm(det) {
    const vw = det._vw || 640;
    const vh = det._vh || 480;
    return {
      nx: (det.bbox[0] + det.bbox[2] / 2) / vw,
      ny: (det.bbox[1] + det.bbox[3] / 2) / vh,
    };
  }

  // Devuelve el nombre reconocido para esta detección de persona, si lo hay.
  function lookupIdentity(det) {
    if (det._identity) return det._identity;
    const { nx, ny } = detectionCenterNorm(det);
    const now = performance.now();
    let best = null;
    let bestDist = 0.14; // distancia normalizada máxima
    for (const entry of state.identityCache) {
      if (now - entry.t > 5000) continue;
      const d = Math.hypot(entry.nx - nx, entry.ny - ny);
      if (d < bestDist) { bestDist = d; best = entry.name; }
    }
    return best;
  }

  function rememberIdentity(det, name, ttlMs) {
    const { nx, ny } = detectionCenterNorm(det);
    const now = performance.now();
    state.identityCache.push({ nx, ny, name, t: now });
    const ttl = ttlMs || 6000;
    state.identityCache = state.identityCache.filter((e) => now - e.t <= ttl);
  }

  function syncEntities(detections) {
    for (const ent of entities) ent._matched = false;

    detections.forEach((det, i) => {
      const pos = detectionToWorld(det, i, detections.length);
      let best = null;
      let bestDist = Infinity;
      for (const ent of entities) {
        if (ent._matched || ent.classKey !== det.class) continue;
        const d = ent.targetPos.distanceTo(pos);
        if (d < bestDist) { bestDist = d; best = ent; }
      }

      const vw = det._vw || 640;
      const vh = det._vh || 480;
      const area = (det.bbox[2] * det.bbox[3]) / (vw * vh);
      const targetScale = 0.75 + Math.min(1.4, area * 6);

      // Identidad reconocida (se conserva entre frames vía caché).
      const identity = det.class === 'person' ? lookupIdentity(det) : null;

      // Reutilizamos siempre la entidad de la misma clase más cercana.
      // Así se evita crear/destruir objetos 3D en cada frame.
      if (best) {
        best._matched = true;
        best.life = Math.min(1, best.life + 0.2);
        best.targetPos.lerp(pos, 0.35);
        best.targetScale = targetScale;
        best.width = det.width || 0;
        best.height = det.height || 0;
        // No borramos la identidad si en este frame aún no se reconoció.
        if (det.class === 'person' && identity) best.identity = identity;
      } else {
        const ent = spawnEntity(det.class, pos);
        ent._matched = true;
        ent.life = 0.6;
        ent.targetScale = targetScale;
        ent.width = det.width || 0;
        ent.height = det.height || 0;
        if (det.class === 'person') ent.identity = identity;
      }
    });

    // Actualiza la etiqueta 3D de las personas cuando cambia su identidad.
    for (const ent of entities) {
      if (ent.classKey !== 'person') continue;
      const text = ent.identity ? `Persona: ${ent.identity}` : 'Persona';
      setEntityLabel(ent, text);
    }

    for (const ent of entities) {
      if (!ent._matched) ent.life -= 0.06;
    }
    for (let i = entities.length - 1; i >= 0; i--) {
      if (entities[i].life <= 0) { removeEntity(entities[i]); entities.splice(i, 1); }
    }
  }

  function updateEntities(dt, time) {
    for (const ent of entities) {
      ent.age += dt;
      ent.mesh.position.lerp(ent.targetPos, 0.06);
      const floatY = Math.sin(time * 1.4 + ent.mesh.userData.floatPhase) * 0.08;
      ent.mesh.position.y = floatY;

      const s = ent.targetScale * Math.min(1, ent.life * 1.5);
      const cur = ent.mesh.scale.x;
      const ns = cur + (s - cur) * 0.08;
      ent.mesh.scale.setScalar(Math.max(0.001, ns));

      // Sin recorrer todos los materiales cada frame: sólo la etiqueta
      const opacity = Math.max(0, Math.min(1, ent.life));
      const sprite = ent.mesh.userData.sprite;
      if (sprite) sprite.material.opacity = opacity;

      const ring = ent.mesh.userData.ring;
      if (ring) {
        ring.rotation.z += dt * 0.6;
        const pulse = 1 + Math.sin(time * 2.2 + ent.mesh.userData.floatPhase) * 0.08;
        ring.scale.setScalar(pulse);
      }
    }
  }

  // ------------------------------------------------------------
  // WEBCAM
  // ------------------------------------------------------------
  async function startWebcam() {
    setStatus('Solicitando cámara...', 'loading');
    const stream = await navigator.mediaDevices.getUserMedia({
      // 640x480 es suficiente para detectar y mucho más ligero que 720p/1080p
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    dom.video.srcObject = stream;
    await dom.video.play();
    await new Promise((resolve) => {
      if (dom.video.readyState >= 2) return resolve();
      dom.video.onloadedmetadata = () => resolve();
    });
    state.videoReady = true;

    const vw = dom.video.videoWidth || 640;
    const vh = dom.video.videoHeight || 480;
    dom.debug.width = vw;
    dom.debug.height = vh;
  }

  function stopWebcam() {
    const stream = dom.video.srcObject;
    if (stream) { stream.getTracks().forEach((t) => t.stop()); dom.video.srcObject = null; }
    state.videoReady = false;
  }

  // ------------------------------------------------------------
  // DETECTION MODEL (YOLO26n + ONNX Runtime Web)
  // ------------------------------------------------------------
  async function loadModel() {
    setStatus('Cargando modelo YOLO...', 'loading');
    dom.modelValue.textContent = 'cargando...';
    if (!window.YoloDetector) {
      throw new Error('No se pudo cargar el detector YOLO (web/yolo.js).');
    }
    const info = await window.YoloDetector.load();
    state.model = window.YoloDetector;
    state.modelName = `${info.name} (${info.backend})`;
    dom.modelValue.textContent = `${info.name} / ${info.backend}`;
    return state.model;
  }

  async function detectFrame() {
    if (!state.running || state.paused || state.detecting || !state.model || !state.videoReady) return;
    if (dom.video.readyState < 2) return;
    state.detecting = true;
    const t0 = performance.now();
    try {
      // YOLO hace su propio letterbox a 640x640 y devuelve las cajas ya
      // convertidas a píxeles del vídeo original.
      const predictions = await state.model.detect(dom.video, { threshold: state.threshold });
      const t1 = performance.now();
      state.lastInferMs = t1 - t0;

      const vw = dom.video.videoWidth || 640;
      const vh = dom.video.videoHeight || 480;

      const filtered = [];
      for (const p of predictions) {
        if (!TARGET_CLASSES.includes(p.class)) continue;
        if (p.score < state.threshold) continue;
        filtered.push({
          class: p.class,
          score: p.score,
          bbox: p.bbox,
          // dimensiones en píxeles del objeto detectado
          width: Math.round(p.bbox[2]),
          height: Math.round(p.bbox[3]),
          _vw: vw,
          _vh: vh,
        });
      }

      state.lastDetections = filtered;
      syncEntities(filtered);
      drawDebug(filtered);
      updateClassList(filtered);
      dom.inferValue.textContent = state.lastInferMs.toFixed(0) + ' ms';

      // Reconocimiento facial en segundo plano (~1 vez por segundo).
      const nowFace = performance.now();
      if (faces.modelsReady && faces.known.length && !faces.busy &&
          nowFace - faces.lastRecognizeAt >= 900) {
        faces.lastRecognizeAt = nowFace;
        recognizePersons(filtered); // actualiza la caché y la etiqueta de la entidad
      }
    } catch (err) {
      console.error('Error de detección:', err);
      setStatus('Error en detección (ver consola)', 'error');
    } finally {
      state.detecting = false;
    }
  }

  // ------------------------------------------------------------
  // DEBUG OVERLAY (2D boxes over video)
  // ------------------------------------------------------------
  function drawDebug(detections) {
    const canvas = dom.debug;
    const ctx = canvas.getContext('2d');
    const vw = dom.video.videoWidth || 640;
    const vh = dom.video.videoHeight || 480;
    if (canvas.width !== vw || canvas.height !== vh) { canvas.width = vw; canvas.height = vh; }
    ctx.clearRect(0, 0, vw, vh);

    ctx.save();
    if (state.mirrored) { ctx.translate(vw, 0); ctx.scale(-1, 1); }

    detections.forEach((det) => {
      const info = CLASS_INFO[det.class];
      const [x, y, w, h] = det.bbox;
      const color = info ? info.hex : '#22d3ee';
      const label = info ? info.label : det.class;
      const score = Math.round(det.score * 100);

      ctx.save();
      ctx.shadowColor = color;
      ctx.shadowBlur = 12;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x, y, w, h);

      const cLen = Math.min(18, w / 4, h / 4);
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(x, y + cLen); ctx.lineTo(x, y); ctx.lineTo(x + cLen, y);
      ctx.moveTo(x + w - cLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cLen);
      ctx.moveTo(x + w, y + h - cLen); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - cLen, y + h);
      ctx.moveTo(x + cLen, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - cLen);
      ctx.stroke();
      ctx.restore();

      let text;
      if (det.class === 'person') {
        // Las personas muestran identidad (si ya fueron reconocidas).
        const id = lookupIdentity(det);
        text = id ? `${label}: ${id} ${score}%` : `${label} ${score}%`;
      } else {
        // Los objetos muestran ancho y alto de su caja en píxeles.
        const dw = det.width || Math.round(w);
        const dh = det.height || Math.round(h);
        text = `${label} ${dw}×${dh}px · ${score}%`;
      }
      ctx.font = 'bold 16px "Share Tech Mono", monospace';
      const tw = ctx.measureText(text).width;
      const th = 20;
      const ly = y - 8 < th ? y + h + th + 4 : y - 6;
      ctx.fillStyle = 'rgba(3,8,18,0.9)';
      ctx.fillRect(x, ly - th + 4, tw + 10, th);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, ly - th + 4, tw + 10, th);
      ctx.fillStyle = color;
      if (state.mirrored) {
        ctx.save();
        ctx.translate(x + tw / 2 + 5, 0);
        ctx.scale(-1, 1);
        ctx.fillText(text, -(tw / 2), ly);
        ctx.restore();
      } else {
        ctx.fillText(text, x + 5, ly);
      }
    });
    ctx.restore();
  }

  // ------------------------------------------------------------
  // FACE RECOGNITION: utilidades
  // ------------------------------------------------------------
  function faceSetStatus(msg, kind) {
    if (!dom.faceStatus) return;
    dom.faceStatus.textContent = msg;
    dom.faceStatus.className = 'face-status' + (kind ? ' ' + kind : '');
  }

  function loadScriptOnce(src) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[data-src="${src}"]`);
      if (existing) {
        if (existing.dataset.loaded === '1') return resolve();
        existing.addEventListener('load', () => resolve());
        existing.addEventListener('error', () => reject(new Error('No se pudo cargar ' + src)));
        return;
      }
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.dataset.src = src;
      s.onload = () => { s.dataset.loaded = '1'; resolve(); };
      s.onerror = () => reject(new Error('No se pudo cargar ' + src));
      document.head.appendChild(s);
    });
  }

  function euclidean(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; sum += d * d; }
    return Math.sqrt(sum);
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('No se pudo cargar la imagen'));
      img.src = src;
    });
  }

  function imageToThumb(source, maxW) {
    const sw = source.videoWidth || source.naturalWidth || source.width;
    const sh = source.videoHeight || source.naturalHeight || source.height;
    if (!sw || !sh) return '';
    const scale = Math.min(1, (maxW || 160) / sw);
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(sw * scale));
    c.height = Math.max(1, Math.round(sh * scale));
    c.getContext('2d').drawImage(source, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.72);
  }

  async function faceDescriptor(source, inputSize) {
    if (!faces.netsReady) return null;
    const options = new faceapi.TinyFaceDetectorOptions({
      inputSize: inputSize || 320,
      scoreThreshold: 0.42,
    });
    const result = await faceapi
      .detectSingleFace(source, options)
      .withFaceLandmarks()
      .withFaceDescriptor();
    return result ? result.descriptor : null;
  }

  // Intenta varias resoluciones (útil para fotos grandes o rostros pequeños).
  async function faceDescriptorMulti(source) {
    for (const size of [320, 416, 512]) {
      const descriptor = await faceDescriptor(source, size);
      if (descriptor) return descriptor;
    }
    return null;
  }

  function matchFace(descriptor) {
    if (!faces.known.length) return null;
    let bestDist = Infinity;
    let bestName = null;
    for (const known of faces.known) {
      if (!known.descriptor) continue;
      const d = euclidean(descriptor, known.descriptor);
      if (d < bestDist) { bestDist = d; bestName = known.name; }
    }
    return bestDist <= FACE_MATCH_DISTANCE ? bestName : null;
  }

  // ------------------------------------------------------------
  // FACE RECOGNITION: persistencia local
  // ------------------------------------------------------------
  function loadKnownFromStorage() {
    try {
      const raw = localStorage.getItem(KNOWN_FACES_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return;
      faces.known = parsed
        .filter((f) => f && f.name && Array.isArray(f.descriptor))
        .map((f) => ({
          name: f.name,
          descriptor: Float32Array.from(f.descriptor),
          thumb: f.thumb || '',
          source: 'usuario',
        }));
    } catch (err) {
      console.warn('No se pudo leer el registro de rostros:', err);
    }
  }

  function persistKnown() {
    try {
      const data = faces.known
        .filter((f) => f.source !== 'proyecto')
        .map((f) => ({ name: f.name, descriptor: Array.from(f.descriptor), thumb: f.thumb }));
      localStorage.setItem(KNOWN_FACES_KEY, JSON.stringify(data));
    } catch (err) {
      console.warn('No se pudo guardar el registro de rostros:', err);
    }
  }

  // ------------------------------------------------------------
  // FACE RECOGNITION: carga de modelos (bajo demanda)
  // ------------------------------------------------------------
  function loadFaceModels() {
    if (faces.modelsReady) return Promise.resolve(true);
    if (faces.loading) return faces.loadingPromise;

    faces.loading = true;
    faceSetStatus('Cargando reconocimiento facial…');

    faces.loadingPromise = (async () => {
      if (typeof faceapi === 'undefined') {
        await loadScriptOnce('./vendor/face-api.min.js');
      }
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(FACE_MODEL_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(FACE_MODEL_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(FACE_MODEL_URL),
      ]);
      faces.netsReady = true;
      loadKnownFromStorage();
      await importProjectFaces();
      renderFaceList();
      faces.modelsReady = true;
      faceSetStatus(
        faces.known.length
          ? `Reconocimiento listo (${faces.known.length} rostro${faces.known.length === 1 ? '' : 's'}).`
          : 'Reconocimiento listo. Presiona S para capturar.',
        'ok'
      );
      return true;
    })()
      .catch((err) => {
        console.error('Error cargando reconocimiento facial:', err);
        faceSetStatus('No se pudo cargar el reconocimiento facial.', 'err');
        throw err;
      })
      .finally(() => {
        faces.loading = false;
      });

    return faces.loadingPromise;
  }

  // Importa (mejor esfuerzo) las fotos de la carpeta rostros_conocidos del proyecto.
  async function importProjectFaces() {
    if (faces.builtinTried || !faces.netsReady) return;
    faces.builtinTried = true;
    try {
      const res = await fetch('../rostros_conocidos/', { cache: 'no-store' });
      if (!res.ok) return;
      const html = await res.text();
      const files = new Set();
      const re = /href="([^"]+\.(?:jpe?g|png|bmp|webp))"/gi;
      let m;
      while ((m = re.exec(html))) {
        let name = m[1];
        if (name.includes('/')) name = name.split('/').pop();
        files.add(decodeURIComponent(name));
      }
      for (const file of files) {
        const name = file.replace(/\.[^.]+$/, '');
        if (faces.known.some((f) => f.name.toLowerCase() === name.toLowerCase())) continue;
        try {
          const img = await loadImageElement('../rostros_conocidos/' + encodeURIComponent(file));
          const descriptor = await faceDescriptorMulti(img);
          if (!descriptor) continue;
          faces.known.push({ name, descriptor, thumb: imageToThumb(img, 160), source: 'proyecto' });
        } catch (_) { /* archivo inválido: se omite */ }
      }
    } catch (_) {
      /* La carpeta puede no estar disponible por HTTP: se ignora. */
    }
  }

  // ------------------------------------------------------------
  // FACE RECOGNITION: captura + guardado (S / R)
  // ------------------------------------------------------------
  function showFacePreview(dataUrl) {
    if (!dom.facePreview || !dom.facePreviewImg) return;
    if (dataUrl) {
      dom.facePreviewImg.src = dataUrl;
      dom.facePreview.classList.add('has-img');
    } else {
      dom.facePreviewImg.removeAttribute('src');
      dom.facePreview.classList.remove('has-img');
    }
  }

  async function captureFaceFromVideo() {
    if (!state.videoReady || !dom.video || dom.video.readyState < 2) {
      faceSetStatus('Inicia la cámara primero para capturar un rostro.', 'err');
      return;
    }
    try {
      await loadFaceModels();
      faceSetStatus('Buscando rostro en la cámara…');
      const descriptor = await faceDescriptorMulti(dom.video);
      if (!descriptor) {
        faceSetStatus('No se detectó un rostro claro. Acércate o mejora la luz.', 'err');
        return;
      }
      faces.pending = { descriptor, thumb: imageToThumb(dom.video, 200) };
      showFacePreview(faces.pending.thumb);
      dom.faceSaveBtn.disabled = false;
      faceSetStatus('Rostro capturado. Escribe un nombre y presiona R para guardar.', 'ok');
      dom.faceName.focus();
    } catch (err) {
      console.error(err);
      faceSetStatus('Error al capturar el rostro.', 'err');
    }
  }

  async function captureFaceFromFile(file) {
    if (!file) return;
    try {
      await loadFaceModels();
      faceSetStatus('Analizando la imagen cargada…');
      const url = URL.createObjectURL(file);
      let img;
      try {
        img = await loadImageElement(url);
      } finally {
        setTimeout(() => URL.revokeObjectURL(url), 2000);
      }
      const descriptor = await faceDescriptorMulti(img);
      if (!descriptor) {
        faceSetStatus('La imagen no contiene un rostro reconocible.', 'err');
        return;
      }
      faces.pending = { descriptor, thumb: imageToThumb(img, 200) };
      showFacePreview(faces.pending.thumb);
      dom.faceSaveBtn.disabled = false;
      const suggested = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
      if (!dom.faceName.value && suggested) dom.faceName.value = suggested;
      faceSetStatus('Foto cargada. Escribe un nombre y presiona R para guardar.', 'ok');
      dom.faceName.focus();
    } catch (err) {
      console.error(err);
      faceSetStatus('No se pudo cargar la imagen.', 'err');
    }
  }

  function savePendingFace() {
    const name = (dom.faceName.value || '').trim();
    if (!name) {
      faceSetStatus('Escribe un nombre antes de guardar.', 'err');
      dom.faceName.focus();
      return;
    }
    if (!faces.pending) {
      faceSetStatus('Primero captura un rostro con S (o carga una foto).', 'err');
      return;
    }
    const entry = { name, descriptor: faces.pending.descriptor, thumb: faces.pending.thumb, source: 'usuario' };
    const idx = faces.known.findIndex((f) => f.name.toLowerCase() === name.toLowerCase());
    if (idx >= 0) faces.known[idx] = entry; else faces.known.push(entry);
    persistKnown();
    renderFaceList();
    faces.pending = null;
    showFacePreview(null);
    dom.faceSaveBtn.disabled = true;
    dom.faceName.value = '';
    faceSetStatus(`Guardado: ${name}. Ya se puede reconocer en la cámara.`, 'ok');
  }

  function deleteKnownFace(name) {
    const idx = faces.known.findIndex((f) => f.name === name);
    if (idx < 0) return;
    faces.known.splice(idx, 1);
    persistKnown();
    renderFaceList();
    faceSetStatus(`Rostro eliminado: ${name}.`);
  }

  function renderFaceList() {
    if (!dom.faceList) return;
    dom.faceList.innerHTML = '';
    faces.known.forEach((f) => {
      const chip = document.createElement('div');
      chip.className = 'face-chip';
      const img = document.createElement('img');
      img.alt = f.name;
      if (f.thumb) img.src = f.thumb;
      const nameEl = document.createElement('span');
      nameEl.className = 'face-chip-name';
      nameEl.textContent = f.name;
      const srcEl = document.createElement('span');
      srcEl.className = 'face-chip-src';
      srcEl.textContent = f.source === 'proyecto' ? 'proyecto' : 'local';
      const del = document.createElement('button');
      del.className = 'face-del';
      del.type = 'button';
      del.title = 'Eliminar';
      del.textContent = '×';
      del.addEventListener('click', () => deleteKnownFace(f.name));
      chip.appendChild(img);
      chip.appendChild(nameEl);
      chip.appendChild(srcEl);
      chip.appendChild(del);
      dom.faceList.appendChild(chip);
    });
  }

  // S: captura el rostro actual (si no hay cámara, abre un archivo).
  function faceCaptureShortcut() {
    if (state.videoReady) captureFaceFromVideo();
    else if (dom.faceFileInput) dom.faceFileInput.click();
  }

  // ------------------------------------------------------------
  // FACE RECOGNITION: reconocimiento en tiempo real
  // ------------------------------------------------------------
  async function recognizePersons(detections) {
    if (!faces.modelsReady || !faces.known.length || faces.busy) return;
    const persons = detections.filter((d) => d.class === 'person');
    if (!persons.length || !dom.video || dom.video.readyState < 2) return;

    faces.busy = true;
    try {
      const options = new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.4 });
      const results = await faceapi
        .detectAllFaces(dom.video, options)
        .withFaceLandmarks()
        .withFaceDescriptors();
      if (!results.length) return;

      for (const r of results) {
        const box = r.detection.box;
        const cx = box.x + box.width / 2;
        const cy = box.y + box.height / 2;
        // Asigna la identidad a la persona cuya caja contiene el rostro.
        let target = null;
        let bestArea = Infinity;
        for (const p of persons) {
          const [px, py, pw, ph] = p.bbox;
          if (cx >= px && cx <= px + pw && cy >= py && cy <= py + ph) {
            const area = pw * ph;
            if (area < bestArea) { bestArea = area; target = p; }
          }
        }
        if (!target) continue;
        const name = matchFace(r.descriptor);
        target._identity = name || undefined;
        if (name) {
          rememberIdentity(target, name);
          // Actualiza de inmediato la entidad 3D correspondiente.
          const idx = detections.indexOf(target);
          const pos = detectionToWorld(target, idx < 0 ? 0 : idx, detections.length);
          let bestEnt = null;
          let bestD = Infinity;
          for (const ent of entities) {
            if (ent.classKey !== 'person') continue;
            const d = ent.targetPos.distanceTo(pos);
            if (d < bestD) { bestD = d; bestEnt = ent; }
          }
          if (bestEnt) {
            bestEnt.identity = name;
            setEntityLabel(bestEnt, `Persona: ${name}`);
          }
        }
      }
    } catch (err) {
      /* El reconocimiento es opcional: nunca debe romper la detección. */
    } finally {
      faces.busy = false;
    }
  }

  // ------------------------------------------------------------
  // MAIN LOOPS
  // ------------------------------------------------------------
  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.05);
    const time = clock.elapsedTime;

    orbit.yaw += (orbit.targetYaw - orbit.yaw) * 0.05;
    orbit.pitch += (orbit.targetPitch - orbit.pitch) * 0.05;
    if (!orbit.dragging && state.running && !state.paused) {
      orbit.targetYaw += dt * 0.06;
    }
    updateCamera();

    if (scanRing) {
      scanRing.rotation.z += dt * 0.4;
      const s = 1 + Math.sin(time * 1.5) * 0.04;
      scanRing.scale.set(s, s, s);
      if (scanRing.userData.ring2) scanRing.userData.ring2.rotation.z -= dt * 0.6;
    }
    if (energyCore) {
      energyCore.rotation.y += dt * 0.5;
      energyCore.rotation.x += dt * 0.25;
      energyCore.position.y = 1.2 + Math.sin(time * 1.8) * 0.12;
      energyCore.material.emissiveIntensity = 0.7 + Math.sin(time * 2.2) * 0.25;
      if (energyCore.userData.wire) {
        energyCore.userData.wire.rotation.y -= dt * 0.8;
        energyCore.userData.wire.rotation.z += dt * 0.3;
      }
    }

    if (particleSystem) {
      const pos = particleSystem.geometry.attributes.position;
      const speeds = particleSystem.geometry.attributes.speed;
      for (let i = 0; i < pos.count; i++) {
        let py = pos.getY(i) + speeds.getX(i) * dt * 0.6;
        if (py > 18) py = 0;
        pos.setY(i, py);
      }
      pos.needsUpdate = true;
      particleSystem.rotation.y += dt * 0.01;
    }

    updateEntities(dt, time);

    state.frames++;
    const now = performance.now();
    if (now - state.fpsTimer >= 1000) {
      state.fps = state.frames;
      state.frames = 0;
      state.fpsTimer = now;
      dom.fpsValue.textContent = state.fps;
    }

    renderer.render(scene, camera);
  }

  async function detectionLoop() {
    const step = async () => {
      if (!state.running) return;
      const now = performance.now();
      // Detección adaptativa: si el equipo es lento, damos más margen entre
      // inferencias para que la escena 3D siga fluida.
      const gap = Math.max(state.detectInterval, state.lastInferMs * 1.15 + 15);
      if (!state.paused && !document.hidden && now - state.lastDetectAt >= gap) {
        state.lastDetectAt = now;
        await detectFrame();
      }
      setTimeout(step, 24);
    };
    step();
  }

  // ------------------------------------------------------------
  // CONTROLS
  // ------------------------------------------------------------
  async function startExperience() {
    if (state.running) return;
    if (autoEnterTimer) {
      clearTimeout(autoEnterTimer);
      autoEnterTimer = null;
    }
    try {
      dom.startBtn.disabled = true;
      dom.startBtnHero.disabled = true;
      // La portada desaparece de inmediato (a los 5 s), sin esperar a la cámara.
      dom.startScreen.classList.add('hidden');
      setStatus('Iniciando cámara…', 'loading');
      await startWebcam();
      if (!state.model) { await loadModel(); }
      state.running = true;
      state.paused = false;
      dom.startBtn.innerHTML = '<span class="btn-icon">●</span> ACTIVO';
      dom.startBtn.disabled = true;
      dom.pauseBtn.disabled = false;
      dom.flipBtn.disabled = false;
      setStatus('Detectando en tiempo real', 'live');
      detectionLoop();

      // Si ya hay personas registradas en el navegador, prepara el
      // reconocimiento en segundo plano sin frenar el arranque.
      if (faces.known.length && !faces.modelsReady) {
        setTimeout(() => { loadFaceModels().catch(() => {}); }, 2000);
      }
    } catch (err) {
      console.error(err);
      // Si falla la cámara/modelo, vuelve a mostrar la portada para reintentar.
      dom.startScreen.classList.remove('hidden');
      dom.startBtnHero.innerHTML = '<span class="btn-icon">◉</span> ENTRAR AL ENTORNO';
      setStatus('Error: ' + (err.message || err), 'error');
      dom.startBtn.disabled = false;
      dom.startBtnHero.disabled = false;
      dom.modelValue.textContent = 'error';
      alert('No se pudo iniciar la experiencia.\n\n' + (err.message || err) +
        '\n\nConsejos:\n- Permite el acceso a la cámara.\n- Sirve la carpeta por HTTP (no file://).\n  Ejemplo: python -m http.server 8000\n  Luego abre: http://localhost:8000/web/');
    }
  }

  function togglePause() {
    if (!state.running) return;
    state.paused = !state.paused;
    dom.pauseBtn.innerHTML = state.paused
      ? '<span class="btn-icon">▶</span> REANUDAR'
      : '<span class="btn-icon">⏸</span> PAUSAR';
    setStatus(state.paused ? 'En pausa' : 'Detectando en tiempo real', state.paused ? '' : 'live');
  }

  function toggleMirror() {
    state.mirrored = !state.mirrored;
    dom.video.classList.toggle('mirrored', state.mirrored);
    drawDebug(state.lastDetections);
  }

  function onThresholdChange() {
    const v = parseInt(dom.thresholdRange.value, 10);
    state.threshold = v / 100;
    dom.thresholdLabel.textContent = v + '%';
  }

  // ------------------------------------------------------------
  // BOOT
  // ------------------------------------------------------------
  // ------------------------------------------------------------
  // ENTRADA AUTOMÁTICA (5 s tras la pantalla de inicio)
  // ------------------------------------------------------------
  let autoEnterTimer = null;
  let autoEnterCount = 5;

  function scheduleAutoEnter() {
    autoEnterCount = 5;
    const tick = () => {
      if (state.running) return;
      autoEnterCount -= 1;
      if (autoEnterCount > 0) {
        dom.startBtnHero.innerHTML = `<span class="btn-icon">◉</span> ENTRANDO EN ${autoEnterCount}...`;
        autoEnterTimer = setTimeout(tick, 1000);
      } else {
        autoEnterTimer = null;
        dom.startBtnHero.innerHTML = '<span class="btn-icon">◉</span> ENTRANDO...';
        startExperience();
      }
    };
    autoEnterTimer = setTimeout(tick, 1000);
  }

  function boot() {
    buildClassList();
    initThree();
    onThresholdChange();
    animate();

    dom.startBtn.addEventListener('click', startExperience);
    dom.startBtnHero.addEventListener('click', startExperience);
    dom.pauseBtn.addEventListener('click', togglePause);
    dom.flipBtn.addEventListener('click', toggleMirror);
    dom.thresholdRange.addEventListener('input', onThresholdChange);
    if (dom.modelSelect) {
      let saved = null;
      try { saved = localStorage.getItem('yoloModel'); } catch (e) { /* modo privado */ }
      dom.modelSelect.value = saved || 'm';
      dom.modelSelect.addEventListener('change', () => {
        try { localStorage.setItem('yoloModel', dom.modelSelect.value); } catch (e) { /* modo privado */ }
        location.reload();
      });
    }

    // Registro de rostros
    if (dom.faceCaptureBtn) dom.faceCaptureBtn.addEventListener('click', faceCaptureShortcut);
    if (dom.faceSaveBtn) dom.faceSaveBtn.addEventListener('click', savePendingFace);
    if (dom.faceLoadBtn && dom.faceFileInput) {
      dom.faceLoadBtn.addEventListener('click', () => dom.faceFileInput.click());
    }
    if (dom.faceFileInput) {
      dom.faceFileInput.addEventListener('change', (e) => {
        const file = e.target.files && e.target.files[0];
        if (file) captureFaceFromFile(file);
        e.target.value = '';
      });
    }
    if (dom.faceName) {
      dom.faceName.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); savePendingFace(); }
      });
    }

    window.addEventListener('keydown', (e) => {
      const el = e.target;
      const typing = el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable);
      if (typing) return; // no interferir mientras se escribe un nombre

      if (e.key === ' ' && state.running) { e.preventDefault(); togglePause(); return; }
      const key = e.key.toLowerCase();
      if (key === 'm' && state.running) toggleMirror();
      if (key === 's') { e.preventDefault(); faceCaptureShortcut(); }
      if (key === 'r') { e.preventDefault(); savePendingFace(); }
    });

    updateClassList([]);
    setStatus('Listo para iniciar', '');
    dom.modelValue.textContent = 'YOLO26 (web)';

    // Muestra los rostros ya guardados aunque los modelos aún no se carguen.
    loadKnownFromStorage();
    renderFaceList();
    faceSetStatus(
      faces.known.length
        ? `Rostros guardados: ${faces.known.length}. Presiona S para capturar otro.`
        : 'Presiona S para capturar un rostro.'
    );
    console.log('[Detector3D] Listo. Clases objetivo:', TARGET_CLASSES);
    scheduleAutoEnter();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
