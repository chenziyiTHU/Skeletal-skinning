import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ============================================================
// State
// ============================================================
const state = {
  animation:    'strut_walking',
  skinning:     'heat_diffusion',
  viewMode:     'mesh',   // 'mesh' | 'wireframe' | 'skeleton' | 'weights'
  selectedBone: 0,
  isPlaying:    true,
  speed:        1.0,
  frameFloat:   0,
  tpose:        false,    // when true, LBS is skipped and rest pose is shown
};

const cache = {
  mesh:       null,
  skeleton:   null,
  animations: {},
  weights:    {},
};

// Three.js objects
let scene, camera, renderer, controls;
let meshObject     = null;
let skeletonObject = null;
let jointDots      = null;
let restVertices   = null;
let posAttr        = null;
let colorAttr      = null;

// Animation
let lastTimestamp = 0;
let frameKeys     = [];

// FPS
let fpsData = { frames: 0, accum: 0, fps: 0 };

// Resize function exposed at module scope so we can call it after unhiding the app
let doResize = null;

// Rotation to convert Blender Z-up → Three.js Y-up
const ZROT = -Math.PI / 2; // rotate -90° around X

// ============================================================
// Loading helpers
// ============================================================
function setProgress(pct, msg, detail) {
  document.getElementById('progress-fill').style.width = pct + '%';
  if (msg)    document.getElementById('loading-text').textContent    = msg;
  if (detail !== undefined)
              document.getElementById('loading-detail').textContent  = detail;
}

function hideLoading() {
  document.getElementById('app').style.display = '';
  // Trigger a resize now that canvas is visible
  if (doResize) doResize();
  const el = document.getElementById('loading');
  el.classList.add('fade-out');
  setTimeout(() => { el.style.display = 'none'; }, 600);
}

// ============================================================
// Fetch
// ============================================================
async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Fetch failed: ${url} (${r.status})`);
  return r.json();
}

// ============================================================
// Data loading
// ============================================================
async function loadMesh() {
  setProgress(5, '加载网格数据...', 'bot.obj → JSON');
  const d = await fetchJSON('/api/mesh');
  cache.mesh = {
    vertices:     new Float32Array(d.vertices),
    faces:        new Uint32Array(d.faces),
    vertex_count: d.vertex_count,
    face_count:   d.face_count,
  };
  document.getElementById('info-vertices').textContent = d.vertex_count.toLocaleString();
  document.getElementById('info-faces').textContent    = d.face_count.toLocaleString();
  setProgress(25, `网格加载完成`, `${d.vertex_count} 顶点, ${d.face_count} 面片`);
}

async function loadSkeleton() {
  setProgress(28, '加载骨架数据...', '');
  cache.skeleton = await fetchJSON('/api/skeleton');
  const n = Object.keys(cache.skeleton.bones).length;
  document.getElementById('info-bones').textContent = n;
  setProgress(32, `骨架加载完成`, `${n} 块骨骼`);
}

async function loadWeights(type) {
  if (cache.weights[type]) return;
  setProgress(type === 'heat_diffusion' ? 35 : 60,
    `加载权重: ${type === 'heat_diffusion' ? '热扩散' : '最近骨骼'}...`, '');
  const d = await fetchJSON(`/api/weights/${type}`);
  cache.weights[type] = {
    bone_names:  d.bone_names,
    skinIndices: new Int32Array(d.skin_indices),
    skinWeights: new Float32Array(d.skin_weights),
  };
  setProgress(type === 'heat_diffusion' ? 55 : 75,
    `权重加载完成: ${type === 'heat_diffusion' ? '热扩散' : '最近骨骼'}`, '');
}

async function loadAnimation(name) {
  if (cache.animations[name]) return;
  const labels = { strut_walking: '走路', rumba_dancing: '舞蹈', flair: '特技' };
  setProgress(78, `加载动画: ${labels[name] || name}...`, '');
  cache.animations[name] = await fetchJSON(`/api/animation/${name}`);
  const n = Object.keys(cache.animations[name].frames).length;
  setProgress(90, '动画加载完成', `${n} 帧`);
}

// ============================================================
// Three.js setup
// ============================================================
function setupThree() {
  const canvas   = document.getElementById('canvas');
  const viewport = document.getElementById('viewport');

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d0d1a);
  scene.fog = new THREE.FogExp2(0x0d0d1a, 0.07);

  // Camera — will be properly positioned after mesh coords are known
  camera = new THREE.PerspectiveCamera(50, 1, 0.001, 100);
  camera.position.set(0, 1.6, 4.0);

  // Renderer
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  // Controls
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.0, 0);
  controls.enableDamping  = true;
  controls.dampingFactor  = 0.08;
  controls.minDistance    = 0.3;
  controls.maxDistance    = 10;
  controls.update();

  // Lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.45));

  const key = new THREE.DirectionalLight(0x9ec8ff, 1.3);
  key.position.set(2, 5, 4);
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xffd8a0, 0.5);
  fill.position.set(-3, 2, -2);
  scene.add(fill);

  const rim = new THREE.DirectionalLight(0x6666ff, 0.25);
  rim.position.set(0, -2, -4);
  scene.add(rim);

  // Ground grid (Y = 0)
  const grid = new THREE.GridHelper(8, 24, 0x2a2a44, 0x1e1e36);
  scene.add(grid);

  // Resize handler
  doResize = function () {
    const w = viewport.clientWidth;
    const h = viewport.clientHeight - 60;
    if (w <= 0 || h <= 0) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  window.addEventListener('resize', doResize);
  // We do NOT call doResize() here — the app div is still hidden.
  // It will be called from hideLoading() once the canvas is visible.
}

// ============================================================
// Build mesh
// ============================================================
function buildMesh() {
  const { vertices, faces } = cache.mesh;

  restVertices = vertices.slice(); // rest-pose, never mutated

  const geo = new THREE.BufferGeometry();

  posAttr = new THREE.BufferAttribute(vertices.slice(), 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', posAttr);

  const colorArr = new Float32Array(vertices.length).fill(1.0);
  colorAttr = new THREE.BufferAttribute(colorArr, 3);
  colorAttr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('color', colorAttr);

  geo.setIndex(new THREE.BufferAttribute(faces, 1));
  geo.computeVertexNormals();

  const mat = new THREE.MeshPhongMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    shininess: 50,
  });

  if (meshObject) scene.remove(meshObject);
  meshObject = new THREE.Mesh(geo, mat);

  // Blender Z-up → Three.js Y-up
  meshObject.rotation.x = ZROT;

  scene.add(meshObject);
  setMeshBaseColor(0x5599ee);
}

function setMeshBaseColor(hex) {
  const c = new THREE.Color(hex);
  const arr = colorAttr.array;
  for (let i = 0; i < arr.length; i += 3) {
    arr[i] = c.r; arr[i + 1] = c.g; arr[i + 2] = c.b;
  }
  colorAttr.needsUpdate = true;
}

// ============================================================
// Skeleton visualization
// ============================================================
function buildSkeletonLines(bonePositions) {
  const pts = [];
  const jPts = [];
  for (const b of Object.values(bonePositions)) {
    pts.push(...b.head, ...b.tail);
    jPts.push(...b.head);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));

  if (skeletonObject) scene.remove(skeletonObject);
  skeletonObject = new THREE.LineSegments(
    geo,
    new THREE.LineBasicMaterial({ color: 0x00ff88 })
  );
  skeletonObject.rotation.x = ZROT; // same Z-up → Y-up
  scene.add(skeletonObject);

  const jGeo = new THREE.BufferGeometry();
  jGeo.setAttribute('position', new THREE.Float32BufferAttribute(jPts, 3));

  if (jointDots) scene.remove(jointDots);
  jointDots = new THREE.Points(
    jGeo,
    new THREE.PointsMaterial({ color: 0xffff44, size: 0.025 })
  );
  jointDots.rotation.x = ZROT;
  scene.add(jointDots);
}

function updateSkeletonFromFrame(frameKey) {
  const animData = cache.animations[state.animation];
  if (!animData || !cache.skeleton) return;

  const frameData = animData.frames[frameKey];
  if (!frameData) return;

  const positions = {};
  for (const [name, bone] of Object.entries(cache.skeleton.bones)) {
    const T = frameData[name];
    if (!T) {
      positions[name] = { head: bone.head, tail: bone.tail };
      continue;
    }
    const h = bone.head, t = bone.tail;
    positions[name] = {
      head: [
        T[0][0]*h[0]+T[0][1]*h[1]+T[0][2]*h[2]+T[0][3],
        T[1][0]*h[0]+T[1][1]*h[1]+T[1][2]*h[2]+T[1][3],
        T[2][0]*h[0]+T[2][1]*h[1]+T[2][2]*h[2]+T[2][3],
      ],
      tail: [
        T[0][0]*t[0]+T[0][1]*t[1]+T[0][2]*t[2]+T[0][3],
        T[1][0]*t[0]+T[1][1]*t[1]+T[1][2]*t[2]+T[1][3],
        T[2][0]*t[0]+T[2][1]*t[1]+T[2][2]*t[2]+T[2][3],
      ],
    };
  }
  buildSkeletonLines(positions);
}

// ============================================================
// LBS
// ============================================================
let _boneMatFlat = null;

function prepareBoneMatrices(frameData, boneNames) {
  const n = boneNames.length;
  if (!_boneMatFlat || _boneMatFlat.length !== n * 16) {
    _boneMatFlat = new Float32Array(n * 16);
  }
  for (let b = 0; b < n; b++) {
    const T = frameData ? frameData[boneNames[b]] : null;
    const base = b * 16;
    if (T) {
      _boneMatFlat[base]    = T[0][0]; _boneMatFlat[base+1]  = T[0][1];
      _boneMatFlat[base+2]  = T[0][2]; _boneMatFlat[base+3]  = T[0][3];
      _boneMatFlat[base+4]  = T[1][0]; _boneMatFlat[base+5]  = T[1][1];
      _boneMatFlat[base+6]  = T[1][2]; _boneMatFlat[base+7]  = T[1][3];
      _boneMatFlat[base+8]  = T[2][0]; _boneMatFlat[base+9]  = T[2][1];
      _boneMatFlat[base+10] = T[2][2]; _boneMatFlat[base+11] = T[2][3];
    } else {
      // identity
      _boneMatFlat[base]=1;   _boneMatFlat[base+1]=0;  _boneMatFlat[base+2]=0;  _boneMatFlat[base+3]=0;
      _boneMatFlat[base+4]=0; _boneMatFlat[base+5]=1;  _boneMatFlat[base+6]=0;  _boneMatFlat[base+7]=0;
      _boneMatFlat[base+8]=0; _boneMatFlat[base+9]=0;  _boneMatFlat[base+10]=1; _boneMatFlat[base+11]=0;
    }
  }
}

function applyLBS(frameKey) {
  const animData = cache.animations[state.animation];
  const w        = cache.weights[state.skinning];
  if (!animData || !w || !posAttr) return;

  const frameData = animData.frames[frameKey];
  if (!frameData) return;

  const boneNames = w.bone_names;
  const si        = w.skinIndices;
  const sw        = w.skinWeights;
  const n         = restVertices.length / 3;

  prepareBoneMatrices(frameData, boneNames);
  const M   = _boneMatFlat;
  const pos = posAttr.array;

  for (let v = 0; v < n; v++) {
    const rx = restVertices[v*3], ry = restVertices[v*3+1], rz = restVertices[v*3+2];
    let nx = 0, ny = 0, nz = 0;
    for (let k = 0; k < 4; k++) {
      const wk = sw[v*4+k];
      if (wk === 0) continue;
      const base = si[v*4+k] * 16;
      nx += wk * (M[base]  *rx + M[base+1]*ry + M[base+2] *rz + M[base+3]);
      ny += wk * (M[base+4]*rx + M[base+5]*ry + M[base+6] *rz + M[base+7]);
      nz += wk * (M[base+8]*rx + M[base+9]*ry + M[base+10]*rz + M[base+11]);
    }
    pos[v*3] = nx; pos[v*3+1] = ny; pos[v*3+2] = nz;
  }
  posAttr.needsUpdate = true;
  meshObject.geometry.computeVertexNormals();
}

// ============================================================
// Weight colour map (Jet)
// ============================================================
function jetColor(t) {
  t = Math.max(0, Math.min(1, t));
  let r, g, b;
  if      (t < 0.25) { r = 0;           g = t * 4;        b = 1; }
  else if (t < 0.50) { r = 0;           g = 1;            b = 1 - (t-0.25)*4; }
  else if (t < 0.75) { r = (t-0.5)*4;  g = 1;            b = 0; }
  else               { r = 1;           g = 1 - (t-0.75)*4; b = 0; }
  return [r, g, b];
}

function applyWeightColors(boneIdx) {
  const w = cache.weights[state.skinning];
  if (!w || !colorAttr) return;
  const si  = w.skinIndices;
  const sw  = w.skinWeights;
  const arr = colorAttr.array;
  const n   = restVertices.length / 3;
  for (let v = 0; v < n; v++) {
    let wt = 0;
    for (let k = 0; k < 4; k++) {
      if (si[v*4+k] === boneIdx) { wt = sw[v*4+k]; break; }
    }
    const [r, g, b] = jetColor(wt);
    arr[v*3] = r; arr[v*3+1] = g; arr[v*3+2] = b;
  }
  colorAttr.needsUpdate = true;
}

// ============================================================
// View mode
// ============================================================
function applyViewMode() {
  const m = state.viewMode;
  if (meshObject) {
    meshObject.visible           = m !== 'skeleton';
    meshObject.material.wireframe = m === 'wireframe';
  }
  const showSkel = m === 'skeleton';
  if (skeletonObject) skeletonObject.visible = showSkel;
  if (jointDots)      jointDots.visible      = showSkel;

  document.getElementById('bone-panel').style.display = m === 'weights' ? '' : 'none';

  if (m === 'weights') {
    applyWeightColors(state.selectedBone);
  } else {
    setMeshBaseColor(m === 'wireframe' ? 0x4a90e2 : 0x5599ee);
  }
}

// ============================================================
// Render loop
// ============================================================
function renderLoop(ts) {
  requestAnimationFrame(renderLoop);

  const dt = Math.min((ts - lastTimestamp) / 1000, 0.1);
  lastTimestamp = ts;

  // FPS
  fpsData.frames++;
  fpsData.accum += dt;
  if (fpsData.accum >= 0.5) {
    document.getElementById('fps-display').textContent =
      Math.round(fpsData.frames / fpsData.accum) + ' FPS';
    fpsData.frames = fpsData.accum = 0;
  }

  const animData = cache.animations[state.animation];
  if (!animData || frameKeys.length === 0) {
    controls.update();
    renderer.render(scene, camera);
    return;
  }

  if (state.isPlaying) {
    state.frameFloat =
      (state.frameFloat + dt * 24 * state.speed) % frameKeys.length;
  }

  const fi       = Math.floor(state.frameFloat) % frameKeys.length;
  const frameKey = frameKeys[fi];

  if (state.viewMode !== 'skeleton' && !state.tpose) {
    applyLBS(frameKey);
  }
  if (state.viewMode === 'skeleton') {
    updateSkeletonFromFrame(frameKey);
  } else if (skeletonObject) {
    skeletonObject.visible = false;
    if (jointDots) jointDots.visible = false;
  }

  // Update UI
  document.getElementById('frame-display').textContent =
    `Frame ${fi + 1} / ${frameKeys.length}`;
  document.getElementById('info-frames').textContent = frameKeys.length;
  const pct = frameKeys.length > 1 ? (fi / (frameKeys.length - 1)) * 100 : 0;
  document.getElementById('timeline').value = pct;

  controls.update();
  renderer.render(scene, camera);
}

// ============================================================
// UI
// ============================================================
function setupRadioGroup(groupId, callback) {
  const group = document.getElementById(groupId);
  group.querySelectorAll('.radio-item').forEach(item => {
    item.addEventListener('click', () => {
      group.querySelectorAll('.radio-item').forEach(el => el.classList.remove('active'));
      item.classList.add('active');
      callback(item.dataset.value);
    });
  });
}

function populateBoneSelect() {
  const sel   = document.getElementById('bone-select');
  const bones = cache.weights[state.skinning]?.bone_names || [];
  sel.innerHTML = '';
  bones.forEach((name, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = name.replace('mixamorig:', '');
    sel.appendChild(opt);
  });
  sel.value = state.selectedBone;
}

function setupUI() {
  setupRadioGroup('animation-group', async val => {
    if (!cache.animations[val]) {
      // Show mini-loader
      document.getElementById('loading-text').textContent = `加载动画: ${val}...`;
      document.getElementById('progress-fill').style.width = '10%';
      document.getElementById('loading').style.display = '';
      document.getElementById('loading').classList.remove('fade-out');
      await loadAnimation(val);
      hideLoading();
    }
    state.animation = val;
    state.frameFloat = 0;
    frameKeys = Object.keys(cache.animations[val].frames).sort((a, b) => +a - +b);
  });

  setupRadioGroup('skinning-group', val => {
    state.skinning = val;
    if (state.viewMode === 'weights') applyWeightColors(state.selectedBone);
  });

  setupRadioGroup('view-group', val => {
    state.viewMode = val;
    applyViewMode();
    if (val === 'skeleton') {
      const fi = Math.floor(state.frameFloat) % frameKeys.length;
      updateSkeletonFromFrame(frameKeys[fi]);
    }
  });

  document.getElementById('bone-select').addEventListener('change', e => {
    state.selectedBone = +e.target.value;
    if (state.viewMode === 'weights') applyWeightColors(state.selectedBone);
  });

  const btnPlay = document.getElementById('btn-play');
  btnPlay.addEventListener('click', () => {
    state.tpose = false;
    state.isPlaying = !state.isPlaying;
    btnPlay.textContent = state.isPlaying ? '⏸' : '▶';
  });

  document.getElementById('btn-prev').addEventListener('click', () => {
    state.tpose = false;
    state.isPlaying = false;
    btnPlay.textContent = '▶';
    state.frameFloat = (Math.floor(state.frameFloat) - 1 + frameKeys.length) % frameKeys.length;
  });
  document.getElementById('btn-next').addEventListener('click', () => {
    state.tpose = false;
    state.isPlaying = false;
    btnPlay.textContent = '▶';
    state.frameFloat = (Math.floor(state.frameFloat) + 1) % frameKeys.length;
  });

  document.getElementById('timeline').addEventListener('input', e => {
    state.tpose = false;
    state.isPlaying = false;
    btnPlay.textContent = '▶';
    state.frameFloat = (+e.target.value / 100) * (frameKeys.length - 1);
  });

  document.getElementById('speed-slider').addEventListener('input', e => {
    state.speed = +e.target.value;
    document.getElementById('speed-value').textContent = state.speed.toFixed(1) + '×';
  });

  // Reset camera to default view
  document.getElementById('btn-reset-camera').addEventListener('click', () => {
    camera.position.set(0, 1.6, 4.0);
    controls.target.set(0, 1.0, 0);
    controls.update();
  });

  // Import custom animation JSON
  const animFileInput = document.getElementById('anim-file-input');
  const importError   = document.getElementById('import-error');

  document.getElementById('btn-import-anim').addEventListener('click', () => {
    importError.textContent = '';
    animFileInput.value = '';
    animFileInput.click();
  });

  animFileInput.addEventListener('change', () => {
    const file = animFileInput.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = e => {
      let data;
      try {
        data = JSON.parse(e.target.result);
      } catch {
        importError.textContent = '解析失败：不是合法的 JSON';
        return;
      }

      if (!data.frames || typeof data.frames !== 'object') {
        importError.textContent = '格式错误：缺少 "frames" 字段';
        return;
      }

      const frameCount = Object.keys(data.frames).length;
      if (frameCount === 0) {
        importError.textContent = '动画为空：frames 中没有帧数据';
        return;
      }

      // Use filename (without extension) as the key
      const key = file.name.replace(/\.json$/i, '');
      cache.animations[key] = data;

      // Add radio item if not already present
      const group = document.getElementById('animation-group');
      if (!group.querySelector(`[data-value="${CSS.escape(key)}"]`)) {
        const label = document.createElement('label');
        label.className = 'radio-item';
        label.dataset.value = key;
        label.innerHTML = `
          <span class="radio-dot"></span>
          <span class="radio-icon">📂</span>
          <div>
            <div class="radio-label">${key}</div>
            <div class="radio-desc">导入 · ${frameCount} 帧</div>
          </div>`;
        label.addEventListener('click', () => {
          group.querySelectorAll('.radio-item').forEach(el => el.classList.remove('active'));
          label.classList.add('active');
          state.animation = key;
          state.tpose = false;
          state.frameFloat = 0;
          frameKeys = Object.keys(cache.animations[key].frames).sort((a, b) => +a - +b);
        });
        group.appendChild(label);
      }

      // Switch to the imported animation
      group.querySelectorAll('.radio-item').forEach(el => el.classList.remove('active'));
      group.querySelector(`[data-value="${CSS.escape(key)}"]`).classList.add('active');
      state.animation = key;
      state.tpose = false;
      state.frameFloat = 0;
      frameKeys = Object.keys(data.frames).sort((a, b) => +a - +b);
      importError.textContent = '';
    };

    reader.onerror = () => { importError.textContent = '读取文件失败'; };
    reader.readAsText(file);
  });

  // Reset to T-Pose (rest pose)
  document.getElementById('btn-reset-tpose').addEventListener('click', () => {
    state.tpose = true;
    state.isPlaying = false;
    btnPlay.textContent = '▶';

    // Restore mesh vertices to rest pose
    const pos = posAttr.array;
    for (let i = 0; i < restVertices.length; i++) pos[i] = restVertices[i];
    posAttr.needsUpdate = true;
    meshObject.geometry.computeVertexNormals();

    // Restore skeleton to rest pose
    if (cache.skeleton) {
      const restPositions = {};
      for (const [name, bone] of Object.entries(cache.skeleton.bones)) {
        restPositions[name] = { head: bone.head, tail: bone.tail };
      }
      buildSkeletonLines(restPositions);
      if (state.viewMode !== 'skeleton') {
        if (skeletonObject) skeletonObject.visible = false;
        if (jointDots)      jointDots.visible      = false;
      }
    }
  });
}

// ============================================================
// Entry point
// ============================================================
async function main() {
  setupThree();

  try {
    await loadMesh();
    await loadSkeleton();
    setProgress(35, '加载热扩散权重...', '首次加载需要约15-30秒');
    await loadWeights('heat_diffusion');
    setProgress(60, '加载最近骨骼权重...', '');
    await loadWeights('nearest_bone');
    setProgress(75, '加载动画数据...', '');
    await Promise.all([
      loadAnimation('strut_walking'),
      loadAnimation('rumba_dancing'),
      loadAnimation('flair'),
    ]);

    setProgress(95, '构建场景...', '');
    buildMesh();

    frameKeys = Object.keys(cache.animations[state.animation].frames)
      .sort((a, b) => +a - +b);

    setupUI();
    populateBoneSelect();
    applyViewMode();

    // Build initial skeleton (hidden)
    updateSkeletonFromFrame(frameKeys[0]);
    if (skeletonObject) skeletonObject.visible = false;
    if (jointDots)      jointDots.visible      = false;

    setProgress(100, '加载完成!', '');
    await new Promise(r => setTimeout(r, 300));

    // Show app — hideLoading() calls doResize() to set canvas dimensions
    hideLoading();

    lastTimestamp = performance.now();
    requestAnimationFrame(renderLoop);

  } catch (err) {
    console.error(err);
    document.getElementById('loading-text').textContent   = '加载失败: ' + err.message;
    document.getElementById('loading-detail').textContent = '请检查服务器是否正常运行，控制台查看详情';
  }
}

main();
