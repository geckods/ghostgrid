// The first lap as reconstructed, drawn with the circuit's own model. Data: scripts/scene.py. Cars without a known place are drawn as ghosts.
import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const Q = new URLSearchParams(location.search), DATA = '/data/' + (Q.get('scene') || 'austria') + '/', FILM = Q.has('film');
const W = () => FILM ? +Q.get('w') || 1920 : innerWidth, H = () => FILM ? +Q.get('h') || 1080 : innerHeight;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: FILM, powerPreference: 'high-performance', logarithmicDepthBuffer: false });
renderer.setPixelRatio(FILM ? 1 : Math.min(devicePixelRatio, 2)); renderer.setSize(W(), H()); document.body.prepend(renderer.domElement);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap; renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = +Q.get('light') || .78; renderer.autoClear = false;
renderer.domElement.addEventListener('webglcontextlost', () => { window.lost = true; });
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, W() / H(), .3, 9000);
const json = u => fetch(DATA + u).then(r => r.json()), bin = u => fetch(DATA + u).then(r => r.arrayBuffer());

// light
const sunDir = new THREE.Vector3().setFromSphericalCoords(1, THREE.MathUtils.degToRad(38), THREE.MathUtils.degToRad(+Q.get('sun') || 318));
const sky = new Sky(); sky.scale.setScalar(8000);
Object.assign(sky.material.uniforms, {}); sky.material.uniforms.turbidity.value = 3; sky.material.uniforms.rayleigh.value = 1.5; sky.material.uniforms.mieCoefficient.value = .004; sky.material.uniforms.mieDirectionalG.value = .8; sky.material.uniforms.sunPosition.value.copy(sunDir);
{ const s = new THREE.Scene(), q = sky.clone(); s.add(q); const g = new THREE.Mesh(new THREE.CircleGeometry(4000, 32).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x4c5648 })); g.position.y = -30; s.add(g); const p = new THREE.PMREMGenerator(renderer); scene.environment = p.fromScene(s, 0, .1, 9000).texture; scene.environmentIntensity = .5; }
scene.add(sky); scene.fog = new THREE.Fog(0xb9cbdc, 900, 8000);
const sun = new THREE.DirectionalLight(0xffeccf, 5.4); sun.castShadow = true; sun.shadow.mapSize.set(4096, 4096); sun.shadow.bias = -.0003; sun.shadow.normalBias = .05; scene.add(sun, sun.target);

// surfaces
const loader = new THREE.TextureLoader(), cache = {};
function tex(folder, name, colour = true) {
  if (!name) return null; const k = folder + name + colour; if (cache[k]) return cache[k];
  const t = loader.load(DATA + folder + '/' + name); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.flipY = false; t.anisotropy = 16; t.colorSpace = colour ? THREE.SRGBColorSpace : THREE.NoColorSpace; return cache[k] = t;
}
function surface(m, folder) {
  const p = m.prop, glow = ((p.ksAmbient ?? .4) + (p.ksDiffuse ?? .4)) / .8, cut = m.atest || /AT$|AT_|Tree|Grass$/.test(m.shader) && m.alpha, clear = !cut && m.blend === 1 && m.alpha;
  const layered = /^ksMultilayer/.test(m.shader) && m.tex.txMask, shine = Math.min(p.fresnelMaxLevel ?? 0, 1);
  const o = { map: tex(folder, m.tex.txDiffuse), color: new THREE.Color().setScalar(THREE.MathUtils.clamp(glow, .35, 1.25)), roughness: shine > .3 ? .35 : .88, metalness: 0, side: cut || clear ? THREE.DoubleSide : THREE.FrontSide };
  if (cut) o.alphaTest = .45; if (clear) { o.transparent = true; o.depthWrite = false; }
  if (m.tex.txNormal && !/Tree|Grass/.test(m.shader)) { o.normalMap = tex(folder, m.tex.txNormal, false); o.normalScale = new THREE.Vector2(.5, .5); }
  const green = /Tree|Grass/.test(m.shader); if (green) { o.roughness = 1; o.color.setScalar(1.15); }
  if (/asph|tarmac|road|track|groove/i.test(m.name) && !green) o.color.multiply(new THREE.Color(1.5, 1.38, 1.2));      // daylight on dry asphalt
  const mat = new THREE.MeshStandardMaterial(o); mat.userData.green = green;
  if (green) mat.onBeforeCompile = q => { q.fragmentShader = q.fragmentShader.replace('float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;', 'float faceDirection = 1.0;').replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;', 'float faceDirection = 1.0;')); };
  if (layered) {
    const u = { uM: { value: tex(folder, m.tex.txMask, false) }, magic: { value: p.magicMult ?? 1 } }, use = [];
    for (const [c, k] of [['r', 'R'], ['g', 'G'], ['b', 'B'], ['a', 'A']]) if (m.tex['txDetail' + k]) { u['u' + k] = { value: tex(folder, m.tex['txDetail' + k], false) }; u['m' + k] = { value: p['mult' + k] ?? 1 }; use.push([c, k]); }
    if (/objsp/.test(m.shader)) for (const [, k] of use) u['m' + k].value *= 1;
    mat.map = tex(folder, m.tex.txDiffuse, false);
    mat.onBeforeCompile = s => { Object.assign(s.uniforms, u);
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform sampler2D uM; uniform float magic;' + use.map(([, k]) => `uniform sampler2D u${k}; uniform float m${k};`).join(''))
        .replace('#include <map_fragment>', `vec4 base = texture2D(map, vMapUv), mk = texture2D(uM, vMapUv); vec3 dt = ${use.map(([c, k]) => `texture2D(u${k}, vMapUv * m${k}).rgb * mk.${c}`).join('+') || 'vec3(1.)'}; diffuseColor.rgb *= pow(clamp(base.rgb * dt * magic, 0., 1.), vec3(2.2));`); };
    mat.customProgramCacheKey = () => 'layers' + use.map(x => x[1]).join('');
  }
  return mat;
}
function geometry(p, buf, up = false) {
  const g = new THREE.BufferGeometry(); let a = p.at;
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, a, p.nv * 3), 3)); a += p.nv * 12;
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(buf, a, p.nv * 3), 3)); a += p.nv * 12;
  g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(buf, a, p.nv * 2), 2)); a += p.nv * 8;
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, a, p.ni), 1)); if (up) { const n = g.attributes.normal.array; for (let i = 0; i < n.length; i += 3) { n[i] *= .25; n[i + 1] = 1; n[i + 2] *= .25; } } return g;
}
const track = new THREE.Group(); scene.add(track);
async function loadTrack() {
  const [j, b] = await Promise.all([json('track.json'), bin('track.bin')]), mats = j.mats.map(m => surface(m, 'tex_track'));
  for (const p of j.parts) { const m = new THREE.Mesh(geometry(p, b, mats[p.mat].userData.green), mats[p.mat]), s = j.mats[p.mat]; m.castShadow = !/Grass/.test(s.shader) && !/ROAD|asph|sky|terrain/i.test(s.name); m.receiveShadow = true; m.matrixAutoUpdate = false; m.userData.grass = /Grass/.test(s.shader); m.geometry.computeBoundingSphere(); track.add(m); if (/sky|cielo/i.test(s.name)) m.visible = false; }
}

async function loadRoad() {                 // the real surface seen by the cars' own cameras, where the measured places are measured
  const r = await fetch(DATA + 'road.json'); if (!r.ok) return; const [j, b] = [await r.json(), await bin('road.bin')];
  for (const p of j.parts) { const t = loader.load(DATA + 'tex_road/' + p.tex); t.flipY = false; t.anisotropy = 16; t.colorSpace = THREE.SRGBColorSpace;
    const m = new THREE.Mesh(geometry(p, b), new THREE.MeshStandardMaterial({ map: t, alphaTest: .5, roughness: .9, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 })); m.receiveShadow = true; m.matrixAutoUpdate = false; track.add(m); }
}

// cars
const WH = ['LF', 'RF', 'LR', 'RR'], cars = []; let C, F, N;
function paint(m, folder, team, ghost) {
  const isBody = /^skin/.test((m.tex.txDiffuse || '').replace(/^\d+_/, '')) || /Carpaint|Carbon_Mult70/.test(m.name), glass = m.name === 'Glass';
  const mat = isBody ? new THREE.MeshPhysicalMaterial({ map: tex(folder, m.tex.txDiffuse), roughness: .42, metalness: .15, clearcoat: .9, clearcoatRoughness: .08, envMapIntensity: 1.3 }) : new THREE.MeshStandardMaterial({ map: tex(folder, m.tex.txDiffuse), roughness: /Tyre/.test(m.name) ? .8 : .45, metalness: /Metal|Rim|Disk/.test(m.name) ? .7 : .1 });
  if (!m.tex.txDiffuse) mat.color.set(/Tyre/.test(m.name) ? 0x111111 : isBody ? 0xffffff : 0x222222);
  if (/Rim/.test(m.name)) mat.color.set(0x8a8d90);
  if (m.atest) { mat.alphaTest = .4; mat.side = THREE.DoubleSide; } if (m.blend === 1 && m.alpha) { mat.transparent = true; mat.depthWrite = false; } if (glass) { mat.transparent = true; mat.opacity = .25; mat.color.set(0x223344); }
  if (isBody) { const u = { one: { value: new THREE.Color(team.body) }, two: { value: new THREE.Color(team.trim) }, plain: { value: m.tex.txDiffuse ? 0 : 1 } };
    mat.onBeforeCompile = s => { Object.assign(s.uniforms, u);                 // the red of the model becomes the team's colour, white its second one
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform vec3 one, two; uniform float plain;').replace('#include <map_fragment>', `#include <map_fragment>
        vec3 q = pow(diffuseColor.rgb, vec3(1./2.2)); float hi = max(q.r, max(q.g, q.b)), sat = hi > .02 ? (hi - min(q.r, min(q.g, q.b))) / hi : 0.; float red = smoothstep(.35, .6, sat) * smoothstep(.12, .25, hi) * step(q.b, q.r);
        float white = (1. - smoothstep(.12, .3, sat)) * smoothstep(.5, .75, hi); vec3 dark = pow(vec3(hi * .5), vec3(2.2));
        diffuseColor.rgb = mix(mix(mix(dark, diffuseColor.rgb, .3), two * hi, white), one * mix(.75, 1.1, clamp(hi, 0., 1.)), red); if (plain > .5) diffuseColor.rgb = one;`); };
    mat.customProgramCacheKey = () => 'body'; }
  if (ghost) { mat.transparent = true; mat.opacity = .28; mat.depthWrite = false; }
  mat.shadowSide = THREE.FrontSide; return mat;
}
function helmet(g, team, i) {
  const c = i ? team.trim : team.body, shell = new THREE.Mesh(new THREE.SphereGeometry(.135, 24, 18), new THREE.MeshPhysicalMaterial({ color: i ? 0xf4f43a : 0xf2f2f2, clearcoat: 1, roughness: .3 })); shell.scale.set(.95, 1.05, 1.15); shell.position.set(0, .79, .02);
  const visor = new THREE.Mesh(new THREE.SphereGeometry(.139, 24, 10, Math.PI * .1, Math.PI * .8, Math.PI * .38, Math.PI * .2), new THREE.MeshPhysicalMaterial({ color: 0x0a0c12, roughness: .08, clearcoat: 1 })); visor.scale.copy(shell.scale); visor.position.copy(shell.position);
  const ring = new THREE.CatmullRomCurve3([[.27, .82, -.3], [.29, .9, -.02], [.27, .93, .3], [.15, .93, .56], [0, .92, .66], [-.15, .93, .56], [-.27, .93, .3], [-.29, .9, -.02], [-.27, .82, -.3]].map(v => new THREE.Vector3(...v)));
  const black = new THREE.MeshStandardMaterial({ color: 0x14161a, roughness: .45, metalness: .3 }), halo = new THREE.Mesh(new THREE.TubeGeometry(ring, 40, .027, 10), black);
  const post = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3([new THREE.Vector3(0, .92, .66), new THREE.Vector3(0, .8, .8), new THREE.Vector3(0, .6, .95)]), 12, .02, 8), black);
  const cam = new THREE.Mesh(new THREE.BoxGeometry(.2, .05, .1), new THREE.MeshStandardMaterial({ color: i ? 0xffe000 : 0x101010 })); cam.position.set(0, 1.13, -.3);
  halo.position.y = post.position.y = -.1;          // where the video shows it from the camera above the driver
  for (const m of [shell, visor, halo, post, cam]) { m.castShadow = true; g.add(m); } cam.userData.top = true; void c;
}
function label(code, team) {
  const c = document.createElement('canvas'); c.width = 256; c.height = 96; const x = c.getContext('2d');
  x.fillStyle = 'rgba(10,12,16,.82)'; x.beginPath(); x.roundRect(4, 8, 248, 70, 12); x.fill(); x.fillStyle = team.tag; x.fillRect(16, 18, 14, 50); x.fillStyle = '#fff'; x.font = 'bold 54px system-ui, sans-serif'; x.textBaseline = 'middle'; x.fillText(code, 48, 45);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true, sizeAttenuation: false, toneMapped: false, fog: false })); s.center.set(.5, 0); s.renderOrder = 9; return s;
}
async function loadCars() {
  const [near, nb, far, fb, cj, cb] = await Promise.all([json('car.json'), bin('car.bin'), json('car_far.json'), bin('car_far.bin'), json('cars.json'), bin('cars.bin')]);
  C = cj; F = new Float32Array(cb); N = 10; const geo = [near.parts.map(p => geometry(p, nb)), far.parts.map(p => geometry(p, fb))], seen = {};
  const hub = {}; near.parts.forEach((p, i) => { if (/^tyre_/.test(p.key)) { geo[0][i].computeBoundingBox(); const b = geo[0][i].boundingBox, k = p.key.slice(-2); hub[k] = (hub[k] || new THREE.Box3()).union(b); } });
  C.codes.forEach((code, n) => {
    const team = C.teams[code], root = new THREE.Group(), second = (seen[team.team] = (seen[team.team] ?? -1) + 1) > 0, car = { code, team, root, lod: [], n };
    [near, far].forEach((j, l) => { const g = new THREE.Group(), solid = j.mats.map(m => paint(m, l ? 'tex_car_far' : 'tex_car', team, false)); g.wheels = {}; g.spin = 0;
      j.parts.forEach((p, i) => { const m = new THREE.Mesh(geo[l][i], solid[p.mat]); m.castShadow = true; m.receiveShadow = true; const w = p.key.match(/^(tyre|rim|blur)_(..)$/);
        if (w) { const h = hub[w[2]].getCenter(new THREE.Vector3()); let q = g.wheels[w[2]]; if (!q) { q = g.wheels[w[2]] = { steer: new THREE.Group(), spin: new THREE.Group(), rim: [], blur: [] }; q.steer.position.copy(h); q.steer.add(q.spin); g.add(q.steer); } m.position.copy(h).negate(); q.spin.add(m); if (w[1] !== 'tyre') q[w[1]].push(m); } else g.add(m); });
      helmet(g, team, second); root.add(g); car.lod.push(g); });
    car.ghost = new THREE.MeshStandardMaterial({ color: team.tag, transparent: true, opacity: .3, depthWrite: false, roughness: .6 });
    car.label = label(code, team); scene.add(car.label); scene.add(root); root.rotation.order = 'YXZ'; cars.push(car);
  });
}
const at = (n, t, k) => { const f = THREE.MathUtils.clamp((t - C.start) * C.rate, 0, C.frames - 1.001), i = Math.floor(f), u = f - i, o = (n * C.frames + i) * N + k; return F[o] * (1 - u) + F[o + N] * u; };
const flag = (n, t) => F[(n * C.frames + Math.round(THREE.MathUtils.clamp((t - C.start) * C.rate, 0, C.frames - 1))) * N + 9];
const pos = (n, t, v = new THREE.Vector3()) => v.set(at(n, t, 0), at(n, t, 1), at(n, t, 2));
const heading = (n, t) => new THREE.Vector3(Math.sin(at(n, t, 3)), 0, Math.cos(at(n, t, 3)));

let hideTop = null;
function place(t) {
  for (const c of cars) {
    pos(c.n, t, c.root.position); const yaw = at(c.n, t, 3), v = at(c.n, t, 6); c.root.rotation.set(-at(c.n, t, 4), yaw, at(c.n, t, 5)); c.v = v; c.s = at(c.n, t, 7); c.known = flag(c.n, t) > 0;
    const d = c.root.position.distanceTo(camera.position) * camera.fov / 40, l = d < 90 ? 0 : 1; c.lod.forEach((g, i) => g.visible = i === l);
    const g = c.lod[l], ahead = at(c.n, t + .12, 3) - yaw, steer = v > 3 ? THREE.MathUtils.clamp(Math.atan(3.5 * ahead / .12 / v) * 1.3, -.35, .35) : 0, roll = (c.s / .33) % (2 * Math.PI);
    for (const k of WH) { const w = g.wheels[k]; if (!w) continue; w.steer.rotation.y = k[1] === 'F' ? steer : 0; w.spin.rotation.x = roll; const fast = v > 14; w.blur.forEach(m => m.visible = fast); w.rim.forEach(m => m.visible = !fast || !w.blur.length); }
    if (c.wasKnown !== c.known) { c.wasKnown = c.known; c.root.traverse(m => { if (m.isMesh) { m.userData.solid ||= m.material; m.material = c.known ? m.userData.solid : c.ghost; m.castShadow = c.known; } }); }
    c.lod[0].wheels && c.lod[0].children.forEach(m => { if (m.userData.top) m.visible = !hideTop || c !== hideTop; });
    c.label.position.copy(c.root.position); c.label.position.y += 1.45;
  }
}

// where the camera is
const REAL_PITCH = (+Q.get('pitch') || -19.5) / 57.3;
const ease = x => x * x * (3 - 2 * x), tmp = new THREE.Vector3(), look = new THREE.Vector3(), orbit = new OrbitControls(camera, renderer.domElement); orbit.enabled = false;
const byName = c => cars.find(q => q.code === c) || cars[0];
const order = t => [...cars].sort((a, b) => at(b.n, t, 7) - at(a.n, t, 7));
function smoothPos(n, t, w = .6) { const p = new THREE.Vector3(); for (let i = -4; i <= 4; i++) p.add(pos(n, t + i * w / 4, tmp)); return p.multiplyScalar(1 / 9); }
function smoothDir(n, t, w = .5) { const p = new THREE.Vector3(); for (let i = -4; i <= 4; i++) p.add(heading(n, t + i * w / 4)); return p.normalize(); }
function view(kind, code, t, opt = {}) {
  const c = byName(code), p = smoothPos(c.n, t, .16), f = smoothDir(c.n, t), side = new THREE.Vector3(f.z, 0, -f.x); let fov = 40;
  if (kind === 'chase') { const b = smoothPos(c.n, t, .5); camera.position.copy(b).addScaledVector(f, -(opt.back ?? 8.5)).addScaledVector(side, opt.side ?? 0); camera.position.y += opt.up ?? 2.6; look.copy(b).addScaledVector(f, 14); look.y += .6; fov = opt.fov ?? 52; }
  else if (kind === 'front') { const b = smoothPos(c.n, t, .5); camera.position.copy(b).addScaledVector(f, opt.back ?? 9).addScaledVector(side, opt.side ?? 1.5); camera.position.y += opt.up ?? 1.3; look.copy(b).addScaledVector(f, -12); look.y += .7; fov = opt.fov ?? 42; }
  else if (kind === 'onboard') { const h = heading(c.n, t); pos(c.n, t, camera.position).addScaledVector(h, -.42); camera.position.y += 1.22; look.copy(camera.position).addScaledVector(smoothDir(c.n, t, .16), 20); look.y -= 1.7; fov = 60; }
  else if (kind === 'real') { const h = heading(c.n, t), pitch = at(c.n, t, 4); pos(c.n, t, camera.position).addScaledVector(h, -.15); camera.position.y += 1.035; look.copy(camera.position).addScaledVector(h, 20); look.y += 20 * Math.tan(pitch + REAL_PITCH); fov = 2 * Math.atan(360 / 718) * 57.2958; }      // the video's own lens and place
  else if (kind === 'heli') { const b = smoothPos(c.n, t, 2.5), g = smoothDir(c.n, t, 3); camera.position.copy(b).addScaledVector(g, opt.back ?? -34).addScaledVector(new THREE.Vector3(g.z, 0, -g.x), opt.side ?? 16); camera.position.y += opt.up ?? 26; look.copy(b).addScaledVector(g, opt.ahead ?? 14); fov = opt.fov ?? 46; }
  else if (kind === 'crane') { const g = opt.at; camera.position.set(...g); look.copy(smoothPos(c.n, t, .8)); fov = opt.fov ?? 35; }
  else if (kind === 'tv') { const u = ((at(c.n, t, 7) / C.lap + C.first) % 1 + 1) % 1, k = C.tv.find(q => q.a <= q.b ? u >= q.a && u < q.b : u >= q.a || u < q.b) || C.tv[0]; camera.position.set(...k.at); look.copy(smoothPos(c.n, t, .3)); look.y += .5; const d = look.distanceTo(camera.position); fov = THREE.MathUtils.clamp(2 * Math.atan((opt.wide ?? 9) / d) * 57.3, 4, 50); }
  camera.fov = fov; camera.up.set(0, 1, 0); camera.lookAt(look); camera.updateProjectionMatrix(); return c;
}
// film: list of [from, view, car or place in the race, options] in the scene's cuts.json
let cuts = [[-9, 'chase', 1, {}]];
function director(t) { let k = cuts[0]; for (const q of cuts) if (q[0] <= t) k = q; const code = typeof k[2] === 'number' ? order(k[0] + .01)[Math.min(k[2], cars.length) - 1].code : k[2]; return view(k[1], code, t, k[3] || {}); }

// words on the picture
const hud = document.createElement('canvas'), hx = hud.getContext('2d'), hudTex = new THREE.CanvasTexture(hud); hudTex.colorSpace = THREE.SRGBColorSpace; hudTex.generateMipmaps = false; hudTex.minFilter = THREE.LinearFilter;
const flat = new THREE.Scene(), flatCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1); flat.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ map: hudTex, transparent: true, toneMapped: false, depthTest: false })));
function words(t, main) {
  hud.width = W(); hud.height = H(); if (Q.has('plain')) { hudTex.needsUpdate = true; return; } const k = H() / 1080, x = hx; x.scale(k, k); const R = W() / k; x.textBaseline = 'middle';
  x.fillStyle = 'rgba(10,12,16,.78)'; x.beginPath(); x.roundRect(36, 36, 230, 62 + cars.length * 31, 12); x.fill(); x.fillStyle = '#fff'; x.font = '600 24px system-ui, sans-serif'; x.fillText('LAP 1', 54, 66); x.textAlign = 'right'; x.font = '500 22px system-ui, sans-serif'; x.fillText(t < 0 ? 'grid' : t.toFixed(1) + ' s', 250, 66); x.textAlign = 'left';
  order(t).forEach((c, i) => { const y = 108 + i * 31; if (c === main) { x.fillStyle = 'rgba(255,255,255,.16)'; x.fillRect(42, y - 15, 218, 30); } x.fillStyle = '#9aa3ad'; x.font = '500 19px system-ui, sans-serif'; x.textAlign = 'right'; x.fillText(i + 1, 76, y); x.textAlign = 'left'; x.fillStyle = c.team.tag; x.fillRect(86, y - 11, 6, 22); x.fillStyle = c.known ? '#fff' : '#7b828a'; x.font = '600 21px system-ui, sans-serif'; x.fillText(c.code, 102, y); if (!c.known) { x.font = '400 16px system-ui, sans-serif'; x.fillText('no data', 168, y); } });
  x.fillStyle = 'rgba(10,12,16,.78)'; x.beginPath(); x.roundRect(R - 330, 990, 294, 56, 12); x.fill(); x.fillStyle = main.team.tag; x.fillRect(R - 316, 1002, 8, 32); x.fillStyle = '#fff'; x.font = '600 26px system-ui, sans-serif'; x.fillText(main.code, R - 296, 1019); x.textAlign = 'right'; x.fillText(Math.max(0, main.v * 3.6).toFixed(0) + ' km/h', R - 52, 1019); x.textAlign = 'left';
  x.fillStyle = 'rgba(255,255,255,.75)'; x.font = '400 17px system-ui, sans-serif'; x.fillText(Q.get('note') || 'Positions measured from the onboard videos. See-through car: place not known at that moment.', 300, 1030); hudTex.needsUpdate = true;
}
function draw(t, kind, code) {
  let main; if (kind === 'free') { main = byName(code); orbit.update(); } else if (kind === 'real') { main = view(kind, code, t); } else main = kind === 'film' ? director(t) : view(kind, code, t);
  hideTop = kind === 'real' ? main : null; camera.updateMatrixWorld(); place(t); const near = kind === 'free' ? main.root.position : look, span = THREE.MathUtils.clamp(camera.position.distanceTo(near) * .9, 45, 130);
  sun.target.position.copy(near); sun.position.copy(near).addScaledVector(sunDir, 400); Object.assign(sun.shadow.camera, { left: -span, right: span, top: span, bottom: -span, near: 50, far: 800 }); sun.shadow.camera.updateProjectionMatrix(); sky.position.copy(camera.position);
  for (const m of track.children) if (m.userData.grass) m.visible = m.geometry.boundingSphere.center.distanceTo(camera.position) - m.geometry.boundingSphere.radius < 260 * 40 / camera.fov;
  for (const c of cars) { const d = c.root.position.distanceTo(camera.position), s = .032; c.label.scale.set(s * 256 / 96 * camera.fov / 40, s * camera.fov / 40, 1); c.label.visible = d < 420 * 40 / camera.fov && !(c === main && (kind === 'onboard' || kind === 'real' || d < 4)); c.label.material.opacity = THREE.MathUtils.clamp((420 * 40 / camera.fov - d) / 120, 0, .95); }
  const taken = [];                                   // names must not lie on each other: the nearest car keeps its own
  for (const c of [...cars].sort((a, b) => a.root.position.distanceTo(camera.position) - b.root.position.distanceTo(camera.position))) { if (!c.label.visible) continue; tmp.copy(c.label.position).project(camera); const x = (tmp.x + 1) * 960, y = (tmp.y + 1) * 540;
    if (tmp.z > 1 || taken.some(q => Math.abs(q[0] - x) < 112 && Math.abs(q[1] - y) < 44)) c.label.visible = false; else taken.push([x, y]); }
  renderer.clear(); renderer.render(scene, camera); words(t, main); renderer.clearDepth(); renderer.render(flat, flatCam);
}
await Promise.all([loadTrack(), loadRoad(), loadCars()]);
try { cuts = await json('cuts.json'); } catch { /* the default */ }
await new Promise(r => { THREE.DefaultLoadingManager.onLoad = r; if (!Object.keys(cache).length) r(); });
// a little at a time: the card may be busy with other work, and one huge first picture makes the browser give up
const rest = () => new Promise(r => setTimeout(r, 15)), gl = renderer.getContext(); let k = 0;
for (const t of Object.values(cache)) { if (t.image) renderer.initTexture(t); if (++k % 6 === 0) { gl.finish(); await rest(); } }
renderer.shadowMap.enabled = false; for (const m of track.children) { m.userData.shown = m.visible; m.visible = false; m.frustumCulled = false; } for (const c of cars) c.root.visible = false;
camera.position.set(0, 60, 0); camera.updateMatrixWorld();
for (let i = 0; i < track.children.length; i += 60) { const g = track.children.slice(i, i + 60); g.forEach(m => m.visible = true); renderer.render(scene, camera); gl.finish(); g.forEach(m => m.visible = false); await rest(); }
for (const m of track.children) { m.visible = m.userData.shown; m.frustumCulled = true; }
for (const c of cars) { c.root.visible = true; renderer.render(scene, camera); gl.finish(); await rest(); } renderer.shadowMap.enabled = true; scene.traverse(m => { if (m.material) for (const q of [m.material].flat()) q.needsUpdate = true; });
draw(0, 'film', C.codes[0]);
document.getElementById('msg').remove();
window.last = Math.min(...[Math.max(...C.end) + 3]); window.info = () => ({ ...renderer.info.render, gpu: renderer.getContext().getParameter(renderer.getContext().getExtension('WEBGL_debug_renderer_info')?.UNMASKED_RENDERER_WEBGL || 7937) });
window.shot = (t, kind = 'film', code = C.codes[0], q = .93) => { draw(t, kind, code); return renderer.domElement.toDataURL('image/jpeg', q); };
if (!FILM) {
  const $ = i => document.getElementById(i), play = $('play'), T = $('time'); $('bar').hidden = false; T.min = C.start; T.max = window.last; let t = C.start, on = true, was = performance.now();
  $('car').innerHTML = [...C.codes].sort().map(c => `<option>${c}</option>`).join(''); $('car').value = order(5)[0].code; play.onclick = () => { on = !on; play.textContent = on ? 'Pause' : 'Play'; }; T.oninput = () => { t = +T.value; };
  $('view').onchange = () => { orbit.enabled = $('view').value === 'free'; if (orbit.enabled) orbit.target.copy(look); };
  addEventListener('resize', () => { renderer.setSize(W(), H()); camera.aspect = W() / H(); });
  renderer.setAnimationLoop(now => { if (on) { t += Math.min(.1, (now - was) / 1000); if (t > window.last) t = C.start; T.value = t; } was = now; $('clock').textContent = t.toFixed(1) + ' s'; draw(t, $('view').value, $('car').value); });
}
window.ready = true;
