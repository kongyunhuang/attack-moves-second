/*
view3d.js, broadcast-style 3D replay (three.js), a TV picture under night floodlights with broadcast graphics on the pitch
============================
Every frame app.js hands render() the current player positions, the ball, the overlay geometry (reach circles, S, R, reaction arrows, pass lines, the actual pass) and extra.turf. This file draws them.
  Emphasis  The selected player, the passer and the receiver keep their colour. Everyone else is desaturated by 28% (uDim). Players outside the camera view whose position is inferred are desaturated by 80% and drawn grey.
  Figures   A skinned human body (assets/figure_glb.js, Quaternius Universal Base Characters, CC0, processed), 22 bones, about 7400 triangles. Plain matte player style, no facial features, no skin texture, no normal map. The bind pose is an A pose.
         retarget() turns the 29 joints directly into a world matrix per bone, without the hierarchy, so there is no accumulated error or shear. When a limb length is abnormal it uses the previous frame's direction. A foot on the ground is laid flat on it. The tracked skeleton first goes through tidyPose (torso length and tilt and the shoulder to neck distance are pulled back into the human range). The neck is never stretched, the whole head moves instead.
         Shirt, shorts, socks, boots, skin, hair and number are split into zones in the shader by T-pose coordinates (the _bind attribute, kitPatch), using the real kit colours. If the model fails to load, it falls back to the old cone and tube figure (dress).
         The two matches with pose data use the tracked joints directly (the skeleton only covers people in the broadcast picture, and when a person enters or leaves the picture the two motions cross-fade over 0.35 s). The other matches use four baked loops (Quaternius Universal Animation Library, CC0, Idle, Walk, Jog, Sprint, stored as position tables of 29 joints), blended by speed (gaitBlend, runLocal).
         The phase advances only with distance travelled, one cycle covers D metres (the stride length), so figures do not jog on the spot when paused. A planted foot is pinned to its world position and released only when lifted (plantFeet). When paused and the position has not changed, no state is updated and the bone matrices stay bit for bit identical.
  Contact   cur.ball.carrier and carry only affect the picture and change no data. The whole body of the ball carrier (including the ring, label and shadow under the feet) is moved towards the tracked ball so the foot touches it, by at most 2.2 m. Only the excess moves the ball, and the ball height is also lowered to the ground (contactShift). When the ball is ten-odd metres away, the event time and the tracking disagree, and the player is not pulled.
         A player without pose data gets a kick layered on by p.action (poseKick, the keyframe curves are pure functions of t). It has the leg swing, the plant foot beside the ball, the contact and the follow-through, and the body turns towards where the ball goes. A shot has a larger swing than a pass. A player with pose data keeps the real motion and is only translated as a whole, aligned to the real foot around the contact.
  Picture   The pmndrs postprocessing chain, RenderPass, a depth of field that blurs only the stands (StandBlur decides by world coordinates whether a pixel is outside the pitch),
         bloom (only the lights and LED boards pass the threshold), Khronos Neutral tone mapping, a light colour grade, vignette, film grain, SMAA. Labels are drawn again after the composite so depth of field and grain do not affect them.
         The quality guard judges dropped frames by this screen's refresh period. When too many frames miss a refresh it steps down level by level (watchFrameTime). It first caps the pixel ratio at 1.25, then turns off depth of field, lowers multisampling to 2 and reduces the resolution. When the load stays clean it slowly steps back up. The default pixel ratio cap is 1.6 and follows the screen the window is on. If the CDN modules cannot be loaded it falls back to renderer.render.
         The URL parameter fx=1 forces full quality (adds N8AO ambient occlusion, a 2x pixel ratio and no downgrading). The released N8AO file has two bare module names, postprocessing and three/examples, that the page's importmap does not define. So the source is fetched, the names are replaced with pinned URLs, and it is loaded from a Blob.
  Shadows   Each of the four corner floodlight towers casts a shadow. Instead of four shadow maps, every frame the low-poly proxies of the figures are flattened onto the ground along the four light positions and written into the four channels of one RGBA texture (renderShadows),
         then blurred and read out by a transparent plane on the ground (shadowPlane). The light each lamp blocks is scaled by the inverse square of its distance to the point, so the shadow of the nearest tower is the darkest.
  Grass     The base canvas holds only large-scale patches and wear (goalmouths, centre circle, linesman running strip). The fine noise, the mowing stripes and the lines are in the grass shader (makeGrass),
         The stripe brightness changes with the angle between the view direction and the mowing direction. The lines are a separate transparent mplsoccer PNG with anisotropy at maximum.
  Stands    The near-rectangular superellipse two-tier bowl, the roof light strip and the four corner light masts keep their positions. The LED boards sit along the pitch edge, all four sides face the pitch, and they show the two teams and the league of this match, with the kit colours as the base. The crowd texture is redrawn (irregular, dark, saturation reduced to 30%) and tiled by arc length, with mipmaps and low anisotropy, so there is no moire and no long stripes.
  Graphics  All on the ground, in only two colours, white and magenta #ff1f8f. S is a white hollow square. R is normally a magenta ring with a white edge, and is filled and given a slight glow only when a defender is placed on R. The line to S is a white dashed line, the line to R a magenta solid line.
         The actual pass is a thick white arrow. The width and opacity of the white lines for pass options follow the probability. The reaction of an attacker is a medium white arrow, the reach circle is a faint white ring, and the selected player has a bright thin ring under the feet.
  Play      With extra.play (the first screen) the given-away pass is an orange (#ff6a00) arrow ending in a ring and a tag at the receiver, other lanes are one faint line,
            the planned spot is a magenta pin, labels stay on their own marker, the reach circle is dashed, and extra.tight lets the broadcast camera zoom in;
            in the play every framing point counts with its feet and its head (1.9 m), so heads, numbers and names stay below the score bug; extra.fill (the
            visitor's own beat) centres the box and keeps a 16 px margin, so the four receivers fill the picture; extra.camKey (a moment) holds one camera angle.
  Names    a named player keeps his number tag even beside the lit defender, drawn over a neighbour's, and a name stays 12 px clear of every
           other man's number tag; in a knot of tags a key name climbs up to six steps on a stem that passes clear of the other tags.
  Big number  extra.turf.value is drawn on the grass in Big Shoulders Display 900, semi-transparent, with one line of extra.turf.label below it (solveTurf picks open ground by camera and player positions, and it only appears in the broadcast and tactical views).
  Labels    Hard-edged rectangles in the font Barlow Semi Condensed. Names are black on white. Number tags use the real shirt colour and number colour with a 1 pixel dark edge. Percentages are white on black. The greedy screen-space layout is kept.
  Cameras   Close (default, on the frame of the pass a low camera stands behind the defender, offset to one side, looking at the ball, with the actual position, S and R in one shot and a slow sway. When the clip plays, it switches to a ball-following camera on the touchline side), broadcast (fixed on the broadcast platform at the back of the near stand, 25.5 m high, slow pan), tactical (top-down), free (OrbitControls), follow, first person. Broadcast and tactical frame by extra.focus so the bounding box lands in the centre of extra.safe.
         The render size uses view.clientWidth and clientHeight, and a ResizeObserver follows changes of the stage, not the window size. The first-person camera follows the tracked position of the followed player. The head offset and height change slowly, the angular speed of the gaze is capped, that player is not drawn, and the near clipping plane is 0.1 m.
         Picking does not raycast the skinned meshes. Each person is one segment from foot to eye.
Coordinates  The display frame (x, y, height) maps to three.js (x, height, -y), so looking from above there is no mirroring. In the display frame app.js has already turned the attacking side to face right (multiplied by sgn).
The goals follow IFAB Laws of the Game, Law 1 (7.32 m wide, 2.44 m high), with a net depth of 2 m. The ball is drawn with a radius of 0.13 m (the real one is about 0.11 m).

Input  the render(cur, overlays, extra) that the ACUP.register3d callback receives, assets/figure_glb.js
Output  the three.js picture

Usage  Loaded by index.html as a plain script, which then uses dynamic import() to fetch three.js (the importmap that index.html writes resolves 'three' to vendor/,
       or to jsdelivr on a file:// page) and the postprocessing modules from jsdelivr.
       It cannot be written as <script type="module" src>, because Chrome does not let a file:// page load local module files (CORS).
*/
(async () => {
let THREE, OrbitControls, GLTFLoader;
try {
  THREE = await import('three');
  ({ OrbitControls } = await import('three/addons/controls/OrbitControls.js'));
  ({ GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js'));
} catch (e) {
  console.warn('three.js could not be loaded, 3D view disabled', e && e.message);
  return;
}
const QUERY = new URLSearchParams(location.search), FX_FORCE = QUERY.get('fx') === '1';
const PP_URL = 'https://cdn.jsdelivr.net/npm/postprocessing@6.36.4/build/index.js', N8_URL = 'https://cdn.jsdelivr.net/npm/n8ao@1.9.4/dist/N8AO.js', PASS_URL = 'three/addons/postprocessing/Pass.js';   // Pass.js through the importmap, like three
const timeout = ms => new Promise(res => setTimeout(() => res(null), ms));
async function loadPost() {
  try {
    const PP = await import(PP_URL);
    let N8 = null;
    if (FX_FORCE) try {                                                              // AO makes almost no visible difference but costs nearly half a frame, so it is only loaded in full quality mode
      const src = await (await fetch(N8_URL)).text();
      const fixed = src.replace(/from\s*"postprocessing"/g, `from "${PP_URL}"`).replace(/from\s*"three\/examples\/jsm\/postprocessing\/Pass\.js"/g, `from "${PASS_URL}"`);
      const url = URL.createObjectURL(new Blob([fixed], { type: 'text/javascript' }));
      N8 = await import(url); URL.revokeObjectURL(url);
    } catch (e) { console.warn('N8AO not available, continuing without ambient occlusion', e && e.message); }
    return { PP, N8 };
  } catch (e) { console.warn('postprocessing not available, plain rendering', e && e.message); return null; }
}
async function loadFigure() {
  try {
    if (!window.ACUP_FIGURE_GLB) {
      const me = document.querySelector('script[src*="view3d.js"]'), base = me ? me.src.replace(/js\/view3d\.js.*$/, '') : '';
      await new Promise((res, rej) => { const sc = document.createElement('script'); sc.src = base + 'assets/figure_glb.js'; sc.onload = res; sc.onerror = rej; document.head.appendChild(sc); });
    }
    const bin = atob(window.ACUP_FIGURE_GLB), buf = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
    window.ACUP_FIGURE_GLB = null;
    return await new Promise((res, rej) => new GLTFLoader().parse(buf.buffer, '', res, rej));
  } catch (e) { console.warn('figure asset not available, using the tube figures', e && e.message); return null; }
}
const [POST, GLTF] = await Promise.all([Promise.race([loadPost(), timeout(9000)]), loadFigure()]);

const view = document.getElementById('view3d');
let renderer;
try { renderer = new THREE.WebGLRenderer({ antialias: !POST, powerPreference: 'high-performance', stencil: false }); } catch (e) { console.warn('WebGL not available, 3D view disabled', e && e.message); return; }
// Pixel ratio. Full quality uses 2x. The default cap is 1.6x, which saves half the pixels on Retina screens, and the picture is meant to have a TV softness anyway. devicePixelRatio changes when the window is dragged to another screen, so it is recomputed on every resize. The quality guard can lower it further
let prLimit = FX_FORCE ? 2 : 1.6, prScale = 1;
const wantedPR = () => Math.min(window.devicePixelRatio || 1, prLimit) * prScale;
renderer.setPixelRatio(wantedPR());
renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = false;
renderer.domElement.style.cssText = 'display:block;width:100%;height:100%';
view.appendChild(renderer.domElement);
const MAXANISO = renderer.capabilities.getMaxAnisotropy();

// ===== Graphics use only two colours, and the fonts match those loaded by index.html =====
const WHITE = '#ffffff', INK = '#0b0d10', STAYC = '#a3a9a3';   // STAYC, the grey of where he stood in the play
let MAG = '#ff1f8f', ALARM = '#ff6a00';   // the play adds a third colour, alarm, only for the pass the tool's spot gives away; both change per match when a kit is close (setHighlights, chosen in app.js)
const fgOn = c => { const v = [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16) / 255); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2] > 0.55 ? INK : WHITE; };   // dark text on a light highlight
const FONT_UI = '"Barlow Semi Condensed", "Arial Narrow", Arial, sans-serif', FONT_BIG = '"Big Shoulders Display", Impact, "Arial Narrow", Arial, sans-serif';
const ART = {
  sky: [[0, '#02030a'], [0.3, '#05080f'], [0.46, '#0d121c'], [0.5, '#141a25'], [0.53, '#0b0e14'], [1, '#0b0e14']],
  fog: ['#141a25', 160, 900],
  grass: { base: '#4f754a', stripe: 6.5, roughness: 1 },
  stands: { wall: '#14161c', roof: '#0e1016', fascia: '#0b0d12', light: '#fff4e4' },
};
let seed = 20261105;
const rand = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const V3 = (x, y, z) => new THREE.Vector3(x, y, z);
const sstep = THREE.MathUtils.smoothstep, clamp = THREE.MathUtils.clamp;
function canvas(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return [c, c.getContext('2d')]; }
function ctex(c, srgb = true) { const t = new THREE.CanvasTexture(c); if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = MAXANISO; t.minFilter = THREE.LinearMipmapLinearFilter; return t; }

const scene = new THREE.Scene(), ui = new THREE.Scene(), shadowScene = new THREE.Scene();
scene.fog = new THREE.Fog(ART.fog[0], ART.fog[1], ART.fog[2]);
const camera = new THREE.PerspectiveCamera(22, 16 / 9, 0.5, 3000);
camera.position.set(0, 28, 82);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enabled = false; controls.maxPolarAngle = Math.PI * 0.47; controls.minDistance = 4; controls.maxDistance = 220; controls.enableDamping = true; controls.dampingFactor = 0.08;
{ // Sky dome, with the horizon and the fog in the same colour
  const [c, g] = canvas(2, 1024); const gr = g.createLinearGradient(0, 0, 0, 1024); for (const [p, col] of ART.sky) gr.addColorStop(p, col); g.fillStyle = gr; g.fillRect(0, 0, 2, 1024);
  scene.add(new THREE.Mesh(new THREE.SphereGeometry(1400, 32, 16), new THREE.MeshBasicMaterial({ map: ctex(c), side: THREE.BackSide, fog: false, toneMapped: false })));
}
// Directional lights from the four corner floodlight towers light the figures and the grass (the light positions are set in setLights by pitch size). A sky hemisphere light adds a little fill. There are no shadow maps
scene.add(new THREE.HemisphereLight('#aab8d0', '#141c10', 0.62));
const LIGHTS = [V3(1, 60, 1), V3(-1, 60, 1), V3(-1, 60, -1), V3(1, 60, -1)];
const lightColors = ['#fff6ea', '#f7f7f8', '#fff4e6', '#f6f7fb'];
const dirLights = LIGHTS.map((_, i) => { const d = new THREE.DirectionalLight(lightColors[i], 1.15); scene.add(d, d.target); return d; });
const outer = new THREE.Mesh(new THREE.PlaneGeometry(1600, 1600), new THREE.MeshBasicMaterial({ color: '#39453b' }));
outer.rotation.x = -Math.PI / 2; outer.position.y = -0.6; scene.add(outer);

let V, S = 1, L = 105, W = 68, PAD = 6, M = null;
const W3 = (x, y, h = 0) => { const [vx, vy] = V(x, y); return new THREE.Vector3(vx, h, -vy); };
const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
function setLights() {
  LIGHTS[0].set(L / 2 + 24, 70, W / 2 + 30); LIGHTS[1].set(-L / 2 - 24, 70, W / 2 + 30); LIGHTS[2].set(-L / 2 - 24, 70, -W / 2 - 30); LIGHTS[3].set(L / 2 + 24, 70, -W / 2 - 30);
  dirLights.forEach((d, i) => { d.position.copy(LIGHTS[i]); d.target.position.set(0, 0, 0); d.target.updateMatrixWorld(); });
}

// ===== Ground shadows =====
// The four channels of the shadow map correspond to the four towers. The proxy mesh vertices are flattened to y=0 along the light position and written into a fitted rectangle, with MAX blending, so overlapping limbs under one light do not get darker. Higher parts are lighter, and the shadow fades with distance from the foot
const SHADOW_RES = 1536;
const shadowRT = new THREE.WebGLRenderTarget(SHADOW_RES, SHADOW_RES, { depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
const blurRT = shadowRT.clone();
const shadowU = { uLightPos: { value: V3(0, 60, 0) }, uChan: { value: new THREE.Vector4(1, 0, 0, 0) }, uBox: { value: new THREE.Vector4(-60, -40, 1 / 120, 1 / 80) } };
const shadowVS = `
#include <common>
#include <skinning_pars_vertex>
uniform vec3 uLightPos; uniform vec4 uBox; varying float vH;
void main() {
  #include <skinbase_vertex>
  #include <begin_vertex>
  #include <skinning_vertex>
  vec4 wp = modelMatrix * vec4(transformed, 1.0); vH = wp.y;
  float t = uLightPos.y / max(uLightPos.y - wp.y, 0.1);
  vec2 g = uLightPos.xz + (wp.xz - uLightPos.xz) * t;
  gl_Position = vec4((g - uBox.xy) * uBox.zw * 2.0 - 1.0, 0.0, 1.0);
}`;
const shadowFS = `
uniform vec4 uChan; varying float vH;
void main() { gl_FragColor = uChan * mix(1.0, 0.7, smoothstep(0.1, 1.9, vH)); }`;
const shadowCaster = () => new THREE.ShaderMaterial({ uniforms: shadowU, vertexShader: shadowVS, fragmentShader: shadowFS, side: THREE.DoubleSide, depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquationAlpha: THREE.MaxEquation, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor, toneMapped: false, fog: false });
const shadowSkinMat = shadowCaster(), shadowMeshMat = shadowCaster();
const shadowCam = new THREE.Camera();
const blurQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
  uniforms: { tSrc: { value: null }, uStep: { value: new THREE.Vector2() } }, depthTest: false, depthWrite: false, toneMapped: false,
  vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: `uniform sampler2D tSrc; uniform vec2 uStep; varying vec2 vUv;
    void main() { gl_FragColor = texture2D(tSrc, vUv) * 0.227 + (texture2D(tSrc, vUv + uStep * 1.385) + texture2D(tSrc, vUv - uStep * 1.385)) * 0.316 + (texture2D(tSrc, vUv + uStep * 3.231) + texture2D(tSrc, vUv - uStep * 3.231)) * 0.0703; }` }));
blurQuad.frustumCulled = false; const blurScene = new THREE.Scene(); blurScene.add(blurQuad);
const shadowPlaneMat = new THREE.ShaderMaterial({
  uniforms: { tShadow: { value: shadowRT.texture }, uBox: shadowU.uBox, uL: { value: LIGHTS }, uDark: { value: 0.54 } }, transparent: true, depthWrite: false, toneMapped: false, fog: false, polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -24,
  vertexShader: 'varying vec3 vW; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }',
  fragmentShader: `uniform sampler2D tShadow; uniform vec4 uBox; uniform vec3 uL[4]; uniform float uDark; varying vec3 vW;
    void main() {
      vec2 uv = (vW.xz - uBox.xy) * uBox.zw;
      if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) discard;
      vec4 s = texture2D(tShadow, uv);
      vec4 I = vec4(1.0 / dot(uL[0] - vW, uL[0] - vW), 1.0 / dot(uL[1] - vW, uL[1] - vW), 1.0 / dot(uL[2] - vW, uL[2] - vW), 1.0 / dot(uL[3] - vW, uL[3] - vW));
      I *= 4.0 / (I.x + I.y + I.z + I.w);
      vec4 k = uDark * pow(I, vec4(0.75)) * s;
      gl_FragColor = vec4(0.010, 0.020, 0.010, 1.0 - (1.0 - k.x) * (1.0 - k.y) * (1.0 - k.z) * (1.0 - k.w));
    }` });
let shadowPlane = null;
const _fr = new THREE.Raycaster(), _nv = new THREE.Vector2();
// The shadow rectangle is fitted to the ground the camera can see. Follow and first person keep only the nearest thirty-odd metres to keep resolution. It is aligned to texture pixels so the shadow edge does not shimmer when the camera pans
function fitShadowBox(who) {
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (const [nx, ny] of [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]]) {
    _nv.set(nx, ny); _fr.setFromCamera(_nv, camera); const o = _fr.ray.origin, d = _fr.ray.direction;
    let t = d.y < -1e-3 ? -o.y / d.y : Infinity; t = Math.min(t, 260);
    const px = o.x + d.x * t, pz = o.z + d.z * t;
    x0 = Math.min(x0, px); x1 = Math.max(x1, px); z0 = Math.min(z0, pz); z1 = Math.max(z1, pz);
  }
  const hx = L / 2 + PAD, hz = W / 2 + PAD;
  if (camEff === 'close' || camEff === 'follow' || camEff === 'eyes' || camEff === 'free') { const cx = who && camEff !== 'free' ? who.pos.x : camera.position.x, cz = who && camEff !== 'free' ? who.pos.z : camera.position.z, r = camEff === 'free' ? 60 : 38; x0 = Math.max(x0, cx - r); x1 = Math.min(x1, cx + r); z0 = Math.max(z0, cz - r); z1 = Math.min(z1, cz + r); }
  x0 = Math.max(x0 - 6, -hx); x1 = Math.min(x1 + 6, hx); z0 = Math.max(z0 - 6, -hz); z1 = Math.min(z1 + 6, hz);
  if (!(x1 - x0 > 8)) { x0 = -hx; x1 = hx; } if (!(z1 - z0 > 8)) { z0 = -hz; z1 = hz; }
  const tw = (x1 - x0) / SHADOW_RES, th = (z1 - z0) / SHADOW_RES, q = Math.max(tw, th) * 8;      // the size is quantised to 8 pixels, then the origin is aligned to a pixel
  const w = Math.ceil((x1 - x0) / q) * q, h = Math.ceil((z1 - z0) / q) * q, sx = w / SHADOW_RES, sz = h / SHADOW_RES;
  x0 = Math.floor(x0 / sx) * sx; z0 = Math.floor(z0 / sz) * sz;
  shadowU.uBox.value.set(x0, z0, 1 / w, 1 / h);
  return Math.max(sx, sz);
}
function renderShadows(who) {
  const tex = fitShadowBox(who);
  renderer.setRenderTarget(shadowRT); renderer.setClearColor(0x000000, 0); renderer.clear(true, false, false);
  const auto = renderer.autoClear; renderer.autoClear = false;
  for (let i = 0; i < 4; i++) { shadowU.uLightPos.value.copy(LIGHTS[i]); shadowU.uChan.value.set(i === 0 ? 1 : 0, i === 1 ? 1 : 0, i === 2 ? 1 : 0, i === 3 ? 1 : 0); renderer.render(shadowScene, shadowCam); }
  const st = Math.max(0.5, 0.05 / tex) / SHADOW_RES, bm = blurQuad.material.uniforms;
  bm.tSrc.value = shadowRT.texture; bm.uStep.value.set(st, 0); renderer.setRenderTarget(blurRT); renderer.render(blurScene, shadowCam);
  bm.tSrc.value = blurRT.texture; bm.uStep.value.set(0, st); renderer.setRenderTarget(shadowRT); renderer.render(blurScene, shadowCam);
  renderer.setRenderTarget(null); renderer.autoClear = auto;
}
// Shadow casters that are not skinned (goalposts, ball, cone and tube figures) share the world matrix of the original object
function shadowProxy(mesh, parent = shadowScene) {
  const p = new THREE.Mesh(mesh.geometry, shadowMeshMat); p.matrixAutoUpdate = false; p.matrixWorldAutoUpdate = false; p.matrixWorld = mesh.matrixWorld; p.frustumCulled = false; parent.add(p); return p;
}

// ===== Pitch, goals, possession texture =====
const pitchGroup = new THREE.Group(); scene.add(pitchGroup);
const pitchShadowGroup = new THREE.Group(); shadowScene.add(pitchShadowGroup);
let pitchBuilt = null, pcTex = null, pcMesh = null, pcData = null;
const PCX = 128;
// Base canvas, with large-scale colour variation. Wear at the goalmouths and centre circle, the linesman running strip and trampled patches. The fine noise and the stripes are in the shader
function grassCanvas() {
  const Wm = L + 2 * PAD, Hm = W + 2 * PAD, ppm = 10;
  const [c, g] = canvas(Math.round(Wm * ppm), Math.round(Hm * ppm));
  const X = x => (x + Wm / 2) * ppm, Y = z => (z + Hm / 2) * ppm;
  g.fillStyle = ART.grass.base; g.fillRect(0, 0, c.width, c.height);
  seed = 20261105;
  for (let i = 0; i < 150; i++) {
    const x = rand() * c.width, y = rand() * c.height, r = (2 + rand() * rand() * 13) * ppm;
    const gr = g.createRadialGradient(x, y, 0, x, y, r), a = 0.03 + rand() * 0.05, dark = rand() < 0.55;
    gr.addColorStop(0, dark ? `rgba(22,44,20,${a})` : `rgba(138,160,92,${a})`); gr.addColorStop(1, dark ? 'rgba(22,44,20,0)' : 'rgba(138,160,92,0)');
    g.fillStyle = gr; g.fillRect(x - r, y - r, 2 * r, 2 * r);
  }
  const wear = (x, z, rx, rz, a, col = '150,132,86') => {
    g.save(); g.translate(X(x), Y(z)); g.scale(rx * ppm, rz * ppm);
    const gr = g.createRadialGradient(0, 0, 0, 0, 0, 1); gr.addColorStop(0, `rgba(${col},${a})`); gr.addColorStop(0.55, `rgba(${col},${a * 0.55})`); gr.addColorStop(1, `rgba(${col},0)`);
    g.fillStyle = gr; g.fillRect(-1, -1, 2, 2); g.restore();
  };
  for (const s of [1, -1]) {
    wear(s * (L / 2 - 3.2), 0, 5.2, 6.5, 0.26, '132,132,88');   // the small box in front of the goal is worn most
    wear(s * (L / 2 - 1.2), 0, 2.0, 4.2, 0.36, '140,126,84');   // the strip of grass just in front of the goal line is the least
    wear(s * (L / 2 - 11), 0, 1.0, 1.0, 0.34, '132,132,88');    // penalty spot
    wear(s * (L / 2 - 10), 0, 9, 13, 0.07, '132,132,88');
    for (let i = 0; i < 14; i++) wear(s * (L / 2 - 2 - rand() * 12), (rand() - 0.5) * 26, 0.6 + rand() * 1.2, 0.6 + rand() * 1.2, 0.08 + rand() * 0.08, '132,132,88');
  }
  wear(0, 0, 8.5, 8.5, 0.09, '132,132,88'); wear(0, 0, 2.6, 2.6, 0.18, '132,132,88');       // centre circle
  for (let i = 0; i < 20; i++) wear((rand() - 0.5) * 22, (rand() - 0.5) * 18, 0.8 + rand() * 1.5, 0.8 + rand() * 1.5, 0.05 + rand() * 0.06, '132,132,88');
  for (const s of [1, -1]) for (let i = 0; i < 12; i++) wear(s * (10 + rand() * 18), W / 2 - 1.4 + (rand() - 0.5) * 0.6, 4 + rand() * 3, 0.75, 0.08, '132,132,88');   // running strip of the near-side linesman
  const t = ctex(c); return t;
}
// Fine grass noise, one grain per channel across three channels. It is stretched a little along the mowing direction (z). The look of non-repetition comes from two samples at different scales and rotations in the shader
function grainTexture() {
  const N = 512, [c, g] = canvas(N, N), img = g.createImageData(N, N), d = img.data;
  const layer = (cell, aspect) => { const nx = Math.ceil(N / cell), ny = Math.ceil(N / (cell * aspect)), a = new Float32Array(nx * ny); for (let i = 0; i < a.length; i++) a[i] = rand();
    return (x, y) => { const fx = x / cell, fy = y / (cell * aspect), ix = Math.floor(fx), iy = Math.floor(fy), tx = fx - ix, ty = fy - iy, sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty), P = (u, v) => a[((v % ny) + ny) % ny * nx + ((u % nx) + nx) % nx];
      return (P(ix, iy) * (1 - sx) + P(ix + 1, iy) * sx) * (1 - sy) + (P(ix, iy + 1) * (1 - sx) + P(ix + 1, iy + 1) * sx) * sy; }; };
  const a1 = layer(4, 3.2), a2 = layer(16, 2.2), a3 = layer(64, 1.4), b1 = layer(2, 5);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = (y * N + x) * 4;
    d[i] = 255 * (0.55 * a1(x, y) + 0.45 * a2(x, y)); d[i + 1] = 255 * (0.6 * a3(x, y) + 0.4 * a2(x, y)); d[i + 2] = 255 * (0.55 * b1(x, y) + 0.45 * a1(x, y)); d[i + 3] = 255; }
  g.putImageData(img, 0, 0); const t = ctex(c, false); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}
function netTexture() {
  const [c, g] = canvas(256, 256); g.clearRect(0, 0, 256, 256); g.strokeStyle = 'rgba(245,245,240,0.95)'; g.lineWidth = 2.2;
  for (let i = 0; i <= 256; i += 16) { g.beginPath(); g.moveTo(i, 0); g.lineTo(i, 256); g.stroke(); g.beginPath(); g.moveTo(0, i); g.lineTo(256, i); g.stroke(); }
  const t = ctex(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}
function disposeGroup(grp) {
  grp.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) { for (const m of [].concat(o.material)) { for (const k of ['map', 'emissiveMap', 'alphaMap']) if (m[k] && m[k].dispose) m[k].dispose(); m.dispose(); } } });
  grp.clear();
}
// Grass material. The mowing stripes are banded by world x, and the brightness changes with the component of the view direction along z (bright when looking along the lie of the grass, dark when looking against it). At grazing angles the whole surface turns slightly grey and brighter. The lines are a separate transparent texture
const GRASS_VS_HEAD = 'varying vec3 vGW;\n';
const GRASS_FS_HEAD = `varying vec3 vGW; uniform sampler2D tGrain, tLines; uniform vec4 uGrass;
`;
const GRASS_FS = `
{
  vec2 g = vGW.xz; vec3 Vd = normalize(cameraPosition - vGW);
  float n1 = texture2D(tGrain, g / 2.13).r, n2 = texture2D(tGrain, vec2(0.809 * g.x - 0.588 * g.y, 0.588 * g.x + 0.809 * g.y) / 7.7).g, n3 = texture2D(tGrain, vec2(0.358 * g.x + 0.934 * g.y, -0.934 * g.x + 0.358 * g.y) / 0.61).b;
  float fine = (n1 - 0.5) * 0.34 + (n2 - 0.5) * 0.17 + (n3 - 0.5) * 0.62;
  diffuseColor.rgb *= 1.0 + fine;
  diffuseColor.g *= 1.0 + 0.05 * (n2 - 0.5);
  float sc = (g.x + uGrass.x) / uGrass.y, tri = abs(fract(sc * 0.5) - 0.5) * 2.0, wd = fwidth(sc) * 0.6 + 0.002, band = smoothstep(0.5 - wd, 0.5 + wd, tri) * 2.0 - 1.0;
  float towards = abs(Vd.z) / (abs(Vd.z) + abs(Vd.y) * 0.55 + abs(Vd.x) * 0.4 + 0.001);
  diffuseColor.rgb *= 1.0 + band * mix(0.03, 0.15, towards);
  float graze = pow(1.0 - clamp(Vd.y, 0.0, 1.0), 5.0);
  float lum = dot(diffuseColor.rgb, vec3(0.3, 0.6, 0.1));
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(lum) * vec3(0.92, 1.06, 0.84) * 1.5, 0.28 * graze);
  vec2 luv = vec2((g.x + uGrass.z) / (uGrass.z * 2.0), 1.0 - (g.y + uGrass.w) / (uGrass.w * 2.0));
  float ln = pow(texture2D(tLines, luv).a, 0.8);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.82, 0.84, 0.80), ln * 0.96);
}
`;
let grassTex = [];
function makeGrass(pitch) {
  for (const t of grassTex) t.dispose();
  const mat = new THREE.MeshStandardMaterial({ map: grassCanvas(), roughness: ART.grass.roughness, metalness: 0 });
  const grain = grainTexture(), lines = new THREE.Texture(); lines.colorSpace = THREE.NoColorSpace; lines.anisotropy = MAXANISO; lines.minFilter = THREE.LinearMipmapLinearFilter; lines.generateMipmaps = true;
  const im = new Image(); im.onload = () => { lines.image = im; lines.needsUpdate = true; }; im.src = pitch.png;
  grassTex = [grain, lines];
  const n = Math.round(L / ART.grass.stripe), sw = L / n;
  const uni = { tGrain: { value: grain }, tLines: { value: lines }, uGrass: { value: new THREE.Vector4(L / 2, sw, L / 2 + PAD, W / 2 + PAD) } };
  mat.onBeforeCompile = s => {
    Object.assign(s.uniforms, uni);
    s.vertexShader = GRASS_VS_HEAD + s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vGW = (modelMatrix * vec4(position, 1.0)).xyz;');
    s.fragmentShader = GRASS_FS_HEAD + s.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>\n' + GRASS_FS);
  };
  mat.customProgramCacheKey = () => 'acup-grass';
  return mat;
}
function buildPitch(pitch) {
  if (pitchBuilt === pitch.L) return;
  disposeGroup(pitchGroup); pitchShadowGroup.clear(); pitchBuilt = pitch.L;
  L = pitch.L; W = pitch.W; PAD = pitch.pad; setLights();
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(L + 2 * PAD, W + 2 * PAD), makeGrass(pitch));
  ground.rotation.x = -Math.PI / 2; pitchGroup.add(ground);
  // a dark apron under and around the grass, so a low wide shot never looks past the ground's edge into the black background
  const apron = new THREE.Mesh(new THREE.PlaneGeometry(L + 2 * PAD + 160, W + 2 * PAD + 160), new THREE.MeshBasicMaterial({ color: '#16241a', toneMapped: false, fog: false }));
  apron.rotation.x = -Math.PI / 2; apron.position.y = -0.05; pitchGroup.add(apron);
  shadowPlane = new THREE.Mesh(new THREE.PlaneGeometry(L + 2 * PAD, W + 2 * PAD).rotateX(-Math.PI / 2), shadowPlaneMat); shadowPlane.position.y = 0.04; shadowPlane.renderOrder = 7; shadowPlane.frustumCulled = false; pitchGroup.add(shadowPlane);
  const netTex = netTexture();
  const postMat = new THREE.MeshStandardMaterial({ color: '#f4f4f4', roughness: 0.35, metalness: 0.05 });
  const netMat = new THREE.MeshStandardMaterial({ map: netTex, transparent: true, opacity: 0.8, side: THREE.DoubleSide, depthWrite: false, roughness: 0.9, alphaTest: 0.05 });
  for (const s of [1, -1]) {
    const g = new THREE.Group(); pitchGroup.add(g);
    const hw = 3.66, h = 2.44, dpt = 2.0, hb = 1.9, x0 = s * L / 2;
    const bar = (a, b, r = 0.06, shadow = true) => { const len = a.distanceTo(b), m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, 10), postMat); m.position.copy(a).add(b).multiplyScalar(0.5); m.quaternion.setFromUnitVectors(up, b.clone().sub(a).normalize()); g.add(m); m.updateMatrixWorld(true); if (shadow) shadowProxy(m, pitchShadowGroup); };
    const P = (dx, y, hh) => V3(x0 + s * dx, hh, -y);
    bar(P(0, -hw, 0), P(0, -hw, h)); bar(P(0, hw, 0), P(0, hw, h)); bar(P(0, -hw, h + 0.06), P(0, hw, h + 0.06));
    bar(P(dpt, -hw, 0), P(dpt, -hw, hb), 0.03, false); bar(P(dpt, hw, 0), P(dpt, hw, hb), 0.03, false); bar(P(dpt, -hw, hb), P(dpt, hw, hb), 0.03, false);
    bar(P(0, -hw, h), P(dpt, -hw, hb), 0.025, false); bar(P(0, hw, h), P(dpt, hw, hb), 0.025, false);
    const quad = (a, b, c, d2, ru, rv) => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute([...a, ...b, ...c, ...d2], 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, ru, 0, ru, rv, 0, rv], 2));
      geo.setIndex([0, 1, 2, 0, 2, 3]); geo.computeVertexNormals();
      const m = new THREE.Mesh(geo, netMat); m.renderOrder = 2; g.add(m);
    };
    const A = (dx, y, hh) => [x0 + s * dx, hh, -y];
    quad(A(dpt, -hw, 0), A(dpt, hw, 0), A(dpt, hw, hb), A(dpt, -hw, hb), 2 * hw / 1.6, hb / 1.6);
    quad(A(0, -hw, h), A(0, hw, h), A(dpt, hw, hb), A(dpt, -hw, hb), 2 * hw / 1.6, 2.1 / 1.6);
    quad(A(0, -hw, 0), A(dpt, -hw, 0), A(dpt, -hw, hb), A(0, -hw, h), dpt / 1.6, h / 1.6);
    quad(A(0, hw, 0), A(dpt, hw, 0), A(dpt, hw, hb), A(0, hw, h), dpt / 1.6, h / 1.6);
  }
  // Possession area texture, above the grass and below the other graphics
  const PCY = Math.floor(PCX * W / L);
  pcData = new Uint8Array(PCX * PCY * 4);
  pcTex = new THREE.DataTexture(pcData, PCX, PCY); pcTex.magFilter = THREE.LinearFilter; pcTex.minFilter = THREE.LinearFilter;
  pcMesh = new THREE.Mesh(new THREE.PlaneGeometry(L, W), new THREE.MeshBasicMaterial({ map: pcTex, transparent: true, depthWrite: false, toneMapped: false, fog: false, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -12 }));
  pcMesh.rotation.x = -Math.PI / 2; pcMesh.position.y = 0.012; pcMesh.renderOrder = 1; pcMesh.visible = false; pitchGroup.add(pcMesh);
  buildStadium();
}
function updatePC(sc) {
  const E = window.__acup.E, g = E.surface(sc, PCX, L, W);
  const ca = [255, 31, 143], cd = [255, 255, 255];
  for (let iy = 0; iy < g.ny; iy++) for (let ix = 0; ix < g.nx; ix++) {
    const v = g.data[iy * g.nx + ix];
    const dx = S > 0 ? ix : g.nx - 1 - ix, dy = S > 0 ? iy : g.ny - 1 - iy;
    const k = (dy * g.nx + dx) * 4, c = v >= 0.5 ? ca : cd, a = Math.abs(v - 0.5) * 2;
    pcData[k] = c[0]; pcData[k + 1] = c[1]; pcData[k + 2] = c[2]; pcData[k + 3] = 10 + 80 * a;
  }
  pcTex.needsUpdate = true;
}

// ===== Stands =====
const stadium = new THREE.Group(); scene.add(stadium);
function ringPoint(d, h, u, out) { const hx = L / 2 + d, hz = W / 2 + d, e = 2 / 8, c = Math.cos(u), s = Math.sin(u); return out.set(hx * Math.sign(c) * Math.pow(Math.abs(c), e), h, hz * Math.sign(s) * Math.pow(Math.abs(s), e)); }
// tile is the arc length (metres) each texture covers. If given, the texture is tiled by arc length so it does not stretch at the corners. If blocks is given, vertex colours are written per stand section, so sections differ in brightness
function ringSurface(d0, h0, d1, h1, mat, { tile = 0, blocks = false, N = 192 } = {}) {
  const pos = [], uv = [], idx = [], col = [], p = V3(), q = V3(); let s = 0, bright = 1;
  for (let i = 0; i <= N; i++) {
    const u = i / N * Math.PI * 2; ringPoint(d0, h0, u, p); ringPoint(d1, h1, u, q);
    if (i) { const t = V3(); ringPoint((d0 + d1) / 2, 0, (i - 1) / N * Math.PI * 2, t); const t2 = V3(); ringPoint((d0 + d1) / 2, 0, u, t2); s += t.distanceTo(t2); }
    if (blocks && i % 8 === 0) bright = 0.8 + rand() * 0.34;
    pos.push(p.x, p.y, p.z, q.x, q.y, q.z); uv.push(tile ? s / tile : i / N, 0, tile ? s / tile : i / N, 1);
    if (blocks) col.push(bright, bright, bright, bright, bright, bright);
  }
  for (let i = 0; i < N; i++) { const a = 2 * i; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); if (blocks) geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); geo.setIndex(idx); geo.computeVertexNormals();
  const m = new THREE.Mesh(geo, mat); stadium.add(m); return m;
}
// The crowd of one stand block, about 24 m wide. Bodies are dark small ellipses and heads are small skin-coloured dots. Ninety percent are dark, a few are grey or white, and very few have colour. There are no regular row lines, to avoid moire.
// The front rows get spill light and fall off to dark going up, almost black on the roof side
function crowdTexture() {
  const Wt = 1024, Ht = 512, rows = 30, rh = Ht / rows, [c, g] = canvas(Wt, Ht);
  g.fillStyle = '#0d0f13'; g.fillRect(0, 0, Wt, Ht);
  const dark = ['#23262d', '#2a2c33', '#1f2228', '#2f3138', '#26272c', '#33343a', '#24272f', '#2b2c2f'], mid = ['#42444b', '#4d4f55', '#3c3f46', '#55565c'], vivid = ['#54323a', '#34475e', '#5d5840', '#3a5048', '#5a5c62', '#5e3f3c'], skin = ['#6e5546', '#7f6453', '#57433a', '#8b6f5d'];
  for (let r = 0; r < rows; r++) {
    let x = rand() * 8 - 8;
    while (x < Wt + 6) {
      const w = 8.5 + rand() * 5, y = (r + 0.35) * rh + (rand() - 0.5) * 5;
      if (rand() > 0.07) {
        const p = rand(), body = p < 0.89 ? dark[Math.floor(rand() * dark.length)] : p < 0.975 ? mid[Math.floor(rand() * mid.length)] : vivid[Math.floor(rand() * vivid.length)];
        g.fillStyle = body; g.beginPath(); g.ellipse(x + w / 2, y + 5, w * 0.52, 6.5, 0, 0, Math.PI * 2); g.fill();
        g.fillStyle = skin[Math.floor(rand() * skin.length)]; g.globalAlpha = 0.45 + rand() * 0.4; g.beginPath(); g.ellipse(x + w / 2, y - 3.5, w * 0.24, 3.4, 0, 0, Math.PI * 2); g.fill(); g.globalAlpha = 1;
      }
      x += w + rand() * 2.5;
    }
  }
  const fall = g.createLinearGradient(0, 0, 0, Ht); fall.addColorStop(0, 'rgba(1,2,3,0.6)'); fall.addColorStop(0.5, 'rgba(1,2,3,0.25)'); fall.addColorStop(1, 'rgba(1,2,3,0)');
  g.fillStyle = fall; g.fillRect(0, 0, Wt, Ht);
  const spill = g.createLinearGradient(0, Ht * 0.55, 0, Ht); spill.addColorStop(0, 'rgba(150,160,180,0)'); spill.addColorStop(1, 'rgba(150,160,180,0.14)');
  g.globalCompositeOperation = 'lighter'; g.fillStyle = spill; g.fillRect(0, Ht * 0.55, Wt, Ht * 0.45); g.globalCompositeOperation = 'source-over';
  const t = ctex(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = Math.min(3, MAXANISO); return t;   // when anisotropy is too high, the rows of people stay sharp at grazing angles and turn into long thin stripes
}
function glowTexture() {
  const [c, g] = canvas(256, 256); const gr = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  gr.addColorStop(0, 'rgba(255,244,228,1)'); gr.addColorStop(0.16, 'rgba(255,240,220,0.5)'); gr.addColorStop(0.45, 'rgba(255,236,214,0.1)'); gr.addColorStop(1, 'rgba(255,230,200,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 256, 256); return ctex(c);
}
// The LED board is a looping dark background with white text, and it is drawn again when the font arrives
let boardCanvases = [];
// The boards show the two teams of this match by full name (no league name or mark anywhere), and the base colour is the two teams' shirt colours
function drawBoard(c, g) {
  const w = c.width, h = c.height, K = M && M.kits;
  const blocks = [[0, 0.45, K ? K.home.jersey : '#101216', K ? K.home.number : '#f2f4f7', M ? (M.homeName || M.home) : ''], [0.45, 0.55, '#0b0d10', '#f2f4f7', ''], [0.55, 1, K ? K.away.jersey : '#101216', K ? K.away.number : '#f2f4f7', M ? (M.awayName || M.away) : '']];
  g.textBaseline = 'middle'; g.textAlign = 'center';
  for (const [a, b, bg, fg, txt] of blocks) {
    g.fillStyle = bg; g.fillRect(a * w, 0, (b - a) * w, h); if (!txt) continue;
    let fs = h * 0.66; g.font = `800 ${fs}px ${FONT_BIG}`; const tw = g.measureText(String(txt).toUpperCase()).width, room = (b - a) * w * 0.92;
    if (tw > room) { fs *= room / tw; g.font = `800 ${fs}px ${FONT_BIG}`; }   // a long full name shrinks to fit its block instead of running off it
    g.fillStyle = fg; g.fillText(String(txt).toUpperCase(), (a + b) / 2 * w, h * 0.53);
  }
}
function buildStadium() {
  disposeGroup(stadium); boardCanvases = []; seed = 20261106;
  const crowd = crowdTexture();
  const wallMat = new THREE.MeshBasicMaterial({ color: ART.stands.wall, side: THREE.DoubleSide });
  const tierMat = new THREE.MeshBasicMaterial({ map: crowd, color: '#ffffff', vertexColors: true, side: THREE.DoubleSide });
  tierMat.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <map_fragment>', 'vec4 sampledDiffuseColor = texture2D(map, vMapUv, 0.7); sampledDiffuseColor.rgb = mix(vec3(dot(sampledDiffuseColor.rgb, vec3(0.3, 0.59, 0.11))), sampledDiffuseColor.rgb, 0.3) * 0.72; diffuseColor *= sampledDiffuseColor;'); };
  tierMat.customProgramCacheKey = () => 'acup-crowd';
  const roofMat = new THREE.MeshBasicMaterial({ color: ART.stands.roof, side: THREE.DoubleSide });
  const fasciaMat = new THREE.MeshBasicMaterial({ color: ART.stands.fascia, side: THREE.DoubleSide });
  ringSurface(10.5, 0, 10.5, 1.3, wallMat); ringSurface(10.5, 1.3, 30, 12, tierMat, { tile: 24, blocks: true }); ringSurface(30, 12, 30, 12.9, wallMat); ringSurface(30, 12.9, 32.5, 12.9, wallMat);
  ringSurface(32.5, 12.9, 32.5, 14.6, wallMat); ringSurface(32.5, 14.6, 56, 30, tierMat, { tile: 27, blocks: true }); ringSurface(56, 30, 56, 34, wallMat); ringSurface(57.5, 35, 36, 29.6, roofMat); ringSurface(36, 29.6, 36, 27.4, fasciaMat);
  const [sc, sg] = canvas(1024, 16); sg.fillStyle = '#040405'; sg.fillRect(0, 0, 1024, 16); sg.fillStyle = ART.stands.light; for (let x = 0; x < 1024; x += 64) sg.fillRect(x + 8, 4, 40, 8);
  const stripTex = ctex(sc); stripTex.wrapS = THREE.RepeatWrapping; stripTex.repeat.x = 56;
  ringSurface(36.3, 27.6, 37.9, 27.6, new THREE.MeshBasicMaterial({ map: stripTex, color: new THREE.Color(7, 7, 7), side: THREE.FrontSide, fog: false }));
  const glow = glowTexture(), glowMat = new THREE.SpriteMaterial({ map: glow, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.1, fog: false });
  const p = V3();
  for (let i = 0; i < 56; i++) { const u = (i + 0.5) / 56 * Math.PI * 2; ringPoint(37.0, 27.4, u, p); const sp = new THREE.Sprite(glowMat); sp.position.copy(p); sp.scale.set(11, 11, 1); stadium.add(sp); }
  const poleMat = new THREE.MeshBasicMaterial({ color: '#15171c' }), panelMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(11, 10.4, 9.6) });
  const mastGlow = new THREE.SpriteMaterial({ map: glow, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.28, fog: false });
  for (let k = 0; k < 4; k++) {
    const u = Math.PI / 4 + k * Math.PI / 2; ringPoint(60, 0, u, p);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.8, 50, 8), poleMat); pole.position.set(p.x, 25, p.z); stadium.add(pole);
    const panel = new THREE.Mesh(new THREE.BoxGeometry(9, 4.5, 0.5), panelMat); panel.position.set(p.x, 48, p.z); panel.lookAt(0, 10, 0); stadium.add(panel);
    const sp = new THREE.Sprite(mastGlow); sp.position.set(p.x, 48, p.z); sp.scale.set(24, 24, 1); stadium.add(sp);
  }
  const [bc, bg] = canvas(2048, 64); drawBoard(bc, bg); boardCanvases.push([bc, bg]);
  const bx = L / 2 + PAD, bz = W / 2 + PAD, boardTex = ctex(bc); boardTex.wrapS = THREE.RepeatWrapping; boardCanvases[0].push(boardTex);
  for (const [x, z, len, rot] of [[0, bz, 2 * bx, 0], [0, -bz, 2 * bx, Math.PI], [bx, 0, 2 * bz, Math.PI / 2], [-bx, 0, 2 * bz, -Math.PI / 2]]) {
    const geo = new THREE.PlaneGeometry(len, 0.95), uvs = geo.attributes.uv, rep = len / 44; for (let i = 0; i < uvs.count; i++) uvs.setX(i, uvs.getX(i) * rep);
    const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: boardTex, color: new THREE.Color(1.9, 1.9, 1.9), fog: false }));
    m.position.set(x, 0.48, z); m.rotation.y = rot + Math.PI; stadium.add(m);
    const back = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: '#0a0b0e' })); back.position.set(x, 0.48, z); back.rotation.y = rot; stadium.add(back);
  }
}

// ===== Figures =====
const JN = ['nose', 'neck', 'lEye', 'rEye', 'lEar', 'rEar', 'lShoulder', 'rShoulder', 'lElbow', 'rElbow', 'lWrist', 'rWrist', 'lThumb', 'rThumb', 'lPinky', 'rPinky', 'midHip', 'lHip', 'rHip', 'lKnee', 'rKnee', 'lAnkle', 'rAnkle', 'lHeel', 'rHeel', 'lBigToe', 'rBigToe', 'lSmallToe', 'rSmallToe'];
const JI = Object.fromEntries(JN.map((n, i) => [n, i]));
const SKIN = ['#8d5a3b', '#c48e6a', '#e0b296', '#5c3b25', '#a9714f', '#d8a080'], HAIR = ['#2b211b', '#3a2a1e', '#58422e', '#231e1b', '#7a5a3a'];
const ringMat = new THREE.MeshBasicMaterial({ color: WHITE, transparent: true, opacity: 0.95, side: THREE.DoubleSide, depthWrite: false, toneMapped: false, fog: false, polygonOffset: true, polygonOffsetFactor: -8, polygonOffsetUnits: -32 });
const RING_GEO = new THREE.RingGeometry(0.60, 0.645, 72);
const PLAY_RING_GEO = new THREE.RingGeometry(0.55, 0.8, 72);   // on the play page the lit defender stands in a broad white halo, the same in every moment and readable whatever his kit
// Kits. The data has only the shirt colour and the number colour, and the shorts, socks and trim are derived from them. The goalkeeper gets a separate colour that avoids the hues of both teams' shirts
function kitFor(team, gk) {
  const k = M.kits[team], other = M.kits[team === 'home' ? 'away' : 'home'];
  const jersey = new THREE.Color(k.jersey), hsl = {}; jersey.getHSL(hsl);
  const hue = c => { const h = {}; new THREE.Color(c).getHSL(h); return h; };
  if (gk) {
    const far = c => [k.jersey, other.jersey].every(j => { const hj = hue(j); return hj.s < 0.2 || Math.min(Math.abs(hj.h - hue(c).h), 1 - Math.abs(hj.h - hue(c).h)) > 0.11; });
    const shirt = ['#2f9e6b', '#f2c94c', '#8e44ad', '#e67e22'].find(far) || '#2f9e6b';
    return { shirt, shorts: '#15161a', socks: shirt, trim: '#15161a', number: '#ffffff' };
  }
  const light = hsl.l > 0.5;
  const shorts = light ? '#1b2440' : '#' + jersey.clone().offsetHSL(0, -0.08, -0.2).getHexString();
  return { shirt: k.jersey, shorts, socks: k.jersey, trim: k.number, number: k.number };
}

// ===== Skinned human body =====
const IDENT = new THREE.Matrix4();
const BODY = (() => {
  if (!GLTF) return null;
  try {
    const found = {}; GLTF.scene.traverse(o => { if (o.isMesh) found[o.name] = o; });
    const ex = GLTF.scene.userData, fig = found.figure;
    const bones = ex.bones, bi = Object.fromEntries(bones.map((n, i) => [n, i])), rest = n => V3(...ex.rest[n]);
    const pts = ex.points, hipMid = V3(...pts.hipMid), earMid = V3(...pts.earMid), nose = V3(...pts.nose);
    const R = [];   // anchor and orthonormal basis of each bone in the bind pose (a is the bone direction, c = a × b)
    const set = (name, h, a, bHint) => { const A = a.clone().normalize(), B = bHint.clone().addScaledVector(A, -bHint.dot(A)).normalize(); R[bi[name]] = { h, a: A, b: B, c: new THREE.Vector3().crossVectors(A, B), len: 0 }; return R[bi[name]]; };
    const X = V3(1, 0, 0), Y = V3(0, 1, 0), Z = V3(0, 0, 1);
    set('pelvis', hipMid, Y, X); set('spine_01', rest('spine_01'), Y, X); set('spine_02', rest('spine_02'), Y, X); set('spine_03', rest('spine_03'), Y, X);
    set('neck_01', rest('neck_01'), rest('Head').sub(rest('neck_01')), X).len = rest('Head').distanceTo(rest('neck_01'));
    set('Head', earMid, earMid.clone().sub(rest('neck_01')), nose.clone().sub(earMid));
    for (const s of ['l', 'r']) {
      const cl = rest('clavicle_' + s), up0 = rest('upperarm_' + s), lo = rest('lowerarm_' + s), ha = rest('hand_' + s), armA = lo.clone().sub(up0).normalize(), hinge = V3(0, 0, -1).cross(armA).normalize();   // the bind pose is an A pose, the hinge axis is perpendicular to the arm, and the thumb side faces +z
      set('clavicle_' + s, cl, up0.clone().sub(cl), Z).len = up0.distanceTo(cl);
      set('upperarm_' + s, up0, lo.clone().sub(up0), hinge).len = lo.distanceTo(up0);
      set('lowerarm_' + s, lo, ha.clone().sub(lo), hinge).len = ha.distanceTo(lo);
      set('hand_' + s, ha, ha.clone().sub(lo), Z);
      const th = rest('thigh_' + s), ca = rest('calf_' + s), fo = rest('foot_' + s), ba = rest('ball_' + s);
      set('thigh_' + s, th, ca.clone().sub(th), X).len = ca.distanceTo(th);
      set('calf_' + s, ca, fo.clone().sub(ca), X).len = fo.distanceTo(ca);
      set('foot_' + s, fo, Z, Y); set('ball_' + s, ba, Z, Y);
    }
    const dummy = bones.map(() => new THREE.Bone()), inv = bones.map(() => IDENT);
    fig.geometry.boundingSphere = new THREE.Sphere(V3(0, 1, 0), 3);
    // Four looping motions, position tables of 29 joints, in millimetres, body origin at the hip, the first phase has the left foot furthest forward
    const clips = {};
    for (const k of Object.keys(ex.clips)) {
      const c = ex.clips[k], bin = atob(c.b64), a = new Float32Array(bin.length >> 1);
      for (let i = 0; i < a.length; i++) a[i] = ((bin.charCodeAt(2 * i) | bin.charCodeAt(2 * i + 1) << 8) << 16 >> 16) / 1000;
      clips[k] = { n: c.n, T: c.T, D: c.D, v: c.v, a };
    }
    return { fig: fig.geometry, shadow: found.shadow.geometry, R, bi, dummy, inv, cuts: ex.cuts, clips, restOf: rest, pts,
      trunk: rest('neck_01').distanceTo(hipMid), neck0: rest('neck_01'), head0: rest('Head'), hipMid, earMid, nose, soleY: pts.soleY, heelZ: pts.heelZ, toeZ: pts.toeZ, earDist: earMid.distanceTo(rest('neck_01')) };
  } catch (e) { console.warn('figure asset could not be prepared, using the tube figures', e && e.message); return null; }
})();
// Kit zones. Zone coordinates are T-pose coordinates (_bind), the arms run along x, so the cuff is a threshold on |x|. The boundaries are anti-aliased with screen derivatives. Everything is flat matte colour blocks, with no texture, normal map or facial features
const KIT_VS_HEAD = 'attribute vec3 _bind; varying vec3 vBind;\n';
const KIT_FS_HEAD = `varying vec3 vBind;
uniform vec3 uShirt, uShorts, uSocks, uTrim, uSkin, uBoot, uHairCol, uNumCol, uGlove;
uniform float uSleeve, uDim, uHairLo; uniform vec4 uCuts; uniform sampler2D uNumTex;
float gStep(float e, float x) { float w = fwidth(x) * 0.7 + 1e-5; return smoothstep(e - w, e + w, x); }
float gRough = 0.8;
`;
const KIT_FS_MAP = `
{
  vec3 P = vBind; float ax = abs(P.x), Y = P.y;
  float HEM = uCuts.x, SH = uCuts.y, TOP = uCuts.z, BT = uCuts.w;
  vec3 col = uSkin; gRough = 0.72;
  float sleeveIn = 1.0 - gStep(uSleeve, ax), armZone = gStep(0.27, ax) * gStep(1.25, Y);
  float collarY = 1.508 - 0.22 * (P.z + 0.03), nr = length(vec2(P.x / 0.086, (P.z + 0.03) / 0.098));
  float neck = gStep(collarY, Y) * (1.0 - gStep(1.2, nr));
  float neck2 = gStep(collarY - 0.017, Y) * (1.0 - gStep(1.39, nr));
  neck = max(neck, gStep(1.60, Y)); neck2 = max(neck2, gStep(1.60, Y));
  float shirtM = gStep(HEM, Y) * sleeveIn * (1.0 - neck);
  float shortsM = gStep(SH, Y) * (1.0 - gStep(HEM, Y));
  float sockM = gStep(BT + 0.012 * smoothstep(0.0, -0.1, P.z), Y) * (1.0 - gStep(TOP, Y));
  float bootM = 1.0 - gStep(BT + 0.012 * smoothstep(0.0, -0.1, P.z), Y);
  vec3 kitC = uShirt;
  kitC = mix(kitC, uTrim, max(clamp(neck2 - neck, 0.0, 1.0), gStep(uSleeve - 0.016, ax) * sleeveIn * armZone));
  if (P.z < -0.015) { vec2 nuv = vec2(0.5 - P.x / 0.30, (Y - 1.135) / 0.30); if (nuv.x > 0.0 && nuv.x < 1.0 && nuv.y > 0.0 && nuv.y < 1.0) kitC = mix(kitC, uNumCol, texture2D(uNumTex, nuv).a); }
  if (ax > 0.72 && Y > 1.2 && uGlove.r >= 0.0) col = mix(col, uGlove, gStep(0.70, ax));
  col = mix(col, kitC, shirtM);
  col = mix(col, mix(uShorts, uTrim, (1.0 - gStep(SH + 0.016, Y)) * 0.85), shortsM);
  col = mix(col, mix(uSocks, uTrim, gStep(TOP - 0.03, Y) * (1.0 - gStep(TOP - 0.012, Y))), sockM);
  col = mix(col, mix(uBoot, uBoot * 0.45, 1.0 - gStep(0.012, Y)), bootM);
  float kitAll = clamp(shirtM + shortsM + sockM + bootM, 0.0, 1.0);
  gRough = mix(0.72, 0.9, kitAll); gRough = mix(gRough, 0.55, bootM);
  // Hair is just a patch of colour on the scalp, and its boundary is the same line as the area raised in modelling. The hairline is high at the front and low at the back, and it leaves the ears free at the sides. The boundary on the forehead is narrow, and the back and sides have a 5 cm gradient, so it does not look like a hood
  float hl = 1.6 + 0.155 * pow(smoothstep(-0.10, 0.09, P.z), 1.6) + 0.05 * smoothstep(0.065, 0.085, ax) * smoothstep(-0.09, -0.04, P.z) * smoothstep(0.03, -0.01, P.z);
  float fadeH = mix(0.022, 0.008, smoothstep(-0.02, 0.06, P.z)), hairM = smoothstep(hl + uHairLo - fadeH, hl + uHairLo + fadeH, Y);
  if (Y > 1.5) { col = mix(col, uHairCol, hairM); gRough = mix(gRough, 0.95, hairM); }
  diffuseColor.rgb = col;
}
`;
function kitPatch(mat, U) {
  mat.onBeforeCompile = s => {
    Object.assign(s.uniforms, U);
    s.vertexShader = KIT_VS_HEAD + s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n  vBind = _bind;');
    s.fragmentShader = KIT_FS_HEAD + s.fragmentShader.replace('#include <map_fragment>', KIT_FS_MAP)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = gRough;')
      .replace('#include <dithering_fragment>', '#include <dithering_fragment>\n  gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(dot(gl_FragColor.rgb, vec3(0.3, 0.59, 0.11))), uDim);');
  };
  mat.customProgramCacheKey = () => 'acup-kit';
}
function numberTexture(kit, number) {
  const [c, g] = canvas(128, 128); g.clearRect(0, 0, 128, 128);
  g.fillStyle = '#fff'; g.font = `700 112px ${FONT_UI}`; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(String(number == null ? '' : number), 64, 70);
  const t = ctex(c); t.colorSpace = THREE.NoColorSpace; t.anisotropy = Math.min(4, MAXANISO); return t;
}
function makeBodyFigure(pl, kit, look, gk) {
  const grp = new THREE.Group(); grp.visible = false; scene.add(grp);
  const sk = new THREE.Skeleton(BODY.dummy, BODY.inv); sk.computeBoneTexture(); sk.update = () => {};   // bone matrices are written directly by retarget, uploaded once per frame, and shared by the shadow pass
  const numTex = numberTexture(kit, pl.number);
  const U = {
    uShirt: { value: new THREE.Color(kit.shirt) }, uShorts: { value: new THREE.Color(kit.shorts) }, uSocks: { value: new THREE.Color(kit.socks) }, uTrim: { value: new THREE.Color(kit.trim) },
    uSkin: { value: new THREE.Color(look.skin) }, uBoot: { value: new THREE.Color(look.boot) }, uHairCol: { value: new THREE.Color(look.hair) }, uNumCol: { value: new THREE.Color(kit.number) },
    uGlove: { value: gk ? new THREE.Color('#e9eadf') : new THREE.Color(-1, -1, -1) }, uHairLo: { value: look.hairLo },
    uDim: { value: 0 }, uSleeve: { value: gk ? 0.70 : BODY.cuts.SLEEVE }, uCuts: { value: new THREE.Vector4(BODY.cuts.HEM, BODY.cuts.SHORTS_HEM, BODY.cuts.SOCK_TOP, BODY.cuts.BOOT_TOP) }, uNumTex: { value: numTex },
  };
  const mat = new THREE.MeshStandardMaterial({ roughness: 1, metalness: 0 }); kitPatch(mat, U);
  const body = new THREE.SkinnedMesh(BODY.fig, mat); body.bind(sk, IDENT); body.frustumCulled = false; body.matrixAutoUpdate = false; body.userData.id = pl.id; grp.add(body);
  const shadowRoot = new THREE.Group(); shadowScene.add(shadowRoot);
  const shm = new THREE.SkinnedMesh(BODY.shadow, shadowSkinMat); shm.bind(sk, IDENT); shm.frustumCulled = false; shadowRoot.add(shm);
  const F = { pl, grp, size: look.size, scale: look.size * 0.97, mats: [mat], sk, numTex, U, shadowRoot, facing: V3(1, 0, 0), eye: V3(0, 1.65, 0), pos: V3(), tagPos: V3(), mem: JN.map(() => V3()), memOk: JN.map(() => false), segOk: new Array(8).fill(false), seg: Array.from({ length: 8 }, () => V3()), lastHip: V3(1, 0, 0), lastSh: V3(1, 0, 0), tag: null, name: null };
  F.ring = new THREE.Mesh(RING_GEO, ringMat); F.ring.rotation.x = -Math.PI / 2; F.ring.position.y = 0.05; F.ring.visible = false; F.ring.renderOrder = 8; grp.add(F.ring);
  return F;
}
function dropFigure(F) {
  scene.remove(F.grp); shadowScene.remove(F.shadowRoot);
  if (BODY) { for (const m of F.mats) m.dispose(); F.numTex.dispose(); F.sk.dispose(); }
  else { disposeTube(F); }
  F.grp.clear(); F.shadowRoot.clear();
}

// ===== Retargeting, 29 joints to 22 bones =====
// The world matrix of each bone is computed directly from the target direction, without the parent and child hierarchy. When a limb segment is too short (tracking squeezed the joints together), the previous frame's direction is kept. The length is limited to near the rest length and only stretched along the bone direction, with the thickness unchanged
const _a = V3(), _b = V3(), _c = V3(), _d = V3(), _e = V3(), _f = V3(), _g = V3(), _h = V3(), _p = V3(), _qa = new THREE.Quaternion(), _qb = new THREE.Quaternion(), _qc = new THREE.Quaternion(), _bm = new THREE.Matrix4();
const WX = V3(1, 0, 0), WY = V3(0, 1, 0), WZ = V3(0, 0, 1);
const pelvisA = V3(), pelvisB = V3(), pelvisC = V3(), chestA = V3(), chestB = V3(), chestC = V3(), chestF = V3(), trunkUp = V3();
function writeBone(mat, i, p, a, b, c, k, s, R, h = R.h) {
  const o = i * 16, ka = k * s, a0 = R.a, b0 = R.b, c0 = R.c;
  for (let j = 0; j < 3; j++) {
    const ax = j === 0 ? a0.x : j === 1 ? a0.y : a0.z, bx = j === 0 ? b0.x : j === 1 ? b0.y : b0.z, cx = j === 0 ? c0.x : j === 1 ? c0.y : c0.z, q = o + 4 * j;
    mat[q] = ka * a.x * ax + s * (b.x * bx + c.x * cx); mat[q + 1] = ka * a.y * ax + s * (b.y * bx + c.y * cx); mat[q + 2] = ka * a.z * ax + s * (b.z * bx + c.z * cx); mat[q + 3] = 0;
  }
  mat[o + 12] = p.x - (mat[o] * h.x + mat[o + 4] * h.y + mat[o + 8] * h.z);
  mat[o + 13] = p.y - (mat[o + 1] * h.x + mat[o + 5] * h.y + mat[o + 9] * h.z);
  mat[o + 14] = p.z - (mat[o + 2] * h.x + mat[o + 6] * h.y + mat[o + 10] * h.z);
  mat[o + 15] = 1;
}
function boneApply(mat, i, v, out) { const o = i * 16, x = v.x, y = v.y, z = v.z; return out.set(mat[o] * x + mat[o + 4] * y + mat[o + 8] * z + mat[o + 12], mat[o + 1] * x + mat[o + 5] * y + mat[o + 9] * z + mat[o + 13], mat[o + 2] * x + mat[o + 6] * y + mat[o + 10] * z + mat[o + 14]); }
// Given a and a hint direction, compute the orthogonal b and c = a × b
function basis(a, hint, b, c, fb) { b.copy(hint).addScaledVector(a, -hint.dot(a)); if (b.lengthSq() < 1e-6) { b.copy(fb).addScaledVector(a, -fb.dot(a)); if (b.lengthSq() < 1e-6) b.set(a.y, a.z, a.x).addScaledVector(a, -a.y * a.x - a.z * a.y - a.x * a.z); } b.normalize(); c.crossVectors(a, b); }
const quatOf = (a, b, c, q) => q.setFromRotationMatrix(_bm.makeBasis(a, b, c));
// Limb segment direction. If it is too short, use the remembered one. Returns the clamped length and writes the direction to out
function segment(F, idx, from, to, restLen, lo, hi, out) {
  out.subVectors(to, from); let len = out.length();
  if (len < restLen * 0.55) { if (F.segOk[idx]) out.copy(F.seg[idx]); else if (len > 1e-3) out.divideScalar(len); else out.set(0, -1, 0); len = restLen; }
  else { out.divideScalar(len); F.seg[idx].copy(out); F.segOk[idx] = true; }
  return clamp(len, restLen * lo, restLen * hi);
}
// Cleaning of tracked joints. A joint whose coordinates are not finite or that is more than 2.6 m from the hip uses this person's last relative position, or the neutral pose if there is none yet
const JNEUTRAL = Array.from({ length: 29 }, () => V3()), JPOSE = Array.from({ length: 29 }, () => V3()), JTMP = Array.from({ length: 29 }, () => V3()), JSAVE = Array.from({ length: 29 }, () => V3());
const POSE_FADE = 0.35;
function cleanPose(F, J, cx, cz) {
  const lh = J[JI.lHip], rh = J[JI.rHip]; let hx = cx, hz = cz;
  if (Number.isFinite(lh.x + lh.z + rh.x + rh.z) && Math.hypot(lh.x - cx, lh.z - cz) < 3 && Math.hypot(rh.x - cx, rh.z - cz) < 3) { hx = (lh.x + rh.x) / 2; hz = (lh.z + rh.z) / 2; }
  for (let j = 0; j < 29; j++) {
    const v = J[j], ok = Number.isFinite(v.x + v.y + v.z) && Math.hypot(v.x - hx, v.y - 1, v.z - hz) < 2.6;
    if (ok) { F.mem[j].set(v.x - hx, v.y, v.z - hz); F.memOk[j] = true; }
    else if (F.memOk[j]) v.set(hx + F.mem[j].x, F.mem[j].y, hz + F.mem[j].z);
    else { const n = JNEUTRAL[j], c = F.facing.z, s = F.facing.x; v.set(hx + n.x * c + n.z * s, n.y, hz - n.x * s + n.z * c); }
  }
}
// The tracked skeleton is noisy. Torso length and tilt and the shoulder to neck distance are pulled back into the human range (the torso tilt of a fallen person is also capped at TILT_MAX). The whole arm translates along, and the skin is not stretched
const UP_J = ['nose', 'neck', 'lEye', 'rEye', 'lEar', 'rEar', 'lShoulder', 'rShoulder', 'lElbow', 'rElbow', 'lWrist', 'rWrist', 'lThumb', 'rThumb', 'lPinky', 'rPinky'].map(n => JI[n]);
const ARM_J = { l: ['lShoulder', 'lElbow', 'lWrist', 'lThumb', 'lPinky'].map(n => JI[n]), r: ['rShoulder', 'rElbow', 'rWrist', 'rThumb', 'rPinky'].map(n => JI[n]) };
const TILT_MAX = 0.6, _tilt = new THREE.Quaternion(), SH_REST = BODY ? BODY.neck0.distanceTo(BODY.restOf('upperarm_l')) : 0.2;
function tidyPose(F, J) {
  const s = F.scale, mid = J[JI.midHip], neck = J[JI.neck];
  _a.subVectors(neck, mid); let len = _a.length();
  if (len > 0.2) {
    _a.divideScalar(len); const cm = Math.cos(TILT_MAX);
    if (_a.y < cm) {
      _b.set(_a.x, 0, _a.z); const hl = _b.length(); if (hl > 1e-4) { _b.divideScalar(hl).multiplyScalar(Math.sin(TILT_MAX)); _b.y = cm; _tilt.setFromUnitVectors(_a, _b); for (const j of UP_J) J[j].sub(mid).applyQuaternion(_tilt).add(mid); _a.copy(_b); }
    }
    const rest = BODY.trunk * s, want = clamp(len, rest * 0.96, rest * 1.05);
    if (want !== len) { const dl = want - len; for (const j of UP_J) J[j].addScaledVector(_a, dl); }
  }
  for (const side of ['l', 'r']) {
    const sh = J[JI[side + 'Shoulder']]; _a.subVectors(sh, neck); const L = _a.length(), rest = SH_REST * s, want = clamp(L, rest * 0.94, rest * 1.05);
    if (L > 1e-3 && want !== L) { _a.multiplyScalar((want - L) / L); for (const j of ARM_J[side]) J[j].add(_a); }
  }
}
function retarget(F, J) {
  const m = F.sk.boneMatrices, s = F.scale, B = BODY.bi, R = BODY.R;
  const midHip = J[JI.midHip], neck = J[JI.neck], lHip = J[JI.lHip], rHip = J[JI.rHip], lSh = J[JI.lShoulder], rSh = J[JI.rShoulder];
  // Torso
  trunkUp.subVectors(neck, midHip); let trunkLen = trunkUp.length();
  if (trunkLen < 0.25) { trunkUp.copy(WY); trunkLen = BODY.trunk * s; } else trunkUp.divideScalar(trunkLen);
  const kTrunk = clamp(trunkLen / (BODY.trunk * s), 0.88, 1.2);
  _a.subVectors(lHip, rHip); if (_a.length() < 0.08) _a.copy(F.lastHip); else F.lastHip.copy(_a);
  _b.subVectors(lSh, rSh); if (_b.length() < 0.1) _b.copy(F.lastSh); else F.lastSh.copy(_b);
  pelvisA.copy(trunkUp).multiplyScalar(0.6).addScaledVector(WY, 0.4).normalize(); basis(pelvisA, _a, pelvisB, pelvisC, WX);
  chestA.copy(trunkUp); basis(chestA, _b, chestB, chestC, pelvisB);
  chestF.copy(chestC).negate();
  quatOf(pelvisA, pelvisB, pelvisC, _qa); quatOf(chestA, chestB, chestC, _qb);
  writeBone(m, B.pelvis, midHip, pelvisA, pelvisB, pelvisC, 1, s, R[B.pelvis]);
  const hip0 = BODY.hipMid, neck0 = BODY.neck0;
  for (const [name, t] of [['spine_01', 0.3], ['spine_02', 0.62], ['spine_03', 1]]) {
    const i = B[name], r = R[i], tt = (r.h.y - hip0.y) / (neck0.y - hip0.y), z0 = r.h.z - (hip0.z + (neck0.z - hip0.z) * tt);
    _qc.copy(_qa).slerp(_qb, t); _d.set(1, 0, 0).applyQuaternion(_qc); _e.set(0, 1, 0).applyQuaternion(_qc); _f.set(0, 0, 1).applyQuaternion(_qc);
    _p.copy(midHip).addScaledVector(trunkUp, tt * trunkLen).addScaledVector(_f, -z0 * s);
    writeBone(m, i, _p, _d, _e, _f, kTrunk, s, r);
  }
  // Head and neck
  _a.addVectors(J[JI.lEar], J[JI.rEar]).multiplyScalar(0.5);   // midpoint of the two ears
  const hUp = _d.subVectors(_a, neck), earLen = BODY.earDist * s; let lEar = hUp.length(); if (lEar < 0.08) { hUp.copy(trunkUp); lEar = earLen; } else hUp.divideScalar(lEar);
  _a.copy(neck).addScaledVector(hUp, clamp(lEar, earLen * 0.93, earLen * 1.08));
  const nose = J[JI.nose], fwd = _e.subVectors(nose, _a); fwd.addScaledVector(hUp, -fwd.dot(hUp));
  if (fwd.length() < 0.03) fwd.copy(chestF).addScaledVector(hUp, -chestF.dot(hUp));
  fwd.normalize();
  const hb = fwd.dot(chestF); if (hb < -0.15) { fwd.addScaledVector(chestF, -0.15 - hb); fwd.addScaledVector(hUp, -fwd.dot(hUp)).normalize(); }
  _f.crossVectors(hUp, fwd);
  writeBone(m, B.Head, _a, hUp, fwd, _f, 1, s, R[B.Head]);
  // The neck must not stretch. When the root of the skull is outside 88% to 112% of the distance from the neck base, the whole head is moved back along this line, and the skin is not stretched
  boneApply(m, B.Head, BODY.head0, _g); _h.subVectors(_g, neck);
  { const L0 = _h.length(), rn = R[B.neck_01].len * s, Lw = clamp(L0, rn * 0.88, rn * 1.12); if (L0 > 1e-4 && Lw !== L0) { const dd = (Lw - L0) / L0, o = B.Head * 16; m[o + 12] += _h.x * dd; m[o + 13] += _h.y * dd; m[o + 14] += _h.z * dd; _a.addScaledVector(_h, dd); } }
  F.eye.copy(_a).addScaledVector(hUp, 0.04).addScaledVector(fwd, 0.09);
  F.facing.copy(fwd); F.facing.y = 0; if (F.facing.lengthSq() < 1e-4) F.facing.copy(chestF).setY(0); F.facing.normalize();
  F.tagPos.copy(_a).addScaledVector(hUp, 0.45);
  boneApply(m, B.Head, BODY.head0, _g);
  _h.subVectors(_g, neck); const lNeck = Math.max(0.02, _h.length()); _h.divideScalar(lNeck); basis(_h, chestF, _b, _c, fwd);
  writeBone(m, B.neck_01, neck, _h, _b, _c, lNeck / (R[B.neck_01].len * s), s, R[B.neck_01]);
  // Arms
  for (let si = 0; si < 2; si++) {
    const side = si === 0 ? 'l' : 'r', sh = si === 0 ? lSh : rSh, el = J[si === 0 ? JI.lElbow : JI.rElbow], wr = J[si === 0 ? JI.lWrist : JI.rWrist], th = J[si === 0 ? JI.lThumb : JI.rThumb], pk = J[si === 0 ? JI.lPinky : JI.rPinky];
    const iC = B['clavicle_' + side], iU = B['upperarm_' + side], iL = B['lowerarm_' + side], iH = B['hand_' + side];
    boneApply(m, B.spine_03, R[iC].h, _p);
    _a.subVectors(sh, _p); const lc = Math.max(0.02, _a.length()); _a.divideScalar(lc); basis(_a, chestF, _b, _c, chestB);
    writeBone(m, iC, _p, _a, _b, _c, clamp(lc / (R[iC].len * s), 0.75, 1.3), s, R[iC]);
    const lenU = segment(F, si, sh, el, R[iU].len * s, 0.93, 1.07, _a);
    _p.copy(sh).addScaledVector(_a, lenU);
    const lenL = segment(F, 2 + si, el, wr, R[iL].len * s, 0.93, 1.07, _d);
    _e.crossVectors(_a, _d); const sinb = _e.length();
    _f.crossVectors(_a, chestF); if (_f.lengthSq() < 0.04) _f.crossVectors(_a, chestA).negate(); _f.normalize();
    let w = sstep(sinb, 0.08, 0.35); if (sinb > 1e-4) _e.divideScalar(sinb); if (_e.dot(_f) < -0.4 && sinb < 0.5) w = 0;
    _g.copy(_e).multiplyScalar(w).addScaledVector(_f, 1 - w);
    basis(_a, _g, _b, _c, chestF);
    writeBone(m, iU, sh, _a, _b, _c, lenU / (R[iU].len * s), s, R[iU]);
    basis(_d, _g, _b, _c, chestF);
    writeBone(m, iL, _p, _d, _b, _c, lenL / (R[iL].len * s), s, R[iL]);
    _p.addScaledVector(_d, lenL);                                     // final wrist position
    // Hand. The direction is taken from the midpoint of the fingers and leans a little towards the forearm direction. The thumb side defaults to the -c of the forearm base, and the tracked direction is trusted only by half
    _e.subVectors(th, wr).add(_h.subVectors(pk, wr)).multiplyScalar(0.5); if (_e.length() < 0.02 || _e.dot(_d) < 0.1) _e.copy(_d); else _e.normalize();
    _e.multiplyScalar(0.6).addScaledVector(_d, 0.4).normalize();
    _f.copy(_c).negate(); _h.subVectors(th, pk); if (_h.length() > 0.015) { _h.normalize(); if (_h.dot(_f) > -0.3) _f.multiplyScalar(0.55).addScaledVector(_h, 0.45); }
    basis(_e, _f, _b, _c, chestF);
    writeBone(m, iH, _p, _e, _b, _c, 1, s, R[iH]);
  }
  // Legs and feet. Solve the foot first, since the foot decides the final ankle height, then the shin and the thigh
  for (let si = 0; si < 2; si++) {
    const side = si === 0 ? 'l' : 'r', hip = si === 0 ? lHip : rHip, knee = J[si === 0 ? JI.lKnee : JI.rKnee], ankle = J[si === 0 ? JI.lAnkle : JI.rAnkle], heel = J[si === 0 ? JI.lHeel : JI.rHeel], bt = J[si === 0 ? JI.lBigToe : JI.rBigToe], st = J[si === 0 ? JI.lSmallToe : JI.rSmallToe];
    const iT = B['thigh_' + side], iC = B['calf_' + side], iF = B['foot_' + side], iB = B['ball_' + side], rF = R[iF], rB = R[iB];
    const lenT = segment(F, 4 + si, hip, knee, R[iT].len * s, 0.94, 1.06, _a);
    const kx = hip.x + _a.x * lenT, ky = hip.y + _a.y * lenT, kz = hip.z + _a.z * lenT;
    _p.set(kx, ky, kz);
    const lenC = segment(F, 6 + si, knee, ankle, R[iC].len * s, 0.94, 1.06, _d);
    const ax = kx + _d.x * lenC, az = kz + _d.z * lenC; let ay = ky + _d.y * lenC;
    // Foot orientation
    _e.addVectors(bt, st).multiplyScalar(0.5).sub(heel);        // forward
    const toeHigh = Math.max(heel.y, (bt.y + st.y) / 2);
    if (_e.length() < 0.08 || Math.abs(_e.y) > 0.92 * _e.length()) _e.copy(F.facing);
    if (si === 0) _f.subVectors(st, bt); else _f.subVectors(bt, st);   // lateral direction towards this person's left
    if (_f.length() < 0.02) _f.crossVectors(WY, _e);
    const t = 1 - sstep(toeHigh, 0.085, 0.19);                  // The foot counts as planted only when both heel and forefoot are low. When planted it is laid flat. In the push-off phase with the heel raised, the pitch of the data is kept
    _e.y *= 1 - t; _e.normalize();
    _g.crossVectors(_e, _f); if (_g.y < 0) _g.negate(); if (_g.lengthSq() < 1e-4) _g.copy(WY);
    _g.normalize().multiplyScalar(1 - t).addScaledVector(WY, t); basis(_e, _g, _b, _c, WY);
    // The lowest of the three sole points (heel, forefoot, toe) is put on the ground. When planted it is held both from above and below, and when off the ground it only prevents going through the ground
    const fx = rF.h.x, fy = rF.h.y, fz = rF.h.z, dy0 = BODY.soleY - fy;
    const offY = zr => s * (_e.y * (zr - fz) + _b.y * dy0);
    const minY = ay + Math.min(offY(BODY.heelZ), offY(rB.h.z), offY(BODY.toeZ));
    ay += Math.max(-minY, -0.05 * t);                           // lift fully out of the ground. When planted, a hovering foot is lowered by at most 5 cm
    _h.set(ax, ay, az);
    writeBone(m, iF, _h, _e, _b, _c, 1, s, rF);
    // Toes. When the forefoot is on the ground, the toe is laid flat
    boneApply(m, iF, rB.h, _g);
    const u = 1 - sstep(_g.y, 0.03, 0.12), tipLen = s * (BODY.toeZ - rB.h.z);
    const ex = _e.x, ez = _e.z; let ey = _e.y * (1 - u);
    if (_g.y + (BODY.soleY - rB.h.y) * s + tipLen * ey < 0) ey = clamp(-(_g.y + (BODY.soleY - rB.h.y) * s) / tipLen, -0.9, 0.9);
    const hl = Math.hypot(ex, ez) || 1, sc = Math.sqrt(Math.max(0.02, 1 - ey * ey)) / hl;
    _f.set(ex * sc, ey, ez * sc); basis(_f, _b, _d, _c, WY);
    writeBone(m, iB, _g, _f, _d, _c, 1, s, rB);
    // Shin and thigh. The knee hinge takes the cross product of the two segments. When the leg is straight, it takes the lateral direction of foot and pelvis
    _d.subVectors(_h, _p); const lC2 = Math.max(0.05, _d.length()); _d.divideScalar(lC2);
    _e.crossVectors(_a, _d); const sinb = _e.length();
    _f.copy(pelvisB);
    _g.subVectors(st, bt); if (si === 1) _g.negate(); if (_g.length() > 0.02) _f.multiplyScalar(0.5).addScaledVector(_g.normalize(), 0.5);
    _f.addScaledVector(_a, -_f.dot(_a)); if (_f.lengthSq() < 1e-4) _f.copy(pelvisB); _f.normalize();
    let w = sstep(sinb, 0.06, 0.3); if (sinb > 1e-4) _e.divideScalar(sinb); if (_e.dot(_f) < -0.2) w = 0;
    _g.copy(_e).multiplyScalar(w).addScaledVector(_f, 1 - w);
    basis(_a, _g, _b, _c, pelvisB);
    writeBone(m, iT, hip, _a, _b, _c, lenT / (R[iT].len * s), s, R[iT]);
    basis(_d, _g, _b, _c, pelvisB);
    writeBone(m, iC, _p, _d, _b, _c, lC2 / (R[iC].len * s), s, R[iC]);
  }
  F.sk.boneTexture.needsUpdate = true;
  F.pos.set(midHip.x, 0, midHip.z);
  if (F.ring) F.ring.position.set(midHip.x, 0.05, midHip.z);
  if (F.tag) F.tag.position.copy(F.tagPos);
  if (F.name) F.name.position.copy(F.tagPos);
}

// ===== Cone and tube figure used when the model fails to load =====
function tube(rows, radial, len) {
  const pts = [[rows[0][0], 0.002, 0.002], ...rows, [rows[rows.length - 1][0], 0.002, 0.002]], pos = [], uv = [], idx = [], R = radial;
  pts.forEach(([y, rx, rz], i) => { for (let j = 0; j <= R; j++) { const a = j / R * Math.PI * 2; pos.push(Math.sin(a) * rx, y, Math.cos(a) * rz); uv.push(j / R, i / (pts.length - 1)); } });
  for (let i = 0; i < pts.length - 1; i++) for (let j = 0; j < R; j++) { const a = i * (R + 1) + j, b = a + R + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); g.userData.len = len; return g;
}
const GEO = BODY ? null : {
  torso: tube([[0, 0.145, 0.09], [0.02, 0.16, 0.10], [0.12, 0.15, 0.095], [0.30, 0.175, 0.11], [0.43, 0.215, 0.115], [0.49, 0.20, 0.105], [0.52, 0.14, 0.085]], 12, 0.52),
  pelvis: tube([[0, 0.14, 0.09], [0.03, 0.17, 0.115], [0.12, 0.18, 0.12], [0.20, 0.165, 0.105], [0.22, 0.15, 0.095]], 10, 0.22),
  thighS: tube([[0, 0.07, 0.07], [0.02, 0.085, 0.085], [0.22, 0.08, 0.08], [0.24, 0.075, 0.075]], 8, 0.24),
  thigh: tube([[0, 0.068, 0.068], [0.20, 0.062, 0.062], [0.27, 0.058, 0.058], [0.30, 0.045, 0.045]], 8, 0.30),
  shin: tube([[0, 0.05, 0.05], [0.04, 0.058, 0.06], [0.12, 0.056, 0.058], [0.30, 0.045, 0.047], [0.40, 0.04, 0.042], [0.43, 0.034, 0.036]], 8, 0.43),
  foot: tube([[0, 0.035, 0.03], [0.03, 0.045, 0.036], [0.14, 0.047, 0.032], [0.22, 0.045, 0.026], [0.26, 0.03, 0.016]], 7, 0.26),
  sleeve: tube([[0, 0.055, 0.055], [0.03, 0.066, 0.066], [0.13, 0.06, 0.06], [0.14, 0.05, 0.05]], 8, 0.14),
  upper: tube([[0, 0.046, 0.046], [0.15, 0.042, 0.042], [0.18, 0.034, 0.034]], 7, 0.18),
  fore: tube([[0, 0.038, 0.038], [0.03, 0.044, 0.044], [0.20, 0.036, 0.036], [0.27, 0.03, 0.03]], 7, 0.27),
  hand: tube([[0, 0.03, 0.02], [0.04, 0.045, 0.022], [0.12, 0.045, 0.02], [0.17, 0.028, 0.012]], 7, 0.17),
  neck: tube([[0, 0.055, 0.055], [0.10, 0.05, 0.05]], 7, 0.10),
  head: new THREE.SphereGeometry(1, 12, 9), hair: new THREE.SphereGeometry(1, 10, 6, 0, Math.PI * 2, 0, Math.PI * 0.56),
};
function kitMaterials(kit, number) {
  const R = 0.85;
  const [c, g] = canvas(256, 256);
  g.fillStyle = kit.shirt; g.fillRect(0, 0, 256, 256);
  g.fillStyle = kit.trim; g.fillRect(0, 0, 256, 9);
  g.fillStyle = kit.number; g.font = `700 76px ${FONT_UI}`; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.save(); g.translate(128, 86); g.scale(0.6, 1); g.fillText(String(number || ''), 0, 0); g.restore();
  const [sc, sg] = canvas(8, 64); sg.fillStyle = kit.shirt; sg.fillRect(0, 0, 8, 64); sg.fillStyle = kit.trim; sg.fillRect(0, 0, 8, 10);
  const [kc, kg] = canvas(8, 64); kg.fillStyle = kit.socks; kg.fillRect(0, 0, 8, 64); kg.fillStyle = kit.trim; kg.fillRect(0, 52, 8, 12);
  return { shirt: new THREE.MeshStandardMaterial({ map: ctex(c), roughness: R }), sleeve: new THREE.MeshStandardMaterial({ map: ctex(sc), roughness: R }),
    shorts: new THREE.MeshStandardMaterial({ color: kit.shorts, roughness: R }), sock: new THREE.MeshStandardMaterial({ map: ctex(kc), roughness: R }) };
}
function makeTubeFigure(pl, kit, look) {
  const mats = kitMaterials(kit, pl.number);
  const skin = new THREE.MeshStandardMaterial({ color: look.skin, roughness: 0.65 }), hair = new THREE.MeshStandardMaterial({ color: look.hair, roughness: 0.9 }), boot = new THREE.MeshStandardMaterial({ color: look.boot, roughness: 0.45 });
  const grp = new THREE.Group(); grp.visible = false; scene.add(grp);
  const shadowRoot = new THREE.Group(); shadowScene.add(shadowRoot);
  const s = look.size, all = [mats.shirt, mats.sleeve, mats.shorts, mats.sock, skin, hair, boot];
  const mk = (geo, mat) => { const m = new THREE.Mesh(geo, mat); m.scale.set(s, 1, s); m.userData.id = pl.id; grp.add(m); shadowProxy(m, shadowRoot); return m; };
  const F = { pl, grp, size: s, mats: all, shadowRoot, torso: mk(GEO.torso, mats.shirt), pelvis: mk(GEO.pelvis, mats.shorts), neck: mk(GEO.neck, skin), facing: V3(1, 0, 0), eye: V3(0, 1.65, 0), pos: V3(), tagPos: V3() };
  for (const side of ['l', 'r']) {
    F[side + 'ThighS'] = mk(GEO.thighS, mats.shorts); F[side + 'Thigh'] = mk(GEO.thigh, skin); F[side + 'Shin'] = mk(GEO.shin, mats.sock); F[side + 'Foot'] = mk(GEO.foot, boot);
    F[side + 'Sleeve'] = mk(GEO.sleeve, mats.sleeve); F[side + 'Upper'] = mk(GEO.upper, skin); F[side + 'Fore'] = mk(GEO.fore, skin); F[side + 'Hand'] = mk(GEO.hand, skin);
  }
  F.head = new THREE.Group(); grp.add(F.head);
  const hd = new THREE.Mesh(GEO.head, skin); hd.scale.set(0.078 * s, 0.112 * s, 0.092 * s); hd.userData.id = pl.id; F.head.add(hd); shadowProxy(hd, shadowRoot);
  const hr = new THREE.Mesh(GEO.hair, hair); hr.scale.set(0.082 * s, 0.117 * s, 0.097 * s); hr.rotation.x = -0.38; hr.position.set(0, 0.004, -0.008); hr.userData.id = pl.id; F.head.add(hr);
  F.ring = new THREE.Mesh(RING_GEO, ringMat); F.ring.rotation.x = -Math.PI / 2; F.ring.position.y = 0.05; F.ring.visible = false; F.ring.renderOrder = 8; grp.add(F.ring);
  F.tag = null; F.name = null;
  return F;
}
function disposeTube(F) { for (const m of F.mats) { if (m.map) m.map.dispose(); m.dispose(); } }
// Players outside the camera view whose position is inferred by SkillCorner. The body is drawn solid grey. Semi-transparency looks like noise up close, and switching transparent would also need a shader reselect. It is semi-transparent only when falling back to the cone and tube figure
function setFigureAlpha(F, det, live, dt) {
  if (F.U && F.U.uDim) { const g = det ? 0 : 1; F.ghost = live && F.ghost != null ? F.ghost + (g - F.ghost) * (1 - Math.exp(-dt / 0.2)) : g; return; }
  const op = det ? 1 : 0.55;
  for (const m of F.mats) { if (m.opacity !== op) { m.opacity = op; if (m.transparent === det) { m.transparent = !det; m.needsUpdate = true; } } }
}
const _x = V3(), _y = V3(), _z = V3(), _m = new THREE.Matrix4();
function place(m, a, b, side) {
  _y.subVectors(b, a); const len = _y.length(); if (len < 1e-4) { m.visible = false; return; } m.visible = true; _y.divideScalar(len);
  _x.copy(side).addScaledVector(_y, -side.dot(_y)); if (_x.lengthSq() < 1e-8) _x.set(0, 0, 1).addScaledVector(_y, -_y.z); _x.normalize();
  _z.crossVectors(_x, _y);
  m.quaternion.setFromRotationMatrix(_m.makeBasis(_x, _y, _z)); m.position.copy(a); m.scale.y = len / m.geometry.userData.len;
}
const T = Array.from({ length: 12 }, () => V3());
function dress(F, J) {
  const j = n => J[JI[n]];
  const midHip = j('midHip'), neck = j('neck');
  const upv = T[0].subVectors(neck, midHip).normalize();
  const shS = T[1].subVectors(j('lShoulder'), j('rShoulder')), hipS = T[2].subVectors(j('lHip'), j('rHip'));
  place(F.torso, midHip, neck, shS);
  place(F.pelvis, T[3].copy(midHip).addScaledVector(upv, -0.16), T[4].copy(midHip).addScaledVector(upv, 0.06), hipS);
  const midEar = T[5].addVectors(j('lEar'), j('rEar')).multiplyScalar(0.5);
  const hUp = T[6].subVectors(midEar, neck).normalize();
  place(F.neck, neck, T[7].copy(midEar).addScaledVector(hUp, -0.07), shS);
  _z.subVectors(j('nose'), midEar); _z.addScaledVector(hUp, -_z.dot(hUp)); if (_z.lengthSq() < 1e-8) _z.crossVectors(hUp, shS); _z.normalize();
  _x.crossVectors(hUp, _z).normalize(); _y.copy(hUp);
  F.head.quaternion.setFromRotationMatrix(_m.makeBasis(_x, _y, _z)); F.head.position.copy(midEar).addScaledVector(hUp, 0.012);
  F.eye.copy(midEar).addScaledVector(hUp, 0.04).addScaledVector(_z, 0.09);
  F.facing.copy(_z); F.facing.y = 0; F.facing.normalize();
  for (const s of ['l', 'r']) {
    const hip = j(s + 'Hip'), knee = j(s + 'Knee'), ank = j(s + 'Ankle'), heel = j(s + 'Heel'), bt = j(s + 'BigToe'), st = j(s + 'SmallToe');
    place(F[s + 'ThighS'], hip, T[3].lerpVectors(hip, knee, 0.53), hipS);
    place(F[s + 'Thigh'], T[3].lerpVectors(hip, knee, 0.35), knee, hipS);
    place(F[s + 'Shin'], knee, ank, hipS);
    const toe = T[4].addVectors(bt, st).multiplyScalar(0.5);
    place(F[s + 'Foot'], T[7].copy(heel).add(T[8].set(0, 0.035, 0)), T[9].copy(toe).add(T[8].set(0, 0.028, 0)), s === 'l' ? T[10].subVectors(st, bt) : T[10].subVectors(bt, st));
    const sh = j(s + 'Shoulder'), el = j(s + 'Elbow'), wr = j(s + 'Wrist'), th = j(s + 'Thumb'), pk = j(s + 'Pinky');
    place(F[s + 'Sleeve'], sh, T[3].lerpVectors(sh, el, 0.47), shS);
    place(F[s + 'Upper'], T[3].lerpVectors(sh, el, 0.40), el, shS);
    place(F[s + 'Fore'], el, wr, shS);
    const hd = T[4].addVectors(th, pk).multiplyScalar(0.5).sub(wr); if (hd.lengthSq() < 1e-6) hd.subVectors(wr, el); hd.normalize();
    place(F[s + 'Hand'], wr, T[7].copy(wr).addScaledVector(hd, 0.17), T[10].subVectors(th, pk));
  }
  F.ring.position.set(midHip.x, 0.05, midHip.z);
  F.pos.set(midHip.x, 0, midHip.z);
  F.tagPos.copy(F.head.position).addScaledVector(hUp, 0.45);
  if (F.tag) F.tag.position.copy(F.tagPos);
  if (F.name) F.name.position.copy(F.tagPos);
  F.grp.updateMatrixWorld(true);
}
// Shared skeleton, used only to compute the kick pose (and also the running when the model fails to load). The proportions come from the bind pose of the body model, with the body origin at the hip, facing +z, and the person's left side is +x
function makeRig() {
  const N = {}, n = (name, parent, x, y, z) => { const o = new THREE.Object3D(); o.position.set(x, y, z); parent.add(o); N[name] = o; return o; };
  const Bd = BODY, hm = Bd ? Bd.hipMid : V3(0, 0.985, 0), rf = name => Bd.restOf(name);
  const neckR = Bd ? rf('neck_01').sub(hm).setY(rf('neck_01').y - hm.y - 0.04) : V3(0, 0.5, 0);
  const noseR = Bd ? V3(0, Bd.nose.y - Bd.neck0.y - 0.05, Bd.nose.z - Bd.neck0.z) : V3(0, 0.09, 0.14), earR = Bd ? V3(0, Bd.earMid.y - Bd.neck0.y - 0.05, Bd.earMid.z - Bd.neck0.z) : V3(0, 0.13, -0.01);
  const root = new THREE.Object3D(); root.updateMatrixWorld(true);
  const pelvis = n('midHip', root, 0, hm.y, 0), spine = n('spine', pelvis, 0, 0.04, 0), neck = n('neck', spine, neckR.x, neckR.y, neckR.z), head = n('head', neck, 0, 0.05, 0);
  n('nose', head, noseR.x, noseR.y, noseR.z); n('lEye', head, 0.032, noseR.y + 0.03, noseR.z - 0.02); n('rEye', head, -0.032, noseR.y + 0.03, noseR.z - 0.02); n('lEar', head, 0.078, earR.y, earR.z); n('rEar', head, -0.078, earR.y, earR.z);
  for (const [s, sx] of [['l', 1], ['r', -1]]) {
    const shR = Bd ? rf('upperarm_' + s).sub(hm).setY(rf('upperarm_' + s).y - hm.y - 0.04) : V3(sx * 0.195, 0.43, 0);
    const hipR = Bd ? rf('thigh_' + s).sub(hm) : V3(sx * 0.105, -0.015, 0);
    const lenU = Bd ? Bd.R[Bd.bi['upperarm_' + s]].len : 0.262, lenL = Bd ? Bd.R[Bd.bi['lowerarm_' + s]].len : 0.25, lenT = Bd ? Bd.R[Bd.bi['thigh_' + s]].len : 0.429, lenC = Bd ? Bd.R[Bd.bi['calf_' + s]].len : 0.459;
    const sh = n(s + 'Shoulder', spine, shR.x, shR.y, shR.z), el = n(s + 'Elbow', sh, 0, -lenU, 0), wr = n(s + 'Wrist', el, 0, -lenL, 0);
    n(s + 'Thumb', wr, 0, -0.07, 0.04); n(s + 'Pinky', wr, 0, -0.10, -0.03);
    const hip = n(s + 'Hip', pelvis, hipR.x, hipR.y, hipR.z), kn = n(s + 'Knee', hip, 0, -lenT, 0), an = n(s + 'Ankle', kn, 0, -lenC, 0);
    const fy = Bd ? Bd.soleY - rf('foot_' + s).y : -0.078, heelZ = Bd ? Bd.heelZ - rf('foot_' + s).z : -0.056, toeZ = Bd ? Bd.toeZ - rf('foot_' + s).z : 0.21;
    n(s + 'Heel', an, 0, fy, heelZ); n(s + 'BigToe', an, -sx * 0.025, fy, toeZ); n(s + 'SmallToe', an, sx * 0.05, fy, toeZ - 0.04);
  }
  return { root, N, ankleY: Bd ? rf('foot_l').y : 0.078, lenT: Bd ? Bd.R[Bd.bi.thigh_l].len : 0.429, lenC: Bd ? Bd.R[Bd.bi.calf_l].len : 0.459, hipY: hm.y };
}
// Running when the model fails to load. The phase advances only with distance travelled, so there is no jogging on the spot
function poseRun(R, phi, v) {
  const N = R.N, moving = v > 0.25, run = sstep(v, 1.6, 3.2);
  const hipA = Math.min(0.9, 0.22 + 0.085 * v), kneeS = Math.min(1.9, 0.5 + 0.17 * v), armA = Math.min(0.85, 0.2 + 0.085 * v);
  const elbow = 0.3 + 1.3 * run, lean = Math.min(0.2, 0.03 * v);
  for (const [s, sg] of [['l', 1], ['r', -1]]) {
    const p = phi + (sg > 0 ? 0 : Math.PI);
    const hip = moving ? hipA * Math.sin(p) : 0;
    const knee = moving ? 0.1 + kneeS * Math.pow(Math.max(0, Math.cos(p + 0.4)), 1.4) : 0.08;
    const stance = moving ? Math.max(0, -Math.cos(p)) : 1;
    const swingAnk = -0.15 + 0.55 * Math.max(0, -Math.sin(p + 0.4));
    N[s + 'Hip'].rotation.set(-hip, 0, sg * 0.03); N[s + 'Knee'].rotation.set(knee, 0, 0);
    N[s + 'Ankle'].rotation.set(stance * (hip - knee) + (1 - stance) * swingAnk, 0, 0);
    N[s + 'Shoulder'].rotation.set(moving ? armA * Math.sin(p) : 0.05, 0, sg * (0.12 + 0.1 * run)); N[s + 'Elbow'].rotation.set(-elbow, 0, 0);
  }
  N.midHip.position.set(0, R.hipY + (moving ? (0.02 + 0.02 * run) * (1 - 2 * run) * Math.cos(2 * phi) - 0.02 * run : 0), 0);
  N.midHip.rotation.set(0, moving ? -0.1 * Math.sin(phi) : 0, moving ? 0.04 * Math.sin(phi) : 0);
  N.spine.rotation.set(lean + (moving ? 0 : 0.03), moving ? 0.12 * Math.sin(phi) : 0, 0);
  N.head.rotation.set(-lean * 0.7, 0, 0); N.neck.rotation.set(0, 0, 0);
}
const rig = makeRig();
// The current skeleton pose written as 87 numbers (body local coordinates)
function rigLocal(out) { rig.root.updateMatrixWorld(true); for (let i = 0; i < 29; i++) { rig.N[JN[i]].getWorldPosition(_p); out[3 * i] = _p.x; out[3 * i + 1] = _p.y; out[3 * i + 2] = _p.z; } return out; }
function rigJoints(out) { rig.root.updateMatrixWorld(true); for (let i = 0; i < 29; i++) rig.N[JN[i]].getWorldPosition(out[i]); return out; }
poseRun(rig, 0, 0); rigJoints(JNEUTRAL);

// ===== Running, four loops blended by speed =====
// The phase advances only with distance travelled. One cycle covers D metres, where D is the stride length of this motion itself, so the planted foot does not slide. With no displacement the phase does not change, and when paused the bone matrices stay bit for bit identical
const CL = BODY && BODY.clips;
const JL = new Float32Array(87), JK = new Float32Array(87), JA = new Float32Array(87), JB = new Float32Array(87);
const LEG_Y = ['lKnee', 'rKnee', 'lAnkle', 'rAnkle', 'lHeel', 'rHeel', 'lBigToe', 'rBigToe', 'lSmallToe', 'rSmallToe'].map(n => 3 * JI[n] + 1);
function addClip(c, ph, w, out) {
  if (w <= 0) return;
  const x = (ph - Math.floor(ph)) * c.n, i0 = Math.min(c.n - 1, Math.floor(x)), i1 = (i0 + 1) % c.n, f = x - i0, a = c.a, o0 = i0 * 87, o1 = i1 * 87, w0 = w * (1 - f), w1 = w * f;
  for (let j = 0; j < 87; j++) out[j] += a[o0 + j] * w0 + a[o1 + j] * w1;
}
// Weights of the four motions for a speed, and the stride length at that speed. Below walking speed the walk is scaled down proportionally, with the same cadence and smaller steps. Above sprint speed the stride stays the same and the cadence increases
const GW = { idle: 0, walk: 0, jog: 0, sprint: 0, D: 1 };
function gaitBlend(v) {
  GW.idle = GW.walk = GW.jog = GW.sprint = 0;
  if (!CL) { GW.D = Math.max(0.5, v / Math.max(0.65, gaitFreq(v))); return GW; }
  const a = CL.walk, b = CL.jog, c = CL.sprint;
  if (v <= a.v) { const u = Math.max(0, v / a.v); GW.walk = u; GW.idle = 1 - u; GW.D = Math.max(0.25, u * a.D); }
  else if (v <= b.v) { const u = (v - a.v) / (b.v - a.v); GW.walk = 1 - u; GW.jog = u; GW.D = a.D + (b.D - a.D) * u; }
  else if (v <= c.v) { const u = (v - b.v) / (c.v - b.v); GW.jog = 1 - u; GW.sprint = u; GW.D = b.D + (c.D - b.D) * u; }
  else { GW.sprint = 1; GW.D = c.D; }
  return GW;
}
const gaitFreq = v => v > 0.25 ? clamp(0.65 + 0.14 * v, 0.6, 1.9) : 0;
function runLocal(F, out) {
  out.fill(0);
  if (CL) {
    addClip(CL.idle, F.idPh, GW.idle, out); addClip(CL.walk, F.phi, GW.walk, out); addClip(CL.jog, F.phi, GW.jog, out); addClip(CL.sprint, F.phi, GW.sprint, out);
    // At very low speed the steps shrink proportionally, but the foot lift must not shrink with them, or the foot would slide along the ground
    if (GW.idle > 0 && GW.walk > 0) {
      const wy = Math.min(1, GW.walk * 2.2) - GW.walk;
      if (wy > 0) { JA.fill(0); JB.fill(0); addClip(CL.walk, F.phi, 1, JA); addClip(CL.idle, F.idPh, 1, JB); for (const i of LEG_Y) out[i] += wy * (JA[i] - JB[i]); }
    }
    return out;
  }
  poseRun(rig, F.phi * 2 * Math.PI, F.vs); return rigLocal(out);
}

// ===== Kicking, layered on top of running =====
// t is seconds relative to the moment of contact (-0.55 to 0.45). The curves are cubic interpolation of keyframes, all pure functions of t, so pausing on any frame does not jitter. The plant foot uses a two-segment inverse solve and the kicking leg uses joint angles. m = 1 is a right-foot kick and m = -1 is a left-foot kick
const KT = [-0.55, -0.34, -0.18, -0.07, 0, 0.07, 0.2, 0.45];
const KEY = {
  shot: {
    thigh: [-0.2, -0.45, -0.62, -0.15, 0.6, 1.0, 1.35, 0.35], knee: [0.6, 1.1, 1.75, 1.95, 0.7, 0.25, 0.25, 0.8], ankle: [0.2, 0.4, 0.7, 0.85, 0.6, 0.6, 0.45, 0.2], ext: [0, 0, 0, 0, 0, 0, 0, 0], abd: [0.05, 0.1, 0.14, 0.1, 0.05, 0.05, 0.05, 0.05],
    pelvY: [0, -0.25, -0.5, -0.3, 0.1, 0.35, 0.6, 0.15], pelvR: [0, 0.03, 0.08, 0.14, 0.18, 0.16, 0.1, 0], sway: [0, 0.02, 0.04, 0.06, 0.07, 0.07, 0.05, 0], drop: [0, 0.03, 0.06, 0.07, 0.05, 0.0, -0.03, 0.01],
    trunkY: [0, 0.2, 0.42, 0.25, -0.12, -0.32, -0.5, -0.1], lean: [0, 0.08, 0.18, 0.3, 0.4, 0.4, 0.28, 0.05], pitch: [0.05, 0.08, 0.12, 0.1, 0.02, -0.08, -0.16, 0.05], headP: [0.15, 0.3, 0.42, 0.5, 0.55, 0.35, 0.15, 0.1],
    armKx: [0.1, -0.3, -0.5, -0.1, 0.45, 0.75, 0.9, 0.15], armKa: [0.2, 0.25, 0.35, 0.45, 0.7, 0.75, 0.7, 0.2], armKe: [0.9, 1.0, 1.1, 1.0, 0.6, 0.6, 0.8, 1.0],
    armPx: [0.1, 0.35, 0.5, 0.05, -0.5, -0.8, -0.95, -0.2], armPa: [0.2, 0.45, 0.8, 1.15, 1.4, 1.45, 1.2, 0.3], armPe: [0.9, 0.7, 0.5, 0.4, 0.35, 0.4, 0.6, 1.0],
    plantX: 0.15, plantZ: 0.3, plantYaw: 0.1,
  },
  pass: {
    thigh: [-0.1, -0.22, -0.42, -0.15, 0.32, 0.62, 0.6, 0.15], knee: [0.4, 0.62, 1.05, 1.1, 0.55, 0.3, 0.4, 0.5], ankle: [0.1, 0.15, 0.25, 0.22, 0.05, 0.1, 0.12, 0.08], ext: [0, 0.35, 0.8, 1.05, 1.2, 1.05, 0.7, 0.1], abd: [0.03, 0.05, 0.08, 0.08, 0.1, 0.06, 0.05, 0.03],
    pelvY: [0, -0.1, -0.22, -0.12, 0.04, 0.12, 0.18, 0.03], pelvR: [0, 0.01, 0.03, 0.05, 0.07, 0.05, 0.03, 0], sway: [0, 0.01, 0.02, 0.03, 0.04, 0.04, 0.03, 0], drop: [0, 0.015, 0.03, 0.04, 0.04, 0.03, 0.01, 0],
    trunkY: [0, 0.07, 0.15, 0.08, -0.05, -0.12, -0.16, -0.03], lean: [0, 0.03, 0.08, 0.15, 0.2, 0.2, 0.12, 0.01], pitch: [0.05, 0.08, 0.1, 0.12, 0.06, 0.03, 0.03, 0.05], headP: [0.15, 0.25, 0.35, 0.42, 0.45, 0.35, 0.2, 0.1],
    armKx: [0.1, -0.12, -0.2, -0.05, 0.18, 0.28, 0.32, 0.1], armKa: [0.18, 0.2, 0.26, 0.3, 0.38, 0.38, 0.3, 0.16], armKe: [0.8, 0.85, 0.9, 0.85, 0.75, 0.75, 0.85, 0.9],
    armPx: [0.1, 0.16, 0.2, 0.0, -0.25, -0.36, -0.4, -0.08], armPa: [0.18, 0.28, 0.45, 0.65, 0.85, 0.85, 0.6, 0.18], armPe: [0.8, 0.7, 0.6, 0.55, 0.55, 0.6, 0.7, 0.9],
    plantX: 0.14, plantZ: 0.28, plantYaw: 0.15,
  },
};
function kv(V, t) {
  const n = KT.length; if (t <= KT[0]) return V[0]; if (t >= KT[n - 1]) return V[n - 1];
  let i = 0; while (i < n - 2 && t >= KT[i + 1]) i++;
  const t0 = KT[i], t1 = KT[i + 1], h = t1 - t0, u = (t - t0) / h, a = V[i], b = V[i + 1];
  const m0 = i > 0 ? (b - V[i - 1]) / (t1 - KT[i - 1]) : (b - a) / h, m1 = i < n - 2 ? (V[i + 2] - a) / (KT[i + 2] - t0) : (b - a) / h;
  const u2 = u * u, u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * a + (u3 - 2 * u2 + u) * h * m0 + (-2 * u3 + 3 * u2) * b + (u3 - u2) * h * m1;
}
const _kh = V3(), _kt = V3(), _kd = V3(), _kb = V3();
function poseKick(kind, m, t, lvx, lvz, out) {
  const K = KEY[kind], N = rig.N, ks = m > 0 ? 'r' : 'l', ps = m > 0 ? 'l' : 'r', sgK = m > 0 ? -1 : 1, sgP = -sgK;
  N.midHip.position.set(sgP * kv(K.sway, t), rig.hipY - kv(K.drop, t), 0);
  const py = m * kv(K.pelvY, t), ty = m * kv(K.trunkY, t);
  N.midHip.rotation.set(0, py, -m * kv(K.pelvR, t));
  N.spine.rotation.set(kv(K.pitch, t), ty, -m * kv(K.lean, t)); N.neck.rotation.set(0, 0, 0);
  N.head.rotation.set(kv(K.headP, t), -0.6 * (py + ty), m * 0.5 * kv(K.lean, t));
  N[ks + 'Hip'].rotation.set(-kv(K.thigh, t), -m * kv(K.ext, t), sgK * kv(K.abd, t)); N[ks + 'Knee'].rotation.set(kv(K.knee, t), 0, 0); N[ks + 'Ankle'].rotation.set(kv(K.ankle, t), 0, 0);
  N[ps + 'Hip'].rotation.set(0, 0, 0); N[ps + 'Knee'].rotation.set(0, 0, 0); N[ps + 'Ankle'].rotation.set(0, 0, 0);
  N[ks + 'Shoulder'].rotation.set(kv(K.armKx, t), 0, sgK * kv(K.armKa, t)); N[ks + 'Elbow'].rotation.set(-kv(K.armKe, t), 0, 0);
  N[ps + 'Shoulder'].rotation.set(kv(K.armPx, t), 0, sgP * kv(K.armPa, t)); N[ps + 'Elbow'].rotation.set(-kv(K.armPe, t), 0, 0);
  rigLocal(out);
  // Plant foot. The body is still moving forward, so the foot moves backwards relative to the body and stays still on the ground. It is a pure function of t and needs no stored state
  const ih = 3 * JI[ps + 'Hip'], ik = 3 * JI[ps + 'Knee'], ia = 3 * JI[ps + 'Ankle'];
  const pt = clamp(t, -0.24, 0.24), lift = 0.17 * (1 - sstep(t, -0.22, -0.07)) + 0.12 * sstep(t, 0.2, 0.42);
  _kh.set(out[ih], out[ih + 1], out[ih + 2]);
  _kt.set(sgP * K.plantX - clamp(lvx * pt, -0.4, 0.4), rig.ankleY + lift, K.plantZ - clamp(lvz * pt, -0.4, 0.75));
  _kd.subVectors(_kt, _kh); const Lm = (rig.lenT + rig.lenC) * 0.998; let L = _kd.length(); if (L > Lm) { _kd.multiplyScalar(Lm / L); L = Lm; _kt.addVectors(_kh, _kd); }
  const a = (rig.lenT * rig.lenT - rig.lenC * rig.lenC + L * L) / (2 * L), hh = Math.sqrt(Math.max(0, rig.lenT * rig.lenT - a * a));
  _kd.divideScalar(L); _kb.set(0, 0, 1).addScaledVector(_kd, -_kd.z); if (_kb.lengthSq() < 1e-4) _kb.set(0, 1, 0); _kb.normalize();
  out[ik] = _kh.x + _kd.x * a + _kb.x * hh; out[ik + 1] = _kh.y + _kd.y * a + _kb.y * hh; out[ik + 2] = _kh.z + _kd.z * a + _kb.z * hh;
  out[ia] = _kt.x; out[ia + 1] = _kt.y; out[ia + 2] = _kt.z;
  const yw = sgP * K.plantYaw, cy = Math.cos(yw), sy = Math.sin(yw), hl = sstep(t, 0.04, 0.3) * 0.5;
  for (const n of ['Heel', 'BigToe', 'SmallToe']) {
    const o = rig.N[ps + n].position, iq = 3 * JI[ps + n], lx = o.x * cy + o.z * sy, lz = -o.x * sy + o.z * cy;
    out[iq] = _kt.x + lx; out[iq + 1] = _kt.y + o.y + (n === 'Heel' ? hl * 0.22 : 0); out[iq + 2] = _kt.z + lz;
  }
  return out;
}
// Position of the ball centre relative to the body origin at the moment of contact (body local coordinates, metres, not multiplied by body height), computed at start-up. The ball sits in front of the instep or the inside of the foot
const KICK_O = { shot: {}, pass: {} };
for (const kind of ['shot', 'pass']) for (const m of [1, -1]) {
  poseKick(kind, m, 0, 0, 0, JK);
  const ks = m > 0 ? 'r' : 'l', ia = 3 * JI[ks + 'Ankle'], ib = 3 * JI[ks + 'BigToe'], is = 3 * JI[ks + 'SmallToe'], ih = 3 * JI[ks + 'Heel'];
  const front = kind === 'shot' ? 0.5 : 0.35, cx = JK[ia] * front + (JK[ib] + JK[is]) / 2 * (1 - front), cz = JK[ia + 2] * front + (JK[ib + 2] + JK[is + 2]) / 2 * (1 - front);
  KICK_O[kind][m] = [cx, cz + 0.135];
}
poseRun(rig, 0, 0);

// The point on the ball carrier's body that is aligned with the ball (body local). When slow it sits in front of the feet, and when fast it is placed further forward, so that the foot at its furthest forward point just touches it
const dribbleZ = v => 0.3 + 0.055 * clamp(v - 1, 0, 6);
const CONTACT_LIM = 2.2, BO = V3();
const CS = { x: 0, z: 0 };
// Move the person towards the ball. ax, az is the world position (before moving) of the point on this person that should touch the ball. The shift does not exceed CONTACT_LIM, and the excess moves the ball. After contact the ball flies away, the shift stays at the moment of contact and slowly returns
function contactShift(F, G, p, cb, ax, az, rpx, rpz, playing, dt) {
  CS.x = CS.z = 0;
  const act = p.action, own = cb && cb.carrier === p.id ? cb.carry || 0 : 0, t = act ? act.t : 0;
  if (!act) G.hOk = false;
  if (cb && (act || own > 0)) contactAim(G, p, cb, ax, az, own, act, t);
  // The ball is a polyline at 10 frames per second, and a body following it directly would stutter. During playback it is low-passed with 0.09 s. When the timeline is dragged it jumps straight there, and when paused it does not move
  const rate = playing ? Math.max(0.05, window.ACUP.state.speed || 1) : 1, same = G.srOk && Math.abs(rpx - G.srx) + Math.abs(rpz - G.srz) < 1e-6, far = G.srOk && Math.hypot(rpx - G.srx, rpz - G.srz) > 3.5;
  if (playing) G.settle = 0; else if (!same) G.settle = 2;
  if (!G.srOk || far || G.settle > 0 && !playing) { G.sx = CS.x; G.sz = CS.z; if (!playing && same && G.settle > 0) G.settle--; }
  else if (playing) { const a = 1 - Math.exp(-dt * rate / 0.09); G.sx += (CS.x - G.sx) * a; G.sz += (CS.z - G.sz) * a; }
  G.srx = rpx; G.srz = rpz; G.srOk = true;
  CS.x = G.sx; CS.z = G.sz;
  return CS;
}
function contactAim(G, p, cb, ax, az, own, act, t) {
  const bp = W3(cb.x, cb.y, 0); let dx = bp.x - ax, dz = bp.z - az;
  if (act && t > 0 && G.hOk) { dx = G.hx; dz = G.hz; } else if (act && t <= 0) { G.hx = dx; G.hz = dz; G.hOk = true; }
  const d = Math.hypot(dx, dz), k = d > CONTACT_LIM ? CONTACT_LIM / d : 1, far = 1 - sstep(d, 8, 14);   // when the ball is ten-odd metres away, the event time and the tracking disagree, so the ball is not pulled over
  const so = own * own * (3 - 2 * own), sc = far * (act ? (t <= 0 ? Math.max(so, sstep(t, -0.55, -0.25)) : 1 - sstep(t, 0.02, 0.45)) : so);
  CS.x = dx * k * sc; CS.z = dz * k * sc;
  if (own > 0 && k < 1) { BO.x -= dx * (1 - k) * own * far; BO.z -= dz * (1 - k) * own * far; }
}
const wrapA = a => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
const newCS = () => ({ hx: 0, hz: 0, hOk: false, sx: 0, sz: 0, srx: 0, srz: 0, srOk: false, settle: 0 }), newLock = () => ({ l: { on: false, x: 0, z: 0, ox: 0, oz: 0 }, r: { on: false, x: 0, z: 0, ox: 0, oz: 0 } });
function initMotion(F) { F.phi = rand(); F.idPh = rand(); F.yaw = 0; F.vs = 0; F.q = V3(); F.qOk = false; F.csC = newCS(); F.csP = newCS(); F.pw = 0; F.lastJ = new Float32Array(87); F.ljOk = false; F.ljx = 0; F.ljy = 0; F.kickM = rand() < 0.78 ? 1 : -1; F.turn = 0; F.turnOk = false; F.lockC = newLock(); F.lockP = newLock(); F.lock = F.lockC; }
// A planted foot is pinned to the ground. The stride length of a motion can only bound sliding to a range, and turning and speed changes still drag the foot along. So when a foot lands its world position is recorded and kept until it lifts, and the knee is solved again. Only when it drifts too far (beyond FOOT_SLIP) does it get dragged along, and 0.07 s after the foot lifts it returns to the motion's position. State is updated only when the position changes, so the result stays the same when paused
const FOOT_J = { l: ['lAnkle', 'lHeel', 'lBigToe', 'lSmallToe'].map(n => JI[n]), r: ['rAnkle', 'rHeel', 'rBigToe', 'rSmallToe'].map(n => JI[n]) };
const FOOT_SLIP = 0.3, _fa = V3();
function plantFeet(F, frozen, dt, free, jump, js, lowY) {
  for (const side of ['l', 'r']) {
    const Lk = F.lock[side], ids = FOOT_J[side], A = JPOSE[ids[0]], H = JPOSE[ids[1]], Tp = JPOSE[ids[2]], low = lowY > 0 ? Math.max(H.y, Tp.y) < lowY : Math.min(H.y, Tp.y) < 0.035, rx = H.x * 0.25 + Tp.x * 0.75, rz = H.z * 0.25 + Tp.z * 0.75;
    if (jump) { Lk.on = false; Lk.ox = Lk.oz = 0; }
    if (!frozen) {
      if (free) Lk.on = false;
      else if (!Lk.on && low && !jump) { Lk.on = true; Lk.x = rx + Lk.ox; Lk.z = rz + Lk.oz; }
      else if (Lk.on && !low) Lk.on = false;
    }
    let ox, oz;
    if (Lk.on) {
      ox = Lk.x - rx; oz = Lk.z - rz; const l = Math.hypot(ox, oz);
      if (l > FOOT_SLIP) { const k = FOOT_SLIP / l; ox *= k; oz *= k; if (!frozen) { Lk.x = rx + ox; Lk.z = rz + oz; } }
      if (!frozen) { Lk.ox = ox; Lk.oz = oz; }
    } else {
      if (!frozen) { const a = Math.exp(-dt / 0.07); Lk.ox *= a; Lk.oz *= a; if (Math.abs(Lk.ox) + Math.abs(Lk.oz) < 1e-4) Lk.ox = Lk.oz = 0; }
      ox = Lk.ox; oz = Lk.oz;
    }
    if (!ox && !oz) continue;
    // if the leg cannot reach, move it a little less
    const hip = JPOSE[JI[side + 'Hip']], knee = JPOSE[JI[side + 'Knee']], lenT = rig.lenT * js, lenC = rig.lenC * js, Lm = (lenT + lenC) * 0.997, dy = A.y - hip.y;
    let dx = A.x + ox - hip.x, dz = A.z + oz - hip.z; const hor = Math.hypot(dx, dz), hm = Math.sqrt(Math.max(1e-4, Lm * Lm - dy * dy));
    if (hor > hm) { const k = hm / hor; dx *= k; dz *= k; ox = hip.x + dx - A.x; oz = hip.z + dz - A.z; }
    for (const j of ids) { JPOSE[j].x += ox; JPOSE[j].z += oz; }
    _fa.set(dx, dy, dz); const L = _fa.length(), a = (lenT * lenT - lenC * lenC + L * L) / (2 * L), h = Math.sqrt(Math.max(0, lenT * lenT - a * a));
    _fa.divideScalar(L); _kb.subVectors(knee, hip).addScaledVector(_fa, -_kb.subVectors(knee, hip).dot(_fa)); if (_kb.lengthSq() < 1e-6) _kb.set(F.facing.x, 0, F.facing.z).addScaledVector(_fa, -(F.facing.x * _fa.x + F.facing.z * _fa.z)); _kb.normalize();
    knee.set(hip.x + _fa.x * a + _kb.x * h, hip.y + _fa.y * a + _kb.y * h, hip.z + _fa.z * a + _kb.z * h);
  }
}

// ===== Labels with fixed screen size =====
// Hard-edged rectangles. With sizeAttenuation off, a sprite of scale s covers s times f times H divided by 2 pixels vertically, where f = 1 / tan(fov / 2) and H is the CSS height of the viewport
// The canvas is drawn at desktop font sizes and scaled down on phones by the PX table (name 13 to 10, number 11 to 9, marker and percentage 12 to 10)
const labels = new Set();
const PX = { name: [13, 10], tag: [11, 9], mark: [12, 10], pct: [12, 10] };
let phoneUI = false, fitKey = '';
function label(text, { fg = '#0b0d10', bg = '#ffffff', px = 13, weight = 600, border = null, kind = 'name', square = false } = {}) {
  const k = Math.max(2, Math.ceil(Math.min(window.devicePixelRatio || 1, 2)) * 2), font = `${weight} ${px * k}px ${FONT_UI}`;
  const [, g0] = canvas(8, 8); g0.font = font; const tw = g0.measureText(text).width;
  const h = Math.round(px * k * (square ? 1.5 : 1.42)), w = square ? Math.max(h, Math.round(tw + px * k * 0.55)) : Math.round(tw + 2 * px * k * 0.42);
  const [c, g] = canvas(w, h); g.font = font; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillStyle = bg; g.fillRect(0, 0, w, h);
  if (border) { g.strokeStyle = border; g.lineWidth = k; g.strokeRect(k / 2, k / 2, w - k, h - k); }
  g.fillStyle = fg; g.fillText(text, w / 2, h / 2 + px * k * 0.05);
  const tex = ctex(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: false, toneMapped: false, fog: false }));
  sp.renderOrder = 20; const rec = { sp, w: w / k, h: h / k, kind, pw: 0, ph: 0, text }; labels.add(rec); sp.userData.rec = rec; fitLabel(rec); return sp;
}
function fitLabel(r) {
  const f = 1 / Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2), H = renderer.domElement.clientHeight || 600, px = PX[r.kind] || PX.name, sc = phoneUI ? px[1] / px[0] : 1;
  r.pw = r.w * sc; r.ph = r.h * sc; r.sp.scale.set(2 * r.pw / (H * f), 2 * r.ph / (H * f), 1);
}
function fitAllLabels() { fitKey = `${camera.fov}|${renderer.domElement.clientHeight}|${phoneUI}`; for (const r of labels) fitLabel(r); }
// In the broadcast camera the field of view zooms with the framing. It is checked once per frame, and all labels are recomputed only when it changed
function refitLabels() { const key = `${camera.fov}|${renderer.domElement.clientHeight}|${phoneUI}`; if (key !== fitKey) fitAllLabels(); }
function dropLabel(sp) { if (!sp) return; const rec = sp.userData.rec; if (rec) labels.delete(rec); sp.material.map.dispose(); sp.material.dispose(); if (sp.parent) sp.parent.remove(sp); }

const figures = new Map();       // player id -> F
function buildPlayers() {
  for (const F of figures.values()) { dropFigure(F); dropLabel(F.tag); dropLabel(F.name); if (F.stem) { F.stem.material.dispose(); ui.remove(F.stem); } }
  figures.clear();
  for (const pl of M.roster) {
    seed = pl.id;
    const look = { skin: SKIN[Math.floor(rand() * SKIN.length)], hair: HAIR[Math.floor(rand() * HAIR.length)], boot: rand() < 0.7 ? '#101115' : rand() < 0.5 ? '#e6e6e4' : '#b23a2e', size: 0.96 + rand() * 0.08, hairLo: -0.012 + rand() * 0.03 };
    const gk = pl.role === 'GK', kit = kitFor(pl.team, gk);
    const F = BODY ? makeBodyFigure(pl, kit, look, gk) : makeTubeFigure(pl, kit, look);
    F.kit = kit;
    initMotion(F);
    figures.set(pl.id, F);
  }
  buildTags();
}
// The number tag uses this person's real shirt colour and number colour, with a 1 pixel dark edge, so a white shirt is still clear on bright grass
function buildTags() {
  for (const F of figures.values()) {
    dropLabel(F.tag);
    F.tag = label(String(F.pl.number == null ? '' : F.pl.number), { fg: F.kit.number, bg: F.kit.shirt, px: 14, weight: 700, border: INK, kind: 'tag', square: true });   // about 20 px square, 14 px figures
    F.tag.visible = false; F.tag.position.copy(F.tagPos); ui.add(F.tag);
  }
}
const ball = (() => {
  const [c, g] = canvas(256, 128); g.fillStyle = '#f6f6f4'; g.fillRect(0, 0, 256, 128); g.fillStyle = '#1c1c20';
  for (let i = 0; i < 10; i++) { const x = (i % 5) * 51 + (i >= 5 ? 25 : 0) + 12, y = i >= 5 ? 92 : 36; g.beginPath(); for (let k = 0; k < 5; k++) { const a = k / 5 * Math.PI * 2 - Math.PI / 2; g.lineTo(x + 11 * Math.cos(a), y + 11 * Math.sin(a)); } g.closePath(); g.fill(); }
  const m = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 14), new THREE.MeshStandardMaterial({ map: ctex(c), roughness: 0.45, transparent: true }));
  scene.add(m); return m;
})();
const ballShadow = shadowProxy(ball);
const trailGeo = new THREE.BufferGeometry(); trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(60 * 3), 3));
const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: WHITE, transparent: true, opacity: 0.32, toneMapped: false, fog: false })); trail.frustumCulled = false; scene.add(trail);

let lastRenderT = 0; const _keep = V3();
let lastTKey = -1e9;
function placePlayers(cur, extra, dt) {
  const seen = new Set(), poseById = new Map(), eyesId = selectedId != null ? selectedId : extra.passer;
  if (extra.pose) for (const [ri, J] of extra.pose) poseById.set(M.roster[ri].id, J);
  const cb = cur.ball, S = window.ACUP.state, playing = !!S.playing, rate = playing ? Math.max(0.05, S.speed || 1) : 1;
  // When not playing, a time change of more than half a frame means the timeline was dragged, and the figures jump straight to place. A smaller change means the clip itself played to its last frame, which still counts as continuous
  const tKey = cur.fr ? cur.fr.f + (cur.sub || 0) : 0, dK = Math.abs(tKey - lastTKey), scrub = !playing && dK > 0.5, live = playing || (dK > 0 && dK <= 0.5); lastTKey = tKey;
  BO.set(0, 0, 0);
  for (const p of cur.players.values()) {
    const F = figures.get(p.id); if (!F) continue; seen.add(p.id);
    F.grp.visible = true;
    const J0 = poseById.get(p.id), rp = W3(p.x, p.y, 0), js = F.scale || F.size, act = p.action, t = act ? act.t : 0;
    const [vx, vy] = V(p.vx, p.vy), spD = p.moved ? 0 : Math.hypot(vx, vy);
    F.rootX = rp.x; F.rootZ = rp.z;
    // The skeleton only covers people in the broadcast picture. When a person enters or leaves the picture, the tracked skeleton is cut. The two motions cross-fade over 0.35 s, and after the skeleton is cut it keeps its last shape and follows the tracked position. When paused or when the timeline is dragged it jumps straight to place
    if (J0) { F.lastJ.set(J0); F.ljOk = true; F.ljx = p.tx; F.ljy = p.ty; }
    if (live) F.pw = clamp(F.pw + (J0 ? 1 : -1) * dt * rate / POSE_FADE, 0, F.ljOk ? 1 : 0); else if (scrub || !F.pwOk) F.pw = J0 ? 1 : 0;
    F.pwOk = true;
    const pw = F.pw, J = pw > 0 ? J0 || F.lastJ : null;
    if (J) {
      const ox = p.x - (J0 ? p.tx : F.ljx), oy = p.y - (J0 ? p.ty : F.ljy);          // for a person who was moved, the whole skeleton is translated by the displacement
      for (let j = 0; j < 29; j++) JPOSE[j].copy(W3(J[3 * j] + ox, J[3 * j + 1] + oy, J[3 * j + 2]));
      // The point on the body that should touch the ball. Normally in front of the hip, and around the contact it is changed to the real foot
      const lh = JPOSE[JI.lHip], rh = JPOSE[JI.rHip]; let ax = rp.x, az = rp.z;
      if (cb && (act || (cb.carrier === p.id && cb.carry > 0)) && Number.isFinite(lh.x + lh.z + rh.x + rh.z)) {
        const hx = (lh.x + rh.x) / 2, hz = (lh.z + rh.z) / 2; let fx = rh.z - lh.z, fz = lh.x - rh.x; const fl = Math.hypot(fx, fz) || 1; fx /= fl; fz /= fl;   // left hip minus right hip is the person's left side, and the cross product with up gives forward
        const zd = dribbleZ(spD) * js; ax = hx + fx * zd; az = hz + fz * zd;
        const wc = act ? (t <= 0 ? sstep(t, -0.5, -0.14) : 1) : 0;
        if (wc > 0) {
          const bp = W3(cb.x, cb.y, 0), L0 = JPOSE[JI.lBigToe], L1 = JPOSE[JI.lAnkle], R0 = JPOSE[JI.rBigToe], R1 = JPOSE[JI.rAnkle];
          const lx = (L0.x + L1.x) / 2, lz = (L0.z + L1.z) / 2, rx = (R0.x + R1.x) / 2, rz = (R0.z + R1.z) / 2;
          if (Number.isFinite(lx + lz + rx + rz)) {
            // The raised foot is the kicking foot, and it gets a 35 cm advantage in distance. The weights of the two feet change smoothly with the distance difference
            const dL = Math.hypot(bp.x - lx, bp.z - lz) - 0.35 * sstep(L0.y, 0.06, 0.25), dR = Math.hypot(bp.x - rx, bp.z - rz) - 0.35 * sstep(R0.y, 0.06, 0.25), wa = 1 / (1 + Math.exp(clamp((dL - dR) / 0.06, -30, 30)));
            let tx = lx * wa + rx * (1 - wa), tz = lz * wa + rz * (1 - wa); const dl = Math.hypot(bp.x - tx, bp.z - tz);
            if (dl > 1e-4) { const g = Math.min(0.14, dl) / dl; tx += (bp.x - tx) * g; tz += (bp.z - tz) * g; }     // the foot touches the surface of the ball, not the centre
            ax += (tx - ax) * wc; az += (tz - az) * wc;
          }
        }
      }
      const sh = contactShift(F, F.csP, p, cb, ax, az, rp.x, rp.z, live, dt);
      if (sh.x || sh.z) for (let j = 0; j < 29; j++) { JPOSE[j].x += sh.x; JPOSE[j].z += sh.z; }
      F.lock = F.lockP;
      if (BODY) {
        cleanPose(F, JPOSE, rp.x + sh.x, rp.z + sh.z); tidyPose(F, JPOSE);
        // The tracked foot is noisy, so it is pinned when planted too. The tracked ankle is higher off the ground, so planting is judged by both heel and toe being low. It is released at the moment of the kick, when the real foot must touch the ball
        const mh = JPOSE[JI.midHip], dq = F.tqOk ? Math.hypot(mh.x - F.tqx, mh.z - F.tqz) : 0, jumpT = !F.tqOk || dq > 3.5;
        plantFeet(F, !playing && dq < 1e-5 && F.tqOk, dt, !!act && t > -0.3 && t < 0.25, jumpT, js, 0.11);
        F.tqx = mh.x; F.tqz = mh.z; F.tqOk = true;
      }
      if (pw < 1) for (let j = 0; j < 29; j++) JSAVE[j].copy(JPOSE[j]); else F.qOk = false;
    } else F.tqOk = false;
    if (pw < 1) {
      // Body orientation. At contact it turns towards where the ball goes, and the amount of turning is a pure function of t
      if (!F.qOk) { const sp0 = Math.hypot(vx, vy); if (sp0 > 0.4) F.yaw = Math.atan2(vx, -vy); }
      let yawV = F.yaw;
      if (act && act.dir) {
        const [dvx, dvy] = V(act.dir[0], act.dir[1]), yd = Math.atan2(dvx, -dvy);
        if (!F.turnOk) { F.turn = wrapA(yd - F.yaw); F.turnOk = true; } else F.turn += wrapA(yd - F.yaw - F.turn);
        yawV = F.yaw + F.turn * sstep(t, -0.5, -0.2) * (1 - sstep(t, 0.15, 0.45));
      } else F.turnOk = false;
      const cy = Math.cos(yawV), sy = Math.sin(yawV), m = F.kickM; F.yawV = yawV;
      // The point on the body that should touch the ball
      let olx = -m * 0.06 * js, olz = dribbleZ(F.vs) * js;
      if (act) { const wc = t <= 0 ? sstep(t, -0.5, -0.14) : 1, O = KICK_O[act.kind][m]; olx += (O[0] * js - olx) * wc; olz += (O[1] * js - olz) * wc; }
      const sh = contactShift(F, F.csC, p, cb, rp.x + olx * cy + olz * sy, rp.z - olx * sy + olz * cy, rp.x, rp.z, live, dt);
      const qx = rp.x + sh.x, qz = rp.z + sh.z, dist = F.qOk ? Math.hypot(qx - F.q.x, qz - F.q.z) : 0, jump = !F.qOk || dist > 3.5, still = dist < 1e-5 && F.qOk;
      // If the clip is not playing and this person's position has not changed, no state is touched and the bone matrices stay bit for bit identical. When switching scenarios, only the people who are moved walk
      const frozen = !playing && still;
      if (!frozen) {
        const vis = dt > 0 ? Math.min(14, dist / (dt * rate)) : 0, snap0 = jump || (scrub && !p.moved);
        const shV = dt > 0 && F.qOk ? Math.min(10, Math.hypot(sh.x - (F.q.x - F.rpx), sh.z - (F.q.z - F.rpz)) / (dt * rate)) : 0;
        const vT = p.moved ? vis : spD + shV;
        if (snap0) F.vs = p.moved ? 0 : spD; else F.vs += (vT - F.vs) * (1 - Math.exp(-dt / 0.2));
        // Facing target. When running it faces the velocity direction, and when slowing down it looks at the ball
        let yT = null, kT = 9;
        if (p.moved && vis > 0.8 && dist > 1e-4) yT = Math.atan2(qx - F.q.x, qz - F.q.z);
        else if (!p.moved && spD > 0.7) yT = Math.atan2(vx, -vy);
        else if (cb) { const bp = W3(cb.x, cb.y, 0), dx = bp.x - rp.x, dz = bp.z - rp.z; if (Math.hypot(dx, dz) > 0.5) { yT = Math.atan2(dx, dz); kT = 2.5; } }   // use the position before the move. For a moved position, the direction to the ball depends on the facing itself, and it would keep turning
        if (yT != null) {
          const dy = wrapA(yT - F.yaw);
          if (snap0) F.yaw = yT; else { const dtm = dt * rate, mx = 6.5 * dtm; F.yaw += clamp(dy * (1 - Math.exp(-dtm * kT)), -mx, mx); }
        }
        gaitBlend(F.vs);
        if (!jump) F.phi += dist / GW.D;
        if (playing && CL) F.idPh += dt / CL.idle.T;
      } else gaitBlend(F.vs);
      F.q.set(qx, 0, qz); F.rpx = rp.x; F.rpz = rp.z; F.qOk = true;
      F.facing.set(Math.sin(F.yaw), 0, Math.cos(F.yaw));
      runLocal(F, JL);
      const w = act ? sstep(t, -0.52, -0.26) * (1 - sstep(t, 0.16, 0.45)) : 0;
      if (act) {
        if (w > 0) {
          const dtv = p.moved ? 0 : 1, lvx = dtv * (vx * cy + vy * sy), lvz = dtv * (vx * sy - vy * cy);
          poseKick(act.kind, m, t, lvx, lvz, JK); for (let j = 0; j < 87; j++) JL[j] += (JK[j] - JL[j]) * w;
        }
      }
      const c1 = cy * js, s1 = sy * js;
      for (let j = 0; j < 29; j++) { const lx = JL[3 * j], lz = JL[3 * j + 2]; JPOSE[j].set(qx + lx * c1 + lz * s1, JL[3 * j + 1] * js, qz - lx * s1 + lz * c1); }
      F.lock = F.lockC;
      plantFeet(F, frozen, dt, w > 0.02, jump, js, 0);
      _keep.copy(F.facing);
      if (pw > 0) { const w2 = pw * pw * (3 - 2 * pw); for (let j = 0; j < 29; j++) JPOSE[j].lerp(JSAVE[j], w2); }
    }
    if (BODY) retarget(F, JPOSE); else dress(F, JPOSE);
    if (pw < 0.5) F.facing.copy(_keep);
    setFigureAlpha(F, p.det, live, dt);
    F.onPitch = true;
    // In first person the followed player is not drawn (the camera is inside his eyes and would only see the inside of the head shell), and his number and name are not drawn either
    const hidden = camMode === 'eyes' && p.id === eyesId;
    F.grp.visible = !hidden; F.tag.visible = !hidden && !(extra.play && extra.sel != null && p.id !== extra.sel && nearSel(F, extra.sel)); F.shadowRoot.visible = !hidden;   // in the play no other number tag stacks on the lit defender's name
    F.ring.visible = p.id === extra.sel; if (F.ring.visible) F.ring.geometry = extra.play ? PLAY_RING_GEO : RING_GEO;
    // The selected player, the passer and the receiver keep their colour, and the others are desaturated a little, so the eye lands on these three first. The number and name of the selected player are drawn over the others
    const main = p.id === extra.sel || p.id === extra.passer || p.id === extra.target;
    if (F.U && F.U.uDim) F.U.uDim.value = Math.max(main || extra.sel == null ? 0 : 0.28, (F.ghost || 0) * 0.8);
    F.tag.renderOrder = extra.play ? (p.id === extra.sel ? 24.6 : 24) : p.id === extra.sel ? 22 : 20;   // in the play every number tag is drawn over the names
    // The passer, the receiver and the selected player (on desktop also the hovered player) get names in black on white. Others show only when the "every name" layer is on, in white on black. On phones only the first three kinds are shown
    const key = (p.id === extra.sel || p.id === extra.passer || (!extra.play && p.id === extra.target) || (!extra.phone && p.id === extra.hover) || (extra.nameIds && extra.nameIds.includes(p.id))) && p.id !== extra.hiId && !(extra.ringIds && extra.ringIds.includes(p.id));   // the play's lit receiver already carries his name in the orange tag; a receiver the caption names (nameIds) gets the defender's stacking, name above number
    const keyQuiet = key;   // the lit defender keeps his name in every beat, so the visitor always knows who is being moved
    const you = extra.youId === p.id && extra.youText ? extra.youText : '', showName = keyQuiet || !!extra.names, style = (key ? 'key' : 'plain') + you;   // the visitor's man says so in his own name tag
    if (showName && (!F.name || F.nameStyle !== style)) {
      dropLabel(F.name); F.nameStyle = style;
      F.name = label(F.pl.name + you, key ? { px: 13, weight: 600, kind: 'name' } : { px: 13, weight: 600, kind: 'name', fg: '#ffffff', bg: 'rgba(8,10,14,0.72)' }); F.name.center.set(0.5, -0.65); F.name.renderOrder = p.id === extra.sel ? 23 : 22.4; ui.add(F.name); F.name.position.copy(F.tagPos);
    }
    F.nameKey = key;
    if (key && p.id !== extra.sel) F.tag.renderOrder = extra.play ? 24.3 : 21;   // a named player's number is drawn over a neighbour's, so the stem from his name ends on his own number (J. Hollman's 8 under C. Ikonomidis's 9)
    if (key && !hidden && extra.play && !F.tag.visible) F.tag.visible = true;   // a player whose name is shown keeps his number beside the lit defender, so his name never floats under another man's number
    if (F.name) F.name.visible = showName && !hidden && camMode !== 'tactical';
  }
  for (const [id, F] of figures) if (!seen.has(id)) { F.onPitch = false; F.grp.visible = false; F.shadowRoot.visible = false; F.tag.visible = false; if (F.name) F.name.visible = false; }
  // A ball that is carried falls to the foot. A ball held by the goalkeeper does not fall and stays at the tracked height
  if (cur.ball) { const hb = Math.max(0.13, cur.ball.z), Pc = cur.ball.carrier != null ? cur.players.get(cur.ball.carrier) : null, ch = Pc && Pc.gk && hb > 0.35 ? 0 : cur.ball.carry || 0; ball.visible = true; ballShadow.visible = true; ball.position.copy(W3(cur.ball.x, cur.ball.y, hb + (0.13 - hb) * ch)).add(BO); ball.updateMatrixWorld(true); ball.material.opacity = cur.ball.det ? 1 : 0.5; }
  else { ball.visible = false; ballShadow.visible = false; }
  const arr = trailGeo.attributes.position.array; let n = 0;
  if (extra.trail) for (const [x, y, z] of extra.trail) { if (n >= 60) break; const v = W3(x, y, z); arr[3 * n] = v.x; arr[3 * n + 1] = v.y; arr[3 * n + 2] = v.z; n++; }
  trailGeo.setDrawRange(0, n); trailGeo.attributes.position.needsUpdate = true;
}

// ===== Overlays, on the ground, white and magenta =====
const OV = new THREE.Group(); scene.add(OV);
// The line and dash textures keep a transparent margin above and below, so they fade by mipmap when shrunk and do not flicker
const lineTex = (() => { const [c, g] = canvas(4, 32); g.clearRect(0, 0, 4, 32); g.fillStyle = '#fff'; g.fillRect(0, 4, 4, 24); const t = ctex(c); t.wrapS = THREE.RepeatWrapping; return t; })();
const dashTex = (() => { const [c, g] = canvas(128, 32); g.clearRect(0, 0, 128, 32); g.fillStyle = '#fff'; g.fillRect(0, 4, 78, 24); const t = ctex(c); t.wrapS = THREE.RepeatWrapping; return t; })();
const haloTex = (() => { const [c, g] = canvas(256, 256); const gr = g.createRadialGradient(128, 128, 0, 128, 128, 128); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.38, 'rgba(255,255,255,0.62)'); gr.addColorStop(0.7, 'rgba(255,255,255,0.16)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(0, 0, 256, 256); return ctex(c); })();
const flat = (geo, mat, y, order = 3) => { const m = new THREE.Mesh(geo, mat); m.position.y = y; m.renderOrder = order; m.frustumCulled = false; OV.add(m); return m; };
const ovMat = (color, opacity, map = null) => new THREE.MeshBasicMaterial({ color, opacity, map, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, fog: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -16 });
// Overlay materials are released after use. When the reference count drops to zero, three deletes the programs together with them, and reusing them needs a recompile, which causes a hitch when a clip starts. This group of hidden meshes keeps holding those programs
{ const g = new THREE.Group(), geo = new THREE.PlaneGeometry(1, 1); g.visible = false; g.add(new THREE.Mesh(geo, ovMat(WHITE, 1)), new THREE.Mesh(geo, ovMat(WHITE, 1, dashTex)), new THREE.Mesh(geo, ovMat(WHITE, 1, lineTex))); scene.add(g); }
// whether a figure stands within 2.5 m of the lit defender (on the ground), so its number tag would stack on his name
function nearSel(F, id) { const S = figures.get(id); return !!(S && S.grp.visible && Math.hypot(F.pos.x - S.pos.x, F.pos.z - S.pos.z) < 2.5); }
// the camera's right on the ground, for placing a label beside its marker
const _labR = new THREE.Vector3();
function labRight() { _labR.setFromMatrixColumn(camera.matrixWorld, 0); _labR.y = 0; if (_labR.lengthSq() < 1e-6) _labR.set(1, 0, 0); return _labR.normalize(); }
// the play's planned spot, a thin magenta pin 1.5 m tall with a ball on top and a small disc at its foot
function rPin(p) {
  const mat = () => new THREE.MeshBasicMaterial({ color: MAG, toneMapped: false, fog: false });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1.5, 8), mat()); pole.position.set(p.x, 0.75, p.z); OV.add(pole);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.17, 16, 12), mat()); head.position.set(p.x, 1.55, p.z); OV.add(head);
  const foot = flat(new THREE.CircleGeometry(0.3, 32).rotateX(-Math.PI / 2), ovMat(MAG, 0.95), 0.03, 5); foot.position.x = p.x; foot.position.z = p.z;
}
function reach(p, r, strong, dash) {
  const a = strong ? 0.75 : 0.42, f = strong ? 0.075 : 0.035;
  const fill = flat(new THREE.CircleGeometry(r, 72).rotateX(-Math.PI / 2), ovMat(WHITE, f), 0.016, 2); fill.position.x = p.x; fill.position.z = p.z;
  if (!dash) { const ring = flat(new THREE.RingGeometry(r - 0.07, r, 96).rotateX(-Math.PI / 2), ovMat(WHITE, a), 0.018, 2); ring.position.x = p.x; ring.position.z = p.z; return; }
  // a dashed ring (36 dashes), so the reach circle cannot be mistaken for a pitch marking such as the centre circle or the penalty arc
  for (let i = 0; i < 36; i++) { const ring = flat(new THREE.RingGeometry(r - 0.09, r, 6, 1, i * Math.PI / 18, Math.PI / 36).rotateX(-Math.PI / 2), ovMat(WHITE, a), 0.018, 2); ring.position.x = p.x; ring.position.z = p.z; }
}
// Rectangular strips on the ground. dash is the length of one segment (metres), 0 means a solid line
function strip(a, b, w, color, opacity, dash = 0, y = 0.024, order = 4) {
  const d = b.clone().sub(a), len = d.length(); if (len < 0.2) return null;
  const tex = (dash ? dashTex : lineTex).clone(); tex.repeat.set(dash ? len / dash : 1, 1); tex.needsUpdate = true; tex.userData.ovClone = true;
  const m = flat(new THREE.PlaneGeometry(len, w * 32 / 24).rotateX(-Math.PI / 2), ovMat(color, opacity, tex), y, order);
  m.position.x = (a.x + b.x) / 2; m.position.z = (a.z + b.z) / 2; m.rotation.y = Math.atan2(-d.z, d.x); return m;
}
function arrowGeo(len, wd, hw, hl) {
  const s = new THREE.Shape(), L2 = Math.max(len - hl, 0.1);
  s.moveTo(0, -wd / 2); s.lineTo(L2, -wd / 2); s.lineTo(L2, -hw / 2); s.lineTo(len, 0); s.lineTo(L2, hw / 2); s.lineTo(L2, wd / 2); s.lineTo(0, wd / 2); s.closePath();
  return new THREE.ShapeGeometry(s).rotateX(-Math.PI / 2);
}
function arrow(a, b, { wd = 0.18, hw = 0.7, hl = 0.8, color = WHITE, opacity = 0.95, y = 0.03, order = 5, shorten = 0 }) {
  const d = b.clone().sub(a), len = d.length() - shorten; if (len < 0.5) return null;
  const m = flat(arrowGeo(len, wd, hw, Math.min(hl, len * 0.5)), ovMat(color, opacity), y, order); m.position.set(a.x, y, a.z); m.rotation.y = Math.atan2(-d.z, d.x); return m;
}
function hollowSquare(side, w, color, opacity, p, y = 0.028, order = 5) {
  const s = new THREE.Shape(), h = side / 2, k = h - w; s.moveTo(-h, -h); s.lineTo(h, -h); s.lineTo(h, h); s.lineTo(-h, h); s.closePath();
  const hole = new THREE.Path(); hole.moveTo(-k, -k); hole.lineTo(-k, k); hole.lineTo(k, k); hole.lineTo(k, -k); hole.closePath(); s.holes.push(hole);
  const m = flat(new THREE.ShapeGeometry(s).rotateX(-Math.PI / 2), ovMat(color, opacity), y, order); m.position.x = p.x; m.position.z = p.z; return m;
}
// R is normally a ring on the ground. It is filled and given a little glow only when a defender arrives (is placed on R)
function rDisc(p, arrived) {
  if (arrived) { const glow = flat(new THREE.PlaneGeometry(4.6, 4.6).rotateX(-Math.PI / 2), ovMat(MAG, 0.32, haloTex), 0.02, 3); glow.position.x = p.x; glow.position.z = p.z; }
  if (arrived) { const fill = flat(new THREE.CircleGeometry(0.64, 64).rotateX(-Math.PI / 2), ovMat(MAG, 0.98), 0.03, 5); fill.position.x = p.x; fill.position.z = p.z; }
  const ring = flat(new THREE.RingGeometry(0.64, 0.86, 72).rotateX(-Math.PI / 2), ovMat(MAG, 0.98), 0.031, 5); ring.position.x = p.x; ring.position.z = p.z;
  const edge = flat(new THREE.RingGeometry(0.86, 0.94, 72).rotateX(-Math.PI / 2), ovMat(WHITE, 0.98), 0.032, 5); edge.position.x = p.x; edge.position.z = p.z;
}
const ovKeep = [];     // R and S on the ground, which name tags must avoid, { p, r }
const ovLabels = [];   // marker and percentage labels, { sp, rec, base }, base is the anchor of the marker on the ground, and the layout engine decides the final position and visibility every frame
function clearOverlays() {
  OV.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) { const t = o.material.map; if (t && t.userData && t.userData.ovClone) t.dispose(); o.material.dispose(); } });
  OV.clear(); for (const L2 of ovLabels) dropLabel(L2.sp); ovLabels.length = 0; ovKeep.length = 0;
}
function ovLabel(text, opts, base) { const sp = label(text, opts); sp.position.copy(base); ui.add(sp); ovLabels.push({ sp, rec: sp.userData.rec, base: base.clone(), fixed: !!opts.fixed }); return sp; }
let ovSig = '';
function buildOverlays(ov, cur, extra) {
  const setup = window.ACUP.state.setup;
  const sig = JSON.stringify([ov, setup, extra.vel, extra.vel ? [...cur.players.values()].map(p => [p.x, p.y, p.vx, p.vy]) : 0]);
  if (sig === ovSig) return; ovSig = sig;
  clearOverlays();
  turfAvoid.length = 0;
  if (ov.pass) { const a = W3(ov.pass.from[0], ov.pass.from[1]), b = W3(ov.pass.to[0], ov.pass.to[1]); for (let i = 1; i < 12; i++) { tmpA.lerpVectors(a, b, i / 12); turfAvoid.push([tmpA.x, tmpA.z, 1.2]); } }
  for (const d of ov.discs) reach(W3(d.x, d.y), d.r, d.strong, d.dash);
  // Set-piece rule position (dashed circle) and the inferred route of this segment (dashed line)
  if (ov.placed) {
    const a = W3(ov.placed.from[0], ov.placed.from[1]), b = W3(ov.placed.to[0], ov.placed.to[1]);
    strip(a, b, 0.11, WHITE, 0.8, 0.62);
    for (let i = 0; i < 12; i++) { const m = flat(new THREE.RingGeometry(0.78, 0.86, 6, 1, i / 12 * Math.PI * 2, Math.PI / 12 * 1.15).rotateX(-Math.PI / 2), ovMat(WHITE, 0.9), 0.022, 3); m.position.x = a.x; m.position.z = a.z; }
  }
  for (const g of ov.ghosts) {
    const a = W3(g.from[0], g.from[1]), b = W3(g.to[0], g.to[1]), toR = setup === 'R' && g.team === 'def';
    const ring = flat(new THREE.RingGeometry(0.34, 0.41, 40).rotateX(-Math.PI / 2), ovMat(WHITE, 0.6), 0.022, 3); ring.position.x = a.x; ring.position.z = a.z;
    if (toR) strip(a, b, 0.13, MAG, 0.92); else strip(a, b, 0.11, WHITE, 0.75, 0.62);
  }
  // the robust plan's spot in the play, a magenta diamond with a white keyline (a four-sided disc turned to point along the pitch)
  const diamond = p => { const e = flat(new THREE.CircleGeometry(0.66, 4).rotateX(-Math.PI / 2), ovMat(WHITE, 0.95), 0.029, 5), d = flat(new THREE.CircleGeometry(0.55, 4).rotateX(-Math.PI / 2), ovMat(MAG, 0.97), 0.03, 5); e.position.x = d.position.x = p.x; e.position.z = d.position.z = p.z; };
  for (const m of ov.marks) {
    if (m.only2d && extra.play) continue;   // the play's 3D end frame marks only the spot on show; the board marks them all
    const p = W3(m.x, m.y), from = W3(m.from[0], m.from[1]); ovKeep.push({ p, r: 1.1 });
    if (m.kind === 'pStay' || m.kind === 'pMine') {   // the play page, where he stood (thin) and the visitor's spot (thick)
      if (m.kind === 'pMine') { const ring = flat(new THREE.RingGeometry(0.5, 0.62, 40).rotateX(-Math.PI / 2), ovMat(WHITE, 0.95), 0.024, 4); ring.position.x = p.x; ring.position.z = p.z; }
      else { const ring = flat(new THREE.RingGeometry(0.42, 0.5, 40).rotateX(-Math.PI / 2), ovMat(STAYC, 0.9), 0.024, 4); ring.position.x = p.x; ring.position.z = p.z; }   // where he stood is a thin grey circle, as in the legend
      // the visitor's label sits to the left of his ring and the tool's to the right of its square, so two close spots never swap labels
      if (m.label && m.label.trim()) ovLabel(m.label, { fg: INK, bg: WHITE, px: 12, weight: 700, kind: 'mark', fixed: true }, p.clone().addScaledVector(labRight(), extra.play ? -1.0 : 0).setY(0.45));
      continue;
    }
    if (m.kind === 'S') { strip(from, p, 0.13, ALARM, 0.92, 0.62); const sq = flat(new THREE.PlaneGeometry(0.9, 0.9).rotateX(-Math.PI / 2), ovMat(ALARM, 0.96), 0.028, 5); sq.position.x = p.x; sq.position.z = p.z; }   // a filled square in the play, in the tool's orange (a hollow one read as a pitch marking)
    else if (m.kind === 'S') { strip(from, p, 0.13, WHITE, 0.92, 0.62); hollowSquare(1.55, 0.15, WHITE, 0.98, p); }
    else if (m.kind === 'Sfoot') { strip(from, p, 0.1, ALARM, 0.85, 0.62); const sq = flat(new THREE.PlaneGeometry(0.62, 0.62).rotateX(-Math.PI / 2), ovMat(ALARM, 0.9), 0.028, 5); sq.position.x = p.x; sq.position.z = p.z; }   // the tool's beats, the dashed path from where he stood to the tool's spot, in the tool's orange
    else if (m.kind === 'Rfoot' || extra.play) { strip(from, p, 0.1, MAG, 0.9); diamond(p); }   // in the play the planned spot is a flat magenta diamond (the robust spot turns magenta when the defender walks to it), with a flat tag beside it, the same style as the tool's square
    else { const dl = from.distanceTo(p); strip(from, tmpA.lerpVectors(from, p, Math.max(0, dl - 0.8) / Math.max(dl, 1e-6)).clone(), 0.15, MAG, 0.96); rDisc(p, setup === 'R'); if (m.kind === 'SR') hollowSquare(2.3, 0.15, WHITE, 0.98, p); }
    // The label is anchored 0.45 m above the marker, so a person standing on the marker is covered only up to the shin
    if (m.label !== undefined && !m.label.trim()) continue;
    ovLabel(m.label || (m.kind === 'SR' ? 'S = R' : m.kind), m.kind === 'S' ? { fg: fgOn(ALARM), bg: ALARM, px: 12, weight: 700, kind: 'mark', fixed: !!extra.play } : { fg: fgOn(MAG), bg: MAG, px: 12, weight: 700, kind: 'mark', fixed: !!extra.play }, p.clone().addScaledVector(labRight(), extra.play ? 1.0 : 0).setY(0.45));
  }
  if (ov.pass && !extra.play) arrow(W3(ov.pass.from[0], ov.pass.from[1]), W3(ov.pass.to[0], ov.pass.to[1]), { wd: 0.24, hw: 0.95, hl: 1.1, opacity: ov.pass.completed ? 0.97 : 0.6, shorten: 0.9, order: 6, y: 0.034 });
  // on the play page the receiver the tool's spot gives away is lit (thick white) and the other lines and runs step back
  const anyHi = ov.lines.some(l => l.hi || l.hiR || l.hiM) || ov.arrows.some(a => a.hi);
  for (const a of ov.arrows) {
    const fa = W3(a.from[0], a.from[1]);
    // in the play the runs are thin and white, starting where each runner stood
    arrow(fa, W3(a.to[0], a.to[1]), a.hi ? (extra.play ? { wd: 0.22, hw: 0.8, hl: 0.9, color: ALARM, opacity: 0.98 } : { wd: 0.32, hw: 0.95, hl: 1.0, opacity: 1 }) : extra.play ? { wd: 0.09, hw: 0.45, hl: 0.55, color: WHITE, opacity: anyHi ? 0.3 : 0.6 } : { wd: 0.2, hw: 0.72, hl: 0.8, opacity: anyHi ? 0.3 : 0.95 });
  }
  // the runner's gap on the play page, thin and dashed from where the defender stood, thick from the tool's spot, metres at the middle
  for (const g of ov.gaps || []) {
    const a = W3(g.from[0], g.from[1]), b = W3(g.to[0], g.to[1]);
    strip(a, b, g.thick ? 0.17 : 0.07, g.thick ? ALARM : WHITE, g.thick ? 0.96 : 0.7, g.thick ? 0 : 0.55, 0.03, 6);   // the thick line runs from the tool's spot, in the tool's orange
    if (g.label) ovLabel(g.label, g.thick ? { fg: fgOn(ALARM), bg: ALARM, px: 12, weight: 700, kind: 'mark', fixed: true } : { fg: INK, bg: WHITE, px: 12, weight: 700, kind: 'mark', fixed: true }, tmpA.lerpVectors(a, b, 0.5).clone().setY(0.45));
  }
  const chips = [];
  for (const l of ov.lines) {
    const a = W3(l.from[0], l.from[1]), b = W3(l.to[0], l.to[1]);
    if (extra.play && l.hiR) {   // the plan's beat, the pass the attack now picks, ending on the receiver, who gets a magenta ring and his name
      arrow(a, b, { wd: 0.42, hw: 1.15, hl: 1.28, color: INK, opacity: 0.6, shorten: 0.78, order: 6, y: 0.035 });   // a dark edge under every lit pass, so it reads on the grass
      arrow(a, b, { wd: 0.26, hw: 0.95, hl: 1.1, color: MAG, opacity: 1, shorten: 0.85, order: 7, y: 0.036 });
      const ring = flat(new THREE.RingGeometry(0.62, 0.78, 48).rotateX(-Math.PI / 2), ovMat(MAG, 0.98), 0.034, 7); ring.position.x = b.x; ring.position.z = b.z;
      if (l.name) ovLabel(l.name, { fg: fgOn(MAG), bg: MAG, px: 12, weight: 700, kind: 'mark', fixed: true }, b.clone().setY(0.45));
      continue;
    }
    if (extra.play && l.hiM) {   // the visitor's beat and staying put, the pass the attack picks against that spot, in white with a dark edge, the receiver's ring dashed in his own kit colour (the white circle is the visitor's)
      arrow(a, b, { wd: 0.4, hw: 1.1, hl: 1.24, color: INK, opacity: 0.6, shorten: 0.78, order: 6, y: 0.035 });
      arrow(a, b, { wd: 0.24, hw: 0.9, hl: 1.05, color: WHITE, opacity: 0.95, shorten: 0.85, order: 7, y: 0.036 });
      const kc = figures.get(l.id) && figures.get(l.id).kit ? figures.get(l.id).kit.shirt : WHITE;
      for (let i = 0; i < 16; i++) { const g = flat(new THREE.RingGeometry(0.62, 0.8, 6, 1, i * Math.PI / 8, Math.PI / 13).rotateX(-Math.PI / 2), ovMat(kc, 0.98), 0.034, 7); g.position.x = b.x; g.position.z = b.z; }
      continue;
    }
    if (extra.play) {   // every lane one faint line; the given-away pass in alarm orange with a head at the receiver, a ring round him and a tag
      if (l.hi) {
        arrow(a, b, { wd: 0.46, hw: 1.2, hl: 1.38, color: INK, opacity: 0.6, shorten: 0.78, order: 6, y: 0.035 });
        arrow(a, b, { wd: 0.3, hw: 1.0, hl: 1.2, color: ALARM, opacity: 1, shorten: 0.85, order: 7, y: 0.036 });
        const ring = flat(new THREE.RingGeometry(0.62, 0.78, 48).rotateX(-Math.PI / 2), ovMat(ALARM, 0.98), 0.034, 7); ring.position.x = b.x; ring.position.z = b.z;
        if (extra.openLabel) ovLabel(extra.openLabel, { fg: fgOn(ALARM), bg: ALARM, px: 12, weight: 700, kind: 'mark', fixed: true }, b.clone().setY(0.45));
      } else if (l.shut) {   // the lane the tool's spot cuts (the one the caption names) is dashed with a cross on it and the receiver's name, so the funnel shows in the picture
        strip(a, b, 0.08, WHITE, 0.4, 0.6);
        // his name comes with his figure (extra.nameIds), stacked above his number like the defender's, so the two tags never overlap
        const m = tmpA.lerpVectors(a, b, 0.55).clone(), d = b.clone().sub(a).setY(0).normalize(), nrm = new THREE.Vector3(-d.z, 0, d.x);
        for (const sgn2 of [1, -1]) { const u = d.clone().addScaledVector(nrm, sgn2).normalize().multiplyScalar(0.55); strip(m.clone().sub(u), m.clone().add(u), 0.14, WHITE, 0.95, 0, 0.03, 6); }
      } else strip(a, b, 0.07, WHITE, anyHi ? 0.1 : 0.22);
      continue;
    }
    strip(a, b, l.hi ? 0.36 : 0.07 + 0.34 * l.w, WHITE, l.hi ? 1 : anyHi ? 0.12 : 0.2 + 0.7 * Math.min(1, l.w * 2.2));
    if (l.w >= 0.08 && !extra.noPct) chips.push({ w: l.w, a, b });
  }
  chips.sort((p, q) => q.w - p.w);
  for (const c of chips.slice(0, 3)) ovLabel(`${Math.round(c.w * 100)}%`, { fg: WHITE, bg: INK, px: 12, weight: 600, kind: 'pct' }, tmpA.lerpVectors(c.a, c.b, 0.55).setY(0.4));
  if (extra.vel) for (const p of cur.players.values()) { if (Math.hypot(p.vx, p.vy) < 0.5) continue; arrow(W3(p.x, p.y), W3(p.x + p.vx, p.y + p.vy), { wd: 0.07, hw: 0.32, hl: 0.36, opacity: 0.45 }); }
}

// ===== Big number on the grass =====
// The big number is drawn on the grass like a broadcast virtual graphic, semi-transparent, so the grass texture shows through. The canvas is redrawn only when the string changes. The position is chosen by camera and players, as large as possible in the picture and covering as few people as possible
const TURF_W = 1024, TURF_H = 512, TURF_ALPHA = 0.62;
const turf = (() => {
  const [c, g] = canvas(TURF_W, TURF_H), tex = ctex(c); tex.generateMipmaps = true;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0, depthWrite: false, toneMapped: false, fog: false, color: WHITE, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -8 }));
  mesh.position.y = 0.008; mesh.renderOrder = 0; mesh.visible = false; mesh.frustumCulled = false; scene.add(mesh);
  return { c, g, tex, mesh, str: null, key: '', alpha: 0, w: 24, d: 12, fixed: false };
})();
function drawTurf(value, lab) {
  const g = turf.g; g.clearRect(0, 0, TURF_W, TURF_H); g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'alphabetic';
  const valH = TURF_H * 0.82;
  let fs = 520; g.font = `900 ${fs}px ${FONT_BIG}`; const mw = g.measureText(value), asc = mw.actualBoundingBoxAscent || fs * 0.72;
  fs *= Math.min((TURF_W * 0.97) / Math.max(1, mw.width), valH / Math.max(1, asc)); g.font = `900 ${fs}px ${FONT_BIG}`;
  g.fillText(value, TURF_W / 2, valH);
  let ls = 44; g.font = `600 ${ls}px ${FONT_UI}`; const lw = g.measureText(lab).width; if (lw > TURF_W * 0.97) { ls *= TURF_W * 0.97 / lw; g.font = `600 ${ls}px ${FONT_UI}`; }
  g.fillText(lab, TURF_W / 2, TURF_H * 0.93);
  turf.tex.needsUpdate = true;
}
// The lower the angle between the view and the ground, the more a text on the ground is squashed, so it is stretched along the view direction. Returns the length along z
function turfDepth(w, elev) { const asp = TURF_H / TURF_W; return w * asp * clamp(0.5 / Math.max(0.1, Math.sin(elev)), 1, 2.2); }
const _tq = V3(), turfAvoid = [];
function turfLines() {
  const out = [], hx = L / 2, hz = W / 2, bx = hx - 16.5, bz = 20.16;
  const add = (x0, z0, x1, z1) => { const n = Math.ceil(Math.hypot(x1 - x0, z1 - z0) / 3); for (let i = 0; i <= n; i++) out.push([x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n, 0.22]); };
  add(-hx, hz, hx, hz); add(-hx, -hz, hx, -hz); add(-hx, -hz, -hx, hz); add(hx, -hz, hx, hz); add(0, -hz, 0, hz);
  for (const s of [1, -1]) { add(s * bx, -bz, s * bx, bz); add(s * bx, bz, s * hx, bz); add(s * bx, -bz, s * hx, -bz); }
  for (let i = 0; i < 20; i++) out.push([9.15 * Math.cos(i / 20 * 2 * Math.PI), 9.15 * Math.sin(i / 20 * 2 * Math.PI), 0.22]);
  return out;
}
// Candidate positions are scattered on a grid inside the pitch, and the bottom edge of the text is perpendicular to the camera direction (parallel to the touchline in tactical view), so it looks upright even when seen obliquely.
// All four corners must be inside the pitch and inside the safe area. Covering people and markers is penalised, larger on screen is better, and the side near the camera gets a bonus
function solveTurf(extra) {
  const Wc = renderer.domElement.clientWidth || 800, Hc = renderer.domElement.clientHeight || 600;
  const safe = extra.safe && extra.safe.w > 0 && extra.safe.h > 0 ? extra.safe : { x: 0, y: 0, w: Wc, h: Hc };
  const mg = extra.phone ? 6 : 16; let best = null;
  camera.updateMatrixWorld(true);
  const pts = [];
  for (const F of figures.values()) if (F.onPitch) pts.push([F.pos.x, F.pos.z, 1]);
  for (const p of focusPts) pts.push([p.x, p.z, 1.3]);
  if (ball.visible) pts.push([ball.position.x, ball.position.z, 6]);
  for (const c of turfAvoid) pts.push(c);
  for (const c of turfLines()) pts.push(c);          // pitch lines running through the text look worst, so they also count as things to avoid
  let cxA = 0, czA = 0; for (const p of pts) { cxA += p[0]; czA += p[1]; } if (pts.length) { cxA /= pts.length; czA /= pts.length; }
  const top = camEff === 'tactical';
  for (const w of extra.phone ? [22, 18, 14] : [28, 25, 22, 19, 16]) {
    for (let cx = -L / 2 + 5; cx <= L / 2 - 5; cx += 2) for (let cz = -W / 2 + 4; cz <= W / 2 - 4; cz += 2) {
      const dx = camera.position.x - cx, dz = camera.position.z - cz, hd = Math.hypot(dx, dz), elev = Math.atan2(camera.position.y, hd), d = turfDepth(w, elev);
      const yaw = top ? 0 : Math.atan2(dx, dz), c = Math.cos(yaw), s = Math.sin(yaw), hw = w / 2, hdp = d / 2;
      let inside = true, ok = true, x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const [u, v] of [[-hw, -hdp], [hw, -hdp], [hw, hdp], [-hw, hdp]]) {
        const X = cx + u * c + v * s, Z = cz - u * s + v * c;
        if (Math.abs(X) > L / 2 + PAD - 0.5 || Math.abs(Z) > W / 2 + PAD - 0.5) { inside = false; break; }
        _tq.set(X, 0, Z).project(camera); if (_tq.z > 1) { ok = false; break; }
        const sx = (_tq.x + 1) / 2 * Wc, sy = (1 - _tq.y) / 2 * Hc; x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
      }
      if (!inside || !ok || x0 < safe.x + mg || x1 > safe.x + safe.w - mg || y0 < safe.y + mg || y1 > safe.y + safe.h - mg) continue;
      let hit = 0;
      for (const p of pts) { const px = p[0] - cx, pz = p[1] - cz, lu = px * c - pz * s, lv = px * s + pz * c, ex = Math.max(0, Math.abs(lu) - hw), ez = Math.max(0, Math.abs(lv) - hdp), dist = Math.hypot(ex, ez); if (dist < 2.2) hit += p[2] * (dist < 0.01 ? 1 : 0.45); }
      const wide = Math.max(0, (x1 - x0) / safe.w - 0.56) * safe.w * 2.2, centered = 1 - Math.abs((x0 + x1) / 2 - (safe.x + safe.w / 2)) / (safe.w / 2);
      const size = (x1 - x0) * 0.8 + (y1 - y0) * 2.2 - wide + centered * 60, nearer = top ? 0 : clamp((hd < Math.hypot(camera.position.x - cxA, camera.position.z - czA) ? 1 : 0), 0, 1);
      const score = size * (1 + 0.18 * nearer) - hit * 95;
      if (!best || score > best.score) best = { cx, cz, w, d, yaw, score };
    }
  }
  return best;
}
function updateTurf(extra, dt) {
  const t = extra.turf, live = t && t.value && /\d/.test(t.value) && (camEff === 'broadcast' || camEff === 'tactical');
  if (!live) { turf.alpha = Math.max(0, turf.alpha - dt * 4); turf.mesh.material.opacity = turf.alpha; turf.mesh.visible = turf.alpha > 0.01; return; }
  const str = t.value + '|' + (t.label || '');
  if (str !== turf.str) { drawTurf(t.value, t.label || ''); turf.str = str; }
  const Wc = renderer.domElement.clientWidth, Hc = renderer.domElement.clientHeight;
  const key = [camEff, M && M.id, window.ACUP.state.ev, Wc, Hc, extra.safe ? extra.safe.w + 'x' + extra.safe.h : ''].join('|');
  // Choose the position again when the scene, camera or stage size changes. Choose once more after the broadcast camera settles, since the framing is then final
  const settled = camera.position.distanceTo(camPos) < 0.4 && Math.abs(camera.fov - fovNow) < 0.02;
  if (key !== turf.key || (!turf.fixed && settled)) {
    if (key !== turf.key) { turf.key = key; turf.fixed = false; }
    if (settled) turf.fixed = true;
    const s = solveTurf(extra);
    turf.spot = s;
    if (s) { turf.mesh.position.x = s.cx; turf.mesh.position.z = s.cz; turf.mesh.scale.set(s.w, 1, s.d); turf.mesh.rotation.y = s.yaw; }
  }
  const show = !!turf.spot;
  turf.alpha = show ? Math.min(1, turf.alpha + dt * 3) : Math.max(0, turf.alpha - dt * 4);
  turf.mesh.material.opacity = turf.alpha * TURF_ALPHA; turf.mesh.visible = turf.alpha > 0.01;
}

// ===== Cameras =====
let camMode = 'close', snap = true, selectedId = null, camEff = 'close';
const camAz = { key: null, t: 0 };   // the broadcast camera's angle held for one key (a moment of the play), as a slope of sideways over depth
let actOk = false; const actS = new THREE.Vector3(), actV = new THREE.Vector3(), actL = new THREE.Vector3(), _av = new THREE.Vector3();
const closeSide = { key: '', a: 0, t: 0 }, eyeS = new THREE.Vector3(), eyeO = new THREE.Vector3(), eyeD = new THREE.Vector3(0, 0, 1), eyeT = new THREE.Vector3(), EYE_RATE = 2.3;
const calmCam = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const FOV = { close: 36, broadcast: 20, tactical: 50, free: 38, follow: 42, eyes: 68 }, FOV_MAX = 40, NEAR0 = 0.5, NEAR_EYES = 0.1;
const PITCH_MIN = THREE.MathUtils.degToRad(11), PITCH_MAX = THREE.MathUtils.degToRad(34);   // range of the broadcast camera's depression angle. Too flat squashes the ground markers, too steep puts the stands out of the picture
const camPos = new THREE.Vector3(), camLook = new THREE.Vector3(), look = new THREE.Vector3();
let fovNow = FOV.broadcast;
const probe = new THREE.PerspectiveCamera(24, 1, 0.5, 3000);
const _pr = V3(), _right = V3(), _upc = V3(), _dir = V3(), _ctr = V3(), focusPts = [];
// Framing points. extra.focus (data frame) is converted to the three.js frame and the ball is added. If there is nothing, only the ball is framed
function collectFocus(extra) {
  focusPts.length = 0;
  if (extra.focus) for (const q of extra.focus) if (q && Number.isFinite(q[0]) && Number.isFinite(q[1])) {
    focusPts.push(W3(q[0], q[1], 0));
    if (extra.play) focusPts.push(W3(q[0], q[1], 1.9));   // in the play's close shots a player's head (and the number and name above it) would reach the score bug, so his head is framed too
  }
  if (ball.visible) focusPts.push(ball.position.clone());
  if (!focusPts.length) focusPts.push(V3(0, 0, 0));
}
// Project the framing points to the screen and compute the bounding box. Then pan, tilt, zoom or raise, iterating six times so the box lands in the centre of the safe area with a margin.
// In this step the broadcast camera only pans sideways and tilts (backing up along the view line would go into the balcony of the near stand, and raising would bring the roof and light strip into shot). If it does not fit, the field of view is enlarged, like a TV camera zooming out the focal length.
// The tactical camera backs up along the view line, which is equal to raising. Returns the target field of view of the broadcast camera
let lastFrame = null;   // the last framing step, for headless checks
function frameFocus(mode, extra) {
  const Wc = renderer.domElement.clientWidth || 800, Hc = renderer.domElement.clientHeight || 600;
  const safe = extra.safe && extra.safe.w > 0 && extra.safe.h > 0 ? extra.safe : { x: 0, y: 0, w: Wc, h: Hc };
  // extra.fill (the visitor's own beat, the ball, the four receivers and the moved defender) keeps a narrow margin and centres the box, so it
  // may use the whole height of the safe area; the other shots keep 40 px, which leaves room above the top player for his name tag
  const mg = extra.phone ? 14 : extra.fill ? 16 : 40, availW = Math.max(40, safe.w - 2 * mg);
  const sx = safe.x + safe.w / 2, sy = safe.y + safe.h * (mode === 'broadcast' && !extra.fill ? 0.47 : 0.5);   // in the broadcast picture the subject is slightly above the midline, the far touchline is near a quarter from the top of the picture, and the grass is left in the foreground
  const availH = Math.max(40, 2 * Math.min(sy - safe.y, safe.y + safe.h - sy) - 2 * mg);       // when the subject is low, the usable height is computed from the shorter side
  let fov = FOV[mode];
  for (let it = 0; it < 6; it++) {
    probe.position.copy(camPos); probe.up.copy(camera.up); probe.lookAt(camLook); probe.fov = fov; probe.aspect = Wc / Hc; probe.updateProjectionMatrix(); probe.updateMatrixWorld(true);
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity; _ctr.set(0, 0, 0);
    for (const p of focusPts) {
      _pr.copy(p).project(probe); const px = (_pr.x + 1) / 2 * Wc, py = (1 - _pr.y) / 2 * Hc;
      if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py; _ctr.add(p);
    }
    _ctr.divideScalar(focusPts.length);
    probe.getWorldDirection(_dir); _right.setFromMatrixColumn(probe.matrixWorld, 0); _upc.setFromMatrixColumn(probe.matrixWorld, 1);
    const depth = Math.max(5, _ctr.sub(probe.position).dot(_dir)), mPerPx = 2 * depth * Math.tan(THREE.MathUtils.degToRad(fov / 2)) / Hc;
    const dx = ((x0 + x1) / 2 - sx) * mPerPx, dy = ((y0 + y1) / 2 - sy) * mPerPx;
    camPos.addScaledVector(_right, dx); camLook.addScaledVector(_right, dx);          // if the box is to the right, move the camera to the right, and the picture moves left accordingly
    if (mode === 'tactical') camPos.addScaledVector(_upc, -dy);                         // the tactical camera translates as a whole
    camLook.addScaledVector(_upc, -dy);                                                 // the broadcast camera only tilts
    if (mode === 'broadcast') {                                                         // the tilt is clamped to the range, and if the box does not fit, it is left to the zoom
      const hd = Math.hypot(camLook.x - camPos.x, camLook.z - camPos.z), pitch = Math.atan2(camPos.y - camLook.y, hd), cl = clamp(pitch, PITCH_MIN, PITCH_MAX);
      if (cl !== pitch) camLook.y = camPos.y - hd * Math.tan(cl);
    }
    const s = Math.max((x1 - x0) / availW, (y1 - y0) / availH);
    lastFrame = { safe, availW, availH, s, box: [x0, y0, x1, y1], it };
    // in the play's replay the broadcast camera also zooms in (a longer focal length from the same platform), so the few players involved fill the picture like a TV close-up
    if (mode === 'broadcast' && extra.tight && s < 0.97) fov = Math.max(extra.fill ? 3 : 5, 2 * THREE.MathUtils.radToDeg(Math.atan(Math.tan(THREE.MathUtils.degToRad(fov / 2)) * Math.max(s, 0.3))));
    else if (s > 1.01) {
      if (mode === 'tactical') camPos.addScaledVector(_dir, -(s - 1) * depth);
      else fov = Math.min(FOV_MAX, 2 * THREE.MathUtils.radToDeg(Math.atan(Math.tan(THREE.MathUtils.degToRad(fov / 2)) * s)));
    }
  }
  return fov * (extra.push || 1);   // extra.push > 1 widens the shot; the play's opening still eases it back to 1, a slow push-in
}
// Height of the near stand surface, d is the distance from the touchline, consistent with the ring surface of buildStadium (lower tier, platform, upper tier)
function standTop(d) { return d < 10.5 ? 0 : d < 30 ? 1.3 + (d - 10.5) * 10.7 / 19.5 : d < 32.5 ? 12.9 : 14.6 + (d - 32.5) * 15.4 / 23.5; }
// The broadcast camera is fixed on the broadcast platform at the back of the near stand (2.5 m above the seats, below the 27.4 m balcony), and like a TV camera it does not rise or fall with the subject. The depression angle is about 14 degrees for far action and about 25 degrees for near action. Returns [height, distance from the touchline]
function broadcastRig() {
  for (let d = 46; d >= 22; d -= 0.5) if (25.5 >= standTop(d) + 2.5) return [25.5, d];
  return [standTop(22) + 2.5, 22];
}
function updateCamera(cur, extra, dt) {
  if (drag3d) { camera.updateMatrixWorld(true); return; }   // a defender is being dragged: the camera holds, so the grass under the pointer stays put
  if (camMode === 'free') { camEff = 'free'; controls.update(); camera.updateMatrixWorld(true); return; }
  const who = figures.get(selectedId != null ? selectedId : extra.passer), hasWho = !!(who && who.onPitch);
  const mode = ((camMode === 'follow' || camMode === 'eyes') && !hasWho) || (camMode === 'close' && !(selectedId != null && hasWho)) ? 'broadcast' : camMode;
  camera.up.set(0, mode === 'tactical' ? 0 : 1, mode === 'tactical' ? -1 : 0);
  let fovT = FOV[mode];
  if (mode === 'broadcast' || mode === 'tactical') {
    collectFocus(extra);
    let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (const p of focusPts) { if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x; if (p.z < z0) z0 = p.z; if (p.z > z1) z1 = p.z; }
    const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
    // The broadcast camera is on the stand on one side of the halfway line and moves sideways with the subject by less than half (action in the box is seen from an oblique side), looking 2 m above the subject
    if (mode === 'broadcast') {
      const [h, d] = broadcastRig(), side = extra.camSide === -1 ? -1 : 1, zc = side * (W / 2 + d), dz = zc - cz;
      let ax = cx * 0.45 + (extra.camShift || 0);
      // with extra.camKey (a moment of the play) the first frame sets the angle and every later beat keeps it, sliding the camera along the
      // stand instead of turning it, so the goal stays on the same side and only the distance and the framing change
      if (extra.camKey != null && Math.abs(dz) > 1) { if (camAz.key !== extra.camKey) { camAz.key = extra.camKey; camAz.t = (cx - ax) / dz; } ax = cx - camAz.t * dz; }
      camPos.set(ax, h, zc); camLook.set(cx, 2, cz);
    }   // the play can use the reverse angle from the far stand, or slide along the stand, when a player would hide the lit defender
    else { camPos.set(cx, 45, cz + 0.01); camLook.set(cx, 0, cz); }
    fovT = frameFocus(mode, extra);
    // The frame of the tactical camera stays inside the advertising boards where possible. When the subject is on the goal line, it does not show more stand (looking at a crowd from straight above gives a field of stripes)
    if (mode === 'tactical') {
      const hh = camPos.y * Math.tan(THREE.MathUtils.degToRad(fovT / 2)), hw = hh * camera.aspect, mX = L / 2 + PAD + 1.5, mZ = W / 2 + PAD + 1.5;
      const nx = hw >= mX ? 0 : clamp(camPos.x, hw - mX, mX - hw), nz = hh >= mZ ? 0 : clamp(camPos.z, hh - mZ, mZ - hh);
      camLook.x += nx - camPos.x; camLook.z += nz - camPos.z; camPos.x = nx; camPos.z = nz;
    }
  } else if (mode === 'close' && !(extra.anchor && extra.anchor.atRelease && !window.ACUP.state.playing)) {
    // When the clip plays or is dragged to another moment, the close view changes to the ball-following camera. It stands on the touchline side of the ball, slightly behind the attacker, low, looking obliquely in the attacking direction, so that when the goal comes into shot the outcome can be seen.
    // There is a hard cut (closeCut) to and from the composition of the frame of the pass, like a TV camera switch, so the camera does not sweep across half the pitch
    const bp = ball.visible ? ball.position : who.pos, dtC = dt || 1 / 60;
    if (!actOk) { actS.copy(bp); actV.set(0, 0, 0); actL.copy(bp); actOk = true; snap = true; }
    if (snap) { actS.copy(bp); actV.set(0, 0, 0); actL.copy(bp); }
    else {
      actV.lerp(_av.subVectors(bp, actL).divideScalar(dtC), 1 - Math.exp(-dtC / 0.2)); actL.copy(bp);
      if (Math.hypot(actV.x, actV.z) < 0.02) actV.set(0, 0, 0);
      const vl = Math.hypot(actV.x, actV.z), lead = Math.min(6, vl * 0.25) / (vl || 1);
      actS.lerp(_av.set(bp.x + actV.x * lead, 0, bp.z + actV.z * lead), 1 - Math.exp(-dtC / 0.22));
    }
    const lx = L / 2 + PAD - 0.8, lz = W / 2 + PAD - 0.8, d = 17, h = 5.2;
    camPos.set(clamp(actS.x - 0.5 * d, -lx, lx), h, clamp(actS.z + 0.866 * d, -lz, lz));
    camLook.set(actS.x + 1.5, 0.8, actS.z);
    fovT = FOV.close + 2;
  } else if (mode === 'close') {
    // Close view. The camera is low, stands behind the defender offset to one side and looks at the ball, with his actual position, S and R in one shot, and the ball and passer far away. This is the composition of the frame of the pass, and when the clip plays it changes to the ball-following camera above.
    if (actOk) { actOk = false; snap = true; }
    // Looking from one side or the other makes S and R further apart in the picture, while keeping the camera inside the first row of the stands. The camera sways slowly left and right a little, so the picture is not dead
    const A = extra.anchor, pts = A && A.pts ? A.pts.map(q => W3(q[0], q[1], 0)) : [who.pos];
    let cx = 0, cz = 0, span = 0; for (const p of pts) { cx += p.x; cz += p.z; } cx /= pts.length; cz /= pts.length;
    for (const p of pts) for (const q of pts) span = Math.max(span, Math.hypot(p.x - q.x, p.z - q.z));
    const b = A && A.ball && A.ball[0] != null ? W3(A.ball[0], A.ball[1], 0) : ball.position;
    const base = Math.atan2(cz - b.z, cx - b.x), d = clamp(8.5 + span * 0.75, 9.5, 18), h = 2.8 + d * 0.16, lx = L / 2 + PAD - 0.8, lz = W / 2 + PAD - 0.8;
    const sideKey = [M.id, window.ACUP.state.ev, selectedId, d.toFixed(2)].join('|');
    if (closeSide.key !== sideKey) {
      // Chosen once per scene (the side is not changed when switching scenarios). The further apart S and R are in the picture the better. The camera stays inside the advertising boards, turns little, has nobody blocking the line between the camera and the three points, and from behind it sees the pitch and not the near stands
      let bestS = -Infinity, best = base;
      for (const off of [0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0, 1.3, -1.3, 1.6, -1.6]) {
        const an = base + off, px = cx + Math.cos(an) * d, pz = cz + Math.sin(an) * d, out = Math.max(0, Math.abs(px) - lx) + Math.max(0, Math.abs(pz) - lz);
        const sep = pts.length === 3 ? Math.abs((pts[2].x - pts[1].x) * Math.sin(an) - (pts[2].z - pts[1].z) * Math.cos(an)) : 0;
        let block = 0;
        for (const F of figures.values()) {
          if (!F.onPitch || F.pl.id === selectedId) continue;
          for (const T of pts) {
            const vx = T.x - px, vz = T.z - pz, vl = Math.hypot(vx, vz) || 1, along = ((F.pos.x - px) * vx + (F.pos.z - pz) * vz) / vl;
            if (along < 0.5 || along > vl - 0.3) continue;
            const off2 = Math.abs((F.pos.x - px) * vz - (F.pos.z - pz) * vx) / vl; if (off2 < 1.0) block += (1 - off2) * (1 + (vl - along) / vl);
          }
        }
        const ux = -Math.cos(an), uz = -Math.sin(an), hx = L / 2 + PAD, hz = W / 2 + PAD;
        const ahead = Math.min(ux > 1e-6 ? (hx - cx) / ux : ux < -1e-6 ? (-hx - cx) / ux : 1e3, uz > 1e-6 ? (hz - cz) / uz : uz < -1e-6 ? (-hz - cz) / uz : 1e3);
        // Do not shoot through a goal. A sight line passing through the goal rectangle (goal line to 2 m behind the net, goal width) is heavily penalised, and a camera right beside a goalpost is also penalised
        let goal = 0;
        for (const sx of [1, -1]) {
          for (const T of pts) for (let t = 0.05; t < 1; t += 0.05) { const qx = px + (T.x - px) * t, qz = pz + (T.z - pz) * t; if (Math.abs(qz) < 4.2 && qx * sx > L / 2 - 0.5 && qx * sx < L / 2 + 2.5) { goal += 1; break; } }
          goal += Math.max(0, 7 - Math.hypot(px - sx * L / 2, pz)) * 0.25;
        }
        const sc = sep - out * 3 - Math.abs(off) * 0.6 - block * 3 - goal * 4 + Math.min(ahead, 60) * 0.2; if (sc > bestS) { bestS = sc; best = an; }
      }
      closeSide.key = sideKey; closeSide.a = best;
    }
    const best = closeSide.a;
    if (!extra.paused) closeSide.t += dt || 0;   // when paused the picture does not move at all
    const a = best + (calmCam ? 0 : 0.09 * Math.sin(closeSide.t * 0.23));
    if (A && !A.atRelease) { cx = who.pos.x; cz = who.pos.z; }
    camPos.set(clamp(cx + Math.cos(a) * d, -lx, lx), h, clamp(cz + Math.sin(a) * d, -lz, lz));
    camLook.set(cx - Math.cos(a) * 1.6, 0.8, cz - Math.sin(a) * 1.6);
    // All three points must be in the picture (leaving the top clear for the scoreboard). If they do not fit, the field of view is enlarged
    fovT = FOV.close;
    for (let it = 0; it < 10; it++) {
      probe.position.copy(camPos); probe.up.set(0, 1, 0); probe.lookAt(camLook); probe.fov = fovT; probe.aspect = camera.aspect; probe.updateProjectionMatrix(); probe.updateMatrixWorld(true);
      let fits = true; for (const p of pts) { _pr.copy(p).project(probe); if (Math.abs(_pr.x) > 0.9 || _pr.y > 0.62 || _pr.y < -0.9) fits = false; }
      if (fits) break; fovT += 3;
    }
  } else if (mode === 'follow') { camPos.copy(who.pos).addScaledVector(who.facing, -9).add(tmpB.set(0, 5.6, 0)); camLook.copy(who.pos).addScaledVector(who.facing, 8).add(tmpB.set(0, 1.0, 0)); }
  else {
    // First person. The camera follows the tracked position and not the body (the ball carrier's body moves aside to touch the ball, and the skeleton also jitters). The head offset and height relative to the tracked position change slowly (0.35 s), and the bob of running does not enter the picture
    const dtE = dt || 1 / 60;
    eyeO.set(who.eye.x - who.rootX, who.eye.y, who.eye.z - who.rootZ);
    if (snap) eyeS.copy(eyeO); else if (!extra.paused) eyeS.lerp(eyeO, 1 - Math.exp(-dtE / 0.35));
    camPos.set(who.rootX + eyeS.x, eyeS.y, who.rootZ + eyeS.z);
    // Normally it looks 10 m ahead. When the ball is far it looks at the ball. When carrying the ball it looks down in front of the feet. The target direction keeps changing, and the current direction chases it exponentially with the angular speed capped, so the picture does not whip when the ball is passed
    tmpA.copy(camPos).addScaledVector(who.facing, 10).setY(1.2);
    if (ball.visible) { const db = Math.hypot(ball.position.x - camPos.x, ball.position.z - camPos.z), wb = clamp((db - 2) / 5, 0, 1); camLook.copy(tmpA).lerp(tmpB.copy(ball.position).setY(Math.max(0.6, Math.min(ball.position.y, camPos.y))), wb); if (db < 3.5) { tmpA.copy(camPos).addScaledVector(who.facing, 2.6).setY(0.15); camLook.lerp(tmpA, 1 - clamp((db - 2) / 1.5, 0, 1)); } }
    else camLook.copy(tmpA);
    eyeT.subVectors(camLook, camPos).normalize();
    if (snap) eyeD.copy(eyeT);
    else { const ang = eyeD.angleTo(eyeT); if (ang < 2e-4) eyeD.copy(eyeT); else { const a = Math.min(ang * (1 - Math.exp(-dtE * 5)), EYE_RATE * dtE); eyeD.lerp(eyeT, a / ang).normalize(); } }
    camLook.copy(camPos).addScaledVector(eyeD, 10);
  }
  // For the other cameras, the smoothing is converted from 0.035 (broadcast), 0.05 (close), 0.06 and 0.08 per frame at 60 frames into frame-rate independent coefficients. First person is already smoothed above and is used directly
  const k60 = mode === 'broadcast' ? 0.035 : mode === 'close' ? (actOk ? 0.2 : 0.05) : mode === 'tactical' ? 0.06 : 0.08, k = snap ? 1 : 1 - Math.pow(1 - k60, Math.max(1, (dt || 1 / 60) * 60));
  if (mode === 'eyes') { camera.position.copy(camPos); look.copy(camLook); }
  else if (camera.position.distanceTo(camPos) < 0.01 && look.distanceTo(camLook) < 0.01) { camera.position.copy(camPos); look.copy(camLook); }   // when it stops, it stops dead and does not drift
  else { camera.position.lerp(camPos, k); look.lerp(camLook, k); }
  if (mode !== 'close') actOk = false;
  // In first person, a person right in front of the face is not drawn, or the picture would be filled by the back of someone's head
  if (mode === 'eyes') for (const F of figures.values()) if (F !== who && F.grp.visible && Math.hypot(F.pos.x - camera.position.x, F.pos.z - camera.position.z) < 1.4) { F.grp.visible = false; F.tag.visible = false; if (F.name) F.name.visible = false; }
  fovNow += (fovT - fovNow) * k; if (Math.abs(fovNow - fovT) < 0.01) fovNow = fovT;
  const near = mode === 'eyes' ? NEAR_EYES : NEAR0;
  if (camera.fov !== fovNow || camera.near !== near) { camera.fov = fovNow; camera.near = near; camera.updateProjectionMatrix(); }
  camera.lookAt(look); camera.updateMatrixWorld(true); snap = false; camEff = mode;
}

// ===== Screen-space layout of labels, every frame =====
// First place the markers and percentages (avoiding the bodies of figures and the labels already placed. In the follow camera, those within 60 pixels of the followed player shift sideways by 0.8 m or are hidden),
// then the names of key people, then the number tags, and last the other names (on a collision try one step higher, then below the number, and if none works hide it). Any name outside the safe area is hidden
const placed = [], bodies = [], _q = [0, 0], _q2 = [0, 0], _q3 = [0, 0], _cand = V3();
// Candidate positions of a name (the sprite centre), in order, above the number, one step higher, below the number, two steps higher, left of the number, right of the number
const NAME_C = [[0.5, -0.65], [1.2, 0.5], [-0.2, 0.5], [0.5, -1.75], [0.5, 1.65], [0.5, -2.85], [0.5, 2.75], [1.2, 1.65], [-0.2, 1.65]];   // beside his own head before stacking up, so two names in a crowd do not read as one column over another player's number   // the last three, lower down, for two named players close together near the top edge of the safe area
const NAME_UP = [[0.5, -1.75], [0.2, -1.75], [0.8, -1.75], [-0.3, -0.9], [1.3, -0.9], [0.5, -2.85], [-0.3, -2.0], [1.3, -2.0], [0.5, -3.95], [-0.3, -3.1], [1.3, -3.1], [0.5, -5.05]];   // a step above his own number, nudged sideways, or set beside it on a slanted stem   // in the play a name stands a step above its own number, on a stem, nudged sideways when two would meet
const NAME_FAR = [[0.5, -3.95], [0.5, -5.05], [0.5, -6.15], [0.5, -7.25]];   // three to six steps up, tried only by a key name with no place clear of the number tags among NAME_C
// When a name is pushed one or two steps above the number, a thin vertical line connects it back to the number, or it would be read as the name of the person beside
const stemTex = (() => { const [c, g] = canvas(4, 4); g.fillStyle = '#fff'; g.fillRect(0, 0, 4, 4); return ctex(c); })();
function placeStem(F, gapPx, halfTag, Hc) {
  if (!F.stem) { F.stem = new THREE.Sprite(new THREE.SpriteMaterial({ map: stemTex, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: false, toneMapped: false, fog: false })); F.stem.renderOrder = 19; ui.add(F.stem); }
  const f = 1 / Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2), k = 2 / (Hc * f);
  F.stem.scale.set(1.5 * k, gapPx * k, 1); F.stem.center.set(0.5, -halfTag / gapPx); F.stem.position.copy(F.tagPos); F.stem.visible = true; F.stem.material.rotation = 0;
}
// a stem slanted from his number to the near lower corner of a name set beside it (q the number's centre, t the corner, in canvas pixels)
function placeLeader(F, qx, qy, tx, ty, halfTag, Hc) {
  const dx = tx - qx, dy = qy - ty, gap = Math.hypot(dx, dy) - halfTag;
  if (gap <= 6) { if (F.stem) F.stem.visible = false; return; }
  placeStem(F, gap, halfTag, Hc); F.stem.material.rotation = Math.atan2(-dx, dy);
}
let uiRects = null;
const uiHit = r => !!uiRects && uiRects.some(u => r[0] < u[2] && r[2] > u[0] && r[1] < u[3] && r[3] > u[1]);   // the page's controls on the picture (the end frame's view switch)
function placeLabels(extra) {
  uiRects = extra.uiRects || null;
  const Wc = renderer.domElement.clientWidth || 800, Hc = renderer.domElement.clientHeight || 600;
  const safe = extra.safe && extra.safe.w > 0 && extra.safe.h > 0 ? extra.safe : { x: 0, y: 0, w: Wc, h: Hc };
  placed.length = 0; bodies.length = 0;
  // The distance of the number tag from the head is set in world coordinates and floats very high when close to the camera, so it is pulled in a little when near
  for (const F of figures.values()) { if (!F.grp.visible) continue; const dc = camera.position.distanceTo(F.tagPos); F.tagPos.y -= 0.27 * (1 - clamp(dc / 22, 0, 1)); F.tag.position.copy(F.tagPos); if (F.name) F.name.position.copy(F.tagPos); }
  const proj = (p, out) => { _pr.copy(p).project(camera); if (_pr.z > 1 || _pr.z < -1) return false; out[0] = (_pr.x + 1) / 2 * Wc; out[1] = (1 - _pr.y) / 2 * Hc; return true; };
  const rectOf = (sp, rec, ax, ay) => [ax - sp.center.x * rec.pw, ay - (1 - sp.center.y) * rec.ph, ax + (1 - sp.center.x) * rec.pw, ay + sp.center.y * rec.ph];
  const hit = (r, list) => { for (const o of list) if (r[0] < o[2] && r[2] > o[0] && r[1] < o[3] && r[3] > o[1]) return true; return false; };
  const inBox0 = (r, b) => r[0] >= b.x && r[1] >= b.y && r[2] <= b.x + b.w && r[3] <= b.y + b.h, inBox = (r, b) => inBox0(r, b) && !uiHit(r), inSafe = r => inBox(r, safe);
  const loose = extra.safeLoose && extra.safeLoose.w > 0 ? extra.safeLoose : null;
  const who = figures.get(selectedId != null ? selectedId : extra.passer);
  const nearWho = (camEff === 'close' || camEff === 'follow' || camEff === 'eyes') && who && who.grp.visible && proj(tmpA.copy(who.pos).setY(1.0), _q3) ? [_q3[0], _q3[1]] : null;
  // the players' bodies on screen (the fifth number is whose body it is), used by the marker labels and, softly, by the names
  _right.setFromMatrixColumn(camera.matrixWorld, 0); _right.y = 0; if (_right.lengthSq() < 1e-6) _right.set(1, 0, 0); _right.normalize();
  const bodyOnly = [];
  for (const F of figures.values()) {
    if (!F.grp.visible || !proj(F.pos, _q) || !proj(tmpA.copy(F.pos).setY(1.75), _q2)) continue;
    const hw = proj(tmpA.copy(F.pos).addScaledVector(_right, 0.28), _q3) ? Math.abs(_q3[0] - _q[0]) : 6;
    const bd = [Math.min(_q[0], _q2[0]) - hw, Math.min(_q[1], _q2[1]), Math.max(_q[0], _q2[0]) + hw, Math.max(_q[1], _q2[1]), F.pl.id];
    bodies.push(bd); bodyOnly.push(bd);
    if (ovLabels.length && F.tag.visible && proj(F.tagPos, _q)) bodies.push(rectOf(F.tag, F.tag.userData.rec, _q[0], _q[1]));
  }
  if (ovLabels.length) {
    // Each label tries its marker, then 0.8 m to either side (not a fixed label, which stays on its own marker), then one label height
    // above or below its marker. Two markers less than a metre apart seen from far away (the tool's and the planned spot) would
    // otherwise put one label on top of the other
    // further out, 1.6 m to either side and two label heights up or down, before a label settles on top of a number tag
    const OV_C = [[0, 0], [0.8, 0], [-0.8, 0], [0, -1.15], [0, 1.15], [1.6, 0], [-1.6, 0], [0.8, -1.15], [-0.8, -1.15], [0, -2.3], [0, 2.3]];
    for (const [k, L2] of ovLabels.entries()) {
      let best = null, fallback = null;
      const c0 = L2.c0 || (L2.c0 = L2.sp.center.clone());
      for (const [side, up] of OV_C) {
        if (L2.fixed && side) continue;
        _cand.copy(L2.base); if (side) _cand.addScaledVector(_right, side);
        if (!proj(_cand, _q)) continue;
        L2.sp.center.set(c0.x, c0.y + up);
        let r = rectOf(L2.sp, L2.rec, _q[0], _q[1]), cx = c0.x, cy = c0.y + up;
        // a label that would run over the edge of the safe area (under the timeline or the menu) is slid back inside it, by at most 60 px
        const m = 6, dx = Math.max(safe.x + m - r[0], 0) - Math.max(r[2] - safe.x - safe.w + m, 0), dy = Math.max(safe.y + m - r[1], 0) - Math.max(r[3] - safe.y - safe.h + m, 0);   // 6 px clear of the edge
        if (Math.abs(dx) > 60 || Math.abs(dy) > 60) continue;
        if (dx || dy) { r = [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy]; cx -= dx / L2.rec.pw; cy += dy / L2.rec.ph; }
        if (nearWho && Math.hypot(_q[0] - nearWho[0], _q[1] - nearWho[1]) < 60) continue;
        if (!fallback) fallback = { r, p: _cand.clone(), cx, cy };
        if (hit(r, bodies) || hit(r, placed)) continue;
        best = { r, p: _cand.clone(), cx, cy }; break;
      }
      const use = best || fallback;
      L2.sp.visible = !!use;
      // a label that found a free place is drawn above everything; one that has to sit on something is drawn above the number tags
      // (so "Tool" stays whole over a shirt number) but under the labels placed before it (a pass-line share never covers "Plan")
      L2.rect = use ? use.r : null;
      if (use) { L2.sp.position.copy(use.p); L2.sp.center.set(use.cx, use.cy); L2.sp.renderOrder = best ? 22.6 : 21.9 - 0.01 * Math.min(k, 80); placed.push(use.r); }   // of two that overlap, the one placed first (a marker before a share) is on top
    }
  }
  for (const k of ovKeep) if (proj(k.p, _q) && proj(tmpA.copy(k.p).addScaledVector(_right.setFromMatrixColumn(camera.matrixWorld, 0), k.r), _q2)) { const rr = Math.max(14, Math.hypot(_q2[0] - _q[0], _q2[1] - _q[1])); placed.push([_q[0] - rr, _q[1] - rr * 0.8, _q[0] + rr, _q[1] + rr * 0.8]); }
  const names = [];
  for (const F of figures.values()) {
    if (F.stem) F.stem.visible = false;
    if (F.name && F.name.visible) names.push(F);
    F.tagRect = null;
    if (F.tag.visible && proj(F.tagPos, _q)) { F.tagRect = rectOf(F.tag, F.tag.userData.rec, _q[0], _q[1]); if (uiHit(F.tagRect)) { F.tag.visible = false; F.tagRect = null; } else placed.push(F.tagRect); }   // kept for the headless name checks too; a tag under the page's own controls is hidden
    else if (F.tag.visible) F.tag.visible = false;
  }
  names.sort((a, b) => (b.nameKey ? 1 : 0) - (a.nameKey ? 1 : 0));
  const tagList = []; for (const F2 of figures.values()) if (F2.tagRect) tagList.push([F2.tagRect, F2]);
  const tagRects = tagList.map(x => x[0]), ovRects = ovLabels.filter(L2 => L2.sp.visible && L2.rect).map(L2 => L2.rect);
  // a name keeps 12 px (9 px up and down) clear of every other man's number tag, so it reads with its own number and not with a neighbour's (A. Kuen over 30 beside 17);
  // the name check flags 10 px and 8 px, so a name that settles a pixel or two differently between runs still passes
  const nearOtherTag = (r, F) => tagList.some(([t2, F2]) => F2 !== F && r[0] - 12 < t2[2] && r[2] + 12 > t2[0] && r[1] - 9 < t2[3] && r[3] + 9 > t2[1]);
  const namesPlaced = [];   // the rectangles of names already placed, so two key names never land on each other
  // a name's stem (straight up from his number) or slanted leader (to the name's near lower corner) passes no other man's number tag, no
  // name and no label, and no name is set across a stem drawn before it; else the line reads as someone else's (H. Steele's stem behind 35)
  const stemsPlaced = [];
  const segHit = (a, b, rects) => { const n = Math.max(2, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2)); for (let i = 0; i <= n; i++) { const x = a[0] + (b[0] - a[0]) * i / n, y = a[1] + (b[1] - a[1]) * i / n; if (rects.some(o => x > o[0] - 1 && x < o[2] + 1 && y > o[1] - 1 && y < o[3] + 1)) return true; } return false; };
  const leadOf = (c, r, halfTag, ph) => { const gap = -c[1] * ph - halfTag;
    if (c[0] >= 0.15 && c[0] <= 0.85) return gap > 6 ? [[_q[0], _q[1] - halfTag], [_q[0], r[3]]] : null;
    if (c[0] < 0 || c[0] > 1) { const tx = c[0] < 0 ? r[0] : r[2], ty = r[3], d = Math.hypot(tx - _q[0], ty - _q[1]) || 1; return d - halfTag > 6 ? [[_q[0] + (tx - _q[0]) / d * halfTag, _q[1] + (ty - _q[1]) / d * halfTag], [tx, ty]] : null; }
    return null; };
  for (const F of names) {
    const sp = F.name, rec = sp.userData.rec;
    F.leadSeg = null;
    if (!proj(F.tagPos, _q)) { sp.visible = false; continue; }
    const halfT = F.tag.userData.rec.ph / 2, otherRects = tagList.filter(x => x[1] !== F).map(x => x[0]);
    const lineClear = (c, r, rp) => { const ld = leadOf(c, r, halfT, rec.ph); return !(ld && segHit(ld[0], ld[1], otherRects.concat(namesPlaced, ovRects))) && !stemsPlaced.some(sg => segHit(sg[0], sg[1], [rp])); };
    let chosen = null, first = null, clearOfNames = null, clearOfTags = null;
    for (const c of (extra.play ? NAME_UP : NAME_C)) {   // in the play every name stands on its own number, on a stem when it climbs, never beside it over a neighbour
      sp.center.set(c[0], c[1]); const r = rectOf(sp, rec, _q[0], _q[1]);
      if (!inBox(r, loose || safe)) continue;   // in the play a name may use the strip kept clear above the framing, which is there for the names and numbers
      const m = extra.play ? 4 : 2, rp = [r[0] - m, r[1] - Math.max(3, m), r[2] + m, r[3] + Math.max(3, m)];   // air round it, 4 px in the play, so no name touches another name or a number tag
      if (!first) first = { c, r };
      if (extra.play) { const ov = [...placed, ...tagRects].reduce((a, q) => a + Math.max(0, Math.min(rp[2], q[2]) - Math.max(rp[0], q[0])) * Math.max(0, Math.min(rp[3], q[3]) - Math.max(rp[1], q[1])), 0); if (!first.ov || ov < first.ov.a) first.ov = { a: ov, c, r }; }
      if (!clearOfNames && !hit(rp, namesPlaced)) clearOfNames = { c, r };
      const lc = lineClear(c, r, rp);
      if (!clearOfTags && lc && !hit(rp, tagRects) && !hit(rp, ovRects) && !hit(rp, namesPlaced) && !nearOtherTag(r, F)) clearOfTags = { c, r };   // clear of every number tag, label and name, though it may cover a body or a marker on the grass
      if (!lc || hit(rp, placed) || nearOtherTag(r, F) || bodyOnly.some(o => o[4] !== F.pl.id && rp[0] < o[2] && rp[2] > o[0] && rp[1] < o[3] && rp[3] > o[1])) continue;   // not on a number tag, a label, or another player's body (N. Walker's name on Z. Machach)
      chosen = { c, r }; break;
    }
    if (!chosen && F.nameKey && !clearOfNames && loose) for (const c of (extra.play ? NAME_UP : NAME_C)) {   // no free place inside the safe area: a key name may use the strip the play keeps clear above it (Z. Machach under N. Walker, the second moment's replay)
      sp.center.set(c[0], c[1]); const r = rectOf(sp, rec, _q[0], _q[1]);
      if (!inBox(r, loose) || hit([r[0] - 2, r[1] - 3, r[2] + 2, r[3] + 3], namesPlaced)) continue;
      clearOfNames = { c, r }; break;
    }
    if (!chosen && F.nameKey && !clearOfTags) for (const c of NAME_FAR) {   // in a knot of number tags (J. Hollman among 2, 5, 98, 9 and 4) a key name climbs higher on a longer stem, as long as the stem itself passes clear of the other tags
      sp.center.set(c[0], c[1]); const r = rectOf(sp, rec, _q[0], _q[1]), rp = [r[0] - 2, r[1] - 3, r[2] + 2, r[3] + 3];
      if (!inBox(r, loose || safe) || hit(rp, tagRects) || hit(rp, ovRects) || hit(rp, namesPlaced) || nearOtherTag(r, F)) continue;
      const top = F.tagRect ? F.tagRect[1] : _q[1], stem = [_q[0] - 3, r[3], _q[0] + 3, top];
      if (tagList.some(([t2, F2]) => F2 !== F && hit(stem, [t2])) || hit(stem, ovRects) || hit(stem, namesPlaced)) continue;
      clearOfTags = { c, r }; break;
    }
    if (!chosen && F.nameKey) chosen = extra.play && first && first.ov ? (clearOfTags || { c: first.ov.c, r: first.ov.r }) : clearOfTags || clearOfNames || first;   // in the play, failing a free place, the place that touches least   // the names of key people are not hidden; on a collision they may cover a number tag, but not another name (the passer 2 m from the lit defender, 2011166 8_709)
    if (!chosen) { sp.visible = false; continue; }
    sp.center.set(chosen.c[0], chosen.c[1]); placed.push(chosen.r); namesPlaced.push(chosen.r); F.nameRect = chosen.r;
    F.leadSeg = leadOf(chosen.c, chosen.r, halfT, rec.ph); if (F.leadSeg) stemsPlaced.push(F.leadSeg);
    const halfTag = F.tag.userData.rec.ph / 2, gap = -chosen.c[1] * rec.ph - halfTag;
    if (chosen.c[0] >= 0.15 && chosen.c[0] <= 0.85 && gap > 6) placeStem(F, gap, halfTag, Hc);
    else if (chosen.c[0] < 0 || chosen.c[0] > 1) placeLeader(F, _q[0], _q[1], chosen.c[0] < 0 ? chosen.r[0] : chosen.r[2], chosen.r[3], halfTag, Hc);   // beside his number, the stem slants to the name's near corner
  }
}
function cameraFootprint() {
  if (camMode === 'tactical') return null;
  const out = [];
  for (const [nx, ny] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
    const ray = new THREE.Raycaster(); ray.setFromCamera(new THREE.Vector2(nx, ny), camera);
    const t = -ray.ray.origin.y / ray.ray.direction.y;
    if (!(t > 0) || t > 400) return null;
    const p = ray.ray.origin.clone().addScaledVector(ray.ray.direction, t);
    out.push(V(p.x, -p.z));
  }
  return out;
}

// ===== Picking =====
// No raycast against the skinned meshes (it would need per-vertex deformation and a bounding sphere that is always updated). Each person is one segment from foot to eye, and a ray within 0.34 m of the segment counts as a hit, taking the nearest
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(), _rp = V3(), _rq = V3(); let down = null;
renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
// Under any camera, dragging or the wheel directly enters the free camera from the current picture, with no need to choose it from a menu first. The OrbitControls listeners are in the bubbling phase, and here it is opened first in the capture phase
function enterFree() {
  if (camMode === 'free') return;
  camMode = 'free'; camEff = 'free'; controls.enabled = true; camera.up.set(0, 1, 0); if (window.ACUP.syncCam) window.ACUP.syncCam('free');
}
let orbitArmed = false;
// in the play the picture is a replay, not a camera to steer, so a click there only skips ahead (window.ACUP.playClick) and dragging or the wheel do not take the camera
const inPlay = () => !!(window.__acup && window.__acup.st.play);
// Dragging a defender in 3D. At the moment of the pass a press on a defender (his body or his number tag) moves him
// over the grass instead of turning the camera; the page does the rest as on the board (window.ACUP.drag3d: the same rules, then the
// attack's reply). This listener is registered before the one that arms the orbit, and stops it, so the camera stays where it was
let drag3d = null;
function pickFigure(e) {
  const r = renderer.domElement.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  mouse.set(px / r.width * 2 - 1, -(py / r.height) * 2 + 1); ray.setFromCamera(mouse, camera);
  let id = null, bd = Infinity;
  for (const F of figures.values()) {
    if (!F.grp.visible) continue;
    const d2 = ray.ray.distanceSqToSegment(tmpA.copy(F.pos).setY(0.05), F.eye, _rp, _rq);
    if (d2 < 0.42 * 0.42) { const t = _rp.distanceTo(ray.ray.origin); if (t < bd) { bd = t; id = F.pl.id; } }
  }
  if (id != null) return id;
  for (const F of figures.values()) {   // the number tag above his head counts too
    if (!F.grp.visible || !F.tag.visible) continue;
    _pr.copy(F.tag.position).project(camera); if (_pr.z > 1) continue;
    const tx = (_pr.x + 1) / 2 * r.width, ty = (1 - _pr.y) / 2 * r.height, rec = F.tag.userData.rec;
    const cx = tx + (0.5 - F.tag.center.x) * rec.pw, cy = ty + (F.tag.center.y - 0.5) * rec.ph;   // the tag's middle on screen (as rectOf in placeLabels)
    if (Math.abs(px - cx) <= rec.pw / 2 + 3 && Math.abs(py - cy) <= rec.ph / 2 + 3) return F.pl.id;
  }
  return null;
}
function groundAt(e) {   // the point of the grass under the pointer, in the data frame
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); ray.setFromCamera(mouse, camera);
  const o = ray.ray.origin, d = ray.ray.direction; if (d.y > -1e-6) return null;
  const t = -o.y / d.y; return V(o.x + d.x * t, -(o.z + d.z * t));
}
// not in the first-person camera, where the grass runs to the horizon and a few pixels are ten metres
const draggable = id => { const A = window.__acup; if (!A || inPlay() || A.st.simple || !A.current || !A.current.atRelease || camEff === 'eyes') return false; const p = A.current.players.get(id); return !!(p && !p.att && !p.gk); };
renderer.domElement.addEventListener('pointerdown', e => {
  if (e.button !== 0 || !window.ACUP.drag3d) return;
  const id = pickFigure(e); if (id == null || !draggable(id) || !window.ACUP.drag3d('start', id)) return;
  drag3d = { id, x: e.clientX, y: e.clientY, moved: false }; down = null;
  e.stopImmediatePropagation(); e.preventDefault();
  try { renderer.domElement.setPointerCapture(e.pointerId); } catch (err) { /* not capturable */ }
}, { capture: true });
window.addEventListener('pointermove', e => {
  if (drag3d) {
    if (!drag3d.moved && Math.hypot(e.clientX - drag3d.x, e.clientY - drag3d.y) < 4) return;
    drag3d.moved = true; const g = groundAt(e); if (g) window.ACUP.drag3d('move', drag3d.id, g[0], g[1]); return;
  }
  if (e.buttons === 0 && e.target === renderer.domElement) { const id = pickFigure(e); renderer.domElement.style.cursor = id != null && draggable(id) ? 'move' : ''; }
}, true);
window.addEventListener('pointerup', () => { if (!drag3d) return; drag3d = null; window.ACUP.drag3d('end'); }, true);
renderer.domElement.addEventListener('pointerdown', () => { if (camMode === 'free' || inPlay()) return; controls.target.copy(look); controls.enabled = true; orbitArmed = true; }, { capture: true });
renderer.domElement.addEventListener('pointermove', e => { if (orbitArmed && down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) { orbitArmed = false; enterFree(); } });
window.addEventListener('pointerup', () => { if (orbitArmed) { orbitArmed = false; if (camMode !== 'free') controls.enabled = false; } });
renderer.domElement.addEventListener('wheel', () => { if (camMode !== 'free' && !inPlay()) { controls.target.copy(look); enterFree(); } }, { capture: true, passive: true });
renderer.domElement.addEventListener('pointerup', e => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
  if (inPlay()) { if (window.ACUP.playClick) window.ACUP.playClick(); return; }
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); ray.setFromCamera(mouse, camera);
  let id = null, bd = Infinity;
  for (const F of figures.values()) {
    if (!F.grp.visible) continue;
    const d2 = ray.ray.distanceSqToSegment(tmpA.copy(F.pos).setY(0.05), F.eye, _rp, _rq);
    if (d2 < 0.34 * 0.34) { const t = _rp.distanceTo(ray.ray.origin); if (t < bd) { bd = t; id = F.pl.id; } }
  }
  const cur = window.__acup.current, p = id != null ? cur.players.get(id) : null;
  window.__acup.st.sel = p && !p.att && !p.gk ? id : null;
  selectedId = window.__acup.st.sel != null ? window.__acup.st.sel : id;
  window.__acup.st.single = null; window.__acup.st.singleSetup = null; window.__acup.st.dirty = window.__acup.st.panelDirty = true; snap = true;
});

// ===== Render chain =====
// RenderPass, N8AO, the depth of field that blurs only the stands, bloom plus tone mapping plus colour grade plus vignette plus grain, SMAA.
// The depth of field does not use the pmndrs DepthOfFieldEffect, which blurs gradually by distance from the focus and would soften the pitch too. Here, by world coordinates, a pixel is judged to be more than 7 m outside the pitch, so players and graphics are always sharp
let composer = null, n8 = null, dofPass = null, standBlur = null, bloomFx = null, fxStep = 0, fxSamples = 0, fxNoDof = false;
function buildComposer() {
  if (!POST) return;
  const { PP, N8 } = POST;
  try {
    renderer.toneMapping = THREE.NoToneMapping;
    const dw = renderer.domElement.width || 2, dh = renderer.domElement.height || 2;
    const samples = Math.min(4, renderer.capabilities.maxSamples || 0);
    fxSamples = samples;
    if (!samples) throw new Error('no multisampling');   // without multisampling, the depth texture is attached to the input buffer, and a later pass that reads depth would form a feedback loop
    composer = new PP.EffectComposer(renderer, { frameBufferType: THREE.HalfFloatType, depthBuffer: true, stencilBuffer: false, multisampling: samples });
    composer.addPass(new PP.RenderPass(scene, camera));
    if (N8) {
      n8 = new N8.N8AOPostPass(scene, camera, dw, dh); n8.autoDetectTransparency = false;
      Object.assign(n8.configuration, { aoSamples: 12, denoiseSamples: 4, denoiseIterations: 1, denoiseRadius: 6, aoRadius: 0.9, distanceFalloff: 0.6, intensity: 2.6, halfRes: renderer.getPixelRatio() > 1.3, screenSpaceRadius: false });
      n8.configuration.color = new THREE.Color(0x020402);
      composer.addPass(n8);
    }
    class StandBlur extends PP.Effect {
      constructor() {
        super('StandBlur', `
uniform mat4 uInvVP; uniform vec2 uHalf; uniform float uMax;
void mainImage(const in vec4 inputColor, const in vec2 uv, const in float depth, out vec4 outputColor) {
  vec4 w = uInvVP * vec4(vec3(uv, depth) * 2.0 - 1.0, 1.0); vec3 P = w.xyz / w.w;
  vec2 q = abs(P.xz) - uHalf;
  float coc = depth >= 0.99999 ? 1.0 : smoothstep(0.0, 16.0, max(q.x, q.y));
  if (coc < 0.02 || uMax <= 0.0) { outputColor = inputColor; return; }
  vec3 sum = inputColor.rgb; float wsum = 1.0, near = (1.0 - depth) * 1.2;
  float a0 = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  for (int i = 1; i <= 22; i++) {
    float fi = float(i), r = sqrt(fi / 22.0) * coc * uMax, a = a0 + fi * 2.3999632; vec2 s = uv + vec2(cos(a), sin(a)) * r * texelSize;
    if (1.0 - readDepth(s) > near) continue;
    sum += texture2D(inputBuffer, s).rgb; wsum += 1.0;
  }
  outputColor = vec4(sum / wsum, inputColor.a);
}`, { attributes: PP.EffectAttribute.CONVOLUTION | PP.EffectAttribute.DEPTH, blendFunction: PP.BlendFunction.SRC, uniforms: new Map([['uInvVP', new THREE.Uniform(new THREE.Matrix4())], ['uHalf', new THREE.Uniform(new THREE.Vector2(60, 41))], ['uMax', new THREE.Uniform(0)]]) });
      }
    }
    standBlur = new StandBlur();
    dofPass = new PP.EffectPass(camera, standBlur); composer.addPass(dofPass);
    // The colour grade comes after tone mapping, and its input is linear. Darks are pressed slightly, green is desaturated slightly, the rest is unchanged, and magenta and white are unchanged
    const grade = new PP.Effect('TVGrade', `
void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
  vec3 c = inputColor.rgb;
  float greenish = smoothstep(0.0, 0.25, c.g - max(c.r, c.b) * 0.92), l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = mix(c, vec3(l), 0.10 * greenish);
  c = c * (1.0 + 0.05) - 0.0045;
  outputColor = vec4(max(c, vec3(0.0)), inputColor.a);
}`, { blendFunction: PP.BlendFunction.SRC });
    bloomFx = new PP.BloomEffect({ blendFunction: PP.BlendFunction.ADD, luminanceThreshold: 1.3, luminanceSmoothing: 0.25, intensity: 0.42, mipmapBlur: true, radius: 0.62, levels: 6 });
    const tone = new PP.ToneMappingEffect({ mode: PP.ToneMappingMode.NEUTRAL });
    const vig = new PP.VignetteEffect({ offset: 0.42, darkness: 0.36 });
    const grain = new PP.NoiseEffect({ premultiply: true, blendFunction: PP.BlendFunction.ADD }); grain.blendMode.opacity.value = 0.05;
    composer.addPass(new PP.EffectPass(camera, bloomFx, tone, grade, vig, grain));
    const smaa = new PP.SMAAEffect({ preset: PP.SMAAPreset.HIGH, edgeDetectionMode: PP.EdgeDetectionMode.COLOR }); smaa.edgeDetectionMaterial.edgeDetectionThreshold = 0.04;
    composer.addPass(new PP.EffectPass(camera, smaa));
    if (!FX_FORCE && window.matchMedia && window.matchMedia('(max-width: 980px)').matches) { fxNoDof = true; dofPass.enabled = false; }
  } catch (e) {
    console.warn('postprocessing setup failed, plain rendering', e && e.message);
    composer = null; renderer.toneMapping = THREE.NeutralToneMapping; renderer.autoClear = true;
  }
}
// Downgrade order. 1 caps the pixel ratio at 1.25 (not visible on Retina screens), 2 turns off depth of field, 3 lowers multisampling to 2, 4 and 5 reduce the resolution further
const FX_LAST = 5;
function setFxStep(n) {
  fxStep = n;
  if (dofPass) dofPass.enabled = n < 2 && !fxNoDof;
  if (composer) { const ms = n >= 3 ? Math.min(2, fxSamples) : fxSamples; if (composer.multisampling !== ms) composer.multisampling = ms; }
  prLimit = n >= 1 ? 1.25 : 1.6; prScale = n >= 5 ? 0.7 : n >= 4 ? 0.85 : 1;
  if (renderer.getPixelRatio() !== wantedPR()) applySize(true);
  resetFrameWatch();
}
// Quality guard. It only watches while a clip plays. When paused the picture does not move, and a hitch from clicking a button to change the panel does not count. Dropped frames are judged by this screen's own refresh period, and a frame longer than 1.5 periods means a refresh was missed.
// It checks once every second. If the missed frames exceed 6% twice in a row, or the rate stays below 38 frames, it steps down one level. The period is the shorter interval in this second (the quarter quantile), and the historical minimum is recorded, so on a 100 Hz screen alternating 10 and 20 ms counts as dropping frames.
// Another program briefly taking resources can also trigger a step down, so after 20 seconds without drops it steps back up one level. If it drops again within 15 seconds of stepping up, the wait next time doubles, so it does not flip back and forth
const FW = { buf: [], sum: 0, per: 0, bad: 0, skip: 30, good: 0, need: 20, upAt: -1e9 };
function resetFrameWatch(forgetPeriod) { FW.buf.length = 0; FW.sum = 0; FW.bad = 0; FW.skip = 30; if (forgetPeriod) FW.per = 0; }
function watchFrameTime(dtMs) {
  if (FX_FORCE || !composer) return;
  if (!window.ACUP.state.playing) { FW.buf.length = 0; FW.sum = 0; FW.skip = Math.max(FW.skip, 5); return; }
  if (FW.skip > 0) { FW.skip--; return; }                                            // the few frames just after pressing play or just after a quality change are rebuilding buffers
  if (dtMs > 400) { FW.buf.length = 0; FW.sum = 0; FW.skip = 10; return; }           // coming back from another tab
  FW.buf.push(dtMs); FW.sum += dtMs; if (FW.sum < 1000 || FW.buf.length < 30) return;
  const so = FW.buf.slice().sort((a, b) => a - b), q = so[so.length >> 2];
  FW.per = FW.per ? Math.min(FW.per, q) : q;
  const lim = FW.per * 1.5, share = so.filter(x => x > lim).length / so.length; FW.buf.length = 0; FW.sum = 0;
  if (share > 0.06 || FW.per > 26) { FW.good = 0; if (++FW.bad >= 2 && fxStep < FX_LAST) { if (performance.now() - FW.upAt < 15000) FW.need = Math.min(FW.need * 2, 320); setFxStep(fxStep + 1); } }
  else { FW.bad = 0; if (fxStep > 0 && ++FW.good >= FW.need) { FW.good = 0; FW.upAt = performance.now(); setFxStep(fxStep - 1); } }
}
// A material is compiled only when first seen, which causes a hitch while a clip plays, so everything is compiled ahead of time when the match is changed. The input buffer put into the composite chain and the one for drawing the interface use two different sets of output settings
function warmShaders() {
  try {
    if (composer) renderer.setRenderTarget(composer.inputBuffer);
    renderer.compile(scene, camera);
    renderer.setRenderTarget(null);
    renderer.compile(ui, camera);
  } catch (e) { renderer.setRenderTarget(null); console.warn('shader warm-up failed', e && e.message); }
}
const _invVP = new THREE.Matrix4();
function paint(dt) {
  if (composer) {
    try {
      if (standBlur && dofPass.enabled) {
        _invVP.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
        standBlur.uniforms.get('uInvVP').value.copy(_invVP);
        standBlur.uniforms.get('uHalf').value.set(L / 2 + 7, W / 2 + 7);
        standBlur.uniforms.get('uMax').value = (camEff === 'tactical' ? 5 : camEff === 'broadcast' ? 5.5 : camEff === 'eyes' ? 3 : camEff === 'close' || camEff === 'follow' ? 8 : 4) * renderer.getPixelRatio();
      }
      composer.render(dt);
    } catch (e) {
      console.warn('postprocessing failed, plain rendering', e && e.message);
      composer = null; renderer.toneMapping = THREE.NeutralToneMapping; renderer.autoClear = true; for (const m of allMaterials()) m.needsUpdate = true;
      renderer.setRenderTarget(null); renderer.render(scene, camera);
    }
  } else { renderer.autoClear = true; renderer.setRenderTarget(null); renderer.render(scene, camera); }
  renderer.autoClear = false; renderer.setRenderTarget(null); renderer.render(ui, camera);
}
function allMaterials() { const s = new Set(); scene.traverse(o => { if (o.material) for (const m of [].concat(o.material)) s.add(m); }); return s; }

// Set the canvas size by the current window and screen. When the quality guard changes the resolution midway, the camera does not jump
function applySize(keepCam) {
  const w = view.clientWidth, h = view.clientHeight; if (!(w > 0 && h > 0)) return;
  const pr = wantedPR(); if (renderer.getPixelRatio() !== pr) renderer.setPixelRatio(pr);
  if (composer) composer.setSize(w, h, false); else renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix(); fitAllLabels(); turf.key = ''; if (!keepCam) snap = true;
}
// ===== Public interface =====
const api = {
  setHighlights(mag, alarm) { MAG = mag; ALARM = alarm; },
  setMatch(m, pitch, s) {
    const sameMatch = M && M.id === m.id;
    M = m; S = s; V = window.ACUP.V;
    buildPitch(pitch);
    if (!sameMatch) { buildPlayers(); if (boardCanvases[0]) { drawBoard(boardCanvases[0][0], boardCanvases[0][1]); boardCanvases[0][2].needsUpdate = true; } }
    clearOverlays(); ovSig = ''; selectedId = null; snap = true; lastRenderT = 0; turf.key = '';
    if (!sameMatch) { warmShaders(); resetFrameWatch(); }
  },
  setCamera(m) {
    camMode = m; controls.enabled = m === 'free';
    fovNow = FOV[m] || 24; camera.fov = fovNow; camera.near = m === 'eyes' ? NEAR_EYES : NEAR0; camera.updateProjectionMatrix(); fitAllLabels(); snap = true; turf.key = '';
    if (m === 'free') { camEff = 'free'; const bp = ball.visible ? ball.position : new THREE.Vector3(); camera.up.set(0, 1, 0); camera.position.set(bp.x - 26 * Math.sign(S || 1), 20, bp.z + 36); look.copy(bp); controls.target.copy(bp); camera.lookAt(bp); }
  },
  select(id) { selectedId = id; snap = true; },
  resize() { applySize(false); },
  render(cur, ov, extra) {
    if (!M) return;
    S = window.ACUP.state.pass.rec.sgn; phoneUI = !!extra.phone;
    const now = performance.now(), dtMs = lastRenderT ? now - lastRenderT : 16, dt = Math.max(0, Math.min(0.1, dtMs / 1000)); lastRenderT = now;
    watchFrameTime(dtMs);
    placePlayers(cur, extra, dt);
    buildOverlays(ov, cur, extra);
    pcMesh.visible = !!extra.pc; if (extra.pc) updatePC(extra.pc);
    updateCamera(cur, extra, dt);
    updateTurf(extra, dt);
    refitLabels();
    placeLabels(extra);
    renderShadows(figures.get(selectedId != null ? selectedId : extra.passer));
    paint(dt);
  },
  cameraFootprint,
  // position of a data-frame point on the page, used for walkthroughs
  screenOf(x, y, h = 0) { const v = W3(x, y, h).project(camera), r = renderer.domElement.getBoundingClientRect(); return [(v.x + 1) / 2 * r.width, (1 - v.y) / 2 * r.height]; },
  kitColours: () => null,
  // internal state of the figures, used for headless browser walkthroughs
  fxStep: () => fxStep,
  debugFigures: () => ({ figures, BODY, ball, camera, controls, JI, GW, renderer, place: placePlayers }),
  // the framing points of the last frame on screen and the camera's field of view, for headless checks of the play's shots
  frameState() { const Wc = renderer.domElement.clientWidth, Hc = renderer.domElement.clientHeight; const dv = camera.getWorldDirection(new THREE.Vector3()); return { w: Wc, h: Hc, fov: camera.fov, eff: camEff, az: +(Math.atan2(dv.x, -dv.z) * 180 / Math.PI).toFixed(1), last: lastFrame, pts: focusPts.map(p => { const v = p.clone().project(camera); return [(v.x + 1) / 2 * Wc, (1 - v.y) / 2 * Hc]; }) }; },
  // the names on screen, for headless checks: each player's name tag (visible, its rectangle in canvas pixels) and the overlay labels
  nameState() {
    const Wc = renderer.domElement.clientWidth, Hc = renderer.domElement.clientHeight, out = [];
    for (const F of figures.values()) if (F.name) out.push({ id: F.pl.id, text: F.pl.name, visible: !!(F.name.visible && F.grp.visible), rect: F.name.visible ? F.nameRect || null : null });
    for (const L2 of ovLabels) out.push({ id: null, text: L2.sp.userData.rec ? L2.sp.userData.rec.text : null, visible: !!L2.sp.visible, rect: L2.sp.visible ? L2.rect || null : null });
    const tags = []; for (const F of figures.values()) if (F.tag && F.tag.visible && F.tagRect) tags.push({ id: F.pl.id, rect: F.tagRect });
    const stems = []; for (const F of figures.values()) if (F.name && F.name.visible && F.grp.visible && F.leadSeg) stems.push({ id: F.pl.id, seg: F.leadSeg });
    return { w: Wc, h: Hc, labels: out, tags, stems };
  },
  screenPos(id) {
    const F = figures.get(id); if (!F || !F.grp.visible) return null;
    const v = F.pos.clone().add(new THREE.Vector3(0, 1.0, 0)).project(camera), r = renderer.domElement.getBoundingClientRect();
    return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height];
  },
};
buildComposer();
api.resize();
window.addEventListener('resize', api.resize);
if (window.ResizeObserver) new ResizeObserver(() => { if (view.clientWidth > 0) api.resize(); }).observe(view);
// When the window is dragged to another screen the CSS size may stay the same, and neither of the two above responds, so the resolution change is listened to separately. The refresh periods of the two screens also differ, so it is measured again
(function watchScreen() { try { window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`).addEventListener('change', () => { resetFrameWatch(true); api.resize(); watchScreen(); }, { once: true }); } catch (e) { } })();
// After the fonts arrive, all canvas text (labels, numbers, LED boards, big number on the grass) is redrawn once
if (document.fonts && document.fonts.load) {
  Promise.all(['600 13px "Barlow Semi Condensed"', '700 13px "Barlow Semi Condensed"', '900 64px "Big Shoulders Display"', '800 64px "Big Shoulders Display"'].map(f => document.fonts.load(f))).then(() => document.fonts.ready).then(() => {
    turf.str = null; ovSig = '';
    for (const [c, g, t] of boardCanvases) { drawBoard(c, g); t.needsUpdate = true; }
    if (!M) return;
    for (const F of figures.values()) { dropLabel(F.name); F.name = null; if (BODY && F.U) { const old = F.numTex; F.numTex = numberTexture(F.kit, F.pl.number); F.U.uNumTex.value = F.numTex; old.dispose(); } }
    buildTags();
  }).catch(() => {});
}
window.ACUP.register3d(api);
})();
