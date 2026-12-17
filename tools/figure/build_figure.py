"""
build_figure.py, turn a CC0 human model into a GLB for the players and write it as assets/figure_glb.js
============================
Reads Superhero_Male from the Quaternius Universal Base Characters (CC0) and does the following, in order.
  1. Bends the fingers into a relaxed half fist, merges the finger weights into the palm, and reduces the bones from 65 to 22.
  2. Reduces the muscle (arms, chest, neck and thighs slimmed), pulls the legs towards the midline, narrows the pelvis, smooths the face several times into a head shape without facial features, and drops the eyes, eyebrows, skin colour map and normal map.
  3. Smooths the muscle detail off the jersey and shorts, then expands them along the normal by region, with cuffs and trouser hems turned out, so that they look like cloth and not body paint.
  4. Lowers the arms from a T shape to an A shape and uses that as the bind pose (the linear skinning deformation at the shoulder is halved, so the shoulder does not collapse). The T-shape coordinates stay in the _BIND attribute, for the shader to split regions by coordinate.
  5. Reduces faces by quadric error, about 7400 triangles for the main model and about 800 triangles for the shadow proxy.
  6. Reads the four loops Idle, Walk, Jog and Sprint of the Universal Animation Library, computes world coordinates by forward kinematics, converts them to the bone lengths of this model along the limb directions, and stores them as a position table of 29 joints (millimetres, int16, base64). The forward lean of the trunk is limited to a reasonable range, the vertical bounce is reduced, and the stance phase is lengthened in time (this run cycle is the exaggerated one of a game, with too long a flight phase). It also computes the stride length of each loop and the speed that corresponds to a real stride frequency.
Input  the Standard zip from https://quaternius.com/packs/universalbasecharacters.html (CC0) and the Universal Animation Library Standard mannequin GLB (CC0); neither is distributed with the repository
Output  web/assets/figure_glb.js (window.ACUP_FIGURE_GLB = base64); it also prints the size, the triangle count of each mesh and the stride length of each motion

Usage
  python -I tools/figure/build_figure.py <body zip> <animation GLB> [output js path]
"""
import base64, heapq, json, os, struct, sys, zipfile
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
z = zipfile.ZipFile(sys.argv[1])
UAL_PATH = sys.argv[2]
OUT_PATH = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, '..', '..', 'web', 'assets', 'figure_glb.js')
ROOT = 'Universal Base Characters[Standard]/'
CT = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class G:
    def __init__(s, path):
        s.g = json.loads(z.read(ROOT + path)); s.buf = z.read(ROOT + os.path.dirname(path) + '/' + s.g['buffers'][0]['uri'])

    def acc(s, i):
        a = s.g['accessors'][i]; bv = s.g['bufferViews'][a['bufferView']]; off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        n = NC[a['type']]; dt = np.dtype(CT[a['componentType']]); st = bv.get('byteStride', n * dt.itemsize)
        if st == n * dt.itemsize: out = np.frombuffer(s.buf, dt, a['count'] * n, off).reshape(a['count'], n)
        else: out = np.stack([np.frombuffer(s.buf, dt, n, off + k * st) for k in range(a['count'])])
        if a.get('normalized'): out = out / {5121: 255., 5123: 65535.}.get(a['componentType'], 1.)
        return out.astype(float) if a['componentType'] == 5126 or a.get('normalized') else out

    def mesh(s, name=None, idx=None):
        m = [x for x in s.g['meshes'] if x['name'] == name][0] if name else s.g['meshes'][idx]; pr = m['primitives'][0]; at = pr['attributes']
        return dict(X=s.acc(at['POSITION']).copy(), N=s.acc(at['NORMAL']).copy(), UV=s.acc(at['TEXCOORD_0']).copy(), J=s.acc(at['JOINTS_0']).astype(int).copy(), W=s.acc(at['WEIGHTS_0']).copy(), I=s.acc(pr['indices']).astype(int).ravel().copy())

    def joints(s):
        sk = s.g['skins'][0]; names = [s.g['nodes'][j]['name'] for j in sk['joints']]; ibm = s.acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        return names, np.linalg.inv(ibm)


A = G('Base Characters/Godot - UE/Superhero_Male_FullBody.gltf')
names, B = A.joints(); idx = {n: i for i, n in enumerate(names)}
body = A.mesh('Sphere.005_Retopology.004')
# ---------- Step 1  bend the fingers, then merge them into the palm ----------
def rot(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis); c, s = np.cos(ang), np.sin(ang); x, y, zz = axis
    R = np.array([[c + x * x * (1 - c), x * y * (1 - c) - zz * s, x * zz * (1 - c) + y * s], [y * x * (1 - c) + zz * s, c + y * y * (1 - c), y * zz * (1 - c) - x * s], [zz * x * (1 - c) - y * s, zz * y * (1 - c) + x * s, c + zz * zz * (1 - c)]])
    M = np.eye(4); M[:3, :3] = R; return M
parent = {}
for i, n in enumerate(A.g['nodes']):
    for c in n.get('children', []): parent[c] = i
jidx = A.g['skins'][0]['joints']; node2j = {nd: j for j, nd in enumerate(jidx)}
par = [node2j.get(parent.get(nd, -1), -1) for nd in jidx]
skin = [np.eye(4) for _ in names]      # transform of each bone from the bind pose to the bent pose, in bind coordinates
order = sorted(range(len(names)), key=lambda j: (lambda f: f(f, j))(lambda f, k: 0 if par[k] < 0 else 1 + f(f, par[k])))
for j in order:
    n = names[j]; M = skin[par[j]].copy() if par[j] >= 0 else np.eye(4)
    fingers = ['index', 'middle', 'ring', 'pinky', 'thumb']
    if any(n.startswith(f) for f in fingers) and 'leaf' not in n:
        side = 1 if n.endswith('_l') else -1; pivot = B[j][:3, 3]; thumb = n.startswith('thumb'); seg = int(n.split('_')[1])
        ang = np.radians({1: 58, 2: 78, 3: 58}[seg] * (0.6 if thumb else 1.0)); axis = (0, 0, -side) if not thumb else (0.2, -1.0 * side * 0.2, -side)
        R = rot(axis, ang); T = np.eye(4); T[:3, 3] = pivot; Ti = np.eye(4); Ti[:3, 3] = -pivot; M = M @ T @ R @ Ti
    skin[j] = M
def bake(m):
    n = len(m['X']); H = np.c_[m['X'], np.ones(n)]; X = np.zeros((n, 3)); NN = np.zeros((n, 3))
    for k in range(4):
        S = np.stack([skin[j] for j in m['J'][:, k]]); w = m['W'][:, k, None]
        X += w * np.einsum('nij,nj->ni', S, H)[:, :3]; NN += w * np.einsum('nij,nj->ni', S[:, :3, :3], m['N'])
    m['X'] = X; m['N'] = NN / np.maximum(1e-9, np.linalg.norm(NN, axis=1, keepdims=True))
bake(body)
# thumb towards the palm, not sticking out
for _sd in 'lr':
    _tj = [i for i, n in enumerate(names) if n.startswith('thumb') and n.endswith('_' + _sd)]; _tw = np.isin(body['J'], _tj).astype(float); _tw = (_tw * body['W']).sum(1)[:, None]
    _pv = B[idx['thumb_01_' + _sd]][:3, 3]; _hc = B[idx['hand_' + _sd]][:3, 3] + np.array([0.06 if _sd == 'l' else -0.06, -0.01, 0.0])
    body['X'] = body['X'] + _tw * ((_hc + 0.42 * (body['X'] - _pv)) - body['X'])

KEEP = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head', 'clavicle_l', 'clavicle_r', 'upperarm_l', 'upperarm_r', 'lowerarm_l', 'lowerarm_r', 'hand_l', 'hand_r', 'thigh_l', 'thigh_r', 'calf_l', 'calf_r', 'foot_l', 'foot_r', 'ball_l', 'ball_r']
kidx = {n: i for i, n in enumerate(KEEP)}
def remap_name(n):
    if n in kidx: return kidx[n]
    if n == 'root': return kidx['pelvis']
    if n.endswith('_l') and any(n.startswith(f) for f in ['index', 'middle', 'ring', 'pinky', 'thumb']): return kidx['hand_l']
    if n.endswith('_r') and any(n.startswith(f) for f in ['index', 'middle', 'ring', 'pinky', 'thumb']): return kidx['hand_r']
    if n == 'ball_leaf_l': return kidx['ball_l']
    if n == 'ball_leaf_r': return kidx['ball_r']
    raise KeyError(n)
remap = np.array([remap_name(n) for n in names])
def remap_weights(m):
    n = len(m['X']); W = np.zeros((n, len(KEEP)))
    for k in range(4): np.add.at(W, (np.arange(n), remap[m['J'][:, k]]), m['W'][:, k])
    return W            # full weights of each vertex over the 22 bones, used during processing and reduced to 4 at the end
body['WW'] = remap_weights(body)
rest = {n: B[idx[n]][:3, 3].copy() for n in KEEP}
tips = {'upperarm_l': 'lowerarm_l', 'upperarm_r': 'lowerarm_r', 'lowerarm_l': 'hand_l', 'lowerarm_r': 'hand_r', 'thigh_l': 'calf_l', 'thigh_r': 'calf_r', 'calf_l': 'foot_l', 'calf_r': 'foot_r', 'neck_01': 'Head'}

# ---------- welding; smoothing and normals both need connectivity computed by position ----------
def weld(X, tol=1e-5):
    key = np.round(X / tol).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); return first, inv.ravel()
_, wid = weld(body['X'])
def weld_adjacency(wid, I):
    n = wid.max() + 1; adj = [set() for _ in range(n)]
    for t in range(0, len(I), 3):
        a, b, c = wid[I[t:t + 3]]
        adj[a] |= {b, c}; adj[b] |= {a, c}; adj[c] |= {a, b}
    return adj
adj = weld_adjacency(wid, body['I'])
def smooth_field(F, mask, iters, lam=0.55, mu=-0.53):
    # Taubin smoothing, moves only welded vertices with mask>0; mask is a strength from 0 to 1; the first dimension of F is the welded vertices
    F = F.copy(); nb = [np.fromiter(a, int) for a in adj]
    for it in range(iters * 2):
        k = lam if it % 2 == 0 else mu
        L = np.stack([F[nb[i]].mean(0) - F[i] if len(nb[i]) else 0 * F[i] for i in range(len(F))])
        F += (k * mask)[:, None] * L
    return F
def smoothstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def recalc_normals(X, I, wid):
    n = wid.max() + 1; NN = np.zeros((n, 3)); a, b, c = I[0::3], I[1::3], I[2::3]; f = np.cross(X[b] - X[a], X[c] - X[a])
    for v in (a, b, c): np.add.at(NN, wid[v], f)
    NN /= np.maximum(1e-12, np.linalg.norm(NN, axis=1, keepdims=True)); return NN[wid]

# ---------- Step 2  reduce muscle, from superhero to athlete proportions ----------
X = body['X'].copy(); W = body['WW']
def closest_on_seg(p, a, b):
    d = b - a; t = np.clip((p - a) @ d / (d @ d), -0.25, 1.25); return a + t[:, None] * d
slim = {'upperarm_l': .82, 'upperarm_r': .82, 'lowerarm_l': .86, 'lowerarm_r': .86, 'thigh_l': .84, 'thigh_r': .84, 'calf_l': .88, 'calf_r': .88, 'neck_01': .90}
Y = X.copy()
for bn, k in slim.items():
    c = closest_on_seg(X, rest[bn], rest[tips[bn]]); Y += W[:, kidx[bn]][:, None] * ((c + k * (X - c)) - X)
for bn, (kx, kz) in {'spine_03': (.90, .86), 'spine_02': (.90, .88), 'spine_01': (.92, .84), 'pelvis': (.90, .88), 'clavicle_l': (.90, .86), 'clavicle_r': (.90, .86)}.items():
    c = np.array([0, 0, rest['spine_02'][2]]); f = X.copy(); f[:, 0] = kx * X[:, 0]; f[:, 2] = c[2] + kz * (X[:, 2] - c[2])
    Y += W[:, kidx[bn]][:, None] * (f - X)
# lower the trapezius; the shoulders and neck of the superhero are too high
trap = smoothstep(1.44, 1.56, X[:, 1]) * smoothstep(0.26, 0.09, np.abs(X[:, 0])) * (W[:, kidx['spine_03']] + W[:, kidx['clavicle_l']] + W[:, kidx['clavicle_r']] + 0.6 * W[:, kidx['neck_01']])
Y[:, 1] -= 0.016 * trap
# make the hands a little smaller; they look big as a half fist
for bn in ['hand_l', 'hand_r']:
    hcw = rest[bn]; Y += W[:, kidx[bn]][:, None] * (hcw + 0.84 * (X - hcw) - X)
# make the head slightly smaller; an athlete's head is about one eighth of body height
HEAD_K = 0.97
hc = rest['Head']; hw = W[:, kidx['Head']][:, None]; Y += hw * (hc + HEAD_K * (X - hc) - X)
# pull the legs towards the midline; the hips of this model are wider than a real person's, and with shorts on they look like wide hips
LEG_IN = 0.026
for sd, sg in (('l', 1.0), ('r', -1.0)):
    wl = sum(W[:, kidx[b + '_' + sd]] for b in ['thigh', 'calf', 'foot', 'ball'])
    Y[:, 0] -= sg * LEG_IN * wl
    for b in ['thigh', 'calf', 'foot', 'ball']: rest[b + '_' + sd][0] -= sg * LEG_IN
X = Y

# pull the face onto an ellipsoid head shape and smooth it several times, keeping only the broad shape of nose and chin and no facial features. Do not make the jaw too pointed; a pointed chin on a face without features looks most like a mannequin
_wn0 = wid.max() + 1; _first0 = np.zeros(_wn0, int); _first0[wid] = np.arange(len(wid))
_hc = np.array([0.0, 1.692, -0.006]); _d = X - _hc; _dy = _d[:, 1]
_rx = 0.083 - 0.007 * smoothstep(-0.02, -0.11, _dy); _ry = np.where(_dy > 0, 0.122, 0.106); _rz = np.where(_d[:, 2] > 0, 0.100, 0.103)
_r = np.linalg.norm(_d, axis=1) + 1e-9; _u = _d / _r[:, None]; _R = 1.0 / np.sqrt((_u[:, 0] / _rx) ** 2 + (_u[:, 1] / _ry) ** 2 + (_u[:, 2] / _rz) ** 2)
_hm = smoothstep(0.5, 0.9, W[:, kidx['Head']]) * smoothstep(1.56, 1.6, X[:, 1]); _a = _hm * (1 - smoothstep(0.075, 0.09, np.abs(X[:, 0]))) * (0.4 + 0.3 * smoothstep(-0.02, 0.04, _d[:, 2]))
X = X + (_hc + _u * _R[:, None] - X) * _a[:, None]
_fm = smoothstep(0.35, 0.8, W[:, kidx['Head']])[_first0]
_Xw0 = smooth_field(X[_first0], _fm, 22, lam=0.6, mu=-0.57)
# flatten and thin the pelvis area; the shorts are loose and not skin tight
_y0 = X[_first0][:, 1]; _pm = smoothstep(0.74, 0.82, _y0) * smoothstep(1.1, 1.0, _y0) * smoothstep(0.2, 0.12, np.abs(X[_first0][:, 0]))
_Xw0[:, 2] += (-0.022 + 0.86 * (_Xw0[:, 2] + 0.022) - _Xw0[:, 2]) * _pm
_Xw0 = smooth_field(_Xw0, _pm, 26, lam=0.6, mu=-0.57)
# flatten the crotch separately; volume is not kept here, and the bulge must really be removed; the shorts cover this part, so leave no shape at all
_cm = smoothstep(0.73, 0.79, _y0) * smoothstep(1.02, 0.94, _y0) * smoothstep(0.17, 0.07, np.abs(X[_first0][:, 0]))
_Xw0 = smooth_field(_Xw0, _cm, 14, lam=0.6, mu=0.0)
X = _Xw0[wid]

# ---------- Step 3  cloth ----------
HEM = 0.985; SHORTS_HEM = 0.700; SLEEVE = 0.385; SOCK_TOP = 0.490; BOOT_TOP = 0.105
ax = np.abs(X[:, 0]); y = X[:, 1]
arm = smoothstep(0.26, 0.30, ax) * smoothstep(1.2, 1.3, y)
neck_dist = np.hypot(X[:, 0] / 0.10, (X[:, 2] + 0.03) / 0.105)
shirt = smoothstep(HEM - 0.01, HEM + 0.01, y) * smoothstep(SLEEVE + 0.012, SLEEVE - 0.012, ax) * (1 - smoothstep(1.47, 1.52, y) * smoothstep(1.35, 1.0, neck_dist))
shorts = smoothstep(SHORTS_HEM - 0.008, SHORTS_HEM + 0.008, y) * smoothstep(HEM + 0.02, HEM - 0.01, y) * (1 - arm)
sock = smoothstep(BOOT_TOP - 0.01, BOOT_TOP + 0.02, y) * smoothstep(SOCK_TOP + 0.01, SOCK_TOP - 0.01, y)
# flatten the muscle under the cloth; weights are split onto the welded vertices for the computation
wn = wid.max() + 1; first = np.zeros(wn, int); first[wid] = np.arange(len(wid))
Xw = X[first]
foot_area = smoothstep(BOOT_TOP + 0.03, BOOT_TOP - 0.02, y)
cloth_mask = np.clip(shirt[first] + shorts[first] + foot_area[first], 0, 1)
Xw = smooth_field(Xw, cloth_mask, 16)
# leave no pectoral or abdominal muscle under the jersey (a white jersey shows it most); flatten only the trunk and leave the arms
_tm = (shirt * smoothstep(0.30, 0.22, ax))[first] * smoothstep(1.02, 1.08, Xw[:, 1]) * smoothstep(1.5, 1.42, Xw[:, 1])
Xw = smooth_field(Xw, _tm, 30, lam=0.6, mu=-0.57)
X = Xw[wid]
Nv = recalc_normals(X, body['I'], wid)
# expansion, in metres. Expand the waist more so that the shirt hangs straight down from the chest; cuffs and trouser hems turned out
waist = smoothstep(1.32, 1.14, y) * smoothstep(HEM - 0.03, 1.02, y)
torso_only = (1 - arm)
d = shirt * (0.009 + 0.004 * waist * torso_only + 0.014 * arm * smoothstep(SLEEVE - 0.09, SLEEVE - 0.005, ax) + 0.002 * torso_only * smoothstep(1.05, HEM, y))
d += shorts * (0.008 + 0.010 * smoothstep(0.90, SHORTS_HEM + 0.01, y))
d += sock * 0.003
foot_box = smoothstep(BOOT_TOP + 0.02, BOOT_TOP - 0.01, y)
d += foot_box * 0.007
dw = np.zeros(wn); dw[wid] = d
X = X + Nv * dw[wid][:, None]
# raise the hair region by one layer along the normal, only on the top and back of the head; the boundary line is the same as in the shader of view3d.js (the hairline is high at the front and low at the back, and leaves the ears free at the sides)
def hairline(xx, zz):
    return 1.6 + 0.155 * smoothstep(-0.10, 0.09, zz) ** 1.6 + 0.05 * smoothstep(0.065, 0.085, np.abs(xx)) * smoothstep(-0.09, -0.04, zz) * smoothstep(0.03, -0.01, zz)
hair_mask = smoothstep(-0.006, 0.02, y - hairline(X[:, 0], X[:, 2])) * smoothstep(1.5, 1.56, y) * smoothstep(0.2, 0.7, W[:, kidx['Head']])
_hw = np.zeros(wn); _hw[wid] = hair_mask
X = X + Nv * (_hw[wid] * 0.011)[:, None]
body['XT'] = X.copy(); body['X'] = X; body['N'] = recalc_normals(X, body['I'], wid)
# even out the weights at the shoulder, so that the shoulder does not fold into a hard angle when the arms are lowered from the T shape
Wf = W[first].copy(); sd = np.minimum(np.linalg.norm(Xw - rest['upperarm_l'], axis=1), np.linalg.norm(Xw - rest['upperarm_r'], axis=1))
shoulder_mask = smoothstep(0.17, 0.07, sd) * smoothstep(0.86, 0.5, Wf[:, kidx['Head']] + Wf[:, kidx['neck_01']])
nb_ = [np.fromiter(a, int) for a in adj]
for _ in range(10):
    Lw = np.stack([Wf[nb_[i]].mean(0) - Wf[i] if len(nb_[i]) else 0 * Wf[i] for i in range(wn)])
    Wf += (0.6 * shoulder_mask)[:, None] * Lw
Wf = np.maximum(Wf, 0); Wf /= Wf.sum(1, keepdims=True); body['WW'] = Wf[wid]; W = body['WW']
print('bbox after shaping', X.min(0).round(3), X.max(0).round(3))

# ---------- lower the arms to an A shape as the bind pose ----------
# The larger the angle that linear skinning rotates, the more the shoulder collapses. From the T shape to hanging arms is close to 80 degrees; from the A shape it is only about 25 degrees. The T-shape coordinates used for the regions stay in XT
ARM_DOWN = np.radians(54)
rest_T = {n: rest[n].copy() for n in KEEP}
Tb = [np.eye(4) for _ in KEEP]
for sd, sg in (('l', 1.0), ('r', -1.0)):
    piv = rest['upperarm_' + sd]; Ta = np.eye(4); Ta[:3, 3] = piv; Tb_ = np.eye(4); Tb_[:3, 3] = -piv
    M = Ta @ rot((0, 0, -sg), ARM_DOWN) @ Tb_
    for b in ['upperarm', 'lowerarm', 'hand']: Tb[kidx[b + '_' + sd]] = M
    for b in ['lowerarm', 'hand']: rest[b + '_' + sd] = (M @ np.append(rest[b + '_' + sd], 1.0))[:3]
_S = np.stack(Tb); _H = np.c_[X, np.ones(len(X))]
XA = np.einsum('nb,bnj->nj', W, np.einsum('bjk,nk->bnj', _S, _H))[:, :3]
# smooth the armpit once; skinning folds it too sharply
_sdw = np.minimum(np.linalg.norm(Xw - rest_T['upperarm_l'], axis=1), np.linalg.norm(Xw - rest_T['upperarm_r'], axis=1))
_am = smoothstep(0.16, 0.05, _sdw) * smoothstep(0.86, 0.5, Wf[:, kidx['Head']] + Wf[:, kidx['neck_01']])
XAw = smooth_field(XA[first], _am, 8, lam=0.5, mu=-0.48)
XA = XAw[wid]
body['X'] = XA; body['N'] = recalc_normals(XA, body['I'], wid)
print('A pose bbox', XA.min(0).round(3), XA.max(0).round(3))

# ---------- key points, used for retargeting at run time ----------
X = body['XT']
ear_mask = W[:, kidx['Head']] > 0.9
ear_verts = X[ear_mask]; earx = ear_verts[np.abs(ear_verts[:, 0]) > np.abs(ear_verts[:, 0]).max() - 0.006]
ear0 = np.array([0, earx[:, 1].mean(), earx[:, 2].mean()])
nosev = ear_verts[ear_verts[:, 2] > ear_verts[:, 2].max() - 0.004]; nose0 = np.array([0, nosev[:, 1].mean(), nosev[:, 2].mean()])
foot_mask = (W[:, kidx['foot_l']] + W[:, kidx['ball_l']]) > 0.5; fv = X[foot_mask]
heel0 = fv[fv[:, 2].argmin()]; toe0 = fv[fv[:, 2].argmax()]; sole0 = fv[:, 1].min()
points = dict(earMid=ear0.tolist(), nose=nose0.tolist(), heelZ=float(heel0[2]), toeZ=float(toe0[2]), soleY=float(sole0), hipMid=[0, rest['thigh_l'][1], rest['thigh_l'][2]], height=float(X[:, 1].max()))
print('points', {k: np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3) for k, v in points.items()})
print('rest shoulder', rest['upperarm_l'].round(3), 'neck', rest['neck_01'].round(3))

# ---------- Step 4  reduce faces ----------
def decimate(X, I, Wfull, target, lock_boundary=True, weight_pen=0.0008):
    # quadric error reduction; the vertices collapse onto a subset and the remaining vertex attributes are unchanged, so UVs and weights need no interpolation. Vertices on open edges (UV seams) are locked
    n = len(X); tris = [tuple(I[i:i + 3]) for i in range(0, len(I), 3)]; alive = [True] * len(tris)
    vt = [set() for _ in range(n)]
    for ti, t in enumerate(tris):
        for v in t: vt[v].add(ti)
    Q = np.zeros((n, 4, 4))
    def plane(t):
        a, b, c = X[list(t)]; nn = np.cross(b - a, c - a); l = np.linalg.norm(nn); 
        if l < 1e-14: return np.zeros(4), 0.
        nn = nn / l; return np.append(nn, -nn @ a), l * 0.5
    for t in tris:
        p, ar = plane(t); K = np.outer(p, p) * ar
        for v in t: Q[v] += K
    edge_count = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e = (min(a, b), max(a, b)); edge_count[e] = edge_count.get(e, 0) + 1
    locked = np.zeros(n, bool)
    if lock_boundary:
        for (a, b), c in edge_count.items():
            if c != 2: locked[a] = locked[b] = True
    def neighbours(v):
        s = set()
        for ti in vt[v]:
            s.update(tris[ti])
        s.discard(v); return s
    ver = np.zeros(n, int); heap = []
    def cost(a, b):       # collapse a onto b
        q = Q[a] + Q[b]; p = np.append(X[b], 1.); c = p @ q @ p
        return float(c) + weight_pen * float(np.abs(Wfull[a] - Wfull[b]).sum()) ** 2 * np.linalg.norm(X[a] - X[b]) ** 2 * 400
    def push(a, b):
        if locked[a] and locked[b]: return
        opts = []
        if not locked[a]: opts.append((cost(a, b), a, b))
        if not locked[b]: opts.append((cost(b, a), b, a))
        c, s, t = min(opts); heapq.heappush(heap, (c, s, t, ver[s], ver[t]))
    for (a, b) in edge_count: push(a, b)
    ntri = len(tris)
    while ntri > target and heap:
        c, s, t, vs, vtv = heapq.heappop(heap)
        if vs != ver[s] or vtv != ver[t] or locked[s]: continue
        if t not in neighbours(s): continue
        # connectivity condition; the common neighbours can only be the two vertices of the shared triangles
        shared = [ti for ti in vt[s] if t in tris[ti]]
        common = neighbours(s) & neighbours(t)
        if len(common) != len(shared): continue
        # flipped face check
        ok = True
        for ti in vt[s]:
            if ti in shared: continue
            tt = tris[ti]; a, b, c2 = X[list(tt)]; old = np.cross(b - a, c2 - a)
            nv = [X[t] if v == s else X[v] for v in tt]; new = np.cross(nv[1] - nv[0], nv[2] - nv[0])
            ln = np.linalg.norm(new)
            if ln < 1e-12 or old @ new <= 0.25 * np.linalg.norm(old) * ln: ok = False; break
        if not ok: continue
        for ti in shared:
            alive[ti] = False; ntri -= 1
            for v in tris[ti]: vt[v].discard(ti)
        for ti in list(vt[s]):
            tt = tris[ti]; tris[ti] = tuple(t if v == s else v for v in tt); vt[t].add(ti)
        vt[s] = set(); Q[t] += Q[s]; ver[t] += 1; ver[s] += 1
        for w in neighbours(t):
            ver[w] += 1
        for w in neighbours(t):
            push(w, t)
            for w2 in neighbours(w):
                if w2 != t and w2 < w: push(w2, w)
    out = np.array([v for ti, t in enumerate(tris) if alive[ti] for v in t])
    used, newi = np.unique(out, return_inverse=True)
    return used, newi.ravel()

Wfull = body['WW']
# there are no UVs any more; weld by position first, so seams need no locking and there are fewer vertices
fw, wid2 = weld(body['XT'])
Iw = wid2[body['I']]; Iw = Iw.reshape(-1, 3); Iw = Iw[(Iw[:, 0] != Iw[:, 1]) & (Iw[:, 1] != Iw[:, 2]) & (Iw[:, 0] != Iw[:, 2])].ravel()
used, Inew = decimate(body['X'][fw], Iw, Wfull[fw], target=7400, lock_boundary=False)
figure = dict(X=body['X'][fw][used], N=body['N'][fw][used], XT=body['XT'][fw][used], WW=Wfull[fw][used], I=Inew)
print('main tris', len(Inew) // 3, 'verts', len(used))

# shadow proxy; only the silhouette is needed, so weld by position, then reduce faces, without UVs
u2, I2 = decimate(body['X'][fw], Iw, Wfull[fw], target=800, lock_boundary=False, weight_pen=0.004)
shadow = dict(X=body['X'][fw][u2], WW=Wfull[fw][u2], I=I2)
print('shadow tris', len(I2) // 3, 'verts', len(u2))

# ---------- reduce the weights back to 4, u8 normalised ----------
def four(WW):
    o = np.argsort(-WW, axis=1)[:, :4]; w = np.take_along_axis(WW, o, axis=1); w = w / w.sum(1, keepdims=True)
    q = np.round(w * 255).astype(int); q[:, 0] += 255 - q.sum(1)
    return o.astype(np.uint8), q.astype(np.uint8)

# ---------- Step 5  motion, bake the four loops into a position table of 29 joints ----------
JN = ['nose', 'neck', 'lEye', 'rEye', 'lEar', 'rEar', 'lShoulder', 'rShoulder', 'lElbow', 'rElbow', 'lWrist', 'rWrist', 'lThumb', 'rThumb', 'lPinky', 'rPinky', 'midHip', 'lHip', 'rHip', 'lKnee', 'rKnee', 'lAnkle', 'rAnkle', 'lHeel', 'rHeel', 'lBigToe', 'rBigToe', 'lSmallToe', 'rSmallToe']
JI = {n: i for i, n in enumerate(JN)}
_b = open(UAL_PATH, 'rb').read(); _jl = struct.unpack('<I', _b[12:16])[0]
UG = G.__new__(G); UG.g = json.loads(_b[20:20 + _jl]); UG.buf = _b[20 + _jl + 8:]
un = UG.g['nodes']; upar = {c: i for i, n in enumerate(un) for c in n.get('children', [])}
_uj = UG.g['skins'][0]['joints']; uname = {un[j]['name']: j for j in _uj}
UB0 = dict(zip([un[j]['name'] for j in _uj], np.linalg.inv(UG.acc(UG.g['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1))))
def depth(i): return 0 if i not in upar else 1 + depth(upar[i])
uorder = sorted(range(len(un)), key=depth)
def q2m(q):
    x, y, zz, w = q; return np.array([[1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)], [2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)], [2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)]])
def channels(name):
    a = [x for x in UG.g['animations'] if x['name'] == name][0]; ch = {}
    for c in a['channels']:
        smp = a['samplers'][c['sampler']]; ch[(c['target']['node'], c['target']['path'])] = (UG.acc(smp['input']).ravel(), UG.acc(smp['output']))
    return ch, max(v[0][-1] for v in ch.values())
def samp(ch, node, path, t, default):
    if (node, path) not in ch: return np.array(default, float)
    ts, vs = ch[(node, path)]
    if t <= ts[0]: return vs[0]
    if t >= ts[-1]: return vs[-1]
    i = np.searchsorted(ts, t) - 1; f = (t - ts[i]) / (ts[i + 1] - ts[i]); a, b = vs[i], vs[i + 1]
    if path == 'rotation':
        if a @ b < 0: b = -b
        q = a + (b - a) * f; return q / np.linalg.norm(q)
    return a + (b - a) * f
def fk(ch, t):
    out = {}
    for i in uorder:
        n = un[i]; M = np.eye(4); M[:3, :3] = q2m(samp(ch, i, 'rotation', t, n.get('rotation', [0, 0, 0, 1]))) * samp(ch, i, 'scale', t, n.get('scale', [1, 1, 1]))[None, :]; M[:3, 3] = samp(ch, i, 'translation', t, n.get('translation', [0, 0, 0]))
        out[i] = out[upar[i]] @ M if i in upar else M
    return out
unit = lambda v: v / max(1e-9, np.linalg.norm(v))
_hm0 = np.array(points['hipMid']); _soleY = points['soleY']; _earx = 0.078
_L = dict(thigh=np.linalg.norm(rest_T['calf_l'] - rest_T['thigh_l']), calf=np.linalg.norm(rest_T['foot_l'] - rest_T['calf_l']), up=np.linalg.norm(rest_T['lowerarm_l'] - rest_T['upperarm_l']), fore=np.linalg.norm(rest_T['hand_l'] - rest_T['lowerarm_l']), trunk=np.linalg.norm(rest_T['neck_01'] - _hm0))
_uleg = np.linalg.norm(UB0['calf_l'][:3, 3] - UB0['thigh_l'][:3, 3]) + np.linalg.norm(UB0['foot_l'][:3, 3] - UB0['calf_l'][:3, 3]); _kleg = (_L['thigh'] + _L['calf']) / _uleg
UPPER = [JI[n] for n in JN if n not in ('midHip', 'lHip', 'rHip', 'lKnee', 'rKnee', 'lAnkle', 'rAnkle', 'lHeel', 'rHeel', 'lBigToe', 'rBigToe', 'lSmallToe', 'rSmallToe')]
HEADJ = [JI[n] for n in ('nose', 'lEye', 'rEye', 'lEar', 'rEar')]
LEGS = [JI[n] for n in ('lKnee', 'rKnee', 'lAnkle', 'rAnkle', 'lHeel', 'rHeel', 'lBigToe', 'rBigToe', 'lSmallToe', 'rSmallToe')]
def rot_x(P, c, a):
    # rotate by a about the x axis through point c; positive leans forward
    Q = P - c; ca, sa = np.cos(a), np.sin(a); y = Q[..., 1] * ca - Q[..., 2] * sa; zz = Q[..., 1] * sa + Q[..., 2] * ca; return np.stack([Q[..., 0], y, zz], -1) + c
FINE = 96
def two_bone(H, A, K0):
    # hip and ankle are given, the knee stays on its original side, and thigh and shank lengths are unchanged; when the ankle cannot be reached it is pulled towards the hip
    d = A - H; L = np.linalg.norm(d); Lm = (_L['thigh'] + _L['calf']) * 0.999
    if L > Lm: A = H + d * (Lm / L); d = A - H; L = Lm
    u = d / max(L, 1e-6); a = (_L['thigh'] ** 2 - _L['calf'] ** 2 + L * L) / (2 * L); h = np.sqrt(max(0.0, _L['thigh'] ** 2 - a * a))
    b = (K0 - H) - u * ((K0 - H) @ u); nb = np.linalg.norm(b); b = b / nb if nb > 1e-5 else unit(np.array([0, 0, 1.0]) - u * u[2])
    return H + u * a + b * h, A
def bake_clip(name, N, lean, head_tilt, lat=1.0, stance=None, bob=1.0, arm=1.0, cadence=None, hip_up=0.0):
    # stance is the share of the cycle in which one foot is on the ground. This run cycle is the exaggerated one of a game, with too long a flight phase and strong vertical bounce. The stance phase is lengthened in time and the vertical bounce is reduced, so that the stride frequency looks like a real person's
    ch, T = channels(name); M = FINE; J = np.zeros((M, 29, 3))
    for k in range(M):
        W_ = fk(ch, T * k / M); P = {nn: W_[uname[nn]][:3, 3] for nn in uname}; D = {nn: W_[uname[nn]][:3, :3] @ UB0[nn][:3, :3].T for nn in uname}
        hm = 0.5 * (P['thigh_l'] + P['thigh_r']) * _kleg; j = J[k]; j[JI['midHip']] = hm
        nk = hm + unit(P['neck_01'] - 0.5 * (P['thigh_l'] + P['thigh_r'])) * _L['trunk']; j[JI['neck']] = nk
        hd = nk + D['neck_01'] @ (rest_T['Head'] - rest_T['neck_01'])
        for nm, off in (('nose', np.array(points['nose'])), ('lEar', np.array(points['earMid']) + [_earx, 0, 0]), ('rEar', np.array(points['earMid']) - [_earx, 0, 0]), ('lEye', np.array(points['nose']) + [0.032, 0.03, -0.02]), ('rEye', np.array(points['nose']) + [-0.032, 0.03, -0.02])):
            j[JI[nm]] = hd + D['Head'] @ (off - rest_T['Head'])
        for sd, sg, S in (('l', 1.0, 'l'), ('r', -1.0, 'r')):
            cl = nk + D['spine_03'] @ (rest_T['clavicle_' + sd] - rest_T['neck_01'])
            sh = cl + D['clavicle_' + sd] @ (rest_T['upperarm_' + sd] - rest_T['clavicle_' + sd]); j[JI[S + 'Shoulder']] = sh
            el = sh + unit(P['lowerarm_' + sd] - P['upperarm_' + sd]) * _L['up']; j[JI[S + 'Elbow']] = el
            wr = el + unit(P['hand_' + sd] - P['lowerarm_' + sd]) * _L['fore']; j[JI[S + 'Wrist']] = wr
            j[JI[S + 'Thumb']] = wr + D['hand_' + sd] @ np.array([sg * 0.07, 0, 0.04]); j[JI[S + 'Pinky']] = wr + D['hand_' + sd] @ np.array([sg * 0.10, 0, -0.03])
            hp = hm + D['pelvis'] @ (rest_T['thigh_' + sd] - _hm0); j[JI[S + 'Hip']] = hp
            kn = hp + unit(P['calf_' + sd] - P['thigh_' + sd]) * _L['thigh']; j[JI[S + 'Knee']] = kn
            an = kn + unit(P['foot_' + sd] - P['calf_' + sd]) * _L['calf']; j[JI[S + 'Ankle']] = an
            f0 = rest_T['foot_' + sd]; b0 = rest_T['ball_' + sd]; ba = an + D['foot_' + sd] @ (b0 - f0)
            j[JI[S + 'Heel']] = an + D['foot_' + sd] @ (np.array([f0[0], _soleY, points['heelZ']]) - f0)
            j[JI[S + 'BigToe']] = ba + D['ball_' + sd] @ (np.array([b0[0] - sg * 0.025, _soleY, points['toeZ']]) - b0)
            j[JI[S + 'SmallToe']] = ba + D['ball_' + sd] @ (np.array([b0[0] + sg * 0.05, _soleY, points['toeZ'] - 0.04]) - b0)
    raw = J[:, JI['neck']] - J[:, JI['midHip']]; lean0 = np.arctan2(raw[:, 2], raw[:, 1]).mean()
    for k in range(M): J[k, UPPER] = rot_x(J[k, UPPER], J[k, JI['midHip']], lean - lean0)
    em = 0.5 * (J[:, JI['lEar']] + J[:, JI['rEar']]); hu = em - J[:, JI['neck']]; tilt0 = np.arctan2(hu[:, 2], hu[:, 1]).mean()
    for k in range(M): J[k, HEADJ] = rot_x(J[k, HEADJ], J[k, JI['neck']], head_tilt - tilt0)
    if arm != 1.0:
        for sd in 'lr':
            for k in range(M):
                sh = J[k, JI[sd + 'Shoulder']]; el = J[k, JI[sd + 'Elbow']]; tr = J[k, JI['neck']] - J[k, JI['midHip']]; t0 = np.arctan2(tr[2], tr[1])
                da = (arm - 1) * (np.arctan2((el - sh)[2], -(el - sh)[1]) + t0)   # swing angle of the upper arm relative to the trunk
                low = [JI[sd + 'Elbow'], JI[sd + 'Wrist'], JI[sd + 'Thumb'], JI[sd + 'Pinky']]
                J[k, low] = rot_x(J[k, low], sh, -da)
    if lat != 1.0:
        for sd in 'lr':
            hx = J[:, JI[sd + 'Hip'], 0]
            for nm in ('Knee', 'Ankle', 'Heel', 'BigToe', 'SmallToe'): J[:, JI[sd + nm], 0] = hx + (J[:, JI[sd + nm], 0] - hx) * lat
    # put the feet on the ground first, then reduce the vertical bounce of the body, and solve the knees again
    feet = [JI[n] for n in ('lHeel', 'rHeel', 'lBigToe', 'rBigToe')]
    J[:, :, 1] -= J[:, feet, 1].min()
    if bob != 1.0:
        hy = J[:, JI['midHip'], 1]; dy = (bob - 1) * (hy - hy.mean()) + hip_up; ub = UPPER + [JI['midHip'], JI['lHip'], JI['rHip']]
        J[:, ub, 1] += dy[:, None]
        for sd in 'lr':
            for k in range(M):
                A0 = J[k, JI[sd + 'Ankle']].copy(); K2, A2 = two_bone(J[k, JI[sd + 'Hip']], A0, J[k, JI[sd + 'Knee']]); J[k, JI[sd + 'Knee']] = K2
                J[k, [JI[sd + 'Ankle'], JI[sd + 'Heel'], JI[sd + 'BigToe'], JI[sd + 'SmallToe']]] += (A2 - A0)
    J[:, :, 0] -= J[:, JI['midHip'], 0].mean(); J[:, :, 2] -= J[:, JI['midHip'], 2].mean()
    def window(sd):
        # the stance interval of this foot (start and length on the loop, in cycles)
        y = np.minimum(J[:, JI[sd + 'Heel'], 1], J[:, JI[sd + 'BigToe'], 1]); on = y < y.min() + 0.05
        if on.all() or not on.any(): return None
        st = np.where(on & ~np.roll(on, 1))[0]; best = None
        for a in st:
            n = 0
            while on[(a + n) % M]: n += 1
            if best is None or n > best[1]: best = (a, n)
        return best
    # lengthen the stance interval in time, up to the share given by stance
    if stance is not None:
        wl, wr_ = window('l'), window('r'); cl = (wl[0] + wl[1] / 2) / M; w0 = (wl[1] + wr_[1]) / 2 / M; cr = cl + 0.5
        kn0 = np.array([cl - w0 / 2, cl + w0 / 2, cr - w0 / 2, cr + w0 / 2, cl - w0 / 2 + 1]); kn1 = np.array([cl - stance / 2, cl + stance / 2, cr - stance / 2, cr + stance / 2, cl - stance / 2 + 1])
        new = (np.arange(M) / M - kn1[0]) % 1.0 + kn1[0]; old = np.interp(new, kn1, kn0)
        xo = (old * M) % M; i0 = np.floor(xo).astype(int) % M; i1 = (i0 + 1) % M; f = (xo - np.floor(xo))[:, None, None]
        J = J[i0] * (1 - f) + J[i1] * f
    # put the phase zero at the moment the left foot is farthest forward, shared by the four loops
    if name != 'Idle_Loop': J = np.roll(J, -int(np.argmax(J[:, JI['lAnkle'], 2])), axis=0)
    # stride length, the distance one foot moves backwards relative to the body during stance divided by the stance interval
    Ds = []; ws = []
    for sd in 'lr':
        w = window(sd)
        if w and w[1] >= 3:
            zc = 0.5 * (J[:, JI[sd + 'Heel'], 2] + J[:, JI[sd + 'BigToe'], 2]); a, n = w; Ds.append(float((zc[(a + 1) % M] - zc[(a + n - 2) % M]) / ((n - 3) / M) if n > 3 else 0.0)); ws.append(n / M)
    Dc = float(np.mean(Ds)) if Ds and name != 'Idle_Loop' else 0.0
    J = J[::M // N][:N]
    v = Dc * cadence if cadence else Dc / T
    print(name, 'T', round(T, 3), 'raw lean', round(float(lean0), 3), 'stride D', round(Dc, 3), 'speed', round(v, 2), 'stance', np.round(ws, 2), 'hip y', round(float(J[:, JI['midHip'], 1].min()), 3), round(float(J[:, JI['midHip'], 1].max()), 3), 'foot x', round(float(J[:, JI['lAnkle'], 0].mean()), 3), 'max fwd', round(float(J[:, JI['lBigToe'], 2].max()), 3), 'tilt deg', round(float(lean * 57.3), 1))
    assert np.abs(J).max() < 30
    d = np.round(J * 1000).astype('<i2')
    return dict(n=N, T=float(T), D=Dc, v=v, b64=base64.b64encode(d.tobytes()).decode('ascii'))
clips = dict(idle=bake_clip('Idle_Loop', 16, 0.02, 0.03, lat=0.45), walk=bake_clip('Walk_Loop', 24, 0.04, 0.03, arm=0.85), jog=bake_clip('Jog_Fwd_Loop', 24, 0.12, 0.05, stance=0.33, bob=0.4, arm=0.85, cadence=1.5, hip_up=0.045), sprint=bake_clip('Sprint_Loop', 24, 0.2, 0.08, stance=0.24, bob=0.45, arm=0.85, cadence=2.05, hip_up=0.02))

# ---------- Step 6  write the GLB ----------
bin_parts = []; views = []; accessors = []; offset = 0
def add(data, ctype, typ, target=None, normalized=False, minmax=False):
    global offset
    raw = data.tobytes(); pad = (-offset) % 4; 
    if pad: bin_parts.append(b'\0' * pad); offset += pad
    v = dict(buffer=0, byteOffset=offset, byteLength=len(raw))
    if target: v['target'] = target
    views.append(v); bin_parts.append(raw); offset += len(raw)
    a = dict(bufferView=len(views) - 1, componentType=ctype, count=len(data), type=typ)
    if normalized: a['normalized'] = True
    if minmax: a['min'] = data.min(0).tolist(); a['max'] = data.max(0).tolist()
    accessors.append(a); return len(accessors) - 1
def prim(m, use_normal, mat=None):
    jj, ww = four(m['WW']); at = {'POSITION': add(m['X'].astype(np.float32), 5126, 'VEC3', 34962, minmax=True)}
    if use_normal: at['NORMAL'] = add(m['N'].astype(np.float32), 5126, 'VEC3', 34962)
    if 'XT' in m: at['_BIND'] = add(m['XT'].astype(np.float32), 5126, 'VEC3', 34962)
    at['JOINTS_0'] = add(jj, 5121, 'VEC4', 34962); at['WEIGHTS_0'] = add(ww, 5121, 'VEC4', 34962, normalized=True)
    p = dict(attributes=at, indices=add(m['I'].astype(np.uint16).reshape(-1, 1), 5123, 'SCALAR', 34963))
    if mat is not None: p['material'] = mat
    return p
meshes = [dict(name='figure', primitives=[prim(figure, True, mat=0)]), dict(name='shadow', primitives=[prim(shadow, False)])]
nodes = [dict(name=n, translation=rest[n].tolist()) for n in KEEP]
n0 = len(nodes)
for i, m in enumerate(meshes): nodes.append(dict(name=m['name'], mesh=i, skin=0))
ibm = add(np.stack([np.linalg.inv(np.array([[1, 0, 0, rest[n][0]], [0, 1, 0, rest[n][1]], [0, 0, 1, rest[n][2]], [0, 0, 0, 1]])).T.astype(np.float32).ravel() for n in KEEP]), 5126, 'MAT4')
gltf = dict(asset=dict(version='2.0', generator='acup build_figure', copyright='Quaternius, Universal Base Characters and Universal Animation Library, CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/); reshaped for this project'),
            scene=0, scenes=[dict(name='acup_root', nodes=list(range(len(nodes))), extras=dict(bones=KEEP, rest={n: rest[n].tolist() for n in KEEP}, points=points, clips=clips, cuts=dict(HEM=HEM, SHORTS_HEM=SHORTS_HEM, SLEEVE=SLEEVE, SOCK_TOP=SOCK_TOP, BOOT_TOP=BOOT_TOP)))],
            nodes=nodes, meshes=meshes, skins=[dict(joints=list(range(n0)), inverseBindMatrices=ibm)],
            materials=[dict(name='kit', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.85))], accessors=accessors, bufferViews=views)
bin_blob = b''.join(bin_parts); bin_blob += b'\0' * ((-len(bin_blob)) % 4); gltf['buffers'] = [dict(byteLength=len(bin_blob))]
js = json.dumps(gltf, separators=(',', ':')).encode('utf8'); js += b' ' * ((-len(js)) % 4)
glb = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_blob)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(bin_blob), 0x004E4942) + bin_blob
b64 = base64.b64encode(glb).decode('ascii')
head = ("/*\nfigure_glb.js, the player body model and its four running cycles as a base64 GLB, assigned to the global ACUP_FIGURE_GLB\n============================\n"
        "Source  Quaternius, Superhero Male from Universal Base Characters and Idle, Walk, Jog, Sprint from Universal Animation Library, all CC0 1.0 (public domain dedication, https://creativecommons.org/publicdomain/zero/1.0/, https://quaternius.com/packs/universalbasecharacters.html, https://quaternius.com/packs/universalanimationlibrary.html).\n"
        "Processing  fingers bent into a half fist and merged into the palm, muscles reduced, face smoothed to a featureless head, cloth areas smoothed and pushed out, arms bound in an A pose, faces reduced; the motions are converted to this model's bone lengths and stored as a table of 29 joint positions.\n"
        "Input  none (data file)\nOutput  window.ACUP_FIGURE_GLB\nUsage  loaded by view3d.js through a dynamically added script tag\n*/\n")
open(OUT_PATH, 'w', encoding='utf8').write(head + 'window.ACUP_FIGURE_GLB = "' + b64 + '";\n')
print('GLB bytes', len(glb), 'js bytes', os.path.getsize(OUT_PATH))
