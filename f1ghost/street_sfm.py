"""Builds the 3-D picture map of a circuit from single laps of a few cars. Steps, each skipped when its file exists:

extract   a picture every 2.5 m, 1400 recognisable points each (GPU)
match     the same points in neighbouring pictures and in the other cars' pictures at the same place (GPU)
clean     drops matches that break a physical rule: a point below the horizon is on the road or nearer, so it must move outwards at least
          as fast as the road does. Blurred asphalt and tunnel walls otherwise match in a pattern that looks like pure turning
relative  turning and direction of travel between two pictures
solve     all headings at once, then all positions at once, with the distance driven from the speed channel. Step-by-step
          reconstruction does not work here: driving straight on, its scale drifts away
adjust    points and cameras together (bundle adjustment), five rounds from coarse to fine, focal length solved for each car
build     metres, the feed's frame, reference line, road surface (``street_map.build``)
"""
import os
import sqlite3
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from . import street_map, visual

N, PITCH, HORIZON, F0, HEIGHT = 1400, .35, 108.0, 700.0, 1.035
MAX_ID = 2147483647


class Laps:
    """The chosen laps: ``laps`` = ["HAM31", ...], first one is the main lap (reference line). ``circuit`` gives time, place and video."""

    def __init__(self, circuit, laps, work):
        self.c, self.names, self.work = circuit, list(laps), work
        work.mkdir(parents=True, exist_ok=True)
        self.L = circuit.length
        self.offset, self.anchor, self.camera = {}, {}, (F0, 640.5, 359.7, 0.)
        self.trust = (5., 3., 1., 6.)                   # how well the road's line is believed: along, sideways, up (m), direction (degrees)
        self.lens, self.thin = {}, False                # own lens of a lap's camera; leave out points seen in two pictures only
        self.known = circuit.facts["map"].get("lens") == "known"    # the cameras are the same in every race: then their lenses are given, not solved again
        if self.known:
            from .street import LENSES
            self.lens = {n: tuple(LENSES[circuit.top.get(n[:3], 0)]) for n in laps}
        self.back, self.horizon, self.pitch = False, HORIZON, PITCH             # looking back?
        self.start, self.near = {}, {}                  # {picture: (R, centre)} where to begin; {picture: m along, across, up} how sure that is (``street_backmap``)
        self.piece = None                               # function place -> number of the piece of the map: pictures of two pieces are never compared

    def rough(self):
        """{picture name: rough place, m from the line} for all pictures."""
        out = {}
        for n in self.names:
            s, f = np.load(self.work / f"{n}.s.npy"), np.load(self.work / f"{n}.f.npy")
            u = s - (int(n[3:]) - 1) * self.L
            x, y = self.offset.get(n, ([0], [0]))
            for i in range(len(u)):
                out[f"{n}/{i:05d}_{f[i]}"] = float(u[i] + np.interp(u[i], x, y))
        return out


def extract(q, log=print):
    todo = [n for n in q.names if not (q.work / f"{n}.f.npy").exists()]
    if not todo:
        return
    net = visual.Points(N)
    for n in todo:
        c, k, t0 = n[:3], int(n[3:]), time.time()
        a, b = q.c.lap(c, k)
        first = int(q.c.frame(c, a - 1.0))
        count = int((b - a + 2.0) * q.c.fps)
        t = q.c.time(c, first + np.arange(count))
        s = q.c.place(c, t)
        keep, last, gap = np.zeros(count, bool), -1e9, 2.5 if n == q.names[0] else 5.0
        for i in range(count):
            if s[i] - last >= gap:
                keep[i], last = True, s[i]
        out, buf = [], []
        for i, g in enumerate(visual.pictures(q.c.video / f"{c}.mp4", first, count)):
            if keep[i]:
                buf.append(g.copy())
            if len(buf) == 16 or (i == count - 1 and buf):
                out.append([v.cpu().numpy() for v in net(np.array(buf))])
                buf = []
        kp, de, sc = (np.concatenate([o[j] for o in out]) for j in range(3))
        m = len(kp)
        np.savez(q.work / f"{n}.npz", kp=kp.astype(np.float32), de=de, sc=sc, s=s[keep][:m], frame=(first + np.flatnonzero(keep))[:m])
        np.save(q.work / f"{n}.s.npy", s[keep][:m])
        np.save(q.work / f"{n}.f.npy", (first + np.flatnonzero(keep))[:m])
        log(f"{n}: {m} pictures, {time.time() - t0:.0f} s", flush=True)


def match(q, log=print, batch=24):
    import pycolmap
    import torch
    path = q.work / "clean.db"
    if path.exists() and (q.work / "pairs.txt").exists():
        return
    L, X = q.L, {}
    for n in q.names:
        with np.load(q.work / f"{n}.npz") as z:
            X[n] = {k: z[k] for k in z}
        X[n]["u"] = X[n]["s"] - (int(n[3:]) - 1) * L
    near = lambda u, s: int(np.argmin(np.abs((u - s + L / 2) % L - L / 2)))  # noqa: E731
    pairs = set()
    for a, n in enumerate(q.names):
        m = len(X[n]["u"])
        pairs |= {(n, i, n, i + d) for d in ((1, 2, 3, 5, 8) if a == 0 else (1, 2, 4)) for i in range(m - d)}
        for b in range(a):
            o = q.names[b]
            pairs |= {(o, near(X[o]["u"], s + e), n, i) for i, s in enumerate(X[n]["u"]) for e in ((-10, -5, 0, 5, 10) if b == 0 else (-6, 6))}
    n = q.names[0]
    pairs |= {(n, near(X[n]["u"], s - L), n, i) for i, s in enumerate(X[n]["u"]) if s > L - 60 and near(X[n]["u"], s - L) < i - 50}
    pairs = sorted(pairs)
    if q.piece is not None:
        P = {n: q.piece(X[n]["u"]) for n in q.names}
        pairs = [(a, i, b, j) for a, i, b, j in pairs if P[a][i] == P[b][j]]
    S, ids = q.rough(), {}
    path.unlink(missing_ok=True)
    db = pycolmap.Database.open(str(path))
    for n in q.names:
        cam = db.write_camera(pycolmap.Camera(model="SIMPLE_RADIAL", width=visual.W, height=visual.H, params=[F0, 640.5, 359.7, 0.], has_prior_focal_length=True))
        for i, f in enumerate(X[n]["frame"]):
            ids[n, i] = db.write_image(pycolmap.Image(name=f"{n}/{i:05d}_{f}", camera_id=cam))
            db.write_keypoints(ids[n, i], (X[n]["kp"][i] + .5).astype(np.float32))
    net, G, t0, kept, listed = visual.Matcher(size=getattr(q, "seen", (visual.ROWS, visual.W))), {n: {k: torch.from_numpy(X[n][k]) for k in ("kp", "de", "sc")} for n in q.names}, time.time(), [0, 0], []
    name = lambda n, i: f"{n}/{i:05d}_{X[n]['frame'][i]}"  # noqa: E731
    for k in range(0, len(pairs), batch):
        P = pairs[k:k + batch]
        take = lambda key, e: torch.stack([G[p[e]][key][p[e + 1]] for p in P]).cuda(non_blocking=True)  # noqa: E731, B023
        r = net(take("kp", 0), take("de", 0), take("sc", 0), take("kp", 2), take("de", 2), take("sc", 2))[0].cpu().numpy()
        for (a, i, b, j), m in zip(P, r):
            w = np.flatnonzero(m >= 0)
            w2 = m[w]
            x, y = X[a]["kp"][i][w, 1], X[b]["kp"][j][w2, 1]
            ahead = (S[name(b, j)] - S[name(a, i)] + L / 2) % L - L / 2
            ok = (X[a]["sc"][i][w] > .01) & (X[b]["sc"][j][w2] > .01) & (plausible(y, x, ahead, a == b, q.horizon) if q.back else plausible(x, y, ahead, a == b, q.horizon))
            kept[0] += len(w)
            kept[1] += ok.sum()
            if ok.sum() >= 18:
                db.write_matches(ids[a, i], ids[b, j], np.column_stack([w, w2])[ok].astype(np.uint32))
                listed.append(f"{name(a, i)} {name(b, j)}")
    db.close()
    (q.work / "pairs.txt").write_text("\n".join(listed))
    log(f"{len(listed)} of {len(pairs)} pairs, {kept[1] / kept[0]:.0%} of the matches kept, {time.time() - t0:.0f} s", flush=True)
    if q.start:                                         # ``street_patch.guide`` checks the pairs, from better starts
        return
    o = pycolmap.TwoViewGeometryOptions()
    o.ransac.max_error, o.ransac.max_num_trials, o.min_num_inliers = 2.0, 1000, 15
    pycolmap.verify_matches(str(path), str(q.work / "pairs.txt"), o)


def plausible(ya, yb, ahead, same, horizon=HORIZON):
    """Rows of the same points in two pictures, the second ``ahead`` metres further on: do they move outwards as they must?"""
    if ahead < 0:
        ya, yb = yb, ya
    ahead = abs(ahead)
    a, b = np.asarray(ya, float) - horizon, np.asarray(yb, float) - horizon
    d, share = (ahead, .45) if same else (max(ahead - 3, 0), .3)
    need = 1 + share * np.minimum(d * np.clip(a, 0, None) / (F0 * HEIGHT), 1.5)
    return (a <= 22) | (b > need * a)


def _relative(a):
    import poselib
    i, j, x, y = a
    cam = {"model": "SIMPLE_RADIAL", "width": visual.W, "height": visual.H, "params": [F0, 640.5, 359.7, 0.]}
    p, o = poselib.estimate_relative_pose(x, y, cam, cam, {"max_epipolar_error": 1.5, "max_iterations": 400, "min_iterations": 50}, {"loss_type": "CAUCHY"})
    return i, j, np.r_[p.R.ravel(), p.t, o["num_inliers"]]


def relative(q, workers=9):
    c = sqlite3.connect(q.work / "clean.db")
    K = {i: np.frombuffer(b, np.float32).reshape(-1, 2) for i, b in c.execute("select image_id,data from keypoints")}
    J = []
    for p, b in c.execute("select pair_id,data from two_view_geometries where rows>=15"):
        j = p % MAX_ID
        i, m = (p - j) // MAX_ID, np.frombuffer(b, np.uint32).reshape(-1, 2)
        J.append((i, j, K[i][m[:, 0]].astype(float), K[j][m[:, 1]].astype(float)))
    with Pool(workers) as pool:
        r = pool.map(_relative, J, chunksize=32)
    return np.array([x[0] for x in r]), np.array([x[1] for x in r]), np.array([x[2] for x in r])


def solve(q, log=print):
    """World-to-camera rotations and camera centres of all pictures, linear and robust."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from scipy.spatial.transform import Rotation as Ro
    if (q.work / "init.npz").exists():
        return
    line, L, S = q.c.line, q.L, q.rough()
    names = dict(sqlite3.connect(q.work / "clean.db").execute("select image_id,name from images"))
    ids = sorted(names)
    ix, nm = {k: a for a, k in enumerate(ids)}, [names[k] for k in ids]
    s, lap, n = np.array([S[x] for x in nm]), np.array([x.split("/")[0] for x in nm]), len(ids)
    P = lambda a: np.column_stack([np.interp(np.asarray(a) % L, np.arange(len(line) + 1) * L / len(line), np.r_[line[:, j], line[0, j]]) for j in range(3)])  # noqa: E731
    unit = lambda v: v / np.linalg.norm(v, axis=1)[:, None]  # noqa: E731
    f = unit(P(s + 4) - P(s - 4))
    l_ = unit(np.column_stack([-f[:, 1], f[:, 0], 0 * f[:, 0]]))
    u = np.cross(f, l_)
    e_, g_ = (-l_, f) if not q.back else (l_, -f)            # right of the picture, way it looks
    R0 = np.stack([e_, -(np.sin(q.pitch) * g_ + np.cos(q.pitch) * u), np.cos(q.pitch) * g_ - np.sin(q.pitch) * u], 1)
    fixed = {k: a for k, a in enumerate(q.anchor.get(x) for x in nm) if a is not None}        # pictures already placed in a finished map
    held = np.zeros(n, bool)
    held[list(fixed)] = True
    for k, (R_, _) in fixed.items():
        R0[k] = R_
    first = {k: q.start[x] for k, x in enumerate(nm) if x in q.start}
    for k, (R_, _) in first.items():
        R0[k] = R_
    sure = np.array([q.near.get(x, q.trust[:3]) for x in nm], float)
    firm = sure[:, 1] < .5
    if (q.work / "guide.npz").exists():
        i, j, v = (np.load(q.work / "guide.npz")[k] for k in "ijv")
    else:
        i, j, v = relative(q)
    i, j = np.array([ix[k] for k in i]), np.array([ix[k] for k in j])
    Rij, t, R = v[:, :9].reshape(-1, 3, 3), v[:, 9:12], R0.copy()
    for again in range(3 if q.trust[3] < 6 else 1):
        if again:                                       # how the camera is mounted: its usual turn against the road, lap by lap, goes into the prior
            for x in set(lap):
                k = lap == x
                turn = np.median(Ro.from_matrix(np.einsum("nab,nbc->nac", R0[k], np.transpose(R[k], (0, 2, 1)))).as_rotvec(), 0)
                R0[k] = np.einsum("ab,nbc->nac", Ro.from_rotvec(-turn).as_matrix(), R0[k])
        for it in range(40):
            e = Ro.from_matrix(np.einsum("nba,nbc,ncd->nad", R[j], Rij, R[i])).as_rotvec()
            a = np.linalg.norm(e, axis=1)
            w = np.minimum(v[:, 12], 150) / 50 / (1 + (a / np.radians(8 if it < 8 else 2 if it < 16 else .5)) ** 2) ** 2
            pr, lam = Ro.from_matrix(np.einsum("nba,nbc->nac", R, R0)).as_rotvec(), np.where(held, 100., (np.radians(.3) / np.radians(np.where(firm, .6, 2 if held.any() else q.trust[3]))) ** 2 / 10)
            A = coo_matrix((np.r_[w, w, -w, -w, lam], (np.r_[i, j, i, j, np.arange(n)], np.r_[i, j, j, i, np.arange(n)])), shape=(n, n)).tocsc()
            b = lam[:, None] * pr
            np.add.at(b, j, w[:, None] * e)
            np.add.at(b, i, -w[:, None] * e)
            x = splu(A).solve(b)
            R = np.einsum("nab,nbc->nac", R, np.transpose(Ro.from_rotvec(x).as_matrix(), (0, 2, 1)).transpose(0, 2, 1))
            if np.abs(x).max() < 1e-5:
                break
    same, good = lap[i] == lap[j], a < np.radians(1.2)
    c = -np.einsum("nba,nb->na", Rij, t)
    d = unit(np.einsum("nba,nb->na", R[i], c))
    b_ = (s[j] - s[i] + L / 2) % L - L / 2
    good &= ~((np.abs(b_) > 6) & (np.sign(b_) != np.sign(np.sum(d * (f[i] + f[j]), 1))))
    g, tgt = np.flatnonzero(good), P(s) + [0, 0, HEIGHT]
    for k, (_, C_) in (*first.items(), *fixed.items()):
        tgt[k] = C_
    unc = .012 * np.maximum(np.abs(b_[g]), 1.5) + .03
    e_ = np.flatnonzero(same & (np.abs(b_) < 14))
    along, sd = unit(f[i[e_]] + f[j[e_]]), .03 * np.abs(b_[e_]) + .05
    w, off = np.ones(len(g)), np.zeros(n)
    for _ in range(12):
        r, k_, val, y, m = [], [], [], [], 0
        Q = (np.eye(3)[None] - d[g][:, :, None] * d[g][:, None, :]) * (w / unc)[:, None, None]
        for p in range(3):
            for k in range(3):
                r += [m + np.arange(len(g)) * 3 + p] * 2
                k_ += [3 * j[g] + k, 3 * i[g] + k]
                val += [Q[:, p, k], -Q[:, p, k]]
        y.append(np.zeros(3 * len(g)))
        m += 3 * len(g)
        for k in range(3):
            r += [m + np.arange(len(e_))] * 2
            k_ += [3 * j[e_] + k, 3 * i[e_] + k]
            val += [along[:, k] / sd, -along[:, k] / sd]
        y.append(b_[e_] / sd)
        m += len(e_)
        for ax, z in zip((f, l_, u), sure.T):
            z = np.where(held, .04, z * (3 if held.any() else 1)) * np.where(firm, np.sqrt(1 + (off / .8) ** 2), 1)      # a firm start may still be wrong
            for k in range(3):
                r.append(m + np.arange(n))
                k_.append(3 * np.arange(n) + k)
                val.append(ax[:, k] / z)
            y.append(np.sum(ax * tgt, 1) / z)
            m += n
        A = coo_matrix((np.concatenate(val), (np.concatenate(r), np.concatenate(k_))), shape=(m, 3 * n)).tocsr()
        C = splu((A.T @ A).tocsc()).solve(A.T @ np.concatenate(y)).reshape(-1, 3)
        D = C[j[g]] - C[i[g]]
        h = np.linalg.norm(D - np.sum(D * d[g], 1)[:, None] * d[g], axis=1) / unc
        w, off = 1 / (1 + (h / 2) ** 2), np.linalg.norm((C - tgt)[:, :2], axis=1)
    if firm.any():
        log(f"{firm.sum()} pictures with a firm start: the rest moves them {np.percentile(off[firm], [50, 90]).round(2)} m (median, 90 %)", flush=True)
    np.savez(q.work / "init.npz", name=nm, R=R, C=C, s=s, held=held, tgt=tgt, sure=sure, firm=firm & (off < 1.5), ahead=f, left=l_)
    log(f"headings: median misfit {np.degrees(np.median(a)):.2f} deg, {good.mean():.0%} of pairs used; positions: median misfit {np.median(h):.2f} sigma; "
        f"largest move from the feed line {np.abs(C - tgt)[:, :2].max():.1f} m", flush=True)


def adjust(q, log=print, threads=11, rounds=((40, 6, 1.0, 6., False), (20, 4, 1.5, 3., True), (10, 3, 2.0, 2., True), (5, 2, 3.0, 1., True), (4, 1.5, 3.0, 1., True))):
    import pycolmap
    if (q.work / "ba" / "DONE").exists():
        return
    z, t0 = np.load(q.work / "init.npz"), time.time()
    org = z["C"].mean(0)
    C0, db = z["C"] - org, pycolmap.Database.open(str(q.work / "clean.db"))
    o = pycolmap.DatabaseCacheOptions()
    cache = pycolmap.DatabaseCache.create(db, o)
    db.close()
    r = pycolmap.Reconstruction()
    m = pycolmap.IncrementalMapper(cache)
    m.begin_reconstruction(r)
    by = {im.name: im for im in r.images.values()}
    for n, R, C in zip(z["name"], z["R"], C0):
        if str(n) not in by:                            # no confirmed match with any other picture
            continue
        fr = r.frames[by[str(n)].frame_id]
        fr.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C)
        r.register_frame(fr.frame_id)
    m.end_reconstruction(False)
    lap_of = {im.camera_id: im.name.split("/")[0] for im in r.images.values()}
    for i, c in r.cameras.items():
        c.params = list(q.lens.get(lap_of.get(i), q.camera))
    held, number = z["held"] if "held" in z else np.zeros(len(C0), bool), {str(n): i for i, n in enumerate(z["name"])}
    pick = np.random.default_rng(1)
    for err, ang, sd, loss, free in (*rounds, *(((*rounds[-1][:4], None),) if q.start else ())):         # the last time only the points again
        for p in list(r.points3D):
            r.delete_point3D(p)
        p = pycolmap.IncrementalPipelineOptions()
        p.triangulation.min_angle, p.triangulation.ignore_two_view_tracks = 1.0, q.thin
        p.triangulation.create_max_angle_error = p.triangulation.continue_max_angle_error = ang
        p.triangulation.merge_max_reproj_error = p.triangulation.complete_max_reproj_error = p.mapper.filter_max_reproj_error = err
        p.mapper.filter_min_tri_angle = .8
        m = pycolmap.IncrementalMapper(cache)
        m.begin_reconstruction(r)
        for i in sorted(r.images):
            m.triangulate_image(p.triangulation, i)
        m.complete_and_merge_tracks(p.triangulation)
        m.filter_points(p.mapper)
        m.end_reconstruction(False)
        if free is None:
            log(f"{r.num_points3D()} points in the end", flush=True)
            break
        if q.start:                                     # for the cameras two fifths of the points say as much, in less than half the time
            for x in [x for x in r.points3D if pick.random() > .4]:
                r.delete_point3D(x)
        b = pycolmap.BundleAdjustmentOptions()
        b.refine_focal_length = free is True and not held.any() and (not q.known or bool(q.start))
        b.refine_extra_params = bool(free) and not held.any() and (not q.known or bool(q.start))     # free = "k": the distortion only
        b.refine_principal_point = False
        b.ceres.loss_function_type, b.ceres.loss_function_scale = pycolmap.LossFunctionType.CAUCHY, loss
        b.ceres.solver_options.max_num_iterations, b.ceres.solver_options.num_threads = 12 if not free or sd < 2 else 18, threads
        c, prior = pycolmap.BundleAdjustmentConfig(), []
        by = {im.name: im for im in r.images.values()}
        for i in r.images:
            c.add_image(i)
        for n, C, own in zip(z["name"], C0, held):
            if str(n) not in by:
                continue
            k = pycolmap.PosePrior()
            k.corr_data_id, k.position, k.position_covariance = by[str(n)].data_id, C, np.eye(3) * (.03 if own else sd) ** 2
            if str(n) in q.start:                       # its height is known; where it is firm, all of its place
                i = number[str(n)]
                a, z_ = np.stack([z["ahead"][i], z["left"][i], np.cross(z["ahead"][i], z["left"][i])]), z["sure"][i]
                on, T = z["firm"][i], z["tgt"][i] - org
                k.position = T if on else C + a[2] * (a[2] @ (T - C))
                k.position_covariance = a.T @ np.diag(np.array([z_[0], z_[1], z_[2]] if on else [sd, sd, z_[2]]) ** 2) @ a
            k.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
            prior.append(k)
        po = pycolmap.PosePriorBundleAdjustmentOptions()
        if q.start:
            po.ceres.prior_position_loss_function_type = pycolmap.LossFunctionType.CAUCHY
        pycolmap.create_pose_prior_bundle_adjuster(b, po, c, prior, r).solve()
        log(f"{r.num_points3D()} points, {r.compute_num_observations()} sightings, {r.update_point_3d_errors() or np.median([x.error for x in r.points3D.values()]):.2f} px, focal lengths "
            f"{[round(float(k.params[0]), 1) for k in r.cameras.values()]}, distortion {[round(float(k.params[3]), 3) for k in r.cameras.values()]}, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(q.work / "ba", exist_ok=True)
    r.write(str(q.work / "ba"))
    (q.work / "ba" / "DONE").write_text("ok")


def build(q, log=print):
    import pycolmap
    r = pycolmap.Reconstruction(str(q.work / "ba"))
    log(street_map.build(r, {n: q.work / f"{n}.npz" for n in q.names}, q.L, q.work, main=q.names[0], feed=q.c.line), flush=True)
    z, road = np.load(q.work / "points.npz"), street_map.frame(q.work)
    _, d, h = road.project(z["centre"])
    for n in q.names:
        k = z["lap"] == n
        log(f"{n}: {k.sum()} pictures, camera height {np.median(h[k]):.3f} m, spread {np.percentile(np.abs(h[k] - np.median(h[k])), 68):.3f}; sideways of the line {np.round(np.percentile(d[k], [1, 50, 99]), 2)}", flush=True)


def run(q, log=print):
    for step in (extract, match, solve, adjust, build):
        t = time.time()
        step(q, log=log)
        log(f"-- {step.__name__} {time.time() - t:.0f} s", flush=True)


__all__ = ["Laps", "run", "subprocess"]
