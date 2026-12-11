"""Estimators: loosely coupled EKF baselines, the context HMM, and the
proposed context-aware robust smoother (iterated, robust RTS smoother).

State x = [px, py, pz, vx, vy, vz, yaw, bax, bay, bgz].
"""
import numpy as np
from scipy.stats import chi2
from env import DT, wrap, CTX_OUT, CTX_TR, CTX_IN

NX = 10
I10 = np.eye(NX)

# ----------------------------------------------------------------------------
# Context HMM (1 Hz).  Emission tables are set from physical reasoning and are
# deliberately not fitted to the simulator.
# ----------------------------------------------------------------------------
TRANS = np.array([[0.95, 0.05, 0.00],
                  [0.025, 0.95, 0.025],
                  [0.00, 0.05, 0.95]])
E_UWB = np.array([[0.90, 0.06, 0.03, 0.009, 0.001],   # 0,1,2,3,>=4 anchors heard
                  [0.30, 0.20, 0.20, 0.15, 0.15],
                  [0.02, 0.03, 0.10, 0.25, 0.60]])
MAG_SCALE = np.array([1.5, 4.0, 8.0])                   # half-normal scale, uT
E_SAT = np.array([[0.02, 0.05, 0.33, 0.60],             # 0, 1-5, 6-8, >=9 satellites
                  [0.40, 0.30, 0.25, 0.05],
                  [0.90, 0.07, 0.02, 0.01]])


def emission(feats, use_gnss=True):
    nu = np.minimum(feats[:, 1].astype(int), 4)
    L = E_UWB[:, nu].T.copy()
    m = feats[:, 2][:, None]
    L *= np.sqrt(2 / np.pi) / MAG_SCALE * np.exp(-0.5 * (m / MAG_SCALE) ** 2) + 1e-6
    if use_gnss:
        ns = feats[:, 3]
        b = np.where(ns == 0, 0, np.where(ns <= 5, 1, np.where(ns <= 8, 2, 3)))
        L *= E_SAT[:, b].T
    return L


def hmm(feats, use_gnss=True, prior=(0.98, 0.02, 0.0)):
    L = emission(feats, use_gnss)
    T = len(L)
    a = np.zeros((T, 3)); b = np.ones((T, 3))
    pr = np.array(prior)
    for t in range(T):
        pr = (pr @ TRANS if t else pr) * L[t]
        a[t] = pr / pr.sum(); pr = a[t]
    for t in range(T - 2, -1, -1):
        bb = TRANS @ (L[t + 1] * b[t + 1]); b[t] = bb / bb.sum()
    s = a * b
    return a, s / s.sum(1, keepdims=True)


def hmm_guarded(feats, thr=0.6):
    """Spoof-guarded context: GNSS features are dropped in epochs where the
    non-GNSS posterior says 'indoor' but a strong GNSS fix is reported."""
    a_ng, s_ng = hmm(feats, False)
    bad = (a_ng[:, CTX_IN] > thr) & (feats[:, 3] >= 6) & (feats[:, 4] >= 33)
    L = emission(feats, True)
    L[bad] = emission(feats[bad], False)
    T = len(L)
    a = np.zeros((T, 3)); b = np.ones((T, 3))
    pr = np.array([0.98, 0.02, 0.0])
    for t in range(T):
        pr = (pr @ TRANS if t else pr) * L[t]
        a[t] = pr / pr.sum(); pr = a[t]
    for t in range(T - 2, -1, -1):
        bb = TRANS @ (L[t + 1] * b[t + 1]); b[t] = bb / bb.sum()
    sm = a * b
    return a, sm / sm.sum(1, keepdims=True), a_ng, bad


def epoch_lookup(feats, N):
    """Map each IMU index to its 1 Hz epoch (the epoch whose window contains k)."""
    ks = feats[:, 0].astype(int)
    idx = np.searchsorted(ks, np.arange(N))
    return np.minimum(idx, len(ks) - 1)


# ----------------------------------------------------------------------------
# Strapdown propagation (planar attitude, 3-D position)
# ----------------------------------------------------------------------------
def propagate(x, P, f, az, wz, q):
    c, s = np.cos(x[6]), np.sin(x[6])
    fb = f - x[7:9]
    an = np.array([c * fb[0] - s * fb[1], s * fb[0] + c * fb[1], az])
    xn = x.copy()
    xn[0:3] += x[3:6] * DT + 0.5 * an * DT * DT
    xn[3:6] += an * DT
    xn[6] = wrap(x[6] + (wz - x[9]) * DT)
    F = I10.copy()
    F[0, 3] = F[1, 4] = F[2, 5] = DT
    F[3, 6] = (-s * fb[0] - c * fb[1]) * DT
    F[4, 6] = (c * fb[0] - s * fb[1]) * DT
    F[3, 7], F[3, 8] = -c * DT, s * DT
    F[4, 7], F[4, 8] = -s * DT, -c * DT
    F[6, 9] = -DT
    Pn = F @ P @ F.T + q
    return xn, Pn, F


def make_Q(g):
    q = np.zeros(NX)
    q[0:3] = 1e-6
    q[3:5] = (g["acc_n"] * DT) ** 2 * 4 + (0.02 * DT) ** 2
    q[5] = (g["acc_n"] * DT) ** 2 * 4 + (0.05 * DT) ** 2
    q[6] = (g["gyr_n"] * DT) ** 2 * 4
    q[7:9] = g["acc_rw"] ** 2 * DT * 4
    q[9] = g["gyr_rw"] ** 2 * DT * 4
    return np.diag(q)


def robust_w(e, one_sided=False):
    """Huber weight with hard rejection beyond 4 sigma.  For UWB, positive
    residuals (range too long, typical of NLOS) are down-weighted more strongly."""
    ae = abs(e)
    if ae <= 2.0:
        return 1.0
    if ae > 4.0:
        return 0.0
    return (2.0 / ae) ** (2 if (one_sided and e > 0) else 1)


def relocalize(recent, anchors, z, guesses):
    """Robust 2-D multilateration (Cauchy loss, Gauss-Newton) from the last
    second of UWB ranges.  Returns (xy, rms) or (None, None)."""
    ids = np.array([i for _, i, _ in recent]); rr = np.array([r for _, _, r in recent])
    if len(np.unique(ids)) < 3:
        return None, None
    A = anchors[ids]
    best = (None, np.inf)
    for g in guesses:
        p = np.array(g, float)
        for _ in range(15):
            d = np.sqrt((p[0] - A[:, 0]) ** 2 + (p[1] - A[:, 1]) ** 2 + (z - A[:, 2]) ** 2)
            res = rr - d
            w = 1.0 / (1.0 + (res / 0.3) ** 2)
            J = -np.c_[(p[0] - A[:, 0]) / d, (p[1] - A[:, 1]) / d]
            JW = J * w[:, None]
            try:
                p = p - np.linalg.solve(JW.T @ J + 1e-6 * np.eye(2), JW.T @ res)
            except np.linalg.LinAlgError:
                break
        d = np.sqrt((p[0] - A[:, 0]) ** 2 + (p[1] - A[:, 1]) ** 2 + (z - A[:, 2]) ** 2)
        rms = float(np.sqrt(np.median((rr - d) ** 2)))
        if rms < best[1]:
            best = (p, rms)
    return best


def kf_update(x, P, nu, H, R):
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    x = x + K @ nu
    x[6] = wrap(x[6])
    IKH = I10 - K @ H
    P = IKH @ P @ IKH.T + K @ R @ K.T
    return x, P


def nis(P, nu, H, R):
    S = H @ P @ H.T + R
    return float(nu @ np.linalg.solve(S, nu)), S


# ----------------------------------------------------------------------------
# Measurement models
# ----------------------------------------------------------------------------
def h_flow(x):
    c, s = np.cos(x[6]), np.sin(x[6])
    v = x[3:5]
    z = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
    H = np.zeros((2, NX))
    H[0, 3], H[0, 4], H[1, 3], H[1, 4] = c, s, -s, c
    H[0, 6] = -s * v[0] + c * v[1]
    H[1, 6] = -c * v[0] - s * v[1]
    return z, H


def h_uwb(x, a):
    d = x[0:3] - a
    r = np.linalg.norm(d)
    H = np.zeros((1, NX)); H[0, 0:3] = d / max(r, 1e-3)
    return r, H


H_BARO = np.zeros((1, NX)); H_BARO[0, 2] = 1
H_MAG = np.zeros((1, NX)); H_MAG[0, 6] = 1
H_GNSS = np.zeros((3, NX)); H_GNSS[0, 0] = H_GNSS[1, 1] = H_GNSS[2, 2] = 1


def gnss_sigma(ns, cn0):
    """Receiver-reported horizontal accuracy (1 sigma) from satellite count and C/N0."""
    if ns >= 9 and cn0 >= 40:
        return 1.5
    if ns >= 6:
        return 3.5
    return 8.0


def schedule(data, N):
    ev = [[] for _ in range(N)]
    for k, z in data["meas"]["baro"]:
        ev[k].append(("baro", z))
    for k, z in data["meas"]["mag"]:
        ev[k].append(("mag", z))
    for k, z, sig in data["meas"]["flow"]:
        ev[k].append(("flow", (z, sig)))
    for j, (k, i, r) in enumerate(data["meas"]["uwb"]):
        ev[k].append(("uwb", (j, i, r)))
    for j, (k, z, ns, cn0, sp) in enumerate(data["meas"]["gnss"]):
        ev[k].append(("gnss", (j, z, ns, cn0)))
    return ev


# ----------------------------------------------------------------------------
# Generic forward filter with method-specific policies
# ----------------------------------------------------------------------------
def forward(data, x0, P0, Q, anchors, cfg, ev, ctx_c=None, ep=None,
            uwb_w=None, gnss_excl=None, store=False):
    """cfg keys:
      gnss: 'none' | 'all' | 'gate_reset' | 'proposed'
      uwb:  'none' | 'plain' | 'gate' | 'huber'
      mag_ctx: bool (inflate magnetometer noise indoors)
    """
    f, az, wz = data["imu_f"], data["imu_az"], data["imu_wz"]
    N = len(f)
    x, P = x0.copy(), P0.copy()
    X = np.zeros((N, NX)); PP = np.zeros((N, NX, NX))
    if store:
        Xp = np.zeros((N, NX)); Pp = np.zeros((N, NX, NX)); FF = np.zeros((N, NX, NX))
    nG = len(data["meas"]["gnss"])
    glog = dict(nis=np.full(nG, np.nan), used=np.zeros(nG, bool),
                flag=np.zeros(nG, bool), alarm_k=[], cusum=np.zeros(nG), k=np.zeros(nG, int),
                implaus=np.zeros(nG, bool))
    g_cusum, alarmed, rej_run, ok_run = 0.0, False, 0, 0
    cum = np.zeros(2); cvar = 0.0; v_src = None; k_flow = -999
    rej_hist = []      # (k, rejected?) for UWB lock-out guard
    recent_uwb = []; last_reset = -10 ** 9
    glog["resets"] = []
    psi_free = x0[6]   # GNSS-independent heading (gyro + magnetometer complementary filter)
    hist = []          # (k, fix_xy, sigma_h, cum_disp, cum_var)
    glog["dct"] = np.zeros(nG)
    W = cfg.get("dct_window", 20.0)
    thr_dct = chi2.ppf(1 - 1e-4, 2)
    gate1 = chi2.ppf(0.999, 1); gate2 = chi2.ppf(0.999, 2); gate3 = chi2.ppf(0.999, 3)
    for k in range(N):
        if k > 0:
            x, P, F = propagate(x, P, f[k - 1], az[k - 1], wz[k - 1], Q)
            if store:
                FF[k] = F
        if store:
            Xp[k] = x; Pp[k] = P
        pc = ctx_c[ep[k]] if ctx_c is not None else None
        if cfg["gnss"] == "proposed":
            if k > 0:
                psi_free = wrap(psi_free + (wz[k - 1] - x[9]) * DT)
            # GNSS-independent displacement: flow velocity rotated by heading,
            # filter velocity when flow is absent
            if v_src is not None and k - k_flow <= 3:
                cum += v_src * DT; cvar += v_var * DT * 0.05
            else:
                cum += x[3:5] * DT; cvar += 0.3 ** 2 * DT
        for typ, z in ev[k]:
            if typ == "baro":
                x, P = kf_update(x, P, np.array([z - x[2]]), H_BARO, np.array([[0.3 ** 2]]))
            elif typ == "mag":
                psi_free = wrap(psi_free + 0.05 * wrap(z - psi_free))
                sig = 3 * np.pi / 180
                if cfg.get("mag_ctx") and pc is not None:
                    s_in = 25 * np.pi / 180
                    sig = np.sqrt(pc[CTX_OUT] * sig ** 2 + (pc[CTX_TR] + pc[CTX_IN]) * s_in ** 2)
                    if data["feats"][ep[k], 2] > 2.0:
                        # field-magnitude anomaly: heading from this sample is not trusted
                        sig = 60 * np.pi / 180
                nu = np.array([wrap(z - x[6])])
                R = np.array([[sig ** 2]])
                if cfg["uwb"] == "gate":
                    q, _ = nis(P, nu, H_MAG, R)
                    if q > gate1:
                        continue
                elif cfg["uwb"] == "huber":
                    q, _ = nis(P, nu, H_MAG, R)
                    w = robust_w(np.sqrt(q))
                    if w == 0.0:
                        continue
                    R = R / w
                x, P = kf_update(x, P, nu, H_MAG, R)
            elif typ == "flow":
                zz, sig = z
                h = max(x[2], 0.3)
                sg = 0.03 + 0.04 * h
                hz, H = h_flow(x)
                nu = zz - hz
                R = np.eye(2) * sg ** 2
                if cfg["uwb"] == "gate":
                    q, _ = nis(P, nu, H, R)
                    if q > gate2:
                        continue
                elif cfg["uwb"] == "huber":
                    q, _ = nis(P, nu, H, R)
                    w = robust_w(np.sqrt(q / 2.0))
                    if w == 0.0:
                        continue
                    R = R / w
                x, P = kf_update(x, P, nu, H, R)
                c_, s_ = np.cos(psi_free), np.sin(psi_free)
                v_src = np.array([c_ * zz[0] - s_ * zz[1], s_ * zz[0] + c_ * zz[1]])
                v_var = sg ** 2; k_flow = k
            elif typ == "uwb":
                if cfg["uwb"] == "none":
                    continue
                j, i, r = z
                recent_uwb.append((k, i, r))
                recent_uwb = [u for u in recent_uwb if k - u[0] <= int(1.0 / DT)]
                hr, H = h_uwb(x, anchors[i])
                nu = np.array([r - hr])
                R = np.array([[0.15 ** 2]])
                if cfg["uwb"] == "gate":
                    q, _ = nis(P, nu, H, R)
                    if q > gate1:
                        continue
                elif cfg["uwb"] == "huber":
                    if uwb_w is not None:
                        w = uwb_w[j]
                    else:
                        q, S = nis(P, nu, H, R)
                        w = robust_w(np.sign(nu[0]) * np.sqrt(q), one_sided=True)
                    rej_hist.append((k, w <= 1e-3, nu[0] > 0))
                    rej_hist = [h_ for h_ in rej_hist if k - h_[0] <= int(2.0 / DT)]
                    rj = [h_ for h_ in rej_hist if h_[1]]
                    # NLOS only lengthens ranges, so a block of rejections with both
                    # signs points to a wrong state rather than to NLOS
                    if (len(rej_hist) >= 10 and len(rj) > 0.5 * len(rej_hist)
                            and 0.2 <= np.mean([h_[2] for h_ in rj]) <= 0.8 and k - last_reset > int(2.0 / DT)):
                        # lock-out guard: most ranges disagree with a confident state.
                        # Re-localise from the last second of ranges and re-open the
                        # position and heading uncertainty.
                        aa = anchors[np.unique([u[1] for u in recent_uwb])] if recent_uwb else anchors[:1]
                        guesses = [x[0:2], aa[:, :2].mean(0)]
                        xy, rms = relocalize(recent_uwb, anchors, x[2], guesses)
                        if xy is not None and rms < 0.5:
                            x[0:2] = xy
                            P[0:2, :] = 0; P[:, 0:2] = 0
                            P[0:2, 0:2] = np.eye(2) * 0.5 ** 2
                        else:
                            P[0:2, 0:2] += np.eye(2) * 2.0 ** 2
                        P[6, 6] += np.radians(10.0) ** 2
                        rej_hist = []; glog["resets"].append(k); last_reset = k
                        hr, H = h_uwb(x, anchors[i]); nu = np.array([r - hr])
                        q, S = nis(P, nu, H, R)
                        w = robust_w(np.sign(nu[0]) * np.sqrt(q), one_sided=True) if uwb_w is None else w
                    if w <= 1e-3:
                        continue
                    R = R / w
                x, P = kf_update(x, P, nu, H, R)
            elif typ == "gnss":
                if cfg["gnss"] == "none":
                    continue
                j, zz, ns, cn0 = z
                glog["k"][j] = k
                nu = zz - x[0:3]
                sh = gnss_sigma(ns, cn0)
                if cfg["gnss"] == "proposed":
                    ptr = pc if pc is not None else np.array([1, 0, 0])
                    sh2 = ptr[CTX_OUT] * sh ** 2 + (ptr[CTX_TR] + ptr[CTX_IN]) * max(sh, 8.0) ** 2
                else:
                    sh2 = sh ** 2
                R = np.diag([sh2, sh2, 2.5 * sh2])
                q, S = nis(P, nu, H_GNSS, R)
                glog["nis"][j] = q
                use = True
                if cfg["gnss"] == "gate_reset":
                    if q > gate3:
                        rej_run += 1
                        use = False
                        if rej_run >= 25:          # 5 s of rejections -> reset to GNSS
                            x[0:3] = zz
                            P[0:3, :] = 0; P[:, 0:3] = 0
                            P[0:3, 0:3] = R
                            rej_run = 0
                            glog["used"][j] = True
                            continue
                    else:
                        rej_run = 0
                elif cfg["gnss"] == "proposed":
                    # (i) indoor plausibility using non-GNSS context evidence
                    pin_ng = data["_ctx_ng"][ep[k], CTX_IN]
                    if pin_ng > 0.6 and cn0 >= 33 and ns >= 6:
                        glog["implaus"][j] = True
                        use = False
                    # (ii) CUSUM on the normalised innovation
                    g_cusum = max(0.0, g_cusum + q - 3.0 - 6.0)
                    glog["cusum"][j] = g_cusum
                    if g_cusum > 60 and not alarmed:
                        alarmed = True; glog["alarm_k"].append(k); glog.setdefault("alarm_src", []).append("cusum")
                    # (iii) displacement-consistency test against flow/INS
                    hist.append((k, zz[:2].copy(), sh, cum.copy(), cvar))
                    hist = [h_ for h_ in hist if (k - h_[0]) * DT <= W + 1.0]
                    end = [h_ for h_ in hist if (k - h_[0]) * DT <= 1.0]
                    beg = [h_ for h_ in hist if (k - h_[0]) * DT >= W]
                    T_dct = 0.0
                    if len(end) >= 3 and len(beg) >= 3:
                        gb = np.mean([h_[1] for h_ in beg], 0); ge = np.mean([h_[1] for h_ in end], 0)
                        cb = np.mean([h_[3] for h_ in beg], 0); ce = np.mean([h_[3] for h_ in end], 0)
                        vb = np.mean([h_[4] for h_ in beg]); ve = np.mean([h_[4] for h_ in end])
                        dg = ge - gb; dc = ce - cb
                        var = (np.mean([h_[2] for h_ in beg]) ** 2 / len(beg) + np.mean([h_[2] for h_ in end]) ** 2 / len(end)
                               + 2 * 0.4 ** 2 + abs(ve - vb) + (np.radians(0.75) * np.linalg.norm(dc)) ** 2)
                        T_dct = float((dg - dc) @ (dg - dc) / var)
                        glog.setdefault("dct_parts", {})[j] = (dg, dc, var)
                    glog["dct"][j] = T_dct
                    if T_dct > thr_dct and not alarmed:
                        alarmed = True; glog["alarm_k"].append(k); glog.setdefault("alarm_src", []).append("dct")
                    ok_run = ok_run + 1 if (q < 9.0 and T_dct < thr_dct) else 0
                    if alarmed and ok_run >= 25:
                        alarmed = False; g_cusum = 0.0
                    if alarmed or q > chi2.ppf(0.9999, 3):
                        use = False
                    if gnss_excl is not None and gnss_excl[j]:
                        use = False
                glog["flag"][j] = not use
                if use:
                    x, P = kf_update(x, P, nu, H_GNSS, R)
                    glog["used"][j] = True
        X[k] = x; PP[k] = P
    out = dict(X=X, P=PP, glog=glog)
    if store:
        out.update(Xp=Xp, Pp=Pp, F=FF)
    return out


def rts(fw):
    X, P, Xp, Pp, F = fw["X"], fw["P"], fw["Xp"], fw["Pp"], fw["F"]
    N = len(X)
    Xs = X.copy(); Ps = P.copy()
    for k in range(N - 2, -1, -1):
        C = np.linalg.solve(Pp[k + 1].T, (P[k] @ F[k + 1].T).T).T
        d = Xs[k + 1] - Xp[k + 1]; d[6] = wrap(d[6])
        Xs[k] = X[k] + C @ d; Xs[k, 6] = wrap(Xs[k, 6])
        Ps[k] = P[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return Xs, Ps


def uwb_weights(data, Xs, Ps, anchors):
    U = data["meas"]["uwb"]
    w = np.ones(len(U))
    for j, (k, i, r) in enumerate(U):
        hr, H = h_uwb(Xs[k], anchors[i])
        e = (r - hr) / np.sqrt(0.15 ** 2 + float((H @ Ps[k] @ H.T)[0, 0]))
        w[j] = robust_w(e, one_sided=True)
    return w


def offline_spoof_exclusion(data, fw, W=20.0):
    """Mark GNSS fixes from the CUSUM change-point to the end of each alarm."""
    gl = fw["glog"]
    excl = gl["flag"].copy()
    cs = gl["cusum"]
    nG = len(cs)
    for ka, src in zip(gl["alarm_k"], gl.get("alarm_src", [])):
        ja = int(np.searchsorted(gl["k"], ka))
        j0 = ja
        if src == "cusum":
            while j0 > 0 and cs[j0 - 1] > 0:
                j0 -= 1
        else:
            j0 = int(np.searchsorted(gl["k"], ka - (W + 1.0) / DT))
        j1 = ja
        while j1 < nG and gl["flag"][j1]:
            j1 += 1
        excl[j0:j1] = True
    return excl


# ----------------------------------------------------------------------------
# Method wrappers
# ----------------------------------------------------------------------------
METHODS = ["DR", "EKF", "EKF-G", "RS-noctx", "Prop-F", "Prop"]


def run_methods(data, traj, fac, imu_grade, methods=METHODS):
    from env import IMU_GRADES
    g = IMU_GRADES[imu_grade]
    Q = make_Q(g)
    N = len(traj["t"])
    x0 = np.zeros(NX)
    rng = np.random.default_rng(int(abs(data["imu_f"][0, 0]) * 1e6) % 2**31)
    x0[0:3] = traj["p"][0] + rng.normal(0, 1, 3) * np.array([1.5, 1.5, 0.5])
    x0[3:6] = traj["v"][0] + rng.normal(0, 0.2, 3)
    x0[6] = wrap(traj["yaw"][0] + rng.normal(0, 5 * np.pi / 180))
    P0 = np.diag([1.5 ** 2, 1.5 ** 2, 0.5 ** 2, 0.2 ** 2, 0.2 ** 2, 0.2 ** 2, (5 * np.pi / 180) ** 2,
                  (2 * g["acc_b0"]) ** 2, (2 * g["acc_b0"]) ** 2, (2 * g["gyr_b0"]) ** 2])
    ev = schedule(data, N)
    feats = data["feats"]
    ep = epoch_lookup(feats, N)
    cf, cs, cfn, bad = hmm_guarded(feats)
    data["_ctx_ng"] = cfn
    A = fac.anchors
    res = {}
    if "DR" in methods:
        fw = forward(data, x0, P0, Q, A, dict(gnss="none", uwb="none"), ev)
        res["DR"] = (fw["X"], fw["P"], fw["glog"])
    if "EKF" in methods:
        fw = forward(data, x0, P0, Q, A, dict(gnss="all", uwb="plain"), ev)
        res["EKF"] = (fw["X"], fw["P"], fw["glog"])
    if "EKF-G" in methods:
        fw = forward(data, x0, P0, Q, A, dict(gnss="gate_reset", uwb="gate"), ev)
        res["EKF-G"] = (fw["X"], fw["P"], fw["glog"])
    if "RS-noctx" in methods:
        c = dict(gnss="gate_reset", uwb="huber")
        fw = forward(data, x0, P0, Q, A, c, ev, store=True)
        Xs, Ps = rts(fw)
        w = uwb_weights(data, Xs, Ps, A)
        fw = forward(data, x0, P0, Q, A, c, ev, uwb_w=w, store=True)
        Xs, Ps = rts(fw)
        res["RS-noctx"] = (Xs, Ps, fw["glog"])
    if "Prop" in methods or "Prop-F" in methods:
        c = dict(gnss="proposed", uwb="huber", mag_ctx=True)
        fw = forward(data, x0, P0, Q, A, c, ev, ctx_c=cf, ep=ep, store=True)
        res["Prop-F"] = (fw["X"], fw["P"], fw["glog"])
        Xs, Ps = rts(fw)
        w = uwb_weights(data, Xs, Ps, A)
        excl = offline_spoof_exclusion(data, fw)
        fw2 = forward(data, x0, P0, Q, A, c, ev, ctx_c=cs, ep=ep, uwb_w=w, gnss_excl=excl, store=True)
        Xs, Ps = rts(fw2)
        gl = fw2["glog"]; gl["online"] = fw["glog"]; gl["excl"] = excl
        res["Prop"] = (Xs, Ps, gl)
    res["_ctx"] = dict(cf=cf, cs=cs, cfn=cfn, bad=bad)
    return res
