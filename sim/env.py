"""Facility model, reference trajectory and sensor simulation for the
seamless indoor-outdoor UAV trajectory-reconstruction study.

Coordinates: local ENU, metres. Floor at z = 0 everywhere.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

DT = 0.02            # IMU period (50 Hz)
ROOMS = {"hangar": (0.0, 40.0, 0.0, 30.0),
         "tunnel": (40.0, 130.0, 12.0, 18.0),
         "warehouse": (130.0, 170.0, 0.0, 30.0)}
DOORS = np.array([[20.0, 0.0], [150.0, 0.0]])   # door centres on the south walls
DOOR_HALF = 4.0
TRANSITION_RADIUS = 6.0
CTX_OUT, CTX_TR, CTX_IN = 0, 1, 2


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def zone_of(p):
    x, y = p[0], p[1]
    for name, (x0, x1, y0, y1) in ROOMS.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            return name
    return "outdoor"


def dist_to_building(p):
    """Horizontal distance from an outdoor point to the nearest building wall."""
    d = np.inf
    for (x0, x1, y0, y1) in ROOMS.values():
        dx = max(x0 - p[0], 0.0, p[0] - x1)
        dy = max(y0 - p[1], 0.0, p[1] - y1)
        d = min(d, np.hypot(dx, dy))
    return d


def door_dist(p):
    return np.min(np.hypot(DOORS[:, 0] - p[0], DOORS[:, 1] - p[1]))


def context_truth(p):
    if door_dist(p) < TRANSITION_RADIUS:
        return CTX_TR
    return CTX_OUT if zone_of(p) == "outdoor" else CTX_IN


# ----------------------------------------------------------------------------
# Reference trajectory
# ----------------------------------------------------------------------------
WAYPOINTS = [  # x, y, z, speed to reach this waypoint (m/s)
    (-30, -45, 10, 0), (5, -25, 8, 6), (20, -8, 3, 4), (20, -2, 2.5, 2),
    (20, 6, 2.5, 2), (32, 10, 2.5, 2), (32, 25, 2.5, 2), (8, 25, 2.5, 2),
    (8, 15, 2.5, 2), (38, 15, 2.5, 2), (60, 15, 2.5, 2.5), (125, 15, 2.5, 3),
    (138, 15, 2.5, 2), (165, 25, 2.5, 2), (165, 6, 2.5, 2), (150, 8, 2.5, 2),
    (150, 2, 2.5, 1.5), (150, -6, 3, 2), (150, -20, 8, 4), (90, -50, 10, 6),
    (10, -50, 10, 6), (-20, -35, 10, 6), (-45, -75, 10, 6),
    (40, -105, 10, 6), (150, -95, 10, 6), (190, -60, 10, 6)]


def reference_trajectory(dt=DT, smooth_s=0.8):
    wp = np.array([w[:3] for w in WAYPOINTS], float)
    sp = np.array([w[3] for w in WAYPOINTS], float)
    pts = [wp[0]]
    for i in range(1, len(wp)):
        seg = wp[i] - wp[i - 1]
        L = np.linalg.norm(seg)
        n = max(int(np.ceil(L / sp[i] / dt)), 1)
        for j in range(1, n + 1):
            pts.append(wp[i - 1] + seg * j / n)
    P = np.array(pts)
    # 3 s hover-like lead in so the filter starts from steady flight
    P = gaussian_filter1d(P, smooth_s / dt, axis=0, mode="nearest")
    V = np.gradient(P, dt, axis=0)
    V = gaussian_filter1d(V, 0.1 / dt, axis=0, mode="nearest")
    A = np.gradient(V, dt, axis=0)
    spd = np.hypot(V[:, 0], V[:, 1])
    yaw = np.arctan2(V[:, 1], V[:, 0])
    for k in range(1, len(yaw)):
        if spd[k] < 0.3:
            yaw[k] = yaw[k - 1]
    yaw = gaussian_filter1d(np.unwrap(yaw), 0.3 / dt, mode="nearest")
    wz = np.gradient(yaw, dt)
    t = np.arange(len(P)) * dt
    ctx = np.array([context_truth(p) for p in P])
    return dict(t=t, p=P, v=V, a=A, yaw=yaw, wz=wz, ctx=ctx)


# ----------------------------------------------------------------------------
# Facility: anchors and magnetic disturbance (fixed across Monte Carlo runs)
# ----------------------------------------------------------------------------
def perimeter_points(room, n):
    x0, x1, y0, y1 = room
    per = 2 * ((x1 - x0) + (y1 - y0))
    out = []
    for i in range(n):
        s = (i + 0.5) / n * per
        if s < x1 - x0:
            out.append((x0 + s, y0))
        elif s < (x1 - x0) + (y1 - y0):
            out.append((x1, y0 + s - (x1 - x0)))
        elif s < 2 * (x1 - x0) + (y1 - y0):
            out.append((x1 - (s - (x1 - x0) - (y1 - y0)), y1))
        else:
            out.append((x0, y1 - (s - 2 * (x1 - x0) - (y1 - y0))))
    pts = np.array(out)
    # pull 0.5 m inside the wall
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pts[:, 0] += np.sign(cx - pts[:, 0]) * 0.5
    pts[:, 1] += np.sign(cy - pts[:, 1]) * 0.5
    return pts


def make_anchors(n_room=4):
    A, Z = [], []
    for name in ("hangar", "warehouse"):
        pts = perimeter_points(ROOMS[name], n_room)
        for i, q in enumerate(pts):
            A.append((q[0], q[1], 2.0 if i % 2 == 0 else 5.0))
            Z.append(name)
    for i, x in enumerate((70.0, 100.0)):
        A.append((x, 12.5 if i == 0 else 17.5, 3.0))
        Z.append("tunnel")
    return np.array(A), Z


class Facility:
    def __init__(self, n_room=4, seed=7):
        r = np.random.default_rng(seed)
        self.anchors, self.anchor_zone = make_anchors(n_room)
        # steel/rebar sources inside the buildings
        src = []
        for name, (x0, x1, y0, y1) in ROOMS.items():
            area = (x1 - x0) * (y1 - y0)
            for _ in range(int(area / 60)):
                src.append((r.uniform(x0, x1), r.uniform(y0, y1)))
        self.src = np.array(src)
        self.src_head = r.uniform(-25, 25, len(src)) * np.pi / 180
        self.src_mag = r.uniform(5, 20, len(src)) * r.choice([-1, 1], len(src))
        self.src_w = r.uniform(3, 6, len(src))

    def mag_disturbance(self, p):
        d2 = (self.src[:, 0] - p[0]) ** 2 + (self.src[:, 1] - p[1]) ** 2
        g = np.exp(-0.5 * d2 / self.src_w ** 2)
        return float(g @ self.src_head), float(g @ self.src_mag)

    def anchor_visibility(self, p):
        """Returns (visible mask, forced-NLOS mask) for every anchor."""
        z = zone_of(p)
        vis = np.zeros(len(self.anchors), bool)
        nl = np.zeros(len(self.anchors), bool)
        d = np.linalg.norm(self.anchors - p, axis=1)
        for i, az in enumerate(self.anchor_zone):
            if d[i] > 50:
                continue
            if az == z:
                vis[i] = True
            elif z == "tunnel" and az == "hangar" and p[0] < 55:
                vis[i] = True; nl[i] = True
            elif z == "tunnel" and az == "warehouse" and p[0] > 115:
                vis[i] = True; nl[i] = True
            elif az == "tunnel" and z in ("hangar", "warehouse") and d[i] < 20:
                vis[i] = True; nl[i] = True
            elif z == "outdoor" and door_dist(p) < 8 and d[i] < 30:
                # signal through the door opening or wall
                vis[i] = True; nl[i] = True
        return vis, nl


# ----------------------------------------------------------------------------
# IMU grades
# ----------------------------------------------------------------------------
IMU_GRADES = {
    "consumer":   dict(acc_n=0.06, acc_b0=0.05, acc_rw=1e-3, gyr_n=0.004, gyr_b0=2e-3, gyr_rw=5e-5),
    "industrial": dict(acc_n=0.01, acc_b0=0.005, acc_rw=1e-4, gyr_n=5e-4, gyr_b0=1e-4, gyr_rw=5e-6),
}


# ----------------------------------------------------------------------------
# Sensor simulation
# ----------------------------------------------------------------------------
def simulate(traj, fac, rng, imu="consumer", p_nlos=0.2, scenario="nominal",
             nlos_mean=0.8, uwb_sigma=0.10):
    t, P, V, A, yaw, wz = (traj[k] for k in ("t", "p", "v", "a", "yaw", "wz"))
    N = len(t)
    g = IMU_GRADES[imu]
    # --- IMU -------------------------------------------------------------
    ba = rng.normal(0, g["acc_b0"], 2) + np.cumsum(rng.normal(0, g["acc_rw"] * np.sqrt(DT), (N, 2)), 0)
    bg = rng.normal(0, g["gyr_b0"]) + np.cumsum(rng.normal(0, g["gyr_rw"] * np.sqrt(DT), N))
    c, s = np.cos(yaw), np.sin(yaw)
    fbx = c * A[:, 0] + s * A[:, 1]
    fby = -s * A[:, 0] + c * A[:, 1]
    imu_f = np.c_[fbx, fby] + ba + rng.normal(0, g["acc_n"], (N, 2))
    imu_az = A[:, 2] + rng.normal(0, g["acc_n"], N)
    imu_wz = wz + bg + rng.normal(0, g["gyr_n"], N)

    meas = {"baro": [], "mag": [], "flow": [], "uwb": [], "gnss": []}
    feats = []  # 1 Hz context features
    every = lambda hz: int(round(1 / (hz * DT)))
    # baro bias random walk
    baro_b = 0.0
    # UWB NLOS Markov state per anchor
    nA = len(fac.anchors)
    nl_state = rng.random(nA) < p_nlos
    nl_bias = rng.exponential(nlos_mean, nA)
    # GNSS multipath Gauss-Markov error
    mp = np.zeros(3)
    tau_mp = 10.0
    # spoofing set-up
    k_exit = np.where((traj["ctx"][:-1] != CTX_OUT) & (traj["ctx"][1:] == CTX_OUT))[0]
    k_enter = np.where((traj["ctx"][:-1] == CTX_OUT) & (traj["ctx"][1:] != CTX_OUT))[0]
    t_exit2 = t[k_exit[-1]] if len(k_exit) else t[-1]
    spoof = dict(kind=scenario, t_on=None)
    if scenario == "meacon":
        spoof["t_on"] = t[k_enter[0]] + 8.0
        spoof["rep"] = np.array([20.0, -25.0, 2.0])
    elif scenario in ("jump", "drift"):
        spoof["t_on"] = t_exit2 + 20.0
        ang = rng.uniform(0, 2 * np.pi)
        spoof["u"] = np.array([np.cos(ang), np.sin(ang), 0.0])
        spoof["mag"] = 25.0
        spoof["rate"] = 0.5
    feat_acc = {"uwb": set(), "mag": [], "nsats": 0, "cn0": []}
    for k in range(N):
        p = P[k]
        tk = t[k]
        # --- baro 10 Hz
        if k % every(10) == 0:
            baro_b += rng.normal(0, 0.02 * np.sqrt(0.1))
            meas["baro"].append((k, p[2] + baro_b + rng.normal(0, 0.25)))
        # --- magnetometer 10 Hz
        if k % every(10) == 0:
            dh, dm = fac.mag_disturbance(p)
            if zone_of(p) == "outdoor":
                db = dist_to_building(p)
                dh *= np.exp(-db / 3.0); dm *= np.exp(-db / 3.0)
            hm = wrap(yaw[k] + dh + rng.normal(0, 2 * np.pi / 180))
            meas["mag"].append((k, hm))
            feat_acc["mag"].append(abs(dm + rng.normal(0, 0.7)))
        # --- optical flow + rangefinder 20 Hz
        if k % every(20) == 0:
            h = p[2]
            drop = 0.30 if zone_of(p) == "tunnel" else 0.05
            if h < 12 and rng.random() > drop:
                sig = 0.03 + 0.04 * h
                vb = np.array([c[k] * V[k, 0] + s[k] * V[k, 1], -s[k] * V[k, 0] + c[k] * V[k, 1]])
                meas["flow"].append((k, vb + rng.normal(0, sig, 2), sig))
        # --- UWB 10 Hz
        if k % every(10) == 0:
            flip = rng.random(nA) < 0.01  # ~1 % per epoch NLOS state change
            nl_state = np.where(flip, rng.random(nA) < p_nlos, nl_state)
            nl_bias = np.where(flip, rng.exponential(nlos_mean, nA), nl_bias)
            vis, forced = fac.anchor_visibility(p)
            z = zone_of(p)
            for i in np.where(vis)[0]:
                if rng.random() < 0.05:
                    continue  # packet loss
                r = np.linalg.norm(p - fac.anchors[i]) + rng.normal(0, uwb_sigma)
                pn = p_nlos * (1.5 if z == "warehouse" else 1.0)
                if forced[i]:
                    r += rng.uniform(1.0, 3.0)
                elif nl_state[i] or rng.random() < 0.02 * pn:
                    r += nl_bias[i]
                meas["uwb"].append((k, i, r))
                feat_acc["uwb"].add(i)
        # --- GNSS 5 Hz
        if k % every(5) == 0:
            fix = None
            z = zone_of(p)
            dd = door_dist(p)
            mp = mp * np.exp(-0.2 / tau_mp)
            if z == "outdoor":
                db = dist_to_building(p)
                near = db < 15
                sig_mp = 2.0 if near else 0.5
                mp += rng.normal(0, sig_mp * np.sqrt(1 - np.exp(-0.4 / tau_mp)), 3)
                sh = 3.0 if near else 1.2
                nsats = int(rng.integers(5, 9)) if near else int(rng.integers(9, 13))
                cn0 = rng.normal(36 if near else 44, 2)
                fix = p + mp + rng.normal(0, 1, 3) * np.array([sh, sh, 1.6 * sh])
            elif dd < 4 and rng.random() < 0.5:
                nsats = int(rng.integers(4, 6)); cn0 = rng.normal(28, 2)
                fix = p + rng.normal(0, 1, 3) * np.array([8.0, 8.0, 12.0])
            # spoofing overrides
            if spoof["t_on"] is not None and tk >= spoof["t_on"]:
                if scenario == "meacon" and np.linalg.norm(p[:2] - spoof["rep"][:2]) < 60 and z != "outdoor":
                    fix = spoof["rep"] + rng.normal(0, 1, 3) * np.array([1.5, 1.5, 2.5])
                    nsats = int(rng.integers(8, 11)); cn0 = rng.normal(40, 2)
                elif scenario == "jump" and fix is not None:
                    fix = p + spoof["u"] * spoof["mag"] + rng.normal(0, 1, 3) * np.array([1.2, 1.2, 2.0])
                    nsats = int(rng.integers(9, 13)); cn0 = rng.normal(46, 2)
                elif scenario == "drift" and fix is not None:
                    fix = p + spoof["u"] * spoof["rate"] * (tk - spoof["t_on"]) + rng.normal(0, 1, 3) * np.array([1.2, 1.2, 2.0])
                    nsats = int(rng.integers(9, 13)); cn0 = rng.normal(46, 2)
                spoofed = True
            else:
                spoofed = False
            if fix is not None:
                is_sp = bool(spoofed and (scenario != "meacon" or z != "outdoor"))
                if scenario == "meacon" and is_sp and np.linalg.norm(p[:2] - spoof["rep"][:2]) >= 60:
                    is_sp = False
                meas["gnss"].append((k, fix, nsats, cn0, is_sp))
                feat_acc["nsats"] = max(feat_acc["nsats"], nsats)
                feat_acc["cn0"].append(cn0)
        # --- 1 Hz feature epoch
        if (k + 1) % every(1) == 0:
            feats.append((k, len(feat_acc["uwb"]),
                          float(np.mean(feat_acc["mag"])) if feat_acc["mag"] else 0.0,
                          feat_acc["nsats"],
                          float(np.mean(feat_acc["cn0"])) if feat_acc["cn0"] else 0.0,
                          int(np.bincount(traj["ctx"][max(0, k - 49):k + 1], minlength=3).argmax())))
            feat_acc = {"uwb": set(), "mag": [], "nsats": 0, "cn0": []}
    return dict(imu_f=imu_f, imu_az=imu_az, imu_wz=imu_wz, meas=meas,
                feats=np.array(feats, float), spoof=spoof)
