"""Monte Carlo driver. Usage: python run_mc.py <out.json> [--sens]"""
import sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import chi2
import env, estimators as E

KAPPA = float(np.sqrt(chi2.ppf(1 - 1e-3, 2)))   # 2-D protection-level multiplier
TR = env.reference_trajectory()
STEP5 = 10                                      # 5 Hz error subsampling


def handover_windows(ctx, half=5.0):
    """IMU index ranges +/- half seconds around every door crossing."""
    io = np.where(ctx == env.CTX_OUT, 0, 1)
    ks = np.where(np.diff(io) != 0)[0]
    # door crossings = outdoor <-> transition switches; take centre of each transition block
    tr = (ctx == env.CTX_TR).astype(int)
    st = np.where(np.diff(np.r_[0, tr]) == 1)[0]; en = np.where(np.diff(np.r_[tr, 0]) == -1)[0]
    h = int(half / env.DT)
    return [(max(0, (a + b) // 2 - h - (b - a) // 2), min(len(ctx) - 1, (a + b) // 2 + h + (b - a) // 2)) for a, b in zip(st, en)]


def metrics(X, P, ctx, ptrue, with_pl):
    e = np.hypot(X[:, 0] - ptrue[:, 0], X[:, 1] - ptrue[:, 1])
    m = dict(rmse=float(np.sqrt(np.mean(e ** 2))), cep50=float(np.median(e)), cep95=float(np.percentile(e, 95)),
             emax=float(e.max()))
    for c, n in ((0, "out"), (1, "tr"), (2, "in")):
        ec = e[ctx == c]
        m[f"rmse_{n}"] = float(np.sqrt(np.mean(ec ** 2)))
        m[f"cep50_{n}"] = float(np.median(ec)); m[f"cep95_{n}"] = float(np.percentile(ec, 95))
    # handover
    W = handover_windows(ctx)
    hr, jumps = [], []
    for a, b in W:
        hr.append(e[a:b]);
        d = (X[a + 50:b, :2] - X[a:b - 50, :2]) - (ptrue[a + 50:b, :2] - ptrue[a:b - 50, :2])
        jumps.append(np.hypot(d[:, 0], d[:, 1]).max())
    m["rmse_handover"] = float(np.sqrt(np.mean(np.concatenate(hr) ** 2)))
    m["jump_max"] = float(np.max(jumps))
    if with_pl:
        Ph = P[:, 0:2, 0:2]
        lam = np.linalg.eigvalsh(Ph)[:, -1]
        sl = np.sqrt(np.maximum(lam, 1e-12))
        m["_r"] = (e / sl)[::STEP5].round(3).tolist()      # normalised error
        m["_sl"] = sl[::STEP5].round(4).tolist()
    m["_e"] = e[::STEP5].round(3).tolist()
    return m


def one(args):
    seed, scenario, imu, n_room, p_nlos, methods, keep = args
    fac = env.Facility(n_room=n_room)
    rng = np.random.default_rng(seed)
    d = env.simulate(TR, fac, rng, imu=imu, p_nlos=p_nlos, scenario=scenario)
    R = E.run_methods(d, TR, fac, imu, methods=methods)
    ctx = TR["ctx"]
    out = dict(seed=seed, scenario=scenario, imu=imu, n_room=n_room, p_nlos=p_nlos, m={})
    for mth in methods:
        X, P, gl = R[mth]
        mm = metrics(X, P, ctx, TR["p"], with_pl=mth in ("Prop", "Prop-F", "EKF-G", "EKF"))
        if not keep:
            for kk in ("_e", "_r", "_sl"):
                mm.pop(kk, None)
        out["m"][mth] = mm
    if "Prop-F" in methods and "Prop-F" not in R:
        pass
    if "Prop" in methods:
        X, P, gl = R["Prop-F"]
        out["m"]["Prop-F"] = metrics(X, P, ctx, TR["p"], with_pl=True)
        if not keep:
            for kk in ("_e", "_r", "_sl"):
                out["m"]["Prop-F"].pop(kk, None)
    # context accuracy (1 Hz)
    f = d["feats"]; lab = f[:, 5].astype(int)
    cx = R["_ctx"]
    a_full, s_full = E.hmm(f, True)
    rule = np.where(f[:, 3] >= 4, 0, 2)
    nb = lab != 1
    out["ctx"] = dict(acc3_guard_s=float(np.mean(cx["cs"].argmax(1) == lab)),
                      acc3_guard_f=float(np.mean(cx["cf"].argmax(1) == lab)),
                      acc3_plain_s=float(np.mean(s_full.argmax(1) == lab)),
                      acc2_guard_s=float(np.mean(np.where(cx["cs"][nb].argmax(1) == 0, 0, 2) == lab[nb])),
                      acc2_rule=float(np.mean(rule[nb] == lab[nb])))
    # GNSS / spoofing logs
    G = d["meas"]["gnss"]
    if len(G) and "Prop" in methods:
        sp = np.array([g[4] for g in G]); gk = np.array([g[0] for g in G])
        gctx = ctx[gk]
        on = R["Prop"][2]["online"]; off = R["Prop"][2]["excl"]
        s = dict(n_sp=int(sp.sum()), n_gen=int((~sp).sum()),
                 on_tpr=float(on["flag"][sp].mean()) if sp.any() else None,
                 on_fpr=float(on["flag"][~sp].mean()),
                 off_tpr=float(off[sp].mean()) if sp.any() else None,
                 off_fpr=float(off[~sp].mean()),
                 on_fpr_out=float(on["flag"][(~sp) & (gctx == 0)].mean()) if ((~sp) & (gctx == 0)).any() else None)
        t_on = d["spoof"]["t_on"]
        if t_on is not None:
            ks_flag = gk[on["flag"] & sp]
            s["delay"] = float(ks_flag.min() * env.DT - t_on) if len(ks_flag) else None
            alarms = [ka * env.DT - t_on for ka in on["alarm_k"] if ka * env.DT >= t_on - 1]
            s["alarm_delay"] = float(min(alarms)) if alarms else None
            for b in ("EKF", "EKF-G", "RS-noctx"):
                if b in R:
                    s[f"acc_{b}"] = float(R[b][2]["used"][sp].mean())
        s["scores"] = dict(cusum=np.round(on["cusum"], 2).tolist(), dct=np.round(on["dct"], 2).tolist(),
                           nis=np.round(np.nan_to_num(on["nis"]), 2).tolist(), implaus=on["implaus"].astype(int).tolist(),
                           sp=sp.astype(int).tolist(), ctx=gctx.astype(int).tolist(), k=gk.tolist()) if keep else None
        out["spoof"] = s
    return out


if __name__ == "__main__":
    outp = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "main"
    jobs = []
    if mode == "main":
        NR = int(sys.argv[3]) if len(sys.argv) > 3 else 100
        for sc in ("nominal", "meacon", "jump", "drift"):
            for s in range(NR):
                jobs.append((3000 + s, sc, "consumer", 4, 0.2, E.METHODS[:4] + ["Prop"], True))
        for s in range(NR // 2):
            jobs.append((6000 + s, "nominal", "industrial", 4, 0.2, E.METHODS[:4] + ["Prop"], False))
    elif mode == "calib":
        for s in range(20):
            jobs.append((20000 + s, "nominal", "consumer", 4, 0.2, E.METHODS[:4] + ["Prop"], True))
        for s in range(10):
            jobs.append((25000 + s, "nominal", "industrial", 4, 0.2, E.METHODS[:4] + ["Prop"], True))
    elif mode == "sens":
        NR = int(sys.argv[3]) if len(sys.argv) > 3 else 30
        for n_room in (3, 4, 6, 8):
            for p in (0.0, 0.2, 0.4):
                for s in range(NR):
                    jobs.append((9000 + s, "nominal", "consumer", n_room, p, ["EKF-G", "RS-noctx", "Prop"], False))
    t0 = time.time()
    with Pool(4) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            res.append(r)
            if i % 20 == 0:
                print(i, len(jobs), round(time.time() - t0), flush=True)
    json.dump(res, open(outp, "w"))
    print("done", len(res), round(time.time() - t0))
