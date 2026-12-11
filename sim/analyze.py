"""Aggregate Monte Carlo output into summary statistics and LaTeX tables."""
import json, os, gzip, numpy as np, sys
import env
TR = env.reference_trajectory()
CTX5 = TR["ctx"][::10]
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
PLM = ["EKF", "EKF-G", "Prop-F", "Prop"]
ORDER = ["DR", "EKF", "EKF-G", "RS-noctx", "Prop-F", "Prop"]

cal = json.load(open(f"{OUT}/calib.json"))
main = json.load(gzip.open(f"{OUT}/main.json.gz", "rt")) if os.path.exists(f"{OUT}/main.json.gz") and not os.path.exists(f"{OUT}/main.json") else json.load(open(f"{OUT}/main.json"))
sens = json.load(open(f"{OUT}/sens.json")) if os.path.exists(f"{OUT}/sens.json") else []

# --- protection-level calibration on disjoint runs (consumer IMU, nominal)
qcal = {}
for m in PLM:
    r = np.concatenate([np.array(c["m"][m]["_r"]) for c in cal if c["imu"] == "consumer"])
    qcal[m] = float(np.quantile(r, 0.999))

S = {"qcal": qcal, "n_cal": sum(c["imu"] == "consumer" for c in cal)}


def agg(runs, m, key):
    v = np.array([r["m"][m][key] for r in runs], float)
    return float(np.mean(v)), float(np.std(v)), float(np.median(v))


def pooled_cep(runs, m, ctx=None):
    # pooled from per-run percentiles is not exact; use pooled 5 Hz errors when available
    e = []
    for r in runs:
        ee = np.array(r["m"][m]["_e"]) if "_e" in r["m"][m] else None
        if ee is None:
            return None
        if ctx is not None:
            ee = ee[CTX5 == ctx]
        e.append(ee)
    e = np.concatenate(e)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), cep50=float(np.median(e)), cep95=float(np.percentile(e, 95)))


for sc in ("nominal", "meacon", "jump", "drift"):
    runs = [r for r in main if r["scenario"] == sc and r["imu"] == "consumer"]
    d = {"n": len(runs)}
    for m in ORDER:
        dm = {}
        for c, n in ((None, "all"), (0, "out"), (1, "tr"), (2, "in")):
            dm[n] = pooled_cep(runs, m, c)
        dm["rmse_run_mean"], dm["rmse_run_sd"], _ = agg(runs, m, "rmse")
        dm["handover_rmse"] = agg(runs, m, "rmse_handover")[0]
        dm["jump_max_mean"] = agg(runs, m, "jump_max")[0]
        dm["jump_max_p95"] = float(np.percentile([r["m"][m]["jump_max"] for r in runs], 95))
        if m in PLM:
            rr = np.concatenate([np.array(r["m"][m]["_r"]) for r in runs])
            sl = np.concatenate([np.array(r["m"][m]["_sl"]) for r in runs])
            cx = np.tile(CTX5, len(runs))
            q = qcal[m]
            dm["pl"] = {"cover": float(np.mean(rr <= q)), "cover_gauss": float(np.mean(rr <= 3.717)),
                        "mi_rate": float(np.mean(rr > q)),
                        **{f"cover_{n}": float(np.mean(rr[cx == c] <= q)) for c, n in ((0, "out"), (1, "tr"), (2, "in"))},
                        **{f"mean_{n}": float(np.mean(q * sl[cx == c])) for c, n in ((0, "out"), (1, "tr"), (2, "in"))}}
        d[m] = dm
    # context classification
    d["ctx"] = {k: float(np.mean([r["ctx"][k] for r in runs])) for k in runs[0]["ctx"]}
    if sc != "nominal":
        sp = [r["spoof"] for r in runs]
        d["spoof"] = {
            "on_tpr": float(np.mean([s["on_tpr"] for s in sp])),
            "off_tpr": float(np.mean([s["off_tpr"] for s in sp])),
            "on_fpr": float(np.mean([s["on_fpr"] for s in sp])),
            "off_fpr": float(np.mean([s["off_fpr"] for s in sp])),
            "detected_frac": float(np.mean([s["delay"] is not None for s in sp])),
            "delay_med": float(np.median([s["delay"] for s in sp if s["delay"] is not None])) if any(s["delay"] is not None for s in sp) else None,
            "delay_p90": float(np.percentile([s["delay"] for s in sp if s["delay"] is not None], 90)) if any(s["delay"] is not None for s in sp) else None,
            **{f"acc_{b}": float(np.mean([s[f"acc_{b}"] for s in sp])) for b in ("EKF", "EKF-G", "RS-noctx")},
        }
    else:
        sp = [r["spoof"] for r in runs]
        d["spoof"] = {"on_fpr": float(np.mean([s["on_fpr"] for s in sp])), "off_fpr": float(np.mean([s["off_fpr"] for s in sp])),
                      "on_fpr_out": float(np.mean([s["on_fpr_out"] for s in sp if s["on_fpr_out"] is not None])),
                      "false_alarm_runs": None}
    S[sc] = d

# false alarms in nominal: runs with any alarm (detected via online flags among outdoor fixes)
nom = [r for r in main if r["scenario"] == "nominal" and r["imu"] == "consumer"]
fa = 0
for r in nom:
    sc_ = r["spoof"]["scores"]
    if sc_ is None:
        continue
    cus = np.array(sc_["cusum"]); dct = np.array(sc_["dct"])
    from scipy.stats import chi2
    if (cus > 60).any() or (dct > chi2.ppf(1 - 1e-4, 2)).any():
        fa += 1
S["nominal"]["spoof"]["false_alarm_runs"] = fa

# industrial IMU
ind = [r for r in main if r["imu"] == "industrial"]
S["industrial"] = {"n": len(ind), **{m: {k: agg(ind, m, k)[0] for k in ("rmse", "rmse_out", "rmse_tr", "rmse_in", "cep95")} for m in ORDER}}

# sensitivity
sens_t = {}
for r in sens:
    key = f'{r["n_room"]}_{r["p_nlos"]}'
    for m, v in r["m"].items():
        sens_t.setdefault(key, {}).setdefault(m, []).append((v["rmse_in"], v["cep95_in"], v["rmse"]))
S["sens"] = {k: {m: {"rmse_in": float(np.mean([a[0] for a in v])), "cep95_in": float(np.mean([a[1] for a in v])),
                     "rmse": float(np.mean([a[2] for a in v])), "n": len(v)} for m, v in d.items()} for k, d in sens_t.items()}

json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps({k: S[k] for k in ("qcal",)}, indent=1))
for sc in ("nominal", "meacon", "jump", "drift"):
    print("==", sc, S[sc]["ctx"], S[sc]["spoof"])
    for m in ORDER:
        d = S[sc][m]
        pl = d.get("pl", {})
        print(f"  {m:9s} all={d['all']['rmse']:.2f}/{d['all']['cep50']:.2f}/{d['all']['cep95']:.2f} out={d['out']['rmse']:.2f} tr={d['tr']['rmse']:.2f} in={d['in']['rmse']:.2f} ho={d['handover_rmse']:.2f} jump={d['jump_max_mean']:.2f}/{d['jump_max_p95']:.2f} "
              + (f"cov={pl['cover']:.4f} ({pl['cover_out']:.4f},{pl['cover_tr']:.4f},{pl['cover_in']:.4f}) PL=({pl['mean_out']:.2f},{pl['mean_tr']:.2f},{pl['mean_in']:.2f})" if pl else ""))
print("industrial", {m: {k: round(v, 2) for k, v in S["industrial"][m].items()} for m in ORDER})
for k in sorted(S["sens"]):
    print(k, {m: round(v["rmse_in"], 2) for m, v in S["sens"][k].items()})
