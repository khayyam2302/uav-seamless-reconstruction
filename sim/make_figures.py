import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy.stats import chi2
import env, estimators as E

OUT = "out"; FIG = sys.argv[1] if len(sys.argv) > 1 else "../paper/figures"
C = {"DR": "#666666", "EKF": "#f47230", "EKF-G": "#257de0", "RS-noctx": "#f2a600", "Prop-F": "#00b894", "Prop": "#008a17"}
LS = {"DR": ":", "EKF": "--", "EKF-G": "-.", "RS-noctx": (0, (3, 1, 1, 1)), "Prop-F": (0, (5, 2)), "Prop": "-"}
LAB = {"DR": "DR", "EKF": "EKF", "EKF-G": "EKF-G", "RS-noctx": "RS (no context)", "Prop-F": "Proposed (forward)", "Prop": "Proposed (smoothed)"}
ORDER = ["DR", "EKF", "EKF-G", "RS-noctx", "Prop-F", "Prop"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
                     "legend.frameon": False, "lines.linewidth": 1.2, "savefig.dpi": 300})
TR = env.reference_trajectory()
S = json.load(open(f"{OUT}/summary.json"))
main = json.load(open(f"{OUT}/main.json"))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    plt.close(fig)


def shade(ax, t, ctx):
    for c, col in ((env.CTX_IN, "#f0f0f0"), (env.CTX_TR, "#fde9d9")):
        m = (ctx == c).astype(int)
        st = np.where(np.diff(np.r_[0, m]) == 1)[0]; en = np.where(np.diff(np.r_[m, 0]) == -1)[0]
        for a, b in zip(st, en):
            ax.axvspan(t[a], t[b], color=col, lw=0, zorder=0)


# ---------------- Fig. 1: facility + case (meacon) --------------------------
fac = env.Facility()
d = env.simulate(TR, fac, np.random.default_rng(1001), scenario="meacon")
R = E.run_methods(d, TR, fac, "consumer", methods=["EKF-G", "Prop"])
np.savez_compressed(f"{OUT}/case_meacon.npz", p=TR["p"], ekfg=R["EKF-G"][0][:, :3], prop=R["Prop"][0][:, :3], propf=R["Prop-F"][0][:, :3])
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.22})
a = ax[0]
for name, (x0, x1, y0, y1) in env.ROOMS.items():
    a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#f5f5f5", ec="#444444", lw=0.8, zorder=1))
    a.text((x0 + x1) / 2, y1 + 2, name, ha="center", fontsize=7, color="#444444")
for dc in env.DOORS:
    a.plot([dc[0] - 4, dc[0] + 4], [0, 0], color="white", lw=2.5, zorder=2)
    a.add_patch(Circle(dc, env.TRANSITION_RADIUS, fc="#fde9d9", ec="none", alpha=0.8, zorder=1.5))
a.scatter(fac.anchors[:, 0], fac.anchors[:, 1], marker="^", s=18, c="#191919", zorder=5, label="UWB anchor")
rep = d["spoof"]["rep"]
a.scatter([rep[0]], [rep[1]], marker="x", s=30, c="#ec4647", zorder=6, label="GNSS repeater")
a.plot(TR["p"][:, 0], TR["p"][:, 1], color="#191919", lw=0.9, label="Truth", zorder=3)
a.plot(R["EKF-G"][0][:, 0], R["EKF-G"][0][:, 1], color=C["EKF-G"], ls=LS["EKF-G"], lw=0.9, label="EKF-G", zorder=4)
a.plot(R["Prop"][0][:, 0], R["Prop"][0][:, 1], color=C["Prop"], lw=0.9, label="Proposed", zorder=4)
a.set_aspect("equal"); a.set_xlabel("East (m)"); a.set_ylabel("North (m)")
a.set_xlim(-55, 200); a.set_ylim(-112, 40)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5, ncol=3, handlelength=1.6)
a.set_title("(a) Facility, anchors and meaconing case", fontsize=8)
b = ax[1]
t = TR["t"]
shade(b, t, TR["ctx"])
for m, X in (("EKF-G", R["EKF-G"][0]), ("Prop-F", R["Prop-F"][0]), ("Prop", R["Prop"][0])):
    e = np.hypot(*(X[:, :2] - TR["p"][:, :2]).T)
    b.semilogy(t, np.maximum(e, 1e-2), color=C[m], ls=LS[m], label=LAB[m])
b.axvline(d["spoof"]["t_on"], color="#ec4647", lw=0.8); b.text(d["spoof"]["t_on"] + 2, 30, "repeater on", color="#ec4647", fontsize=6.5)
b.set_xlabel("Time (s)"); b.set_ylabel("Horizontal error (m)"); b.set_xlim(0, t[-1]); b.set_ylim(0.01, 100)
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5, ncol=2)
b.set_title("(b) Error (grey: indoor, peach: transition)", fontsize=8)
save(fig, "fig_case")

# ---------------- Fig. 2: nominal CDF + per-context RMSE ---------------------
nom = [r for r in main if r["scenario"] == "nominal" and r["imu"] == "consumer"]
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={"wspace": 0.3})
for m in ORDER:
    e = np.sort(np.concatenate([r["m"][m]["_e"] for r in nom]))
    ax[0].semilogx(e, np.arange(1, len(e) + 1) / len(e), color=C[m], ls=LS[m], label=LAB[m])
ax[0].set_xlim(0.02, 30); ax[0].set_xlabel("Horizontal error (m)"); ax[0].set_ylabel("Empirical CDF")
ax[0].legend(fontsize=6.5, loc="upper left"); ax[0].set_title("(a) Nominal, 100 runs pooled", fontsize=8)
w = 0.13; x = np.arange(4)
for i, m in enumerate(ORDER):
    v = [S["nominal"][m][k]["rmse"] for k in ("out", "tr", "in", "all")]
    ax[1].bar(x + (i - 2.5) * w, v, w * 0.9, color=C[m], label=LAB[m])
ax[1].set_xticks(x); ax[1].set_xticklabels(["Outdoor", "Transition", "Indoor", "All"])
ax[1].set_yscale("log"); ax[1].set_ylabel("Horizontal RMSE (m)"); ax[1].set_title("(b) RMSE by true context (colors as in (a))", fontsize=8)
save(fig, "fig_nominal")

# ---------------- Fig. 3: spoofing --------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.6), gridspec_kw={"wspace": 0.42})
scs = ("meacon", "jump", "drift"); x = np.arange(3)
for i, m in enumerate(["EKF", "EKF-G", "RS-noctx", "Prop-F", "Prop"]):
    v = [S[s][m]["all"]["rmse"] for s in scs]
    ax[0].bar(x + (i - 2) * 0.16, v, 0.15, color=C[m], label=LAB[m])
ax[0].set_xticks(x); ax[0].set_xticklabels(["Meacon.", "Jump", "Drift"])
ax[0].set_yscale("log"); ax[0].set_ylabel("Horizontal RMSE (m)"); ax[0].set_ylim(0.2, 2000)
ax[0].legend(fontsize=5.6, loc="upper center", ncol=2, handlelength=1.0, columnspacing=0.6)
ax[0].set_title("(a) Accuracy under attack", fontsize=8)
# ROC for the two outdoor tests (per-fix scores, online forward pass)
for s, key, lab, col in (("jump", "cusum", "CUSUM, jump", "#257de0"), ("drift", "dct", "Displacement test, drift", "#00b894"),
                         ("drift", "cusum", "CUSUM, drift", "#f47230")):
    pos, neg = [], []
    for r in [r for r in main if r["scenario"] == s]:
        sc_ = r["spoof"]["scores"]; v = np.array(sc_[key]); sp = np.array(sc_["sp"], bool); cx = np.array(sc_["ctx"])
        pos.append(v[sp])
    for r in nom:
        sc_ = r["spoof"]["scores"]; v = np.array(sc_[key]); cx = np.array(sc_["ctx"])
        neg.append(v[cx == 0])
    pos = np.concatenate(pos); neg = np.concatenate(neg)
    th = np.unique(np.r_[pos, neg]); th = th[np.linspace(0, len(th) - 1, 400).astype(int)]
    tpr = [(pos >= t_).mean() for t_ in th]; fpr = [(neg >= t_).mean() for t_ in th]
    ax[1].plot(fpr, tpr, color=col, label=lab)
ax[1].set_xscale("log"); ax[1].set_xlim(1e-4, 1); ax[1].set_ylim(0, 1.02)
ax[1].set_xlabel("False-positive rate"); ax[1].set_ylabel("Per-fix detection rate")
ax[1].legend(fontsize=6, loc="lower right"); ax[1].set_title("(b) Per-fix ROC, online statistics", fontsize=8)
# detection delay distribution
dl = {s: [r["spoof"]["delay"] for r in main if r["scenario"] == s and r["spoof"]["delay"] is not None] for s in scs}
ax[2].boxplot([dl[s] for s in scs], tick_labels=["Meaconing", "Jump", "Drift"], widths=0.5,
              medianprops=dict(color="#191919"), flierprops=dict(markersize=3))
ax[2].set_ylabel("Detection delay (s)"); ax[2].set_title("(c) Online detection delay", fontsize=8)
save(fig, "fig_spoof")

# ---------------- Fig. 4: integrity (Stanford-type) ----------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
for a, m in zip(ax, ("EKF-G", "Prop")):
    q = S["qcal"][m]
    E_, PL = [], []
    for r in [r for r in main if r["imu"] == "consumer" and r["scenario"] in ("nominal", "meacon", "jump", "drift")]:
        rr = np.array(r["m"][m]["_r"]); sl = np.array(r["m"][m]["_sl"])
        E_.append(rr * sl); PL.append(q * sl)
    E_ = np.concatenate(E_); PL = np.concatenate(PL)
    h = a.hist2d(np.clip(E_, 1e-3, 1e3), np.clip(PL, 1e-3, 1e3), bins=[np.logspace(-3, 2.5, 70), np.logspace(-2, 2, 60)],
                 cmap="Blues", norm=matplotlib.colors.LogNorm())
    a.plot([1e-3, 1e3], [1e-3, 1e3], color="#191919", lw=0.8)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-3, 3e2); a.set_ylim(1e-2, 1e2)
    mi = np.mean(E_ > PL)
    a.text(0.03, 0.93, f"error > PL: {100*mi:.2f}% of epochs", transform=a.transAxes, fontsize=7)
    a.set_xlabel("Horizontal error (m)"); a.set_ylabel("Protection level (m)")
    a.set_title(f"({'a' if m=='EKF-G' else 'b'}) {LAB[m]}, all four scenarios", fontsize=8)
save(fig, "fig_integrity")

# ---------------- Fig. 5: sensitivity -------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw={"wspace": 0.3})
nr = (3, 4, 6, 8)
for j, p in enumerate((0.0, 0.2, 0.4)):
    for m, mk in (("EKF-G", "o"), ("RS-noctx", "s"), ("Prop", "^")):
        v = [S["sens"][f"{n}_{p}"][m]["rmse_in"] for n in nr]
        ax[0].plot(nr, v, color=C[m], marker=mk, ms=4, ls=["-", "--", ":"][j], label=LAB[m] if j == 0 else None)
ax[0].set_yscale("log"); ax[0].set_xlabel("UWB anchors per room"); ax[0].set_ylabel("Indoor RMSE (m)")
from matplotlib.lines import Line2D
l1 = ax[0].legend(fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.62))
ax[0].add_artist(l1)
ax[0].legend(handles=[Line2D([], [], color="#666666", ls=l) for l in ("-", "--", ":")], labels=["NLOS 0", "NLOS 0.2", "NLOS 0.4"],
             fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.12))
ax[0].set_title("(a) Anchors and NLOS, indoor", fontsize=8)
ind = S["industrial"]
x = np.arange(4)
for i, m in enumerate(["DR", "EKF-G", "RS-noctx", "Prop"]):
    v = [ind[m][k] for k in ("rmse_out", "rmse_tr", "rmse_in", "rmse")]
    ax[1].bar(x + (i - 1.5) * 0.2, v, 0.18, color=C[m], label=LAB[m])
ax[1].set_xticks(x); ax[1].set_xticklabels(["Outdoor", "Transition", "Indoor", "All"]); ax[1].set_yscale("log")
ax[1].set_ylabel("Horizontal RMSE (m)"); ax[1].set_ylim(0.05, 60); ax[1].legend(fontsize=6, ncol=2, loc="upper center"); ax[1].set_title("(b) Industrial-grade IMU, nominal", fontsize=8)
save(fig, "fig_sens")
print("figures done")
