import json, sys
S = json.load(open("out/summary.json")); P = sys.argv[1] if len(sys.argv) > 1 else "../paper"
LAB = {"DR": "DR", "EKF": "EKF", "EKF-G": "EKF-G", "RS-noctx": "RS (no context)", "Prop-F": "Proposed (fwd.)", "Prop": "Proposed (smoothed)"}
ORDER = ["DR", "EKF", "EKF-G", "RS-noctx", "Prop-F", "Prop"]
f = lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}"
n = S["nominal"]
rows = []
for m in ORDER:
    d = n[m]
    rows.append(f"{LAB[m]} & {f(d['out']['rmse'])} & {f(d['tr']['rmse'])} & {f(d['in']['rmse'])} & {f(d['all']['rmse'])} & {f(d['all']['cep50'])} & {f(d['all']['cep95'])} & {f(d['handover_rmse'])} & {f(d['jump_max_mean'])} \\\\")
open(f"{P}/tab_nominal.tex", "w").write(r"""\begin{table*}[t]
\centering
\caption{Nominal Horizontal Error (m)}\label{tab:nominal}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{RMSE by true context} & & & \multicolumn{2}{c}{Doorway handover ($\pm$5 s)} \\
\cmidrule(lr){2-5}\cmidrule(lr){8-9}
Method & Outdoor & Transition & Indoor & All & CEP50 & CEP95 & RMSE & Max 1-s jump \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (n["n"], "\n".join(rows)))
# spoof table
rows = []
for m in ["EKF", "EKF-G", "RS-noctx", "Prop-F", "Prop"]:
    v = [S[s][m]["all"]["rmse"] for s in ("meacon", "jump", "drift")]
    c = [S[s][m]["all"]["cep95"] for s in ("meacon", "jump", "drift")]
    rows.append(f"{LAB[m]} & " + " & ".join(f"{f(a)} / {f(b)}" for a, b in zip(v, c)) + " \\\\")
det = []
for k, lab in (("on_tpr", "Spoofed fixes flagged online (\\%)"), ("off_tpr", "Spoofed fixes excluded offline (\\%)"),
               ("on_fpr", "Genuine fixes flagged online (\\%)"), ("off_fpr", "Genuine fixes excluded offline (\\%)")):
    det.append(f"{lab} & " + " & ".join(f"{100*S[s]['spoof'][k]:.1f}" for s in ("meacon", "jump", "drift")) + " \\\\")
det.append("Median / 90th pct. delay (s) & " + " & ".join(f"{S[s]['spoof']['delay_med']:.2f} / {S[s]['spoof']['delay_p90']:.2f}" for s in ("meacon", "jump", "drift")) + " \\\\")
det.append("Spoofed fixes used by EKF-G (\\%) & " + " & ".join(f"{100*S[s]['spoof']['acc_EKF-G']:.1f}" for s in ("meacon", "jump", "drift")) + " \\\\")
open(f"{P}/tab_spoof.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Spoofing Results}\label{tab:spoof}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccc@{}}
\toprule
 & Meaconing & Jump & Drift \\
\midrule
\multicolumn{4}{@{}l}{\emph{Horizontal RMSE / CEP95 (m)}}\\
%s
\midrule
\multicolumn{4}{@{}l}{\emph{GNSS screening by the proposed method}}\\
%s
\bottomrule
\end{tabular}
\end{table}
""" % (S["meacon"]["n"], "\n".join(rows), "\n".join(det)))
# integrity
rows = []
for m in ["EKF", "EKF-G", "Prop-F", "Prop"]:
    p = S["nominal"][m]["pl"]
    cov_all = sum(S[s][m]["pl"]["cover"] for s in ("nominal", "meacon", "jump", "drift")) / 4
    rows.append(f"{LAB[m]} & {S['qcal'][m]:.1f} & {100*p['cover_gauss']:.1f} & {100*p['cover']:.2f} & {100*cov_all:.2f} & {f(p['mean_out'])} & {f(p['mean_tr'])} & {f(p['mean_in'])} \\\\")
open(f"{P}/tab_integrity.tex", "w").write(r"""\begin{table}[t]
\centering
\caption{Protection-Level Coverage and Size}\label{tab:integrity}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & & \multicolumn{3}{c}{Coverage (\%%)} & \multicolumn{3}{c}{Mean PL (m)}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Method & $\gamma$ & Gauss. & Nom. & 4 scen. & Out & Trans. & In \\
\midrule
%s
\bottomrule
\end{tabular}
\\[2pt]{\scriptsize Gauss.: $\gamma=3.72$ (99.9\%% for a consistent 2-D Gaussian). Nom.: calibrated $\gamma$, nominal test flights. 4 scen.: mean over the four scenarios.}
\end{table}
""" % "\n".join(rows))
print("tables done")
