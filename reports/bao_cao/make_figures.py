"""Vẽ hình cho báo cáo (đọc reports/*.csv và data/train.csv).

    .venv/Scripts/python.exe reports/bao_cao/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
OUT = Path(__file__).resolve().parent / "hinh"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
COL_W = 3.0  # inch, gần bằng độ rộng một cột của template

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 7.5, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def fig_eda():
    d = pd.read_csv(ROOT / "data" / "train.csv")
    base = d.is_fraud.mean()
    bins = [0, 20, 30, 50, 100, 200, 400, 600, 800, 1000, 1e9]
    labels = ["≤20", "20–30", "30–50", "50–100", "100–200", "200–400", "400–600", "600–800", "800–1k", ">1k"]
    amt = d.groupby(pd.cut(d.amount_usd, bins, labels=labels), observed=False).is_fraud.mean() * 100

    groups = [
        ("ip_country_mismatch", True, "ip_country_mismatch"),
        ("is_ai_generated_scam_attempt", True, "is_ai_generated_scam_attempt"),
        ("billing_shipping_mismatch", True, "billing_shipping_mismatch"),
        ("is_foreign_transaction", True, "is_foreign_transaction"),
        ("merchant_category", "Gift Cards", "merchant_category = Gift Cards"),
        ("used_vpn", True, "used_vpn"),
        ("auth_method", "No Authentication", "auth_method = No Authentication"),
        ("is_new_merchant", True, "is_new_merchant"),
        ("auth_method", "Biometric", "auth_method = Biometric"),
    ]
    rates = [(lab, d.loc[d[c] == v, "is_fraud"].mean() * 100) for c, v, lab in groups]

    fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 3.9), gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.75})
    x = np.arange(len(amt))
    a.bar(x, amt.values, width=0.7, color=BLUE)
    a.axhline(base * 100, color=INK2, lw=0.7, ls="--")
    a.text(-0.4, base * 100 + 0.15, f"trung bình {base*100:.2f}%", ha="left", va="bottom", color=INK2, fontsize=6.5)
    a.set_xticks(x, labels, rotation=35, ha="right")
    a.set_ylabel("Tỷ lệ gian lận (%)")
    a.set_xlabel("amount_usd")
    a.set_title("(a) Theo khoảng số tiền", loc="left")

    lab, val = zip(*rates)
    yy = np.arange(len(lab))[::-1]
    b.barh(yy, val, height=0.65, color=[GRAY if v < base * 100 else ORANGE for v in val])
    b.axvline(base * 100, color=INK2, lw=0.7, ls="--")
    for yi, v in zip(yy, val):
        b.text(v + 0.3, yi, f"{v:.1f}%", va="center", fontsize=6.5, color=INK)
    b.set_yticks(yy, lab, fontsize=6.3)
    b.set_xlabel("Tỷ lệ gian lận (%)")
    b.set_xlim(0, 19)
    b.set_title("(b) Theo nhóm và cờ rủi ro", loc="left")
    save(fig, "h1_eda.png")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.85, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec=INK2, size=6.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.1)

    def down(y0, y1, x=5.0):
        ax.annotate("", xy=(x, y1), xytext=(x, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2, mutation_scale=8))

    def tag(y, text):
        ax.text(0.0, y, text, ha="left", va="center", fontsize=6.2, color=INK2, style="italic")

    box(1.6, 8.9, 7.85, 1.0, "Dữ liệu: 24 feature (13 số, 5 phân loại, 6 bool)", fc="#f4f4f4")
    down(8.9, 8.35)
    tag(7.45, "Biểu diễn")
    reps = ["Target encoding\n(cross-fitting) → logit", "Frequency encoding\n(log(1 + số lần))",
            "Quantile → spline\n(chỉ Logistic)", "One-hot / giữ cột gốc"]
    for i, t in enumerate(reps):
        box(1.6 + (i % 2) * 4.0, 7.1 if i < 2 else 5.75, 3.85, 1.15, t, fc="#e8f1fc", ec=BLUE)
    ax.text(5.0, 5.35, "học riêng trên phần train của từng fold", ha="center", fontsize=6, color=INK2, style="italic")
    down(5.15, 4.6)
    tag(3.7, "Model")
    models = ["XGBoost\nsâu 2\n+ enc", "HGB\n4 lá\n+ enc", "Logistic\nv2\n+ enc", "HGB\n5 lá\n(gốc)", "XGBoost\nsâu 2\n(gốc)"]
    w, gap, x0 = 1.45, 0.15, 1.6
    for i, t in enumerate(models):
        box(x0 + i * (w + gap), 2.95, w, 1.55, t, fc="#fff0e8", ec=ORANGE, size=6.2)
    down(2.95, 2.25)
    tag(1.6, "Trộn")
    box(1.6, 1.0, 7.85, 1.2, "Trung bình có trọng số trên thang log-odds\n(trọng số ≥ 0, tổng bằng 1) → xác suất gian lận", fc="#f4f4f4")
    save(fig, "h2_pipeline.png")


def fig_progress():
    s = pd.read_csv(REP / "scores.csv").drop_duplicates("run", keep="last").set_index("run").oof_auc
    rows = [
        ("Random Forest", [("Baseline", s["random_forest_baseline"]), ("Tuning", s["random_forest_tuned_nofe"])]),
        ("HGB", [("Baseline", s["boosting_baseline"]), ("Tuning", s["boosting_tuned"]), ("Encoding", s["boosting_te_l4"])]),
        ("Logistic", [("Baseline", s["logistic_baseline"]), ("Spline", s["logistic_spline_tuned"]), ("Encoding", s["logistic_tuned_v2"])]),
        ("XGBoost", [("Baseline", s["xgboost_baseline"]), ("Tuning", s["xgboost_tuned_nofe"]), ("Encoding", s["xgboost_te_d2"])]),
        ("Ensemble", [("4 baseline", s["ensemble_baseline"]), ("5 model", s["ensemble_team_v2_logit"])]),
    ]
    marker = {"Baseline": ("o", GRAY), "4 baseline": ("o", GRAY), "Tuning": ("s", BLUE), "Spline": ("s", BLUE),
              "Encoding": ("D", ORANGE), "5 model": ("D", ORANGE)}
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for i, (name, pts) in enumerate(rows):
        y = len(rows) - 1 - i
        xs = [v for _, v in pts]
        ax.plot([min(xs), max(xs)], [y, y], color="#d6d6d6", lw=2, zorder=1, solid_capstyle="round")
        for lab, v in pts:
            m, c = marker[lab]
            ax.scatter(v, y, marker=m, s=22, color=c, edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(max(xs) + 0.0004, y, f"{max(xs):.4f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0.9315, 0.9515)
    ax.set_xlabel("OOF ROC-AUC (5-fold)")
    ax.grid(axis="x", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=GRAY, ms=4, label="Baseline"),
         Line2D([], [], ls="", marker="s", color=BLUE, ms=4, label="Tuning / spline"),
         Line2D([], [], ls="", marker="D", color=ORANGE, ms=4, label="Encoding / bản cuối")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False,
              handletextpad=0.2, columnspacing=0.9)
    save(fig, "h3_tien_trien.png")


def fig_depth():
    d = pd.read_csv(REP / "depth.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    ax.plot(d.max_depth, d.oof_auc, color=BLUE, lw=1.4, marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.6)
    best = d.loc[d.oof_auc.idxmax()]
    pos = {1: (0, -1, "center", "top"), 2: (0, 1, "center", "bottom"), 3: (0.12, 1, "left", "bottom"),
           4: (0.12, 1, "left", "bottom"), 6: (0, -1, "center", "top")}
    for _, r in d.iterrows():
        dx, sgn, ha, va = pos[int(r.max_depth)]
        ax.text(r.max_depth + dx, r.oof_auc + sgn * 0.00009, f"{r.oof_auc:.5f}", ha=ha, va=va, fontsize=6.3,
                color=INK, fontweight="bold" if r.max_depth == best.max_depth else "normal")
    ax.set_xticks(d.max_depth)
    ax.set_ylim(0.9455, 0.9481)
    ax.set_xlabel("Độ sâu tối đa của cây (max_depth)")
    ax.set_ylabel("OOF ROC-AUC")
    ax.grid(axis="y", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "h4_do_sau.png")


def fig_roc():
    r = pd.read_csv(REP / "roc.csv")
    r = r[r.fpr > 0]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for col, c, ls, lab in [("Ensemble cuối", ORANGE, "-", "Ensemble 5 model (0.9488)"),
                            ("Logistic baseline", BLUE, "--", "Logistic baseline (0.9419)"),
                            ("Random Forest baseline", GRAY, ":", "Random Forest baseline (0.9329)")]:
        ax.plot(r.fpr, r[col], color=c, ls=ls, lw=1.3, label=lab)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate (thang log)")
    ax.set_ylabel("True positive rate")
    ax.grid(color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, handlelength=2.2)
    save(fig, "h5_roc.png")


def fig_diversity():
    # Ghép từng model với XGBoost depth 1, rank averaging, trọng số bằng nhau
    from scipy.stats import rankdata, spearmanr
    from sklearn.metrics import roc_auc_score
    cv = ROOT / "results" / "cv"
    y = pd.read_csv(ROOT / "data" / "train.csv", usecols=["is_fraud"]).is_fraud.values
    ref = np.load(cv / "xgboost_depth1_oof.npy")
    base = roc_auc_score(y, ref)
    runs = [("xgboost_baseline", "XGBoost sâu 4"), ("xgboost_tuned_fe", "XGBoost sâu 2"),
            ("boosting_tuned", "HGB 10 lá"), ("boosting_shallow", "HGB 2 lá"),
            ("logistic_spline_tuned", "Logistic spline"), ("logistic_cv_a", "Logistic v2"),
            ("random_forest_tuned_nofe", "Random Forest")]
    rows = []
    for run, lab in runs:
        p = np.load(cv / f"{run}_oof.npy")
        gain = roc_auc_score(y, rankdata(ref) + rankdata(p)) - base
        rows.append((lab, spearmanr(ref, p)[0], gain * 1e4))
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.axhline(0, color=INK2, lw=0.6)
    # Nhãn đặt ở vùng trống bên trái, nối về điểm bằng đường mảnh
    pos = {"XGBoost sâu 4": (0.957, 4.0), "XGBoost sâu 2": (0.957, 2.4), "HGB 10 lá": (0.957, 0.9),
           "HGB 2 lá": (0.957, -1.3), "Logistic spline": (0.957, -3.3), "Logistic v2": (0.970, 8.6),
           "Random Forest": (0.862, -4.5)}
    y_lo = -5.6  # Random Forest (-27) nằm ngoài trục: vẽ tam giác ở mép dưới
    for lab, r, g in rows:
        c = ORANGE if lab == "Logistic v2" else BLUE
        mk, gy = ("v", y_lo) if g < y_lo else ("o", g)
        ax.plot(r, gy, mk, ms=4.5, color=c, markeredgecolor="white", markeredgewidth=0.6, clip_on=False, zorder=3)
        tx, ty = pos[lab]
        txt = f"{lab} ({g:+.1f})".replace("-", "−")
        if lab in ("Logistic v2", "Random Forest"):
            ax.text(tx, ty, txt + (", ngoài trục" if g < y_lo else ""), ha="left", va="center", fontsize=6.3, color=INK)
        else:
            ax.annotate(txt, (r, gy), xytext=(tx, ty), ha="right", va="center", fontsize=6.3, color=INK,
                        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.5, shrinkA=1, shrinkB=3))
    ax.set_ylim(-5.6, 10.5)
    ax.set_xlim(0.84, 1.0)
    ax.set_xlabel("Rank correlation với XGBoost sâu 1")
    ax.set_ylabel("Chênh AUC khi trộn (×10⁻⁴)")
    ax.grid(color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
    save(fig, "h6_da_dang.png")
    return rows


if __name__ == "__main__":
    fig_eda()
    fig_pipeline()
    fig_progress()
    fig_depth()
    fig_roc()
    print(fig_diversity())
    print("ok", sorted(p.name for p in OUT.iterdir()))
