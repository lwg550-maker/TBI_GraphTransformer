"""Render calibration and decision curves from the saved analysis stages."""
import os
from pathlib import Path
import sys

RUN = Path(__file__).parent.name
RUN_PATH = Path(__file__).absolute().parent
sys.path.insert(0, str(RUN_PATH.parents[1]))
from common import no_links, output, read_json, require, setup

setup()
FIGURES = output(f"runs/{RUN}/figures/.location").parent
os.environ["MPLCONFIGDIR"] = str(output(f"runs/{RUN}/figures/cache/.location").parent)


import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


def setup_style(journal="nature"):
    require(journal == "nature", "Unrecognized plotting style")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42, "svg.fonttype": "none", "text.usetex": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.facecolor": "white",
    })


BASE = "M0/shared"
GRAY = "#676767"
BLUE = "#145C87"
ORANGE = "#B04B16"
GREEN = "#2E735E"
PURPLE = "#7A477B"
PANELS = (("mimic", 24), ("eicu", 24), ("mimic", 12), ("eicu", 12))
NAMES = {"mimic": "MIMIC external", "eicu": "eICU internal"}
STYLES = {"treat_all":(GRAY, (0,(4,2,1,2))), "treat_none":("#303030", ":")}


def stage(name):
    return read_json(RUN_PATH/f"{name}.json")["payload"]["result"]


def label(model):
    if model == BASE:
        return "M0"
    return model.replace("/shared", " shared").replace("/expanded", " expanded")


def canvas():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7))
    fig.subplots_adjust(left=.112, right=.978, bottom=.142, top=.925, wspace=.34, hspace=.57)
    return fig, axes.ravel()


def panel_title(axis, code, title):
    axis.text(-.13, 1.09, code, transform=axis.transAxes, fontsize=10, fontweight="bold", va="bottom")
    axis.text(.02, 1.09, title, transform=axis.transAxes, fontsize=8, fontweight="bold", va="bottom")


def export(fig, key):
    fig.canvas.draw()

    fig.savefig(FIGURES/f"{key}.pdf")
    fig.savefig(FIGURES/f"{key}.svg")
    fig.savefig(FIGURES/f"{key}.png", dpi=600)
    plt.close(fig)


def style_handle(style, text, wide=1.3):
    color, dash = style
    return Line2D([0], [0], color=color, linestyle=dash, linewidth=wide, label=text)


def calibration_panel(ax, profiles, variants, styles, *, focus=None, maximum=1.0):
    ax.plot([0,maximum], [0,maximum], color="#8A8A8A", linestyle=":", linewidth=1, zorder=1)
    ax.set(xlim=(0,maximum), ylim=(0,1), xlabel="Predicted mortality risk",
           ylabel="Observed mortality risk")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xticks(np.linspace(0, maximum, 5))
    ax.set_yticks([0,.25,.5,.75,1])
    unavailable = []
    for m in variants:
        curve = profiles[m]["spline"]
        if curve["grid"] is None:
            unavailable.append(label(m))
            continue
        color, dash = styles[m]
        if m == focus and curve["ci"] is not None:
            lo, hi = curve["ci"]
            ax.fill_between(curve["grid"], lo, hi, color=color, alpha=.16, linewidth=0, zorder=1.5)
        ax.plot(curve["grid"], curve["estimated_risk"], color=color, linestyle=dash,
                linewidth=1.45 if m == focus else 1.05, zorder=2 if m == focus else 1.8,
                marker="o" if m.endswith("/expanded") else None, markevery=(4,8),
                markersize=2.3, markerfacecolor="white", markeredgewidth=.7)
    if unavailable:
        ax.text(.03,.96,"Unavailable: " + ", ".join(unavailable),transform=ax.transAxes,
                fontsize=7,va="top")


def validation_figures(primary, external, internal, dca):
    palette = {
        primary: (BLUE, "-"),
        "treat_all": STYLES["treat_all"], "treat_none": STYLES["treat_none"],
    }
    if primary != BASE:
        palette[BASE] = (ORANGE, "--")
    key_models = [primary] if primary == BASE else [primary, BASE]
    fig, axes = canvas()
    for code, ax, (db, hour) in zip("abcd",axes,PANELS,strict=True):
        panel_title(ax,code,f"{NAMES[db]}, {hour} h")
        profiles = external[hour]["models"] if db == "mimic" else internal[hour]
        calibration_panel(ax, profiles, key_models, palette,focus=primary)
    handles = [style_handle(palette[m], label(m)) for m in key_models]
    handles.append(style_handle(("#8A8A8A",":"), "Ideal calibration"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.025), ncol=len(handles))
    export(fig, "calibration_locked")

    order = [*key_models,"treat_all","treat_none"]
    legend_name = {"treat_all":"Review all","treat_none":"Review none"}
    fig, axes = canvas()
    values = [np.asarray(values)*100 for item in dca.values() if item["curves"] is not None
              for values in item["curves"].values()]
    lower = 5*np.floor(min(float(v.min()) for v in values)/5)
    caps = []
    for v in dca.values():
        if v["status"]=="ok":
            ci = v["representative"]["values"][primary].get("ci")
            if ci is not None:
                caps.extend(np.ravel(ci)*100)
    lower = min(lower, 5*np.floor(min(caps)/5)) if caps else lower
    upper = 5*np.ceil(max([float(v.max()) for v in values] + caps)/5)
    for code, ax, (db, hour) in zip("abcd",axes,PANELS,strict=True):
        panel_title(ax,code,f"{NAMES[db]}, {hour} h")
        row = dca[(db,hour)]
        ax.set(xlim=(4,31), ylim=(lower-.4,upper+.4), xlabel="Risk threshold",
               ylabel="Net benefit per 100")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xticks([5,10,15,20,25,30])
        ax.set_yticks(np.arange(lower,upper+.01,5))
        if row["status"] != "ok":
            ax.text(.5,.5,"Net benefit unavailable",transform=ax.transAxes,ha="center")
            continue
        for name in order[::-1]:
            col, dash = palette[name]
            ax.plot(row["threshold_pct"], np.asarray(row["curves"][name])*100,
                    color=col, linestyle=dash, linewidth=1.6 if name == primary else 1.05)
        summary = row["representative"]["values"][primary]
        if summary["ci"] is not None:
            lo, hi = np.asarray(summary["ci"])*100
            ax.vlines(row["representative"]["threshold_pct"], lo, hi, color=BLUE, lw=.8, zorder=2.5)
    handles=[style_handle(palette[m], legend_name[m] if m in legend_name else label(m)) for m in order]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.025), ncol=len(handles))
    export(fig,"decision_curves")


def development_calibration(first, final, promoted):
    colors = {"M0": GRAY, "M1": BLUE, "M2": GREEN, "M3": PURPLE}
    solid_stroke = {"M0":(0,(2,2)), "M1":(0,(7,2)), "M2":(0,(4,2,1,2)), "M3":"-"}
    styles = {kind+"/"+version:(color,solid_stroke[kind] if version == "shared" else ":")
              for kind,color in colors.items() for version in ("shared","expanded")}
    share = list(first)
    models = [(share,first,"Shared events")]
    models.extend(([BASE, k+"/shared", k+"/expanded"], final, label(k+"/expanded").split()[0]+" input comparison")
                  for k in promoted)
    if len(models) != 4:
        return
    fig, axes = canvas()
    for code, ax, (which, profiles, title) in zip("abcd",axes,models,strict=True):
        panel_title(ax,code,title)
        calibration_panel(ax, profiles,which,styles)
    handles = [style_handle(styles[k],label(k).replace(" shared","")) for k in share]
    handles.extend([
        Line2D([0],[0],color="#3C3C3C",linestyle=":",marker="o",markersize=2.3,
               markerfacecolor="white",markeredgewidth=.7,label="Expanded version"),
        style_handle(("#8A8A8A",":"), "Ideal calibration"),
    ])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.023), ncol=len(handles))
    export(fig,"calibration_development_24h")


def main():
    setup_style(journal="nature")
    locked = read_json(RUN_PATH/"model_lock.json")["payload"]["landmarks"]
    primary = locked["24"]["primary"]
    first = stage("round1")["report"]
    final = stage("round2")["report"] if first["promoted"] else first
    internal = {24: final["common_profile"], 12: stage("fit12")["report"]["common_profile"]}
    external = {h:stage(f"mimic_{h}h") for h in (24,12)}
    dca = {(db,h):external[h]["decision_curve"] if db=="mimic" else stage(f"eicu_{h}h_dca") for db,h in PANELS}
    validation_figures(primary,external,internal,dca)
    development_calibration(first["common_profile"],final["common_profile"],first["promoted"])
    print(f"Rendered figures for {primary}")


if __name__ == "__main__":
    main()
