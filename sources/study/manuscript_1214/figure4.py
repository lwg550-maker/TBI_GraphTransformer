from pathlib import Path
import os
import sys

output = Path(__file__).resolve().parent / "revision"
os.environ["MPLCONFIGDIR"] = str(output / "mpl-cache")

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np



BLUE = "#145C87"
ORANGE = "#B04B16"

def setup_style(journal="nature"):
    assert journal == "nature"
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


setup_style(journal="nature")
def stripe_segments(x, y, width, height, rise, spacing):
    # Compute only the visible part of each diagonal inside its rectangle.
    for base in np.arange(-rise + spacing / 2, width, spacing):
        lo = max(0, -base / rise)
        hi = min(1, (width - base) / rise)
        if lo < hi:
            yield [x + base + lo * rise, x + base + hi * rise], [y + lo * height, y + hi * height]


class StripedHandle(HandlerPatch):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x, y = -xdescent, -ydescent
        artists = [Rectangle((x, y), width, height, facecolor=ORANGE, edgecolor='none', transform=trans)]
        for xs, ys in stripe_segments(x, y, width, height, .95 * height, 5.5):
            artists.append(Line2D(xs, ys, color='white', linewidth=.7, transform=trans))
        return artists


fig,axes=plt.subplots(3,1,figsize=(7.2,6.6))
striped_bars = []

fig.subplots_adjust(left=.16,right=.959,bottom=.08,top=.955,hspace=.85)
names=['eICU (OOF)','MIMIC-IV','SICdb']
for ax,k,title in zip(axes,'abc',['Patients in each fixed risk group','Mean prediction and observed mortality','Patients in Q4 and deaths captured by Q4']):
 ax.text(-.16,1.09,k,fontweight='bold',size=10,transform=ax.transAxes);ax.text(0,1.09,title,fontweight='bold',transform=ax.transAxes)
for i,counts in enumerate([[760,768,724,738],[417,546,631,696],[0,0,22,76]]):
 left=0
 for j,c in enumerate(counts):
  w=100*c/sum(counts)
  if c:
   axes[0].barh(2-i,w,left=left,color=['#e6eef2','#bacfdc','#7ba6bf','#1c516f'][j],height=.76,edgecolor='white')
   axes[0].text(left+w/2,2-i,f'Q{j+1}   {w:.1f}%',ha='center',va='center',color='white' if j==3 else 'black')
  left+=w
 vals=[100*counts[-1]/sum(counts),100*[275/358,254/306,1][i]]
 for j,v in enumerate(vals):
  y=2-i+.19-.38*j
  bar = axes[2].barh(y, v, height=.32, color=[BLUE,ORANGE][j], edgecolor='white', linewidth=.2)[0]
  if j == 1:
   striped_bars.append(bar)
  axes[2].text(v+1,y,f'{v:.1f}%',va='center',fontsize=7)
for j in [0,2]:
 axes[j].set(yticks=[2,1,0],yticklabels=names,xlim=(0,100 if j==0 else 112),xticks=np.arange(0,101,20))
 axes[j].xaxis.set_major_formatter(PercentFormatter(100,0))
symbol = Rectangle((0, 0), 1, 1, facecolor=ORANGE)
axes[2].legend(handles=[Rectangle((0, 0), 1, 1, facecolor=BLUE), symbol],
               labels=['Patients', 'Deaths'], handler_map={symbol: StripedHandle()},
               loc='lower right', bbox_to_anchor=(1,1.01), ncol=2)
x=np.arange(12)
p=[1.24,3.13,7.79,36.31,1.24,3.14,8.05,38.69,np.nan,np.nan,9.74,35.02]
y=[1.45,2.47,7.32,37.26,0,1.28,7.14,36.65,np.nan,np.nan,0,28.95]
ax=axes[1]
# Link adjacent Q groups within each cohort. NaNs leave empty strata blank.
for first in (0, 4, 8):
    cohort = slice(first, first + 4)
    ax.plot(x[cohort] - .09, np.asarray(p)[cohort], color=BLUE,
            linestyle='-', linewidth=.9, zorder=2)
    ax.plot(x[cohort] + .09, np.asarray(y)[cohort], color=ORANGE,
            linestyle='--', linewidth=.9, zorder=2)
ax.scatter(x-.09, p, marker='s', s=20, color=BLUE, zorder=3)
ax.scatter(x+.09, y, marker='o', s=23, facecolors='white', edgecolors=ORANGE, zorder=3)
for j in [8,9]:ax.text(j,6,'Empty',ha='center',fontsize=7)
for j in [3.5,7.5]:ax.axvline(j,color='#aaaaaa',lw=.6)
ax.set(xticks=x,xticklabels=['Q1','Q2','Q3','Q4']*3,ylim=(-3,44),yticks=[0,20,40])
ax.yaxis.set_major_formatter(PercentFormatter(100,0))
for i,n in enumerate(names):ax.text((i+.5)/3,-.32,n,transform=ax.transAxes,ha='center')
ax.legend(handles=[
    Line2D([], [], color=BLUE, linestyle='-', linewidth=.9, marker='s',
           markersize=4, label='Predicted'),
    Line2D([], [], color=ORANGE, linestyle='--', linewidth=.9, marker='o',
           markersize=4, markerfacecolor='white', label='Observed'),
], loc='lower right', bbox_to_anchor=(1, 1.01), ncol=2)

fig.canvas.draw()
transform = axes[2].transData
origin = transform.transform((0, 0))
dx = transform.transform((1, 0))[0] - origin[0]
dy = transform.transform((0, 1))[1] - origin[1]
for bar in striped_bars:
    for xs, ys in stripe_segments(bar.get_x(), bar.get_y(), bar.get_width(), bar.get_height(),
                                  bar.get_height() * dy / dx, 12 * fig.dpi / 72 / dx):
        axes[2].plot(xs, ys, color='white', linewidth=.85, solid_capstyle='butt', scalex=False, scaley=False)
fig.canvas.draw()

fig.savefig(output/"Figure_4.pdf")
fig.savefig(output/"Figure_4.svg")
fig.savefig(output/"Figure_4.png", dpi=600)
fig.savefig(output/"Figure_4.tiff", dpi=600, pil_kwargs={"compression":"tiff_lzw"})
plt.close(fig)
