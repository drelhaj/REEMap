"""Draw the three paper figures from the archived summary tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data", ROOT / "figures"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.labelcolor": "#203644", "text.color": "#172f3d"})
BLUE, ORANGE, SLATE, INK = "#126594", "#a84822", "#607783", "#183440"

def flow():
    fig, ax = plt.subplots(figsize=(7.15, 3.65))
    ax.set(xlim=(0, 10), ylim=(0, 6.6)); ax.axis("off")
    def box(x, y, w, h, title, detail, tint):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.05,rounding_size=.08",
                                    facecolor=tint, edgecolor="#9cabb1", linewidth=.8, zorder=3))
        ax.text(x+w/2, y+h*.67, title, ha="center", va="center", fontsize=9, weight="bold",zorder=4)
        ax.text(x+w/2, y+h*.28, detail, ha="center", va="center", fontsize=7.6,zorder=4)
    def arrow(x,y,u,v):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",color=SLATE,mutation_scale=11,lw=1,zorder=2))
    box(.2,5,2.7,1.28,"Mindat descriptions","Three regional collections","#eaf2f6")
    box(3.65,5,2.7,1.28,"Map units","GLiM codes and national maps","#eaf2f6")
    box(7.1,5,2.7,1.28,"Research abstracts","Masked geological cues","#eaf2f6")
    box(.2,2.8,2.7,1.28,"Regional DistilBERT","Continued masked pretraining","#f5f7f8")
    box(3.65,2.8,2.7,1.28,"Representation tests","Codes, attributes and text","#f5f7f8")
    box(7.1,2.8,2.7,1.28,"Concept supervision","Frozen encoders + projection","#f5f7f8")
    box(.2,.32,2.7,1.28,"Language evaluation","Masked tokens and mineral names","#faf0e8")
    box(3.65,.32,2.7,1.28,"Spatial evaluation","Groups recovered per area","#faf0e8")
    box(7.1,.32,2.7,1.28,"USGS inventory","Held-out occurrence groups","#fff6df")
    for x in [1.55,5,8.45]:arrow(x,4.95,x,4.15)
    for x in [1.55,5]:arrow(x,2.74,x,1.67)
    arrow(2.96,3.45,3.57,3.45);arrow(7.04,3.45,6.43,3.45);arrow(7.04,.96,6.43,.96)
    fig.savefig(FIG/"study_design.pdf",bbox_inches="tight",pad_inches=.03)
    plt.close(fig)

def retrieval():
    d=pd.read_csv(DATA/"strict_retrieval.csv")
    d["condition"]=d.model.str.replace(r"_seed(?:42|123)$","",regex=True)
    means=d.groupby(["fold","condition"]).recall10.mean().unstack()
    methods=["BM25","Qwen3","Qwen3_pair","Qwen3_anchor","Qwen3_concept"]
    labels=["BM25","Frozen Qwen3","Paired","Anchored","Concept-supervised"]
    vals=np.stack([means.loc[means.index.str.contains("quadrant"),methods].mean(),
                   means.loc["Australia_to_USA",methods],means.loc["USA_to_Australia",methods]])*100
    fig,axs=plt.subplots(1,3,figsize=(7,2.68),sharey=True)
    names=["Within country","Australia to USA","USA to Australia"]
    for i,(ax,nm) in enumerate(zip(axs,names)):
        y=np.arange(len(labels))
        ax.barh(y,vals[i],color=[SLATE,SLATE,BLUE,BLUE,ORANGE],height=.56)
        for yi,v in zip(y,vals[i]):ax.text(v+.5,yi,f"{v:.1f}",va="center",fontsize=7.6)
        ax.set_xlim(0,39);ax.set_xticks([0,10,20,30]);ax.set_title(nm,fontsize=9.4,weight="bold")
        ax.set_xlabel("Recall@10 (%)");ax.spines["left"].set_visible(False)
        ax.set_yticks(y,labels);ax.tick_params(axis="both",length=0);ax.set_axisbelow(True);ax.grid(axis="x",alpha=.18)
    axs[0].invert_yaxis();fig.tight_layout(w_pad=.8);fig.savefig(FIG/"attribute_retrieval.pdf",bbox_inches="tight");plt.close(fig)

def spatial():
    d=pd.read_csv(DATA/"strict_seedmean_block_intervals.csv")
    d=d[(d.target=="strict_hardrock")&(d.reference=="GLiM_structured")&(d.block_km==200)]
    methods=["BGE_M3_pair","BGE_M3_anchor","BGE_M3_concept","Qwen3_pair","Qwen3_anchor","Qwen3_concept"]
    labels=["BGE paired","BGE anchored","BGE concept","Qwen paired","Qwen anchored","Qwen concept"]
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.9),sharey=True)
    for ax,fold,nm in zip(axs,["Australia_to_USA","USA_to_Australia"],["Held-out USA (47 groups)","Held-out Australia (58 groups)"]):
        q=d[d.fold==fold].set_index("model").loc[methods]
        for y,(_,r) in enumerate(q.iterrows()):
            colour=ORANGE if y in (2,5) else BLUE
            ax.plot([r.low*100,r.high*100],[y,y],color=colour,lw=1.6)
            ax.scatter(r.difference*100,y,s=21,c=colour,zorder=3)
        ax.axvline(0,color=INK,ls=":",lw=1.0);ax.set_xlim(-42,30);ax.set_xticks([-40,-20,0,20]);ax.tick_params(length=0)
        ax.set_title(nm,fontsize=9.5,weight="bold");ax.set_yticks(range(len(labels)),labels);ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.16);ax.set_xlabel("Difference in recovery (pp)");ax.spines["left"].set_visible(False)
    axs[0].invert_yaxis();fig.tight_layout(w_pad=.8);fig.savefig(FIG/"spatial_intervals.pdf",bbox_inches="tight");plt.close(fig)

if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    flow()
    retrieval()
    spatial()
