"""Draw the JSR vector figures from stored predictions, reference times and counts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from build_jsr_tables import AUDIT, FAIR, LABELS, NAMES, OOF, PAPER, RESULTS, RF, SCA, STAGES, matrix, stage_f1

FIG = PAPER / "figures"
INK, TEAL, GOLD, BLUE, GREY = "#202f3d", "#00756e", "#ae580a", "#416d9c", "#627480"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": "#a4b0b7", "axes.linewidth": .65, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 8})


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), facecolor="white",
                metadata={"Title": name.replace("_", " "), "Creator": "Matplotlib"})
    plt.close(fig)


def within_confusions(counts=None):
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 3.28))
    fig.subplots_adjust(left=.089, right=.984, bottom=.307, top=.92, wspace=.24)
    cmap = LinearSegmentedColormap.from_list("stages", ["#f3f6f5", "#afd6cc", "#459487", "#13574f"])
    for k, (ds, file) in enumerate(OOF.items()):
        if counts is None:
            with np.load(file, allow_pickle=True) as z:
                y, pred = (z["y_true"],z["y_pred"]) if ds=="sleep_edf" else (z["oof_true"], z["oof_pred"])
            cm = matrix(y, pred)
        else:
            cm = counts[ds]
        pct = cm / cm.sum(1)[:, None] * 100
        a = ax[k]
        im = a.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        for i, j in np.ndindex(cm.shape):
            display = "<0.1" if 0 < pct[i,j] < .05 else f"{pct[i,j]:.1f}"
            a.text(j, i, display, ha="center", va="center",
                   fontsize=7.4, color="white" if pct[i,j]>59 else INK,
                   fontweight="bold" if i==1 else "normal")
        a.add_patch(patches.Rectangle((-.49,.51),4.98,.98,fill=False,ec=GOLD,lw=1.25))
        a.set(xticks=range(5), yticks=range(5), xticklabels=STAGES,
              yticklabels=STAGES if k==0 else [""]*5)
        a.tick_params(axis="both", length=0, pad=3, labelsize=7.5)
        for spine in a.spines.values():
            spine.set_visible(False)
        a.set_title(NAMES[ds], fontsize=10, fontweight="bold", pad=5)
        a.set_xlabel("Predicted stage", fontsize=8)
        if k==0:
            a.set_ylabel("Reference stage", fontsize=8)
        f1 = stage_f1(cm)[1]
        a.text(.5,-.275,f"N1  P {100*cm[1,1]/cm[:,1].sum():.1f}   R {pct[1,1]:.1f}   F1 {100*f1:.1f}",
               transform=a.transAxes, ha="center", fontsize=7.6)
    cb = fig.colorbar(im, cax=fig.add_axes([.29,.089,.46,.027]), orientation="horizontal", ticks=[0,25,50,75,100])
    cb.ax.tick_params(length=2, labelsize=7, pad=1)
    cb.set_label("Percentage of epochs with each reference stage", fontsize=7.8, labelpad=2)
    save(fig, "Fig1_stage_errors")


def example_record():
    scores = pd.read_csv(FAIR / "per_subject_metrics.csv")
    scores = scores[(scores.algo=="SCA-FBTS-full") & (scores.seed==42)]
    assert scores.record_id.nunique() == len(scores) == 135
    dist = (scores.macro_f1 - scores.macro_f1.median()).abs()
    closest = scores[dist==dist.min()]
    assert len(closest)==1
    case = closest.iloc[0]
    timeline = json.loads((AUDIT / f"{case.record_id}_timeline.json").read_text())
    starts, labels = [], []
    for t, n, label in timeline["runs"]:
        starts.extend(range(t, t+30*n, 30))
        labels.extend([label]*n)
    starts = np.array(starts)
    with np.load(OOF["sleep_edf"], allow_pickle=True) as z:
        idx = z["record_id"].astype(str)==case.record_id
        assert set(z["subject"][idx].astype(str))=={case.subject} and set(z["fold"][idx])=={case.fold}
        y, pred = z["y_true"][idx], z["y_pred"][idx]
    np.testing.assert_array_equal(labels, y)
    assert len(y)==case.n_epochs==timeline["scored_epochs"] and np.all(np.diff(starts)>=30)
    cm = matrix(y,pred)
    np.testing.assert_allclose([cm.trace()/cm.sum(),stage_f1(cm).mean(),stage_f1(cm)[1]],
                               [case.accuracy,case.macro_f1,case.stage_N1_f1])
    gaps = np.flatnonzero(np.diff(starts)>30)
    chosen = None
    for i in range(1, len(y)-1):
        if y[i-1]!=0 or y[i]!=1 or starts[i]!=starts[i-1]+30:
            continue
        j = i+1
        while j<len(y) and y[j]==1 and starts[j]==starts[j-1]+30:
            j += 1
        if j<len(y) and y[j]==2 and starts[j]==starts[j-1]+30:
            chosen = i
            break
    assert chosen is not None
    onset = starts[chosen]
    window = (starts>=onset-300) & (starts<onset+300)
    assert window.sum()==20 and np.all(np.diff(starts[window])==30)
    missed = (y[window]==1) & (pred[window]!=1)
    extra = (y[window]!=1) & (pred[window]==1)
    audit = dict(record=str(case.record_id), subject=str(case.subject), fold_one_based=int(case.fold+1),
                 epochs=len(y), reference_N1=int(cm[1].sum()), accuracy=case.accuracy,
                 macro_f1=case.macro_f1, N1_f1=case.stage_N1_f1, first_s=int(starts[0]),
                 end_exclusive_s=int(starts[-1]+30), gap_intervals_s=[[int(starts[i]+30),int(starts[i+1])] for i in gaps],
                 zoom_anchor_s=int(onset), zoom_window_s=[int(onset-300),int(onset+300)],
                 zoom_reference_N1=int((y[window]==1).sum()), zoom_missed_N1=int(missed.sum()),
                 zoom_false_N1=int(extra.sum()), zoom_confusion=matrix(y[window],pred[window]).tolist())
    (AUDIT/"hypnogram_check.json").write_text(json.dumps(audit,indent=2)+"\n")
    return starts, y, pred, gaps, onset, window


def hypnogram(example=None):
    t, truth, pred, gaps, anchor, local = example_record() if example is None else example
    order = np.array([4,2,1,0,3])
    fig = plt.figure(figsize=(7.3,5.3))
    gs = fig.add_gridspec(7,1, height_ratios=[1,1,.95,1,1,.38,.29],
                          left=.141, right=.976, top=.912, bottom=.085, hspace=.18)
    top = [fig.add_subplot(gs[j]) for j in (0,1)]
    bottom = [fig.add_subplot(gs[j]) for j in (3,4)]
    err = fig.add_subplot(gs[5])
    for pair, values, color, who in (([top[0],bottom[0]],truth,INK,"Reference"),
                                     ([top[1],bottom[1]],pred,TEAL,"Model")):
        for j,a in enumerate(pair):
            a.set_ylim(-.28,4.28)
            a.set_yticks(range(5),["N3","N2","N1","REM","W"])
            a.tick_params(axis="y",labelsize=6.3,pad=2,length=0)
            a.text(-.055,.5,who,transform=a.transAxes,ha="right",va="center",fontsize=8,color=color)
            a.grid(axis="y",lw=.35,color="#d6dfe2")
            a.spines["left"].set_visible(False)
            if j==0:
                for ix in np.split(np.arange(len(t)),gaps+1):
                    a.step(np.r_[t[ix],t[ix[-1]]+30]/3600,order[np.r_[values[ix],values[ix[-1]]]],
                           where="post",color=color,lw=.68)
                a.axvspan((anchor-300)/3600,(anchor+300)/3600,color=GOLD,alpha=.20,lw=0)
                for i in gaps:
                    a.axvline((t[i]+30)/3600,color=BLUE,lw=.7,ls=":")
                a.set_xlim(t[0]/3600,(t[-1]+30)/3600)
                a.set_xticks([3,6,9,12,15,18])
            else:
                x = (t[local]-anchor)/60
                a.step(np.r_[x,5],order[np.r_[values[local],values[local][-1]]],where="post",color=color,lw=1.55)
                a.axvline(0,color="#737f88",lw=.65,ls=":")
                a.set_xlim(-5,5)
            a.tick_params(axis="x",length=0,labelbottom=False)
    top[1].tick_params(axis="x",length=2,labelbottom=True,labelsize=7)
    top[1].set_xlabel("Hours since the start of the PSG recording",fontsize=8,labelpad=1)
    top[0].set_title("A   Scored interval of the held-out recording",loc="left",pad=8,fontweight="bold",fontsize=10)
    top[0].text((t[gaps[0]]+30)/3600,4.52,"1-min gap",ha="center",color=BLUE,fontsize=6.8)
    bottom[0].set_title("B   First reference W–N1–N2 sequence",loc="left",pad=7,fontweight="bold",fontsize=10)
    x = (t[local]-anchor+15)/60
    missed = (truth[local]==1) & (pred[local]!=1)
    extra = (truth[local]!=1) & (pred[local]==1)
    err.scatter(x[missed],np.zeros(missed.sum()),marker="v",s=23,color=GOLD,label="Missed N1")
    err.scatter(x[extra],np.zeros(extra.sum()),marker="x",s=27,linewidth=1.3,color=BLUE,label="False N1")
    err.set(xlim=(-5,5),ylim=(-1,1),yticks=[],xticks=[-5,-4,-3,-2,-1,0,1,2,3,4,5])
    err.spines["left"].set_visible(False)
    err.tick_params(axis="x",length=2,pad=1,labelsize=7)
    err.set_xlabel("Minutes from the first reference N1 epoch in this sequence",fontsize=8,labelpad=2)
    err.legend(loc="lower right",bbox_to_anchor=(1,-2.3),ncol=2,handletextpad=.3,columnspacing=1.5,fontsize=7.8)
    save(fig, "Fig2_hypnogram")


def transfer():
    base = RESULTS / "common"
    tab = pd.read_csv(base / "cross_dataset_results.csv").set_index("Algorithm")
    for model, stem in [(SCA,SCA),(RF,"HandcraftedFeatures_RF"),("DeepSleepNet","DeepSleepNet")]:
        cm = pd.read_csv(base / f"cross_dataset_confusion_{stem}.csv", index_col=0).to_numpy()
        np.testing.assert_allclose([cm.trace()/cm.sum(),stage_f1(cm).mean()],
                                   tab.loc[model,["Accuracy","Macro-F1"]].astype(float).to_numpy())
    cm = pd.read_csv(base/"cross_dataset_confusion_SCA-FBTS.csv",index_col=0).to_numpy()
    ref, pred = cm.sum(1)/cm.sum(), cm.sum(0)/cm.sum()
    always_w = np.zeros_like(cm)
    always_w[:,0] = cm.sum(1)
    fig, (a,b) = plt.subplots(1,2,figsize=(7.3,3.08),gridspec_kw={"width_ratios":[1.02,1]})
    fig.subplots_adjust(left=.185,right=.984,top=.82,bottom=.22,wspace=.28)
    models = [RF,"DeepSleepNet",SCA,"W"]
    names = [LABELS[RF], LABELS["DeepSleepNet"].replace(" (", "\n("), LABELS[SCA], "Always W"]
    for i,m in enumerate(models):
        vals = tab.loc[m,["Accuracy","Macro-F1"]].to_numpy()*100 if m!="W" else [ref[0]*100,stage_f1(always_w).mean()*100]
        a.plot(vals,[i,i],color="#aab9bf",linewidth=1.1)
        for j,(v,col,mk) in enumerate(zip(vals,(TEAL,GOLD),("o","s"))):
            a.scatter(v,i,s=29,marker=mk,color=col,zorder=3)
            a.text(v,i+(.26 if j else -.27),f"{v:.1f}",ha="center",va="center",fontsize=6.6,color=col)
    a.set(yticks=range(4),yticklabels=names,xlim=(0,60),ylim=(3.55,-.55),xticks=range(0,61,15))
    a.tick_params(axis="y",length=0,labelsize=7.6)
    a.set_xlabel("Score on target data (%)",fontsize=8)
    a.set_title("A   Transfer performance",loc="left",fontweight="bold",pad=10,fontsize=9.4)
    a.legend(handles=[Line2D([],[],marker="o",color=TEAL,ls="",label="Accuracy"),
                      Line2D([],[],marker="s",color=GOLD,ls="",label="Macro-F1")],loc="upper center",
             bbox_to_anchor=(.5,-.25),ncol=2,fontsize=7.5,columnspacing=1)
    x = np.arange(5)
    b.bar(x-.18,ref*100,.36,color="#7b8d99",label="Reference")
    b.bar(x+.18,pred*100,.36,color=TEAL,label="SCA-FBTS")
    b.text(.18,pred[0]*100+3,f"{pred[0]*100:.1f}",ha="center",fontsize=7.5,color=TEAL)
    b.set(xticks=x,xticklabels=STAGES,ylim=(0,100),yticks=[0,25,50,75,100])
    b.set_ylabel("Epochs (%)",fontsize=8,labelpad=1)
    b.set_title("B   Target stage distribution",loc="left",fontweight="bold",pad=10,fontsize=9.4)
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.25),ncol=2,fontsize=7.5,columnspacing=1)
    for ax in (a,b):
        ax.grid(axis="x" if ax==a else "y",color="#e0e6e8",lw=.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x",labelsize=7.5)
    save(fig,"Fig3_transfer")


def workflow():
    fig, a = plt.subplots(figsize=(7.3,2.55))
    fig.subplots_adjust(left=.015,right=.985,top=.96,bottom=.02)
    a.set(xlim=(0,1),ylim=(0,1))
    a.axis("off")
    centers = [.120,.373,.627,.880]
    titles = ["EEG epoch", "Sub-band covariance", "Stage probabilities", "Offline stage call"]
    bodies = ["30 s at 100 Hz\n2 or 6 derivations", "8 fixed bands\nOAS per band",
              "Tangent features\nBalanced RBF SVM", "3-epoch average\nProtect raw N1 calls"]
    for i, (x, title, body) in enumerate(zip(centers,titles,bodies)):
        a.add_patch(patches.FancyBboxPatch((x-.111,.54),.222,.32,boxstyle="round,pad=.006,rounding_size=.016",
                    edgecolor="#91aaa8",facecolor="#f1f6f5",lw=.8))
        a.text(x,.784,title,ha="center",va="center",fontsize=9,fontweight="bold")
        a.text(x,.646,body,ha="center",va="center",fontsize=8.2,linespacing=1.35)
        if i<3:
            a.annotate("",(centers[i+1]-.118,.70),(x+.117,.70),arrowprops=dict(arrowstyle="->",color=INK,lw=.85))
    a.text(.008,.40,"Training folds",fontweight="bold",fontsize=9,color=TEAL)
    a.text(.215,.40,"Fit one tangent reference per band, rank features and fit the probability SVM.",fontsize=8.8)
    a.text(.008,.238,"Held-out data",fontweight="bold",fontsize=9,color=TEAL)
    a.text(.215,.238,"Apply the fitted transforms and classifier, then smooth the stage probabilities.",fontsize=8.8)
    a.text(.215,.092,"Keep 24 of 24 features with two channels and 100 of 168 with six.",fontsize=8.5)
    save(fig,"FigS1_workflow")


if __name__=="__main__":
    FIG.mkdir(exist_ok=True)
    within_confusions()
    hypnogram()
    transfer()
    workflow()
