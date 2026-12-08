"""Recompute the paper Clarke panels from the published *observations*, then validate."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from priorlens.methods.clarke_exact import EmpiricalSearch

MODES = {"original":"full","truncated":"baseline_only","both_truncated":"each_own"}


def display_means(raw, axes, cap):
    """Only the plotting copy counts all-infinite results at the search maximum."""
    infinite = raw.status.eq("all_infinite_kl")
    ok = raw.status.eq("ok")
    if not (ok | infinite | raw.status.eq("no_valid_candidate")).all():
        raise ValueError("Unexpected raw status")
    if (not np.isposinf(raw.min_kl[infinite]).all() or not raw.epss[infinite].isna().all()
            or not raw.variant[infinite].eq("each_own").all() or not np.isfinite(raw.epss[ok]).all()):
        raise ValueError("Inconsistent raw Clarke results")
    return (raw.assign(display=raw.epss.where(ok).mask(infinite,cap), capped=infinite)
            .groupby(axes,as_index=False).agg(mean_epss=("display","mean"),
                capped_reps=("capped","sum"), included_reps=("display","count"), total_reps=("display","size")))


def replay(path,gaussian):
    ref=pd.read_csv(path,float_precision="round_trip")
    if gaussian:
        ref=ref.rename(columns={"obs_rep":"rep","ess":"epss"})
        ref["variant"]=ref.method.map(MODES)
        axes=["prior_mean","prior_sd","variant"]
        low,high="ess_search_min","ess_search_max"
    else:
        ref=ref.rename(columns={"obs_replicate":"rep","clarke_ess":"epss"})
        ref["variant"],ref["status"]="full","ok"
        axes=["alpha0","beta0","variant"]
        low,high="ess_clarke_min","ess_clarke_cap"
    if ref[low].nunique()!=1 or ref[high].nunique()!=1:
        raise ValueError("Expected a common candidate grid")
    cap=int(ref[high].iloc[0]); grid=range(int(ref[low].iloc[0]),cap+1)
    parts=[]
    for rep,group in ref.groupby("rep"):
        if group.observed_data.nunique()!=1: raise ValueError("Dataset identity not preserved")
        y=np.fromstring(group.observed_data.iloc[0],sep=";")
        model="normal_known" if gaussian else "poisson_gamma"
        engine=EmpiricalSearch(y,grid,model)
        for variant,cell in group.groupby("variant"):
            priors=([dict(family="normal",mean=a,sd=b) for a,b in zip(cell.prior_mean,cell.prior_sd)] if gaussian
                    else [dict(family="gamma",shape=a,rate=b) for a,b in zip(cell.alpha0,cell.beta0)])
            base=dict(family="flat" if gaussian else "jeffreys")
            opts=dict(sigma=float(cell.sigma.iloc[0]),alpha=float(cell.alpha.iloc[0])) if gaussian else {}
            result=engine.select(priors,base,variant=variant,**opts)
            parts.append(cell[["rep",*axes]].assign(**result))
    keys=["rep",*axes]
    raw=pd.concat(parts,ignore_index=True).sort_values(keys).reset_index(drop=True)
    ref=ref.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[keys],ref[keys])
    if raw.duplicated(keys).any(): raise ValueError("Duplicate reference cells")
    np.testing.assert_array_equal(raw.status,ref.status)
    np.testing.assert_allclose(raw.epss,ref.epss,rtol=0,atol=0,equal_nan=True)
    np.testing.assert_allclose(raw.min_kl,ref.min_kl,rtol=1e-9,atol=1e-8)
    means=display_means(raw,axes,cap)
    pd.testing.assert_frame_equal(means,display_means(ref,axes,cap))
    finite=raw.status.eq("ok")
    return raw,means,dict(rows=len(raw),all_infinite=int((~finite).sum()),mean_cells=len(means),
        max_abs_loss_error=float(abs(raw.min_kl[finite]-ref.min_kl[finite]).max()),cap=cap)


def plot_gaussian(means,cap,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("paper",["white","blue"],N=1024)
    cmap.set_bad((.85,.85,.85))
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42}):
        fig=plt.figure(figsize=(552/72,225/72))
        for j,(mode,title) in enumerate(zip(MODES.values(),
                ["(a) No truncation","(b) One density truncated","(c) Both densities truncated"])):
            table=means[means.variant==mode].pivot(index="prior_sd",columns="prior_mean",values="mean_epss")
            x,y=np.asarray(table.columns),np.asarray(table.index)
            dx,dy=(x[1]-x[0])/2,(y[1]-y[0])/2
            ax=fig.add_axes([(60+152*j)/552,43/225,112/552,112/225])
            im=ax.imshow(table.to_numpy(),origin="lower",extent=[x[0]-dx,x[-1]+dx,y[0]-dy,y[-1]+dy],
                         vmin=0,vmax=cap,cmap=cmap,interpolation="nearest",aspect="auto")
            ax.set(title=title,xlabel=r"Prior mean, $\mu_0$",xticks=[x[0],x[len(x)//2],x[-1]])
            ax.title.set_fontsize(9); ax.tick_params(labelsize=8)
            ax.spines[["right","top"]].set_visible(False)
            if j==0: ax.set_ylabel(r"Prior SD, $\tau_0$")
            else: ax.set_yticks([])
        cb=fig.colorbar(im,cax=fig.add_axes([492/552,43/225,10/552,112/225]),ticks=range(cap+1))
        cb.set_ticklabels([str(i) for i in range(cap)]+[f"{cap}+"])
        cb.set_label("Mean estimated EPSS"); cb.ax.tick_params(labelsize=8)
        fig.suptitle("Estimating EPSS: KL-based prior matching",fontsize=11,y=.95)
        fig.savefig(path);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulations",type=Path,required=True,help="Collaborator repository simulations directory")
    p.add_argument("--output",type=Path,required=True,help="New directory; never overwrite an archive")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    report={}
    for tag,file,g in [("figure2","KL-based/output_dir/Clarke_gaussian_known.csv",True),
                       ("figure3a","Poisson/output_dir/Poisson_CL.csv",False)]:
        raw,means,audit=replay(args.simulations/file,g)
        raw.to_csv(args.output/(tag+"_raw.csv.gz"),index=False)
        means.to_csv(args.output/(tag+"_means.csv"),index=False)
        if g: plot_gaussian(means,audit["cap"],args.output/"figure2_clarke.pdf")
        report[tag]=audit
    (args.output/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
