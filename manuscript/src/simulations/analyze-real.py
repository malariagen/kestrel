import argparse

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.markers as markers
import numpy as np
import pandas as pd
import seaborn as sns

import util

cb_palette = {
    "Kestrel": "#56B4E9",
    "NgsRelate": "#009E73",
    "KING": "#CC79A7"
}

def parse_kestrel_runtime(path):

    times = []

    with open(path) as infile:
        for line in infile:
            if "Wall Time" in line:
                words = line.strip().split()
                word = words[4]
                if word.endswith("ms,"):
                    time = float(word[:-3]) / 1000
                elif word.endswith("s,"):
                    time = float(word[:-2])
                else:
                    print(word)
                    raise
                times.append(time)

    assert len(times) == 2

    return times[1] - times[0]

def parse_ngsrelate_runtime(path):

    with open(path) as infile:
        for line in infile:
            if "walltime" in line:
                words = line.strip().split()
                t1 = float(words[5])
                t2 = float(words[9])
                return t1 - t2

def process_reps(base_dir):
    rep_dirs = util.list_dirs(base_dir)

    gl_dfs = []
    gt_dfs = []
    records = []

    for rep_dir in rep_dirs:
        #kes_gt = pd.read_csv(f"{rep_dir}/kestrel.tsv", sep='\t')
        # Remove self-analysis since ngsrelate doesn't do that
        #kes_gt = kes_gt[kes_gt['sample1'] != kes_gt['sample2']]
        #kes_gt = kes_gt.assign(tool="Kestrel", repetition=rep_dir.name)
        #gt_dfs.append(kes_gt)

        depth_dirs = util.list_dirs(rep_dir)
        for depth_dir in depth_dirs:
            depth = depth_dir.name.rstrip("x")

            ngs_df = pd.read_csv(f"{depth_dir}/ngsrelate.tsv", sep='\t')
            ngs_df = ngs_df.rename(columns={"theta": "kinship", "nIter": "iterations", "a": "sample1", "b": "sample2", "Fa": "inbreeding1", "Fb": "inbreeding2"}) # | {f"J{i}": f"jacquard{i}" for i in range(1, 10)}

            kes_df = pd.read_csv(f"{depth_dir}/kestrel.tsv", sep='\t')
            # Remove self-analysis since ngsrelate doesn't do that
            kes_df = kes_df[kes_df['sample1'] != kes_df['sample2']]

            assert len(ngs_df) == len(kes_df)

            # Overwrite the ngsrelate names with the kestrel ones, since those match the VCF
            ngs_df[["sample1", "sample2"]] = kes_df[["sample1", "sample2"]].to_numpy()

            cols = ["sample1", "sample2", "kinship", "inbreeding1", "inbreeding2", "iterations"]# + [f"jacquard{i}" for i in range(1, 10)] + ["iterations"]
            ngs_sub = ngs_df[cols].assign(tool="NgsRelate")
            king_sub = ngs_df[["sample1", "sample2", "iterations", "KING"]].rename(columns={"KING": "kinship"}).assign(tool="KING", inbreeding1=0.0, inbreeding2=0.0)
            kes_sub = kes_df[cols].assign(tool="Kestrel")

            combined = pd.concat([ngs_sub, king_sub, kes_sub], ignore_index=True).assign(repetition=rep_dir.name, depth=depth)
            gl_dfs.append(combined)

            ngs_time = parse_ngsrelate_runtime(f"{depth_dir}/ngsrelate.out")
            kes_time = parse_kestrel_runtime(f"{depth_dir}/kestrel.out")

            records.append({
                "repetition": rep_dir.name,
                "depth": depth,
                "tool": "Kestrel",
                "time": kes_time
            })

            records.append({
                "repetition": rep_dir.name,
                "depth": depth,
                "tool": "NgsRelate",
                "time": ngs_time
            })

    #gt_df = pd.concat(gt_dfs, ignore_index=True)
    gl_df = pd.concat(gl_dfs, ignore_index=True)

    return gl_df, pd.DataFrame(records)

def plot_pairwise_concordance(gl_df, dir):
    piv = gl_df.pivot(
        index=["repetition", "depth", "depth_str", "sample1", "sample2"],
        columns="tool",
        values="kinship",
    ).reset_index()

    depths = sorted(gl_df["depth"].unique())
    fig, axes = plt.subplots(1, len(depths), figsize=(3.5 * len(depths), 3.5), sharex=True, sharey=True)

    for ax, d in zip(axes, depths):
        sub = piv[piv["depth"] == d]
        ax.plot([0, 0.55], [0, 0.55], ls="--", color="gray", lw=1, zorder=1)
        ax.scatter(sub["NgsRelate"], sub["Kestrel"], alpha=0.45, s=16, color="#0072B2", edgecolors="none")
        ax.set_title(f"{d}x")
        ax.set_xlabel("NgsRelate Kinship")
        ax.set_xlim(-0.02, 0.55)
        ax.set_ylim(-0.02, 0.55)

    axes[0].set_ylabel("Kestrel Kinship")
    #fig.suptitle("Pairwise Kinship Concordance Across Sequencing Depths", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{dir}/concordance_by_depth.png", dpi=300, bbox_inches="tight")

def plot_kestrel_vs_king(gl_df, dir):
    piv = gl_df.pivot(
        index=["repetition", "depth", "depth_str", "sample1", "sample2"],
        columns="tool",
        values="kinship",
    ).reset_index()

    # Attach pair-mean inbreeding F_bar = (F_1 + F_2) / 2 from Kestrel's estimates
    kes_inb = (
        gl_df[gl_df["tool"] == "Kestrel"][["repetition", "depth", "sample1", "sample2", "inbreeding1", "inbreeding2"]]
        .assign(mean_inbreeding=lambda df: 0.5 * (df["inbreeding1"] + df["inbreeding2"]))
    )
    piv = piv.merge(
        kes_inb[["repetition", "depth", "sample1", "sample2", "mean_inbreeding"]],
        on=["repetition", "depth", "sample1", "sample2"],
        how="left",
    )

    depths = sorted(gl_df["depth"].unique())

    pad = 0.05
    x_min = min(-pad, max(piv["KING"].min() - pad, -0.5))
    x_max = piv["KING"].max() + pad
    y_min = -0.02
    y_max = piv["Kestrel"].max() + pad
    diag_max = min(x_max, y_max)

    norm = plt.Normalize(
        vmin=0.0,
        vmax=piv["mean_inbreeding"].max(),
    )
    x_grid = np.linspace(x_min, x_max, 200)

    for species, sp_piv in piv.groupby("repetition", sort=True):
        fig, axes = plt.subplots(
            1, len(depths),
            figsize=(3.4 * len(depths) + 0.8, 3.6),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        if len(depths) == 1:
            axes = [axes]

        sc = None
        for ax, d in zip(axes, depths):
            # Sort ascending so inbred pairs render on top of the dense outbred cluster
            sub = sp_piv[sp_piv["depth"] == d].sort_values("mean_inbreeding", ascending=True)

            ax.axhline(0, color="#E0E0E0", lw=0.8, zorder=0)
            ax.axvline(0, color="#E0E0E0", lw=0.8, zorder=0)

            # Outbred identity line (F_bar = 0)
            ax.plot([0, diag_max], [0, diag_max], ls="--", color="#333333", lw=1.1, zorder=2, label=r"$y = x$")

            sc = ax.scatter(
                sub["KING"],
                sub["Kestrel"],
                c=sub["mean_inbreeding"],
                cmap="viridis",
                norm=norm,
                alpha=0.65,
                s=16,
                edgecolors="none",
                rasterized=True,
                zorder=3,
            )

            ax.set_title(f"{d}x")
            ax.set_xlabel("KING Kinship")
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)

        axes[0].set_ylabel("Kestrel Kinship")
        axes[0].legend(loc="upper left", frameon=True, fontsize=8)

        cbar = fig.colorbar(sc, ax=axes, shrink=0.88, pad=0.02)
        cbar.set_label(r"Mean Inbreeding")

        #fig.suptitle(f"Kestrel vs. KING Kinship by Depth — An. {species}", fontsize=12)
        plt.savefig(f"{dir}/kestrel_vs_king_{species}.png", dpi=300, bbox_inches="tight")
        plt.savefig(f"{dir}/kestrel_vs_king_{species}.svg")
        plt.close(fig)

def print_kinship_err(gt_df, gl_df):
# 1. Filter GT pairs with kinship >= 0.2
    gt_rel = (
        gt_df[["repetition", "sample1", "sample2", "kinship"]]
        .rename(columns={"kinship": "kinship_gt"})
    )

    # 2. Keep only those pairs across all depths and tools in df
    rel_eval = gl_df.merge(gt_rel, on=["repetition", "sample1", "sample2"], how="inner")

    # 3. Compute signed error (bias) and absolute error relative to GT
    rel_eval["error"] = rel_eval["kinship"] - rel_eval["kinship_gt"]
    rel_eval["abs_error"] = rel_eval["error"].abs()

    # 4. Summarize across depths and pivot tools side-by-side
    error_summary = (
        rel_eval.groupby(["depth", "tool"], observed=True)
        .agg(
            MAE=("abs_error", "mean"),
            Bias=("error", "mean"),
            RMSE=("error", lambda s: np.sqrt(np.mean(s**2))),
        )
        .reset_index()
    )

    error_table = (
        error_summary.pivot(index="depth", columns="tool", values=["MAE", "Bias", "RMSE"])
        .swaplevel(0, 1, axis=1)
        .sort_index(axis=1)
    )
    error_table.index = [f"{d}x" for d in error_table.index]
    error_table.index.name = "Depth"

    print(error_table.round(4))

def plot_iterations_violin(df, rep_dir):
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.violinplot(
        data=df[df["tool"].isin(["NgsRelate", "Kestrel"])],
        x="depth_str",
        y="iterations",
        hue="tool",
        hue_order=["NgsRelate", "Kestrel"],
        split=True,
        inner=None,
        gap=0.2,
        log_scale=True,
        cut=0,
        density_norm="width",
        palette=cb_palette,
        ax=ax,
    )

    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{int(y):,}"))
    #ax.set_ylim(1, 22000)

    ax.axhline(100, color="#B22222", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(
        x=df["depth_str"].nunique() - 0.52,
        y=110,
        s="Kestrel Limit",
        color="#B22222",
        fontsize=9,
        ha="right",
    )

    ax.axhline(10003, color="#B22222", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(
        x=df["depth_str"].nunique() - 0.52,
        y=11500,
        s="NgsRelate Limit",
        color="#B22222",
        fontsize=9,
        ha="right",
    )

    ax.set_xlabel("Sequencing Depth")
    ax.set_ylabel("Iterations")
    #ax.set_title("Iterations to Convergence by Depth")
    ax.legend(title="Tool", loc="upper center")

    plt.tight_layout()
    plt.savefig(f"{rep_dir}/iterations_violin.png", dpi=300)
    plt.savefig(f"{rep_dir}/iterations_violin.svg")
    plt.savefig(f"{rep_dir}/iterations_violin.pdf")

def plot_iterations_strip(df, rep_dir):

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.stripplot(
        data=df[df["tool"].isin(["NgsRelate", "Kestrel"])],
        x="depth_str",
        y="iterations",
        hue="tool",
        dodge=True,             # places ngsrelate and kestrel side-by-side at each depth
        jitter=0.25,            # spreads overlapping points horizontally
        alpha=0.25,             # transparency reveals point density at the 10,003 ceiling
        log_scale=True,
        size=3.5,
        palette=cb_palette,
        ax=ax,
    )

    #custom_markers={"Kestrel": "o", "NgsRelate": "s"}
    #hue_order = ["Kestrel", "NgsRelate"]
    #n_hues = len(hue_order)
    #for i, coll in enumerate(ax.collections):
        #m = markers.MarkerStyle(custom_markers[hue_order[i % n_hues]])
        #coll.set_paths([m.get_path().transformed(m.get_transform())])

# Log scale with standard integer tick labels
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{int(y):,}"))
    ax.set_ylim(1, 22000)

    ax.axhline(100, color="#B22222", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(
        x=gl_df["depth_str"].nunique() - 0.52,
        y=120,
        s="Kestrel Limit",
        color="#B22222",
        fontsize=9,
        ha="right",
    )

    ax.axhline(10003, color="#B22222", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(
        x=gl_df["depth_str"].nunique() - 0.52,
        y=11500,
        s="NgsRelate Limit",
        color="#B22222",
        fontsize=9,
        ha="right",
    )

# Keep legend dots fully opaque even when plot points are translucent
    leg = ax.legend(title="Tool")
    for handle in leg.legend_handles:
        handle.set_alpha(1.0)

    ax.set_xlabel("Sequencing Depth")
    ax.set_ylabel("Iterations")
    #ax.set_title("Iterations to Convergence by Depth")

    plt.tight_layout()
    plt.savefig(f"{args.dir}/iterations_strip.png", dpi=300)

def plot_kinship_error_violin(gt_df, gl_df, dir, min_gt_kinship=None):
    gt_sub = (
        gt_df[["repetition", "sample1", "sample2", "kinship"]]
        .rename(columns={"kinship": "kinship_gt"})
    )
    if min_gt_kinship is not None:
        gt_sub = gt_sub[gt_sub["kinship_gt"] >= min_gt_kinship]

    kes_gl = gl_df[gl_df["tool"] == "Kestrel"] if "tool" in gl_df.columns else gl_df
    merged = kes_gl.merge(gt_sub, on=["repetition", "sample1", "sample2"], how="inner")
    merged["kinship_diff"] = merged["kinship"] - merged["kinship_gt"]

    if "depth_str" not in merged.columns:
        merged["depth_str"] = merged["depth"].astype(str) + "x"

    depth_order = [f"{d}x" for d in sorted(merged["depth"].unique())]
    rep_order = sorted(merged["repetition"].unique())

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)

    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)

    sns.violinplot(
        data=merged,
        x="depth_str",
        y="kinship_diff",
        order=depth_order,
        hue="repetition",
        hue_order=rep_order,
        split=True,
        inner=None,
        cut=0,
        density_norm="width",
        ax=ax,
    )

    ax.set_xlabel("Sequencing Depth")
    ax.set_ylabel("Kestrel Kinship Error (GL − GT)")
    ax.legend(title="Repetition", loc="lower left", frameon=True)

    plt.savefig(f"{dir}/kestrel_kinship_error_violin.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{dir}/kestrel_kinship_error_violin.svg", bbox_inches="tight")
    plt.savefig(f"{dir}/kestrel_kinship_error_violin.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == '__main__':

    p = argparse.ArgumentParser()
    p.add_argument("dir", type=str, help="VCF file directory")
    args = p.parse_args()

    gl_df, df_time = process_reps(args.dir)

    gl_df = gl_df.sort_values(by="depth")
    gl_df["depth_str"] = gl_df["depth"].astype(str) + "x"

    total_time = df_time.groupby(["depth", "tool"], as_index=False)["time"].sum()
    kestrel_by_depth = (
        total_time.loc[total_time["tool"] == "Kestrel"]
        .set_index("depth")["time"]
    )
    total_time["ratio"] = total_time["time"] / total_time["depth"].map(kestrel_by_depth)

    print(total_time)

    sns.set_theme(style="ticks")

    #plot_pairwise_concordance(gl_df, args.dir)
    plot_kestrel_vs_king(gl_df, args.dir)

    plot_iterations_violin(gl_df, args.dir)
    plot_iterations_strip(gl_df, args.dir)
    #plot_kinship_error_violin(gt_df, gl_df, args.dir)
    #plot_kinship_distribution(gl_df, args.dir)

    summary_by_tool = (
        gl_df.groupby(["tool"], observed=True)["iterations"]
        .agg(["min", "mean", "median", "max"])
        .reset_index()
    )

    print(summary_by_tool)

