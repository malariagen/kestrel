import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import util

irels = ["ifs", "ihs", "ifc", "iur"]
orels = ["ofs", "ohs", "ofc", "our"]
rels = irels + orels

cb_palette = {
    "True": "#E69F00",
    "NgsRelate": "#009E73",
    "Kestrel": "#56B4E9",
    "KING": "#CC79A7"
}

def tvd(p, q):
    return np.sum(np.abs(p - q)) / 2.0

def parse_true(rep_dir):
    jac = {rel: np.zeros(9) for rel in rels}
    kin = {rel: 0.0 for rel in rels}

    # We need to iterate over all the contigs and count up the IBD modes for each
    for infile in Path(rep_dir).glob("*.tsv"):
        df = pd.read_csv(infile, sep='\t')

        for rel in rels:
            match = (df['rel'] == rel)
            cols = [f'jacquard{i}' for i in range(1, 10)]
            jac[rel] += df.loc[match, cols].to_numpy().flatten()
            kin[rel] += float(df.loc[match, 'kinship'].item())

    # Then normalize to turn it into probabilities
    for rel in rels:
        s = np.sum(jac[rel])
        jac[rel] /= s
        kin[rel] /= s

    return jac, kin

def parse_ngsrelate(infile):
    df = pd.read_csv(infile, sep='\t')

    indices = { "ifs": (0, 1), "ihs": (2, 3), "ifc": (4, 5), "iur": (6, 7), "ofs": (8, 9), "ohs": (10, 11), "ofc": (12, 13), "our": (14, 15) }

    jac = dict()
    kin = dict()
    king = dict()
    for (rel, pair) in indices.items():
        match = (df['a'] == pair[0]) & (df['b'] == pair[1])
        cols = [f'J{i}' for i in range(1, 10)]
        jac[rel] = df.loc[match, cols].to_numpy().flatten()
        kin[rel] = float(df.loc[match, 'theta'].item())
        king[rel] = float(df.loc[match, 'KING'].item())

    return jac, kin, king

def parse_kestrel(infile):
    df = pd.read_csv(infile, sep='\t')

    jac = dict()
    kin = dict()
    for rel in rels:
        match = (df['sample1'] == f"{rel}0") & (df['sample2'] == f"{rel}1")
        cols = [f'jacquard{i}' for i in range(1, 10)]
        jac[rel] = df.loc[match, cols].to_numpy().flatten()
        kin[rel] = float(df.loc[match, "kinship"].item())

    return jac, kin

def process_reps(base_dir):
    records = []
    rep_dirs = util.list_dirs(base_dir)

    for rep_dir in rep_dirs:
        true_jac, true_kin = parse_true(rep_dir)

        depth_dirs = util.list_dirs(rep_dir)
        for depth_dir in depth_dirs:
            depth = int(depth_dir.name.rstrip("x"))

            ngs_jac, ngs_kin, king_kin = parse_ngsrelate(f"{depth_dir}/ngsrelate.tsv")
            kes_jac, kes_kin = parse_kestrel(f"{depth_dir}/kestrel.tsv")

            for rel in rels:
                records.append({
                    "rep": rep_dir.name,
                    "depth": depth,
                    "rel": rel,
                    "Tool": "True",
                    "kinship": true_kin[rel],
                    #"jac_tvd": 0.0,
                    "kin_abs_err": 0.0
                }) #| {f"jac{i+1}": true_jac[rel][i] for i in range(9)})

                records.append({
                    "rep": rep_dir.name,
                    "depth": depth,
                    "rel": rel,
                    "Tool": "NgsRelate",
                    "kinship": ngs_kin[rel],
                    #"jac_tvd": tvd(true_jac[rel], ngs_jac[rel]),
                    "kin_abs_err":  np.abs(true_kin[rel] - ngs_kin[rel])
                }) #| {f"jac{i+1}": ngs_jac[rel][i] for i in range(9)})

                records.append({
                    "rep": rep_dir.name,
                    "depth": depth,
                    "rel": rel,
                    "Tool": "Kestrel",
                    "kinship": kes_kin[rel],
                    #"jac_tvd": tvd(true_jac[rel], kes_jac[rel]),
                    "kin_abs_err":  np.abs(true_kin[rel] - kes_kin[rel])
                }) #| {f"jac{i+1}": kes_jac[rel][i] for i in range(9)})

                records.append({
                    "rep": rep_dir.name,
                    "depth": depth,
                    "rel": rel,
                    "Tool": "KING",
                    "kinship": king_kin[rel],
                    #"jac_tvd": tvd(true_jac[rel], kes_jac[rel]),
                    "kin_abs_err":  np.abs(true_kin[rel] - king_kin[rel])
                }) #| {f"jac{i+1}": kes_jac[rel][i] for i in range(9)})

    return pd.DataFrame(records)

def print_tables(df, tool):
    print(tool)

    df_tool = df[df["Tool"] == tool]

    kin_table = df_tool.pivot_table(
        index="rel",
        columns="depth",
        values="kin_abs_err",
        aggfunc="mean"
    ).reindex(rels)

    #tvd_table = tvd_table.reindex(sorted(tvd_table.columns), axis=1)
    kin_table = kin_table.reindex(sorted(kin_table.columns), axis=1)
    #iter_table = iter_table.reindex(sorted(iter_table.columns), axis=1)

    #print("Jacquard TVD")
    #print(tvd_table.round(4))

    print("Kinship Err")
    print(kin_table.round(4))

    #print("Average iterations")
    #print(iter_table.round(4))

def plot_kinship(df):
    sns.set_theme(style="ticks", font_scale=1.1)

    expected_kinship = {
        "ifs": 0.375,
        "ihs": 0.3125,
        "ifc": 0.25,
        "iur": 0.0,
        "ofs": 0.25,
        "ohs": 0.125,
        "ofc": 0.125,
        "our": 0.0
    }

    g = sns.catplot(
        data=df,
        x="depth_str",
        y="kinship",
        hue="Tool",
        hue_order=["True", "NgsRelate", "Kestrel", "KING"],
        palette=cb_palette,
        col="rel",
        col_order=rel_labels.values(),
        col_wrap=4,
        kind="violin",
        inner=None,
        cut=0,
        height=3.5,
        aspect=1.2
    )

    for rel_key, col_title in rel_labels.items():
        ax = g.axes_dict[col_title]
        ax.axhline(
            y=expected_kinship[rel_key],
            color="#B22222",
            #color="#D55E00",
            #color="black",
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
        )

    g.set_axis_labels("Sequencing Depth", "Kinship")
    g.set_titles(col_template="{col_name}")
    #g.fig.suptitle("Kinship Distributions Across Sequencing Depths", y=1.03, fontsize=16, fontweight="bold")

    plt.savefig(f"{args.dir}/kinship_distribution.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{args.dir}/kinship_distribution.pdf", bbox_inches="tight")
    plt.savefig(f"{args.dir}/kinship_distribution.svg", bbox_inches="tight")
    plt.close(g.fig)

def plot_kinship_error(df):

    sns.set_theme(style="ticks", font_scale=1.1)

    g = sns.relplot(
        data=df[df["Tool"] != "True"],
        x="depth",
        y="kin_abs_err",
        hue="Tool",
        style="Tool",
        markers={"Kestrel": "o", "NgsRelate": "s", "KING": "^"},
        dashes={"Kestrel": (2, 2), "NgsRelate": "", "KING": (1, 1)},
        hue_order=["Kestrel", "NgsRelate", "KING"],
        palette=cb_palette,
        col="rel",
        col_order=rel_labels.values(),
        col_wrap=4,
        kind="line",
        linewidth=2.5,
        markersize=7,
        errorbar=("ci", 95),
        height=3.5,
        aspect=1.2,
        seed=10
    )

    for ax in g.axes.flat:
        if ax.lines:
            ax.lines[0].set_zorder(10)
        if ax.collections:
            ax.collections[0].set_zorder(5)

    g.set_axis_labels("Sequencing Depth", "Kinship Absolute Error")
    g.set_titles(col_template="{col_name}")
    #g.fig.suptitle("Kinship Error Across Sequencing Depths (Mean ± 95% CI)", y=1.03, fontsize=16, fontweight="bold")

    plt.savefig(f"{args.dir}/kinship_error.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{args.dir}/kinship_error.pdf", bbox_inches="tight")
    plt.savefig(f"{args.dir}/kinship_error.svg", bbox_inches="tight")
    plt.close(g.fig)


if __name__ == '__main__':

    p = argparse.ArgumentParser()
    p.add_argument("dir", type=str, help="VCF file directory")
    args = p.parse_args()

    df = process_reps(args.dir)
    print_tables(df, "NgsRelate")
    print_tables(df, "Kestrel")
    print_tables(df, "KING")

    df = df.sort_values(by="depth")
    df["depth_str"] = df["depth"].astype(str) + "x"

    rel_labels = {
        "ifs": "Inbred Full Siblings",
        "ihs": "Inbred Half Siblings",
        "ifc": "Inbred Double First Cousins",
        "iur": "Inbred and Unrelated",
        "ofs": "Outbred Full Siblings",
        "ohs": "Outbred Half Siblings",
        "ofc": "Outbred Double First Cousins", 
        "our": "Outbred and Unrelated",
    }

    df = df.assign(rel=lambda d: d["rel"].replace(rel_labels))

    plot_kinship(df)
    plot_kinship_error(df)

