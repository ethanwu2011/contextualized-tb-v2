"""Figure 4 (Plotly parallel version) — the context-conditioned coefficient atlas, hierarchically clustered.

Upgrades the flat context×drug heatmap into a dendrogram-clustered, significance-stippled atlas: the
106 contexts and 26 drugs are each clustered (Ward) so response *modules* — blocks of contexts and
drugs that behave alike — become adjacent and visible. Diverging blue→red on a symmetric scale about
0 (blue = more favorable recorded association, red = less favorable); a small dot marks the 853 cells
flagged by the unadjusted bootstrap sign-stability screen (no multiplicity correction). Reads only the aggregate atlas
table (DUA-safe).

Run: ``.venv/bin/python -m figures.fig04_atlas_plotly``
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist

from figures.plotly_style import DIVERGING, INK, OUT, TABLES, save

ATLAS = TABLES / "heterogeneity_atlas_unfavorable_raw.csv"
GREY = "#9AA0A6"

# Display names only. The table keeps its schema tokens, which are used for indexing.
DRUG_LABELS = {"Cotrimoxazol": "Cotrim", "other_second_line": "2nd-line"}
_DST_DRUGS = {
    "amikacin": "Amikacin", "aminoglycosides_injectible_agents": "Injectable aminoglycosides",
    "bedaquiline": "Bedaquiline", "capreomycin": "Capreomycin", "clofazimine": "Clofazimine",
    "cycloserine": "Cycloserine", "delamanid": "Delamanid", "ethambutol": "Ethambutol",
    "isoniazid": "Isoniazid", "kanamycin": "Kanamycin", "levofloxacin": "Levofloxacin",
    "linezolid": "Linezolid", "moxifloxacin": "Moxifloxacin", "ofloxacin": "Ofloxacin",
    "p_aminosalicylic_acid": "Para-aminosalicylic acid", "prothionamide": "Prothionamide",
    "pyrazinamide": "Pyrazinamide", "rifampicin": "Rifampicin", "streptomycin": "Streptomycin",
}
_DST_RESULTS = {"R": "resistant", "S": "susceptible", "R, S": "mixed results"}
_ABOVE_MEDIAN = {
    "age_of_onset": "Age at onset", "bmi": "BMI", "lab_albumin": "Albumin", "lab_alt": "ALT",
    "lab_ast": "AST", "lab_creatinine": "Creatinine", "lab_glucose": "Glucose",
    "number_of_children": "Number of children", "number_of_daily_contacts": "Daily contacts",
    "timika_score": "Timika score",
}
_COMORBIDITIES = {
    "anemia": "Anemia", "covid": "COVID-19", "diabetes": "Diabetes", "hepatic": "Liver disease",
    "hepatitis_b": "Hepatitis B", "hepatitis_c": "Hepatitis C", "hiv": "HIV",
    "missing": "Comorbidities not recorded", "psychiatric": "Psychiatric illness", "renal": "Kidney disease",
}
_VALUES = {
    "affect_pleura": {"No": "Pleura not involved"},
    "baseline_smear": {"negative": "Smear negative", "positive": "Smear positive", "unknown": "Smear unknown"},
    "case_definition": {"Chronic TB": "Chronic TB", "Failure": "Treatment after failure",
                        "Lost to follow up": "Treatment after loss to follow-up", "New": "New case",
                        "Other": "Other case type", "Relapse": "Relapse"},
    "cavitation": {"no": "No cavitation", "yes": "Cavitation", "unknown": "Cavitation unknown"},
    "dissemination": {"Yes": "Disseminated disease"},
    "education": {"Basic school (incl. primary)": "Basic or primary schooling", "College (bachelor)": "College degree",
                  "Complete school (a-level, gymnasium)": "Completed secondary school",
                  "Higher (university)": "University education", "No education": "No education"},
    "gender": {"Female": "Female"},
    "lung_localization": {"Extrapulmonary": "Extrapulmonary", "Pulmonary": "Pulmonary",
                          "Pulmonary and Extrapulmonary": "Pulmonary and extrapulmonary"},
    "main_lineage": {"lineage2": "Lineage 2", "lineage4": "Lineage 4", "lineage2;lineage4": "Lineage 2 and 4"},
    "shadow_pattern": {"Infiltrate(s)": "Infiltrates (imaging)", "Nodule and node": "Nodule and node (imaging)",
                       "Nodule less than 10mm": "Nodule under 10 mm (imaging)",
                       "Nodule, node and infiltrate": "Nodule, node, infiltrate (imaging)"},
    "type_of_resistance": {"Sensitive": "Drug-sensitive", "Mono DR": "Mono-resistant", "Poly DR": "Poly-resistant",
                           "MDR non XDR": "MDR (not XDR)", "Pre-XDR": "Pre-XDR", "XDR": "XDR"},
}


def context_label(raw: str) -> str:
    """Plain-language row label for a context indicator such as ``bactec_isoniazid=S``."""
    if raw.endswith(">med"):
        name = raw[: -len(">med")]
        return f"{_ABOVE_MEDIAN.get(name, name.replace('_', ' '))} above median"
    key, _, val = raw.partition("=")
    if key.startswith("bactec_") and key[len("bactec_"):] in _DST_DRUGS:
        return f"{_DST_DRUGS[key[len('bactec_'):]]} {_DST_RESULTS.get(val, val)} (DST)"
    if key.startswith("comorb_") and key[len("comorb_"):] in _COMORBIDITIES:
        return _COMORBIDITIES[key[len("comorb_"):]]
    if key == "country" or key == "employment":
        return val
    if key == "sub_lineage":
        return "Sublineage " + val.removeprefix("lineage")
    if val in _VALUES.get(key, {}):
        return _VALUES[key][val]
    return f"{key.replace('_', ' ')} {val}".strip().capitalize()


def _ward(x):
    return sch.linkage(x, method="ward")


def main() -> int:
    a = pd.read_csv(ATLAS)
    piv = a.pivot_table(index="context", columns="drug", values="delta_beta")
    sig = a.pivot_table(index="context", columns="drug", values="significant").fillna(0).astype(bool)
    contexts, drugs = piv.index.tolist(), piv.columns.tolist()
    M = piv.to_numpy()

    # --- top dendrogram: cluster the 26 drugs (columns) -> shares heatmap x, sits on y2 ---
    fig = ff.create_dendrogram(M.T, orientation="bottom", labels=drugs,
                               linkagefun=_ward, colorscale=[GREY] * 8)
    for tr in fig["data"]:
        tr["yaxis"] = "y2"
        tr["line"]["width"] = 0.8

    # --- side dendrogram: cluster the 106 contexts (rows) -> shares heatmap y, sits on x2 ---
    side = ff.create_dendrogram(M, orientation="right", labels=contexts,
                                linkagefun=_ward, colorscale=[GREY] * 8)
    for tr in side["data"]:
        tr["xaxis"] = "x2"
        tr["line"]["width"] = 0.7
        fig.add_trace(tr)

    col_order = list(fig["layout"]["xaxis"]["ticktext"])   # drug leaf order
    row_order = list(side["layout"]["yaxis"]["ticktext"])  # context leaf order
    heat_x = list(fig["layout"]["xaxis"]["tickvals"])
    heat_y = list(side["layout"]["yaxis"]["tickvals"])

    Mr = piv.loc[row_order, col_order].to_numpy()
    Sr = sig.loc[row_order, col_order].to_numpy()
    vmax = float(np.nanmax(np.abs(M)))

    fig.add_trace(go.Heatmap(
        x=heat_x, y=heat_y, z=Mr, colorscale=DIVERGING, zmid=0, zmin=-vmax, zmax=vmax,
        xgap=0.4, ygap=0.4,
        colorbar=dict(title=dict(text="Δβ<br>less favorable →<br>← more favorable", font=dict(size=10)),
                      len=0.55, y=0.43, yanchor="middle", x=1.04, thickness=13,
                      tickfont=dict(size=9.5), outlinewidth=0),
        customdata=np.dstack([Mr]),
        hovertemplate="%{customdata[0]:.3f} Δβ<extra></extra>"))

    # significance stipple: a small dot on each of the 853 significant cells
    sx, sy = [], []
    for i, yv in enumerate(heat_y):
        for j, xv in enumerate(heat_x):
            if Sr[i, j]:
                sx.append(xv)
                sy.append(yv)
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", hoverinfo="skip",
                             marker=dict(symbol="circle", size=2.2, color="rgba(20,20,20,0.55)")))

    # --- layout: heatmap [.13,1]x[0,.86]; side dendro x2 [0,.13]; top dendro y2 [.87,1] ---
    fig.update_layout(
        width=1080, height=1500, showlegend=False, hovermode="closest",
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Arial, Helvetica, sans-serif", size=11, color=INK),
        margin=dict(l=10, r=150, t=60, b=64),
        title=dict(text="Context-conditioned coefficient atlas Δβ(C): clustered context × drug response modules",
                   x=0.06, xanchor="left", y=0.985, font=dict(size=16, color=INK)))
    fig.update_layout(xaxis=dict(domain=[0.13, 0.80], tickvals=heat_x,
                                 ticktext=[DRUG_LABELS.get(d, d) for d in col_order],
                                 tickangle=-90, tickfont=dict(size=9), showgrid=False, zeroline=False,
                                 showline=False, ticks="", mirror=False))
    fig.update_layout(xaxis2=dict(domain=[0.0, 0.125], showgrid=False, zeroline=False, showline=False,
                                  showticklabels=False, ticks=""))
    fig.update_layout(yaxis=dict(domain=[0.0, 0.86], tickvals=heat_y,
                                 ticktext=[context_label(c) for c in row_order], side="right",
                                 tickfont=dict(size=6.5, color=INK), showgrid=False, zeroline=False, showline=False,
                                 ticks=""))
    fig.update_layout(yaxis2=dict(domain=[0.875, 1.0], showgrid=False, zeroline=False, showline=False,
                                  showticklabels=False, ticks=""))
    png, html = save(fig, "fig04_atlas", width=1080, height=1500, scale=3)
    print(f"wrote {png.relative_to(OUT.parents[2])} + {html.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
