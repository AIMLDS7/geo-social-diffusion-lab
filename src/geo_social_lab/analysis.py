"""Publication-style aggregate figures and a compact interactive dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "ink": "#14212b",
    "muted": "#586979",
    "grid": "#e4e9ee",
    "rumour": "#b44b40",
    "non-rumour": "#347c8d",
    "gps": "#1c7182",
    "place": "#8161a9",
    "profile": "#cc8a2e",
    "baseline": "#64748b",
    "root": "#347c8d",
    "dynamics": "#d2882d",
    "geo": "#7256a6",
}


def plot_research_overview(
    event_audit: pd.DataFrame,
    thread_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelcolor": COLORS["muted"],
            "text.color": COLORS["ink"],
            "axes.edgecolor": "#cbd5df",
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "figure.facecolor": "#f6f8fa",
            "axes.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), constrained_layout=True)
    ax_posts, ax_geo, ax_model, ax_size = axes.flat
    events = event_audit["event"].tolist()
    y = np.arange(len(events))

    # A. Dataset composition by event, with a shared event scale.
    rumour = event_audit.get("rumour_posts", pd.Series(0, index=event_audit.index)).to_numpy()
    nonrumour = event_audit.get("nonrumour_posts", pd.Series(0, index=event_audit.index)).to_numpy()
    ax_posts.barh(y, nonrumour, color=COLORS["non-rumour"], height=0.68, label="Non-rumour posts")
    ax_posts.barh(y, rumour, left=nonrumour, color=COLORS["rumour"], height=0.68, label="Rumour posts")
    ax_posts.set_yticks(y, events)
    ax_posts.invert_yaxis()
    ax_posts.set_xlabel("Archived posts")
    ax_posts.set_title("A  ·  Conversation corpus by event", loc="left", pad=9)
    ax_posts.grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    ax_posts.set_axisbelow(True)
    ax_posts.spines[["top", "right", "left"]].set_visible(False)
    ax_posts.tick_params(axis="y", length=0)
    ax_posts.legend(loc="lower right", frameon=False, ncol=1, fontsize=8)

    # B. Separate location precision levels instead of treating profile strings as points.
    for column, label, color in [
        ("exact_coordinate_share", "Exact post coordinate", COLORS["gps"]),
        ("place_share", "Platform place label", COLORS["place"]),
        ("profile_location_text_share", "Profile location text", COLORS["profile"]),
    ]:
        values = event_audit.get(column, pd.Series(0, index=event_audit.index)).to_numpy() * 100
        ax_geo.plot(values, y, marker="o", markersize=4.5, linewidth=1.8, color=color, label=label)
    ax_geo.set_yticks(y, events)
    ax_geo.invert_yaxis()
    ax_geo.set_xlim(0, 100)
    ax_geo.set_xlabel("Posts with field present (%)")
    ax_geo.set_title("B  ·  Location evidence is uneven", loc="left", pad=9)
    ax_geo.grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    ax_geo.set_axisbelow(True)
    ax_geo.spines[["top", "right", "left"]].set_visible(False)
    ax_geo.tick_params(axis="y", length=0)
    ax_geo.legend(loc="lower right", frameon=False, fontsize=8)

    # C. Every point is a held-out event; macro mean lines make fold variability visible.
    model_names = [
        "Training-sample median",
        "Root text proxies",
        "Early reply dynamics",
        "Dynamics + observed geography",
    ]
    model_colors = [COLORS["baseline"], COLORS["root"], COLORS["dynamics"], COLORS["geo"]]
    jitter = np.linspace(-0.15, 0.15, max(event_audit.shape[0], 1))
    for index, (name, color) in enumerate(zip(model_names, model_colors)):
        values = fold_metrics.loc[fold_metrics["feature_set"] == name, "mae_log1p_posts"].to_numpy(dtype=float)
        xx = index + jitter[: len(values)]
        ax_model.scatter(xx, values, s=22, color=color, alpha=0.76, edgecolor="white", linewidth=0.45, zorder=3)
        if len(values):
            ax_model.plot([index - 0.25, index + 0.25], [np.mean(values)] * 2, color=color, linewidth=2.2, zorder=4)
    ax_model.set_xticks(np.arange(len(model_names)), ["Train\nmedian", "Root\ntext", "Early\ndynamics", "Dynamics\n+ geo"])
    ax_model.set_ylabel("Held-out MAE · log(1 + thread posts)")
    ax_model.set_title("C  ·  Event-held-out forecast error", loc="left", pad=9)
    ax_model.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax_model.set_axisbelow(True)
    ax_model.spines[["top", "right"]].set_visible(False)
    ax_model.text(
        0.01,
        0.98,
        "Dots = held-out events  ·  short bars = macro mean",
        transform=ax_model.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=COLORS["muted"],
    )

    # D. Thread-level distributions are log-scaled to keep long-tail cascades legible.
    groups = [
        ("non-rumour", "not_applicable", "Non-rumour"),
        ("rumour", "true", "Rumour · true"),
        ("rumour", "false", "Rumour · false"),
        ("rumour", "unverified", "Rumour · unverified"),
    ]
    data, labels, box_colors = [], [], []
    for thread_type, veracity, label in groups:
        values = thread_metrics.loc[
            (thread_metrics["thread_type"] == thread_type) & (thread_metrics["veracity"] == veracity), "total_posts"
        ].to_numpy(dtype=float)
        if len(values):
            data.append(values)
            labels.append(label)
            box_colors.append(COLORS["non-rumour"] if thread_type == "non-rumour" else COLORS["rumour"])
    if data:
        bp = ax_size.boxplot(data, patch_artist=True, showfliers=False, widths=0.58, medianprops={"color": "white", "linewidth": 1.5})
        for box, color in zip(bp["boxes"], box_colors):
            box.set_facecolor(color)
            box.set_alpha(0.82)
            box.set_edgecolor(color)
        for element in ("whiskers", "caps"):
            for item in bp[element]:
                item.set_color("#8796a4")
                item.set_linewidth(1.0)
        ax_size.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=10, ha="right")
        ax_size.set_yscale("log")
    ax_size.set_ylabel("Final posts in conversation · log scale")
    ax_size.set_title("D  ·  Cascade size by source-thread annotation", loc="left", pad=9)
    ax_size.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax_size.set_axisbelow(True)
    ax_size.spines[["top", "right"]].set_visible(False)
    ax_size.text(
        0.01,
        0.98,
        "Descriptive only; rumour status is not a stance or polarisation label.",
        transform=ax_size.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=COLORS["muted"],
    )

    fig.suptitle(
        "Geo-social evidence in PHEME: observable, incomplete, and event-dependent",
        fontsize=16,
        fontweight="bold",
        ha="left",
        x=0.035,
        y=1.025,
        color=COLORS["ink"],
    )
    fig.text(
        0.035,
        -0.015,
        "Location levels are kept distinct. No individual points or tweet text are displayed.  ·  Source: PHEME veracity archive, 9 breaking-news events.",
        fontsize=8,
        color=COLORS["muted"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=210, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_dashboard(event_audit: pd.DataFrame, fold_metrics: pd.DataFrame, summary: dict[str, object], output_path: Path) -> None:
    payload = {
        "events": event_audit.to_dict(orient="records"),
        "folds": fold_metrics.to_dict(orient="records"),
        "summary": summary,
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Geo-social diffusion · PHEME evidence audit</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:#14212b;background:#f3f6f8}*{box-sizing:border-box}body{margin:0;padding:32px}main{max-width:1320px;margin:auto}header{display:flex;justify-content:space-between;align-items:end;gap:24px;padding:12px 4px 22px}.eyebrow{font-size:.74rem;letter-spacing:.13em;text-transform:uppercase;color:#347c8d;font-weight:700}h1{font-size:clamp(1.8rem,3vw,2.7rem);line-height:1.04;letter-spacing:-.04em;margin:8px 0}.lead{max-width:760px;color:#586979;line-height:1.55;margin:0}.tag{border:1px solid #d6e0e7;background:#fff;border-radius:999px;padding:8px 12px;color:#526373;font-size:.8rem;white-space:nowrap}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:6px 0 16px}.card,.panel{background:#fff;border:1px solid #dfe6eb;border-radius:13px;box-shadow:0 6px 22px #192c3a08}.card{padding:16px 18px}.card .value{font-size:1.7rem;font-weight:700;letter-spacing:-.04em;font-variant-numeric:tabular-nums}.card .label{margin-top:5px;color:#687887;font-size:.78rem}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{padding:10px;min-width:0}.plot{height:390px}.wide{grid-column:1/-1}.wide .plot{height:440px}.notes{display:grid;grid-template-columns:1.15fr 1fr;gap:14px;margin-top:14px}.note{padding:18px 20px;line-height:1.55;color:#526373}.note h2{color:#14212b;font-size:1rem;margin:0 0 8px}.note p{margin:7px 0}.note a{color:#236e81}.foot{margin:16px 4px;color:#697a88;font-size:.8rem;line-height:1.55}@media(max-width:980px){body{padding:14px}header{display:block}.tag{display:inline-block;margin-top:14px}.cards{grid-template-columns:repeat(2,1fr)}.grid,.notes{grid-template-columns:1fr}.wide{grid-column:auto}.plot,.wide .plot{height:365px}}
</style></head><body><main>
<header><div><div class="eyebrow">Reproducible computational social science · data audit</div><h1>What the archive can tell us about diffusion</h1><p class="lead">An event-held-out study of early conversation growth, with location precision and missingness measured as part of the evidence.</p></div><div class="tag">PHEME · 9 breaking-news events</div></header>
<section class="cards" id="cards"></section>
<section class="grid"><article class="panel"><div id="coverage" class="plot"></div></article><article class="panel"><div id="errors" class="plot"></div></article><article class="panel wide"><div id="composition" class="plot"></div></article></section>
<section class="notes"><article class="panel note"><h2>Interpretation</h2><p>Exact coordinates are uncommon and vary by event. Platform place labels and profile location text are different evidence types; profile text is not treated as a geocode. The dashboard therefore reports observability and model ablations, not a population-wide map of diffusion.</p><p>PHEME annotates rumour status and, for rumours, veracity. It does not provide stance or ideology labels, so these results do not measure political polarisation.</p></article><article class="panel note"><h2>Evaluation protocol</h2><p>Predict final conversation size from the source post and the first 60 minutes. Each outer fold holds out one entire event; ridge strength is selected within training events only. Errors use log(1 + final post count). Geography enters only through observed post points and reply edges with two observed points.</p><p>Tweet text, IDs, handles, and coordinates are not present in the exported dashboard data.</p></article></section>
<p class="foot">Data: <a href="https://doi.org/10.6084/m9.figshare.6392078.v1">PHEME veracity archive</a>. Dataset annotations are CC-BY; Twitter retains rights to tweet content. Created as a transparent research prototype; see the repository README and research design for full caveats and citations.</p>
</main><script>
const D=__DATA__;const C={ink:"#14212b",muted:"#687887",grid:"#e8edf1",gps:"#1c7182",place:"#8161a9",profile:"#cc8a2e",baseline:"#64748b",root:"#347c8d",dynamics:"#d2882d",geo:"#7256a6",rumour:"#b44b40",non:"#347c8d"};
const total=D.events.reduce((s,e)=>s+(e.posts||0),0),gps=D.events.reduce((s,e)=>s+(e.posts_with_exact_coordinate||0),0),reply=D.events.reduce((s,e)=>s+(e.posts_with_reply_parent||0),0);
document.getElementById("cards").innerHTML=[[total.toLocaleString(),"archived posts"],[D.events.length,"independent events"],[(100*gps/total).toFixed(1)+"%","posts with exact coordinates"],[(100*reply/total).toFixed(1)+"%","posts with reply parent"]].map(x=>`<div class="card"><div class="value">${x[0]}</div><div class="label">${x[1]}</div></div>`).join("");
const base={paper_bgcolor:"white",plot_bgcolor:"white",font:{family:"Inter,system-ui,sans-serif",color:C.ink,size:11},margin:{l:78,r:24,t:62,b:58},hoverlabel:{namelength:40}};
const names=D.events.map(e=>e.event);const covers=[{key:"exact_coordinate_share",label:"GPS point",color:C.gps},{key:"place_share",label:"Place label",color:C.place},{key:"profile_location_text_share",label:"Profile text",color:C.profile}];
Plotly.newPlot("coverage",covers.map(s=>({x:names,y:D.events.map(e=>100*(e[s.key]||0)),type:"scatter",mode:"lines+markers",name:s.label,line:{color:s.color,width:2.4},marker:{size:7},customdata:D.events.map(e=>[e.posts_with_exact_coordinate||0,e.posts||0]),hovertemplate:"%{x}<br>%{y:.1f}%<extra>"+s.label+"</extra>"})),{...base,margin:{l:72,r:20,t:88,b:92},title:{text:"Location fields by event",x:.02,xanchor:"left",font:{size:15}},xaxis:{tickangle:-35,gridcolor:C.grid},yaxis:{title:"Posts with field (%)",range:[0,100],ticksuffix:"%",gridcolor:C.grid},legend:{orientation:"h",y:1.08,x:.5,xanchor:"center",font:{size:10}}},{responsive:true,displaylogo:false});
const models=[...new Set(D.folds.map(r=>r.feature_set))], mc=[C.baseline,C.root,C.dynamics,C.geo];
Plotly.newPlot("errors",models.map((m,i)=>{const a=D.folds.filter(r=>r.feature_set===m);return{x:a.map(r=>r.mae_log1p_posts),y:a.map(()=>m),type:"box",orientation:"h",name:m,marker:{color:mc[i%mc.length],size:7},line:{color:mc[i%mc.length]},boxpoints:"all",jitter:.28,pointpos:0,hovertext:a.map(r=>r.held_out_event),hovertemplate:"Held-out event: %{hovertext}<br>MAE: %{x:.3f}<extra>"+m+"</extra>"}}),{...base,margin:{l:194,r:22,t:78,b:68},title:{text:"Leave-one-event-out forecast error",x:.02,xanchor:"left",font:{size:15}},xaxis:{title:"MAE · log(1 + final posts)",gridcolor:C.grid},yaxis:{title:"",autorange:"reversed",gridcolor:"white"},showlegend:false},{responsive:true,displaylogo:false});
const ev=D.events;Plotly.newPlot("composition",[{y:ev.map(e=>e.event),x:ev.map(e=>e.nonrumour_posts||0),type:"bar",orientation:"h",name:"Non-rumour posts",marker:{color:C.non},hovertemplate:"%{y}<br>Non-rumour: %{x:,}<extra></extra>"},{y:ev.map(e=>e.event),x:ev.map(e=>e.rumour_posts||0),type:"bar",orientation:"h",name:"Rumour posts",marker:{color:C.rumour},hovertemplate:"%{y}<br>Rumour: %{x:,}<extra></extra>"}],{...base,title:{text:"Conversation corpus composition",font:{size:15}},barmode:"stack",xaxis:{title:"Archived posts",gridcolor:C.grid},yaxis:{autorange:"reversed",gridcolor:"white"},legend:{orientation:"h",y:1.12}},{responsive:true,displaylogo:false});
</script></body></html>'''.replace("__DATA__", raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
