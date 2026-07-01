#!/usr/bin/env python3
"""
fig03_site_map.py — the study-area / network figure for Paper 2 (A2O occupancy): a globe (orthographic, centred on Australia)
showing where the Australian Acoustic Observatory network sits on Earth, with the sites we analysed lit up.
Two panels: (A) the globe ("planet" view), (B) Australia zoomed, sites coloured by recordings analysed.
Source: A2O site coords from 01_site_coverage.py. USAGE: python3 fig03_site_map.py --sites <coverage.csv> --out <png stem>
"""
import argparse, os, numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = pd.read_csv(os.path.expanduser(args.sites)).dropna(subset=["lat", "lon"])
    d = d[d.total_recs > 0]
    sz = 4 + 10 * (np.log1p(d.total_recs) / np.log1p(d.total_recs.max()))

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scattergeo"}, {"type": "scattergeo"}]],
                        column_widths=[0.5, 0.5], horizontal_spacing=0.02,
                        subplot_titles=("A2O on Earth", f"{len(d)} sites across Australia"))

    pts = dict(mode="markers", lon=d.lon, lat=d.lat,
               marker=dict(size=sz, color=d.total_recs, colorscale="Plasma", line=dict(width=0.4, color="white"),
                           cmin=0, opacity=0.95, colorbar=dict(title="recordings", x=1.0, len=0.7)))
    fig.add_trace(go.Scattergeo(**pts, showlegend=False), row=1, col=1)
    fig.add_trace(go.Scattergeo(**{**pts, "marker": {**pts["marker"], "showscale": False}}, showlegend=False), row=1, col=2)

    # (A) globe centred on Australia
    fig.update_geos(dict(projection_type="orthographic", projection_rotation=dict(lon=134, lat=-25),
                         showland=True, landcolor="#26334d", showocean=True, oceancolor="#0b1220",
                         showcoastlines=True, coastlinecolor="#5b6e8c", showcountries=False,
                         bgcolor="rgba(0,0,0,0)"), row=1, col=1)
    # (B) Australia zoom
    fig.update_geos(dict(projection_type="natural earth", lonaxis_range=[112, 155], lataxis_range=[-45, -9],
                         showland=True, landcolor="#26334d", showocean=True, oceancolor="#0b1220",
                         showcoastlines=True, coastlinecolor="#5b6e8c", showcountries=False,
                         bgcolor="rgba(0,0,0,0)"), row=1, col=2)
    fig.update_layout(paper_bgcolor="#0b1220", font_color="#dfe6f0",
                      margin=dict(l=0, r=0, t=40, b=0), width=1200, height=560,
                      title=dict(text="The Australian Acoustic Observatory: a continental insect-monitoring network",
                                 x=0.5, font=dict(size=15)))
    out = os.path.expanduser(args.out)
    try:
        fig.write_image(f"{out}.png", scale=3)
        print(f"  wrote {out}.png ({len(d)} sites)", flush=True)
    except Exception as e:
        fig.write_html(f"{out}.html")
        print(f"  PNG export failed ({e}); wrote interactive {out}.html instead", flush=True)


if __name__ == "__main__":
    main()
