# patent_hlr

Hidden-line renderer and sheet layout for patent-style line drawings.

- `render.py`: orthographic and axonometric hidden-line removal for models built from
  tubes, slabs and marks. Each outline is resampled and ray-tested against every
  occluder, so hidden segments drop out.
- `layout.py`: places the seven standard views (FIG. 1-7) on A4 sheets inside the
  USPTO 37 CFR 1.84(g) / PCT r.11.6 / IP Australia margins and writes the PDF
  (one combined file, optionally one file per sheet). It reads the rendered lines from
  `lines.pkl`.

Needs `numpy`, `shapely` and `reportlab`.
