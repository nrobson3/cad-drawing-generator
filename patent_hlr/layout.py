"""Lay the 7 rendered views out as patent drawing sheets (A4, one figure per sheet)."""
import pickle, sys
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm

A4W, A4H = 210 * mm, 297 * mm
# minimum margins (USPTO 37 CFR 1.84(g) A4 / PCT r.11.6 / IP Australia): top 2.5, left 2.5,
# right 1.5, bottom 1.0 cm.  We stay inside a tighter box: top 2.5, left 2.5, right 2.0, bottom 2.0.
BOX = dict(x0=25 * mm, x1=A4W - 20 * mm, y0=20 * mm, y1=A4H - 25 * mm)
LW = 0.25 * mm
SHEET_NO_H = 4.5 * mm          # sheet-number text height (>= 3.2 mm)
FIG_H = 6.0 * mm               # FIG. label text height

ORDER = [('front', 'FIG. 1'), ('back', 'FIG. 2'), ('top', 'FIG. 3'), ('bottom', 'FIG. 4'),
         ('left', 'FIG. 5'), ('right', 'FIG. 6'), ('persp', 'FIG. 7')]
# one scale for the four long elevations/plans, one for the two ends, one for the perspective
SCALES = {'front': 0.25, 'back': 0.25, 'top': 0.25, 'bottom': 0.25, 'left': 0.55, 'right': 0.55}


def fit_scale(lines, w, h):
    pts = np.vstack(lines)
    ext = pts.max(0) - pts.min(0)
    return min(w / (ext[0] * 25.4 * mm), h / (ext[1] * 25.4 * mm))


def draw_sheet(c, lines, label, sheet, n_sheets, scale):
    c.setPageSize((A4W, A4H))
    # sheet number: centred at the top, inside the sight (not in the margin)
    c.setFont('Helvetica', SHEET_NO_H / 0.72)
    sn = f'{sheet}/{n_sheets}'
    c.drawCentredString(A4W / 2, BOX['y1'] - SHEET_NO_H - 4 * mm, sn)
    # figure area below the sheet number, above the label
    top = BOX['y1'] - SHEET_NO_H - 12 * mm
    bottom = BOX['y0']
    pts = np.vstack(lines)
    lo, hi = pts.min(0), pts.max(0)
    k = scale * 25.4 * mm                      # model inch -> points
    fw, fh = (hi - lo) * k
    gap = 10 * mm
    total_h = fh + gap + FIG_H
    cx = (BOX['x0'] + BOX['x1']) / 2
    cy_top = (top + bottom) / 2 + total_h / 2  # centre the figure+label block vertically
    ox = cx - fw / 2 - lo[0] * k
    oy = cy_top - fh - lo[1] * k
    assert cx - fw / 2 >= BOX['x0'] - 0.1 and cx + fw / 2 <= BOX['x1'] + 0.1, (label, fw / mm)
    assert cy_top <= top + 0.1 and cy_top - total_h >= bottom - 0.1, (label, total_h / mm)
    c.setLineWidth(LW)
    c.setLineCap(1)
    c.setLineJoin(1)
    c.setStrokeColorRGB(0, 0, 0)
    for l in lines:
        p = c.beginPath()
        p.moveTo(ox + l[0, 0] * k, oy + l[0, 1] * k)
        for x, y in l[1:]:
            p.lineTo(ox + x * k, oy + y * k)
        c.drawPath(p, stroke=1, fill=0)
    c.setFont('Helvetica', FIG_H / 0.72)
    c.drawCentredString(cx, cy_top - fh - gap - FIG_H, label)
    return dict(fig_w_mm=fw / mm, fig_h_mm=fh / mm, scale=scale,
                fig_box_mm=((cx - fw / 2) / mm, (cy_top - fh) / mm, (cx + fw / 2) / mm, cy_top / mm))


def main(out_pdf, single_dir=None):
    res = pickle.load(open('lines.pkl', 'rb'))
    # perspective: fit the same width the long views use, capped by height
    w_avail = BOX['x1'] - BOX['x0'] - 2 * mm
    h_avail = BOX['y1'] - BOX['y0'] - SHEET_NO_H - 12 * mm - 10 * mm - FIG_H - 4 * mm
    SCALES['persp'] = round(fit_scale(res['persp'], w_avail, h_avail) * 0.98, 3)
    info = []
    c = canvas.Canvas(out_pdf, pagesize=(A4W, A4H))
    c.setTitle('Patent drawings - sheets 1-7')
    c.setAuthor('')
    c.setCreator('')
    c.setProducer('')
    for i, (v, label) in enumerate(ORDER, 1):
        info.append((label, draw_sheet(c, res[v], label, i, len(ORDER), SCALES[v])))
        c.showPage()
    c.save()
    if single_dir:
        for i, (v, label) in enumerate(ORDER, 1):
            cc = canvas.Canvas(f'{single_dir}/Sheet {i} of 7 - {label}.pdf', pagesize=(A4W, A4H))
            cc.setCreator(''); cc.setProducer(''); cc.setAuthor('')
            draw_sheet(cc, res[v], label, i, len(ORDER), SCALES[v])
            cc.showPage(); cc.save()
    for label, d in info:
        print(label, {k: (round(x, 1) if isinstance(x, float) else [round(y, 1) for y in x]) for k, x in d.items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
