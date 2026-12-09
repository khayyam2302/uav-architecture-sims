"""Build every article figure as editable PowerPoint slides (python-pptx).

Diagrams are native shapes and text, so they can be edited in PowerPoint.
Simulation plots are placed as high-resolution images on their own slides.
The deck is exported to PDF with LibreOffice and each page is cropped for LaTeX.
"""
import os, subprocess, glob
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "figures", "pptx")
PLOTS = os.path.join(ROOT, "figures", "plots")
FONT = "Arial"
H = RGBColor.from_string
# Colour-blind-safe palette (Okabe-Ito) with light tints for fills; all text is near-black
INK, SOFT, EDGE = H("1A1A1A"), H("1A1A1A"), H("3D3D3D")
WHITE = H("FFFFFF")
BLUE, BLUE_F = H("0072B2"), H("D7EAF7")
ORANGE, ORANGE_F = H("C77C00"), H("FDECC8")
GREEN, GREEN_F = H("00876A"), H("D3F0E6")
RED, RED_F = H("C0504D"), H("F8DDD5")
PURPLE, PURPLE_F = H("A0527F"), H("F3DFEA")
GREY, GREY_F = H("6B6B6B"), H("EFEFEF")
T_SENS, T_COMP, T_FCU = PURPLE_F, BLUE_F, GREEN_F
ACC_FILL, ACC_EDGE = ORANGE_F, ORANGE

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def _tf(shape, paras, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, margin=0.06):
    tf = shape.text_frame; tf.clear(); tf.word_wrap = True; tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    for i, (text, size, bold, color) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = text; f = r.font
        f.name = FONT; f.size = Pt(size); f.bold = bold; f.color.rgb = color

def box(s, x, y, w, h, title=None, lines=(), fill=WHITE, edge=EDGE, lw=1.75, tsize=19, lsize=16,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, dash=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = min(0.18, 0.12 / max(min(w, h), 0.3) * 1.2)
    sh.shadow.inherit = False
    if fill is None: sh.fill.background()
    else: sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = edge; sh.line.width = Pt(lw)
    if dash: sh.line.dash_style = 7
    paras = []
    if title: paras.append((title, tsize, True, INK))
    for ln in lines: paras.append((ln, lsize, False, SOFT))
    if paras: _tf(sh, paras, anchor=anchor, align=align)
    return sh

def text(s, x, y, w, h, t, size=16, bold=False, color=SOFT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _tf(tb, [(t, size, bold, color)], anchor=anchor, align=align, margin=0.02)
    return tb

def line(s, pts, color=H("333333"), w=2.25, arrow=True, dash=False):
    """Polyline from straight connectors; arrowhead on the last segment."""
    for i in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = color; c.line.width = Pt(w)
        if dash: c.line.dash_style = 7
        if arrow and i == len(pts) - 2:
            ln = c.line._get_or_add_ln()
            te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")

def band(s, x, y, w, h, fill, label, edge, right=False):
    b = box(s, x, y, w, h, fill=fill, edge=edge, lw=1.5)
    text(s, x + 0.2, y + 0.06, w - 0.4, 0.4, label, size=18, bold=True, color=edge,
         align=PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT)
    return b

# ---------------- Figure: baseline architecture ----------------
s = prs.slides.add_slide(BLANK)
band(s, 0.3, 0.25, 12.7, 1.45, T_SENS, "Sensors", PURPLE)
for i, nm in enumerate(["GNSS / RTK", "IMU", "3D LiDAR", "Stereo camera", "Rangefinder"]):
    box(s, 0.6 + i * 2.45, 0.75, 2.2, 0.7, nm, tsize=18, edge=PURPLE)
band(s, 0.3, 2.0, 12.7, 2.55, T_COMP, "Companion computer", BLUE, right=True)
box(s, 4.6, 2.5, 5.2, 0.6, "Mission logic and phase gates", tsize=17, edge=BLUE)
box(s, 0.6, 3.35, 3.7, 1.0, "Estimation", ["health-weighted fusion"], edge=BLUE)
box(s, 4.6, 3.35, 3.7, 1.0, "Local planner", ["committed safe trajectory"], edge=BLUE)
box(s, 8.6, 3.35, 3.7, 1.0, "Nonlinear MPC", ["with disturbance observer"], edge=BLUE)
band(s, 0.3, 4.9, 12.7, 1.85, T_FCU, "Flight control unit (FCU)", GREEN, right=True)
box(s, 0.6, 5.4, 3.7, 1.05, "Backup EKF", ["independent estimate"], edge=GREEN)
box(s, 4.6, 5.4, 3.7, 1.05, "RTA monitor", ["switches to fallback"], fill=ACC_FILL, edge=ACC_EDGE, lw=3)
box(s, 8.6, 5.4, 3.7, 1.05, "INDI inner loop", ["rate and attitude control"], edge=GREEN)
box(s, 8.6, 6.95, 3.7, 0.5, "Motors", tsize=17)
line(s, [(2.45, 1.7), (2.45, 3.35)])
line(s, [(6.45, 3.1), (6.45, 3.35)])
line(s, [(4.3, 3.85), (4.6, 3.85)]); line(s, [(8.3, 3.85), (8.6, 3.85)])
line(s, [(10.45, 4.35), (10.45, 4.72), (6.45, 4.72), (6.45, 5.4)]); text(s, 6.6, 4.98, 2.4, 0.35, "thrust, body rates", 15)
line(s, [(4.3, 5.92), (4.6, 5.92)]); line(s, [(8.3, 5.92), (8.6, 5.92)])
line(s, [(10.45, 6.45), (10.45, 6.95)])
line(s, [(0.45, 1.7), (0.45, 5.92), (0.6, 5.92)])
line(s, [(5.55, 4.35), (5.55, 5.4)], dash=True, color=ACC_EDGE)
text(s, 3.2, 4.58, 2.3, 0.35, "ξₓ, x̂ₓ (100 Hz)".replace("ₓ", "c"), 15, color=ACC_EDGE, align=PP_ALIGN.RIGHT)

# ---------------- Figure: mission phases and gates ----------------
s = prs.slides.add_slide(BLANK)
ph = [("P1 Cruise", ["fixed-wing flight"]), ("P2 Transition", ["wing to rotor lift"]),
      ("P3 Approach", ["hover, ≤ 5 m/s"]), ("P4 Terminal", ["≤ 1 m/s"]),
      ("P5 Descent", ["≤ 0.5 m/s"])]
X0, W, GAP = 0.3, 2.2, 0.45
for i, (t_, l_) in enumerate(ph):
    hi = (i == 3)
    box(s, X0 + i * (W + GAP), 0.55, W, 1.35, t_, l_, fill=ACC_FILL if hi else BLUE_F, edge=ACC_EDGE if hi else BLUE,
        lw=3 if hi else 1.75, tsize=19, lsize=15)
    if i < 4:
        xa = X0 + i * (W + GAP) + W
        line(s, [(xa, 1.22), (xa + GAP, 1.22)])
        box(s, xa + GAP / 2 - 0.16, 1.06, 0.32, 0.32, shape=MSO_SHAPE.DIAMOND, fill=WHITE, edge=INK, lw=1.75)
        text(s, xa - 0.1, 0.62, GAP + 0.2, 0.35, f"G{i+1}", 16, True, INK, PP_ALIGN.CENTER)
cx3 = X0 + 2 * (W + GAP) + W / 2; cx4 = X0 + 3 * (W + GAP) + W / 2
line(s, [(cx4, 1.9), (cx4, 2.4), (cx3, 2.4), (cx3, 1.9)], dash=True, color=RED)
text(s, cx3 - 0.6, 2.47, 5.2, 0.35, "gate fails: go around", 16, color=RED, align=PP_ALIGN.CENTER)
box(s, 0.3, 3.15, 12.7, 4.05, fill=GREY_F, edge=GREY, lw=1.25)
text(s, 0.55, 3.25, 8, 0.45, "Conditions checked at every gate", 19, True, INK)
checks = [("Estimator agreement", ["old vs new frame"]), ("Covariance", ["incoming 3σ bound"]),
          ("Wind margin", ["gusts within thrust margin"]), ("Go-around energy", ["one go-around + reserve"])]
for i, (t_, l_) in enumerate(checks):
    box(s, 0.55 + i * 3.1, 3.85, 2.9, 1.2, t_, l_, tsize=17, lsize=15, edge=EDGE)
box(s, 0.55, 5.4, 6.0, 1.5, "Pass", ["re-express reference in new frame", "blend over about 1 s"],
    fill=GREEN_F, edge=GREEN, tsize=19, lsize=16)
box(s, 6.8, 5.4, 5.95, 1.5, "Fail", ["hold, then go around", "divert after two failures"],
    fill=RED_F, edge=RED, tsize=19, lsize=16)

# ---------------- Figure: navigation modes ----------------
s = prs.slides.add_slide(BLANK)
def mode(x, y, name, src, cap, fill, edge, outcome, oc):
    box(s, x, y, 3.5, 1.3, name, [src, f"speed cap {cap}" if cap else "controlled landing"], fill=fill, edge=edge, tsize=19, lsize=15)
    box(s, x + 0.15, y - 0.2, 1.55, 0.38, None, [outcome], fill=oc, edge=oc, lw=1.0, lsize=13)
    tb = s.shapes[-1].text_frame.paragraphs[0].runs[0].font; tb.bold = True; tb.color.rgb = WHITE
mode(4.9, 0.35, "N0 Nominal", "GNSS, LiDAR, vision, IMU", "100%", GREEN_F, GREEN, "CONTINUE", GREEN)
mode(0.4, 2.6, "N1 GNSS degraded", "LiDAR, vision, IMU", "70%", BLUE_F, BLUE, "CONTINUE", GREEN)
mode(4.9, 2.6, "N2 LiDAR degenerate", "GNSS, vision, IMU", "70%", BLUE_F, BLUE, "CONTINUE", GREEN)
mode(9.4, 2.6, "N3 Vision degraded", "GNSS, LiDAR, IMU", "70 to 100%", BLUE_F, BLUE, "CONTINUE", GREEN)
mode(2.65, 5.1, "N4 Single source", "one source + IMU", "40%", ORANGE_F, ACC_EDGE, "DIVERT", ACC_EDGE)
mode(7.6, 5.1, "N5 Inertial only", "IMU, barometer", "", RED_F, RED, "LAND NOW", RED)
line(s, [(5.9, 1.65), (2.7, 2.6)]); line(s, [(7.0, 1.65), (7.0, 2.6)]); line(s, [(7.9, 1.65), (11.8, 2.6)])
text(s, 1.3, 1.75, 2.8, 0.4, "GNSS fault", 16, align=PP_ALIGN.RIGHT)
text(s, 7.15, 1.9, 2.5, 0.4, "degeneracy", 16)
text(s, 9.5, 1.75, 2.8, 0.4, "vision loss", 16)
line(s, [(2.15, 3.9), (4.6, 5.1)]); line(s, [(6.65, 3.9), (5.4, 5.1)]); line(s, [(11.15, 3.9), (6.0, 5.1)])
text(s, 0.3, 4.45, 3.0, 0.4, "second source lost", 16, align=PP_ALIGN.RIGHT)
line(s, [(6.15, 5.95), (7.6, 5.95)]); text(s, 6.15, 5.25, 1.45, 0.65, "last source\nlost", 15, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)

# ---------------- Figure: latency budget ----------------
s = prs.slides.add_slide(BLANK)
stages = [("Sensing", 8, PURPLE_F, PURPLE), ("Estimation", 5, BLUE_F, BLUE), ("Mapping", 10, BLUE_F, BLUE),
          ("Planning", 15, BLUE_F, BLUE), ("MPC", 5, BLUE_F, BLUE), ("Link", 2, ORANGE_F, ACC_EDGE),
          ("Inner loop", 5, GREEN_F, GREEN)]
X0, SC, Y = 0.7, 11.8 / 50, 2.3
x = X0
for i, (nm, ms, col, ed) in enumerate(stages):
    w = ms * SC
    b = box(s, x, Y, w, 1.1, None, [f"{ms}"], fill=col, edge=ed, shape=MSO_SHAPE.RECTANGLE, lsize=20, lw=1.75)
    hi_row = (i % 2 == 1)
    ty = 0.45 if hi_row else 1.2
    line(s, [(x + w / 2, Y), (x + w / 2, ty + 0.6)], arrow=False, w=1.25, color=GREY)
    text(s, x + w / 2 - 1.2, ty, 2.4, 0.6, nm, 18, True, INK, PP_ALIGN.CENTER, MSO_ANCHOR.BOTTOM)
    x += w
for t_ in range(0, 51, 10):
    xx = X0 + t_ * SC
    line(s, [(xx, Y + 1.1), (xx, Y + 1.25)], arrow=False, w=1.25)
    text(s, xx - 0.5, Y + 1.3, 1.0, 0.35, f"{t_} ms", 15, align=PP_ALIGN.CENTER)
legend = [(PURPLE_F, PURPLE, "sensor"), (BLUE_F, BLUE, "companion computer"), (ORANGE_F, ACC_EDGE, "link"), (GREEN_F, GREEN, "FCU")]
for i, (col, ed, nm) in enumerate(legend):
    box(s, 1.2 + i * 3.0, 4.35, 0.4, 0.4, fill=col, edge=ed, shape=MSO_SHAPE.RECTANGLE)
    text(s, 1.7 + i * 3.0, 4.35, 2.4, 0.4, nm, 16, anchor=MSO_ANCHOR.MIDDLE)

# ---------------- Figure: validation pipeline ----------------
s = prs.slides.add_slide(BLANK)
lv = [("Software-in-the-loop", ["full-stack simulation", "rare-event rates"], GREY_F, GREY),
      ("Hardware-in-the-loop", ["target FCU and computer", "timing distributions"], BLUE_F, BLUE),
      ("Flight test", ["staged envelope", "error distributions"], GREEN_F, GREEN)]
for i, (t_, l_, f_, e_) in enumerate(lv):
    box(s, 0.5 + i * 4.3, 0.35, 3.8, 1.75, t_, l_, tsize=20, lsize=16, fill=f_, edge=e_)
    if i < 2: line(s, [(4.3 + i * 4.3, 1.22), (4.8 + i * 4.3, 1.22)])
text(s, 0.5, 2.5, 12, 0.45, "Ablation design", 20, True, INK)
cols = ["Configuration", "E1", "E2", "E3", "Stages"]
rows = [["Baseline", "", "", "", "SIL, HIL, flight"], ["Baseline + E1", "✓", "", "", "SIL, HIL"],
        ["Baseline + E2", "", "✓", "", "SIL, flight"], ["Baseline + E3", "", "", "✓", "SIL, HIL"],
        ["Full proposal", "✓", "✓", "✓", "SIL, HIL, flight"]]
widths = [3.4, 1.5, 1.5, 1.5, 3.6]; y = 3.1
for r, row in enumerate([cols] + rows):
    xx = 0.5 + (12.3 - sum(widths)) / 2
    for c, val in enumerate(row):
        fill = BLUE if r == 0 else (BLUE_F if val == "✓" else WHITE)
        b = box(s, xx, y, widths[c], 0.62, None, [val], fill=fill, edge=H("9A9A9A"), lw=1.0,
                shape=MSO_SHAPE.RECTANGLE, lsize=17)
        if r == 0: _tf(b, [(val, 17, True, WHITE)])
        xx += widths[c]
    y += 0.62

# ---------------- Result plots (images) ----------------
for nm in ["fig_e1_speedcap", "fig_e1_mpc_budget", "fig_e2_terminal", "fig_e3_fusion", "fig_energy_radius"]:
    s = prs.slides.add_slide(BLANK)
    pic = s.shapes.add_picture(os.path.join(PLOTS, nm + ".png"), Inches(0.5), Inches(0.4), height=Inches(6.7))
    if pic.width > Inches(12.3):
        r = Inches(12.3) / pic.width; pic.width = Inches(12.3); pic.height = int(pic.height * r)
    text(s, 0.5, 7.1, 12, 0.3, f"Simulation result ({nm}). Generated by code/{nm.replace('fig_', 'sim_').rsplit('_',0)[0]}*.py; edit the script, not the image.", 10)

path = os.path.join(OUTD, "UAV_article_figures.pptx")
prs.save(path); print("saved", path)

# Export to PDF and crop each page for LaTeX
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", OUTD, path], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
from pypdf import PdfReader, PdfWriter
rd = PdfReader(os.path.join(OUTD, "UAV_article_figures.pdf"))
names = ["fig1_architecture", "fig2_phases", "fig3_nav_modes", "fig4_latency_budget", "fig5_validation"]
DD = os.path.join(ROOT, "figures", "diagrams")
for i, nm in enumerate(names):
    w = PdfWriter(); w.add_page(rd.pages[i]); raw = os.path.join(DD, nm + "_raw.pdf")
    with open(raw, "wb") as f: w.write(f)
    subprocess.run(["pdfcrop", "--margins", "4", raw, os.path.join(DD, nm + ".pdf")], check=True, stdout=subprocess.DEVNULL)
    os.remove(raw)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", os.path.join(DD, nm + ".pdf"), os.path.join(DD, nm)], check=True)
print(sorted(os.listdir(DD)))
