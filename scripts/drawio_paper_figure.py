"""SAPR architecture figure for the publication-style paper (draw.io, clean line-art, plain language).

Figure contract
  Core message: the ratings are prepared once with Spark; an old model (trained on older ratings) gives each user
                the top-10 list they saw before the update, and an updated model (retrained with newer ratings) gives
                100 candidates that the SAPR re-ranker turns into the new top-10 list, using the user's taste mix and
                the previous list so the new list is relevant, balanced and stable. Evaluation compares the
                previous and new lists.
  Layout:       two rows, "Before the update" (old model) above "After the update" (updated model); the dashed
                accent arrow carries the previous list down into SAPR. Chosen by the user from three drafts
                (2026-11-15, option B).
  Style:        journal line-art: white / light-grey boxes, thin dark outlines, one accent colour reserved for SAPR
                and its feedback arrow, plain words instead of formulas or notation, no icons.

Writes results/figures/v3/drawio/architecture_paper.drawio; export with the draw.io desktop CLI:
    drawio -x -f png -s 3 -b 12 -o results/figures/v3/fig_architecture_paper.png \
        results/figures/v3/drawio/architecture_paper.drawio
"""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "v3" / "drawio" / "architecture_paper.drawio"

INK, MUTED, LINE, PANEL = "#1F1F1F", "#5F6368", "#3C3C3C", "#F6F6F6"
ACCENT = "#B8560B"  # the only colour: SAPR and the previous-list arrow
FONT = "fontFamily=Helvetica;"


class Diagram:
    def __init__(self, name):
        self.name, self.cells, self.n = name, [], 2

    def _id(self, hint):
        self.n += 1
        return f"{hint}{self.n}"

    def box(self, x, y, w, h, label, style):
        i = self._id("n")
        self.cells.append(f'<mxCell id="{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" vertex="1" '
                          f'parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def edge(self, s, t, style, label="", pts=(), offset=None):
        i = self._id("e")
        p = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
        arr = f'<Array as="points">{p}</Array>' if pts else ""
        off = f'<mxPoint as="offset" x="{offset[0]}" y="{offset[1]}"/>' if offset else ""
        self.cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="{style}" edge="1" parent="1" source="{s}" '
                          f'target="{t}"><mxGeometry relative="1" as="geometry">{arr}{off}</mxGeometry></mxCell>')

    def save(self, path):
        xml = ('<?xml version="1.0" encoding="UTF-8"?><mxfile host="drawio" version="26.0.0"><diagram name="'
               f'{self.name}"><mxGraphModel grid="1" gridSize="10" page="0"><root><mxCell id="0"/>'
               '<mxCell id="1" parent="0"/>' + "".join(self.cells) + "</root></mxGraphModel></diagram></mxfile>")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(xml)
        return path


def box(fill="#FFFFFF", stroke=LINE, sw=1.3, size=15, extra=""):
    return (f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
            f"fontSize={size};fontColor={INK};{FONT}{extra}")


CYL = (f"shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=12;fillColor=#FFFFFF;strokeColor={LINE};"
       f"strokeWidth=1.3;fontSize=15;fontColor={INK};{FONT}")
NOTE = (f"shape=note;whiteSpace=wrap;html=1;size=14;fillColor=#FFFFFF;strokeColor={LINE};strokeWidth=1.3;"
        f"fontSize=15;fontColor={INK};{FONT}")
ROW_LABEL = f"text;html=1;align=left;verticalAlign=middle;fontSize=15;fontStyle=1;fontColor={MUTED};{FONT}"


def arrow(color=LINE, dashed=False, extra=""):
    return (f"edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;endArrow=block;endSize=8;"
            f"endFill=1;strokeColor={color};strokeWidth=1.5;fontSize=13;fontColor={MUTED if color == LINE else color};"
            f"labelBackgroundColor=#FFFFFF;{FONT}{'dashed=1;dashPattern=6 4;' if dashed else ''}{extra}")


def small(text):
    return f"<br><span style='font-size:13px;color:{MUTED}'>{text}</span>"


def sapr_label():
    rows = [(1, "Relevant", "likely to enjoy"), (2, "Balanced", "popular / niche mix"),
            (3, "Stable", "keeps earlier movies")]
    body = "".join(f"<div style='margin-top:9px'><b>{n}&nbsp; {w}</b><br><span style='font-size:14px;color:{MUTED}'>"
                   f"{t}</span></div>" for n, w, t in rows)
    return (f"<div style='font-weight:bold;color:{ACCENT};font-size:18px'>SAPR re-ranker</div>"
            f"<div style='color:{MUTED};font-size:14px'>picks 10 movies that are</div>"
            f"<div style='text-align:left;font-size:16px'>{body}</div>")


def architecture_paper():
    d = Diagram("architecture_paper")
    d.box(430, 0, 300, 26, "Before the update: old model", ROW_LABEL)
    d.box(430, 236, 300, 26, "After the update: updated model", ROW_LABEL)
    db = d.box(0, 186, 130, 104, "<b>MovieLens 25M</b><br>25 million<br>ratings", CYL)
    sp = d.box(180, 176, 200, 124, "<b>Prepare data</b><br>clean, split by time,<br>popularity groups"
               + small("Apache Spark"), box(fill=PANEL))
    old = d.box(430, 36, 200, 92, "<b>Old model</b><br>3 ALS models<br>on older ratings" + small("Spark MLlib"),
                box(fill=PANEL))
    rr = d.box(730, 46, 180, 72, "<b>Same re-ranker</b><br>on old candidates", box())
    prev = d.box(990, 36, 190, 92, "<b>Previous top-10</b><br>what the user saw", NOTE)
    new = d.box(430, 300, 200, 92, "<b>Updated model</b><br>3 ALS models<br>with newer ratings" + small("Spark MLlib"),
                box(fill=PANEL))
    sa = d.box(720, 272, 220, 210, sapr_label(), box(stroke=ACCENT, sw=2.4, extra="spacingLeft=12;spacingRight=6;"))
    top = d.box(1030, 300, 190, 92, "<b>New top-10</b><br>what the user sees now", NOTE)
    ev = d.box(1290, 150, 190, 150, "<b>Evaluation</b><br>accuracy<br>balance<br>stability<br>"
               f"<span style='font-size:13px;color:{MUTED}'>(previous vs new list)</span>", box())
    d.edge(db, sp, arrow(extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;"))
    d.edge(sp, old, arrow(extra="exitX=0.75;exitY=0;entryX=0;entryY=0.5;"), "older ratings", pts=[(330, 82)])
    d.edge(sp, new, arrow(extra="exitX=0.75;exitY=1;entryX=0;entryY=0.5;"), "older + newer ratings", pts=[(330, 346)])
    d.edge(old, rr, arrow(extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;"))
    d.edge(rr, prev, arrow(extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;"))
    d.edge(new, sa, arrow(extra="exitX=1;exitY=0.5;entryX=0;entryY=0.35;"), "100 candidates", offset=(0, -14))
    d.edge(sa, top, arrow(extra="exitX=1;exitY=0.35;entryX=0;entryY=0.5;"), "top 10", offset=(0, -14))
    d.edge(prev, sa, arrow(color=ACCENT, dashed=True, extra="exitX=0.5;exitY=1;entryX=0.75;entryY=0;"),
           "previous list", pts=[(1085, 200), (885, 200)])
    d.edge(sp, sa, arrow(extra="exitX=0.5;exitY=1;entryX=0.5;entryY=1;"), "each user's taste mix",
           pts=[(280, 530), (830, 530)])
    d.edge(prev, ev, arrow(extra="exitX=1;exitY=0.5;entryX=0.3;entryY=0;"), pts=[(1347, 82)])
    d.edge(top, ev, arrow(extra="exitX=1;exitY=0.5;entryX=0.3;entryY=1;"), pts=[(1347, 346)])
    return d.save(OUT)


if __name__ == "__main__":
    print(architecture_paper())
