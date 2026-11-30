"""Generate the SAPR architecture and workflow diagrams as editable draw.io files (results/figures/v3/drawio/).

Export to PNG with the draw.io desktop CLI:
    drawio -x -f png -s 3 -b 10 -o results/figures/v3/fig_architecture.png results/figures/v3/drawio/architecture.drawio
Style follows the reference figures: pastel fills, dashed titled group containers, one accent colour for the core
module (SAPR), icons for data and outputs, orthogonal arrows. Palette: academic blue-grey + amber accent.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "v3" / "drawio"
BLUE, LBLUE, NAVY, GREY, LGREY = "#1565C0", "#E3F2FD", "#1A237E", "#546E7A", "#ECEFF1"
AMBER, LAMBER, GREEN, LGREEN = "#E65100", "#FFF3E0", "#2E7D32", "#E8F5E9"
FONT = "fontFamily=Helvetica;"


class Diagram:
    def __init__(self, name, w, h):
        self.name, self.w, self.h, self.cells, self.n = name, w, h, [], 2

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def box(self, x, y, w, h, text, style, parent="1"):
        cid = self._id()
        self.cells.append(f'<mxCell id="{cid}" value="{escape(text)}" style="{style}" vertex="1" parent="{parent}">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return cid

    def edge(self, s, t, style, pts=(), label=""):
        cid = self._id()
        wp = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
        arr = f'<Array as="points">{wp}</Array>' if pts else ""
        self.cells.append(f'<mxCell id="{cid}" value="{escape(label)}" style="{style}" edge="1" parent="1" '
                          f'source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry>'
                          f'</mxCell>')
        return cid

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        xml = ('<mxfile host="drawio"><diagram name="{n}" id="{n}"><mxGraphModel dx="{w}" dy="{h}" grid="0" '
               'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
               'pageWidth="{w}" pageHeight="{h}" math="0" shadow="0"><root><mxCell id="0"/>'
               '<mxCell id="1" parent="0"/>{c}</root></mxGraphModel></diagram></mxfile>').format(
            n=self.name, w=self.w, h=self.h, c="".join(self.cells))
        path = OUT / f"{self.name}.drawio"
        path.write_text(xml)
        return path


def group(fill, stroke, dashed=True, title_color=None):
    return (f"rounded=1;arcSize=4;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1.5;"
            f"{'dashed=1;dashPattern=6 4;' if dashed else ''}verticalAlign=top;align=center;spacingTop=6;"
            f"fontStyle=1;fontSize=14;fontColor={title_color or stroke};{FONT}")


def node(fill, stroke, size=12, bold=False, color="#263238"):
    return (f"rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1.2;"
            f"fontSize={size};fontColor={color};{'fontStyle=1;' if bold else ''}{FONT}")


ARROW = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;strokeColor={GREY};"
         "strokeWidth=1.6;endSize=7;targetPerimeterSpacing=3;fontSize=11;fontColor=#37474F;" + FONT)
ARROW_AMBER = ARROW.replace(GREY, AMBER) + "dashed=1;dashPattern=6 3;fontColor=" + AMBER + ";"
TEXT = "text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;fontSize={s};fontColor={c};" + FONT


def architecture():
    """Plain-language architecture: data -> Spark -> models -> SAPR -> top-10 -> evaluation."""
    d = Diagram("architecture", 1060, 360)
    db = d.box(20, 135, 120, 110, "<b>MovieLens 25M</b><br>25 million<br>movie ratings",
               f"shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=12;fillColor={LGREEN};strokeColor={GREEN};"
               f"strokeWidth=1.5;fontSize=13;fontColor=#1B5E20;{FONT}")
    sp = d.box(170, 40, 190, 300, "Data Preparation<br>(Apache Spark, pandas)", group(LBLUE, BLUE))
    prev = None
    for i, t in enumerate(["Clean the data", "Split by time<br>(older / newer)", "Measure how popular<br>each movie is"]):
        b = d.box(185, 105 + i * 78, 160, 54, t, node("#FFFFFF", BLUE, 13))
        if prev:
            d.edge(prev, b, ARROW)
        prev = b
    ml = d.box(390, 40, 200, 300, "Recommendation Model<br>(Spark MLlib ALS)", group(LGREY, GREY, title_color="#37474F"))
    v1 = d.box(405, 105, 170, 64, "<b>Old model (v1)</b><br>3 ALS models combined", node(LBLUE, BLUE, 13))
    v2 = d.box(405, 205, 170, 64, "<b>Updated model (v2)</b><br>3 ALS models combined", node(LBLUE, BLUE, 13))
    d.edge(v1, v2, ARROW + "exitX=0.5;exitY=1;entryX=0.5;entryY=0;", label="new data")
    d.box(395, 282, 190, 40, "→ 100 candidate movies<br>for each user", TEXT.format(s=12, c="#37474F"))
    sa = d.box(620, 40, 220, 300, "SAPR Re-ranker<br>(Python, NumPy)", group(LAMBER, AMBER, dashed=False))
    d.box(630, 90, 200, 18, "picks 10 movies that are:", TEXT.format(s=12, c="#4E342E") + "fontStyle=2;")
    goals = ["<b>Relevant</b><br>to the user", "<b>Balanced</b><br>popular and niche, like<br>the user's history",
             "<b>Stable</b><br>close to the user's<br>previous list"]
    for i, t in enumerate(goals):
        d.box(640, 114 + i * 74, 180, 62, t, node("#FFFFFF", AMBER, 12))
    top = d.box(890, 60, 150, 90, "<b>Top-10</b><br>recommendations",
                f"shape=note;whiteSpace=wrap;html=1;size=14;fillColor=#FFFFFF;strokeColor={NAVY};strokeWidth=1.5;"
                f"fontSize=13;fontColor={NAVY};{FONT}")
    ev = d.box(890, 190, 150, 150, "<b>Evaluation</b><br>(NumPy, bootstrap)<br><br>Accuracy<br>Popularity balance<br>Stability",
               node(LGREY, GREY, 13, color="#263238") + "verticalAlign=middle;")
    for a, b in ((db, sp), (sp, ml), (ml, sa)):
        d.edge(a, b, ARROW + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge(sa, top, ARROW + "exitX=1;exitY=0.2167;entryX=0;entryY=0.5;")
    d.edge(top, ev, ARROW + "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")
    d.edge(top, sa, ARROW_AMBER + "exitX=0;exitY=0.85;entryX=1;entryY=0.8;", pts=[(865, 136.5), (865, 280)])
    d.box(868, 152, 60, 32, "previous<br>list", TEXT.format(s=11, c=AMBER) + "fontStyle=2;align=left;")
    return d.save()


def workflow():
    """Plain-language workflow, left to right: prepare -> tune -> lock -> final test -> results."""
    d = Diagram("workflow", 1020, 340)
    prep = d.box(10, 125, 120, 90, "<b>Prepare data</b><br>(Apache Spark)", node(LGREEN, GREEN, 13, color="#1B5E20"))
    s1 = d.box(160, 20, 270, 300, "Stage 1: Tuning<br>(validation data, 2015–2017)", group(LBLUE, BLUE))
    s2 = d.box(600, 20, 270, 300, "Stage 2: Final test<br>(test data, 2017–2019)", group(LAMBER, AMBER, title_color=AMBER))
    steps1 = ["Train the old and<br>updated models", "Try 42 settings of SAPR",
              "Choose the setting that is<br>accurate, balanced and stable"]
    steps2 = ["Train the old and<br>updated models", "Run SAPR and the baseline<br>methods (3 repeats)",
              "Measure accuracy,<br>balance and stability"]
    for x, steps, col in ((175, steps1, BLUE), (615, steps2, AMBER)):
        prev = None
        for i, t in enumerate(steps):
            b = d.box(x, 95 + i * 75, 240, 56, t, node("#FFFFFF", col, 13))
            if prev:
                d.edge(prev, b, ARROW)
            prev = b
    lock = d.box(460, 125, 110, 90, "<b>Lock</b> the chosen<br>setting before<br>testing", node(LGREY, "#263238", 13) + "strokeWidth=2;")
    res = d.box(900, 125, 110, 90, "<b>Results</b><br>and report",
                f"shape=note;whiteSpace=wrap;html=1;size=12;fillColor=#FFFFFF;strokeColor={NAVY};strokeWidth=1.5;"
                f"fontSize=13;fontColor={NAVY};{FONT}")
    for a, b in ((prep, s1), (s1, lock), (lock, s2), (s2, res)):
        d.edge(a, b, ARROW + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    return d.save()


if __name__ == "__main__":
    print(architecture(), workflow())
