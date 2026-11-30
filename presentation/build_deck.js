// Builds the class presentation of the SAPR project (SAPR_Class_Presentation.pptx).
// Every number comes from the final report (SAPR_Publication_Report.pdf).
// Light background, Times New Roman throughout.
//
// Run:  NODE_PATH=<folder with pptxgenjs in node_modules> node presentation/build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const ROOT = path.join(HERE, "..");
const OUT = path.join(HERE, "SAPR_Class_Presentation.pptx");
const APPLY_THEME = process.env.PPTX_APPLY_THEME;  // path to the pptx skill's apply_theme.js

const THEME = {
  name: "SAPR Class",
  headFontFace: "Times New Roman",
  bodyFontFace: "Times New Roman",
  colors: {
    dk1: "1F1F1F", lt1: "FFFFFF", dk2: "2B2D42", lt2: "F1F2F4",
    accent1: "9E1B32",  // SAPR (cinema red)
    accent2: "2F4B7C",  // baselines (navy)
    accent3: "8A8F98",  // reference models (grey)
    accent4: "C08A1E",  // highlight (amber)
    accent5: "4E7D6B",  // validation era (green)
    accent6: "D9DCE1",  // light rule
    hlink: "2F4B7C", folHlink: "6B4E71",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";  // 13.33 x 7.5 in
pres.title = "Stability-Aware Popularity Re-Ranking for Movie Recommendation";
pres.subject = "Big Data Analytics (DSC 502) class presentation";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333, M = 0.6;  // slide width and side margin
const FOOT = "SAPR  ·  Big Data Analytics (DSC 502)  ·  SRM University–AP";

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "SAPR Title",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.2, w: 7.4, h: 2.3, fontSize: 40, bold: true,
      color: C.text2, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: M, y: 3.7, w: 7.4, h: 0.6, fontSize: 20,
      italic: true, color: C.accent1, valign: "top", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "people", type: "body", x: M, y: 4.6, w: 7.4, h: 2.2, fontSize: 16,
      color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SAPR Content",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontSize: 32,
      bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: M, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

const content = (title, section) => {
  const s = pres.addSlide({ masterName: "SAPR Content", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
};

// small helpers ---------------------------------------------------------------
let n = 0;
const nm = (s) => `${s}-${++n}`;
const card = (s, x, y, w, h, fill = C.background2) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: nm("card") });
const txt = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, color: C.text1, fontSize: 16,
  valign: "top", objectName: nm("text"), ...o });
const badge = (s, label, x, y, d = 0.55, fill = C.accent1) => {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 },
    objectName: nm("badge") });
  txt(s, label, { x, y, w: d, h: d, fontSize: 18, bold: true, color: C.background1, align: "center",
    valign: "middle" });
};
const stat = (s, value, label, x, y, w, color = C.accent1, size = 54) => {
  txt(s, value, { x, y, w, h: 0.95, fontSize: size, bold: true, color, valign: "bottom" });
  txt(s, label, { x, y: y + 1.0, w, h: 0.75, fontSize: 15, color: C.text1 });
};
// a row of ten list slots: the visual motif of the deck (a user's top-10 list)
const slots = (s, x, y, colors, size = 0.34, gap = 0.08) => colors.forEach((c, i) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + i * (size + gap), y, w: size, h: size, rectRadius: 0.05,
    fill: { color: c }, line: { color: c, width: 0 }, objectName: nm("slot") }));

// ------------------------------------------------------------------ 1 title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "SAPR Title", sectionTitle: "Introduction" });
  s.addText([{ text: "Stability-Aware Popularity", options: { breakLine: true } },
    { text: "Re-Ranking for Movie", options: { breakLine: true } }, { text: "Recommendation" }],
    { placeholder: "title" });
  s.addText("SAPR  ·  Big Data Analytics (DSC 502)", { placeholder: "subtitle" });
  s.addText([
    { text: "Kadiyala Rajesh  ·  Matta Vikas  ·  Nallapathi Rashmika", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Under the guidance of Dr. Rajiv Senapati", options: { italic: true, breakLine: true } },
    { text: "Department of Computer Science and Engineering, SRM University–AP", options: {} },
  ], { placeholder: "people" });
  // motif: one user's top-10 list before and after a model update
  const R = HEX.accent1, G = HEX.accent6, N = HEX.accent2;
  txt(s, "A user's top-10 list", { x: 8.75, y: 1.75, w: 4, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  txt(s, "Before the update", { x: 8.75, y: 2.3, w: 4, h: 0.35, fontSize: 14, color: C.accent3 });
  slots(s, 8.75, 2.7, [R, R, N, R, N, R, R, N, R, R]);
  txt(s, "After the update, without SAPR", { x: 8.75, y: 3.35, w: 4, h: 0.35, fontSize: 14, color: C.accent3 });
  slots(s, 8.75, 3.75, [R, G, N, G, N, R, G, G, R, G]);
  txt(s, "After the update, with SAPR", { x: 8.75, y: 4.4, w: 4, h: 0.35, fontSize: 14, color: C.accent3 });
  slots(s, 8.75, 4.8, [R, R, N, R, N, R, G, N, G, R]);
  txt(s, "Coloured = kept from the previous list, grey = a new movie (illustration only)",
    { x: 8.75, y: 5.35, w: 4.1, h: 0.6, fontSize: 12, italic: true, color: C.accent3 });
  s.addNotes("Introduce the team and the guide. One sentence on the topic: movie platforms retrain their "
    + "recommendation models regularly, and every retraining can reshuffle the list a user sees. SAPR keeps "
    + "lists fair to the user's taste for popular and niche movies while keeping them stable across updates. "
    + "The picture on the right is only an illustration of the idea, not real data.");
}

// ------------------------------------------------------------------ 2 problem
{
  const s = content("Two things users want from a recommendation list", "Introduction");
  const cw = (W - 2 * M - 0.5) / 2;
  [[M, "1", "The right popularity mix",
    "Collaborative filtering has more evidence about popular movies, so it scores them higher and shows them "
    + "more often. Calibrated popularity (CP) re-ranks each list so its share of popular, mid-popular and niche "
    + "movies matches the user's own history."],
   [M + cw + 0.5, "2", "Stability across model updates",
    "Platforms retrain as new ratings arrive. A retrained model may recommend different movies even though the "
    + "user's behaviour has not changed, which makes the recommender less consistent."]]
    .forEach(([x, k, head, body]) => {
      card(s, x, 1.6, cw, 3.9);
      badge(s, k, x + 0.35, 1.9);
      txt(s, head, { x: x + 1.1, y: 1.9, w: cw - 1.4, h: 0.55, fontSize: 22, bold: true, color: C.text2,
        valign: "middle" });
      txt(s, body, { x: x + 0.35, y: 2.75, w: cw - 0.7, h: 2.5, fontSize: 17 });
    });
  txt(s, "Question of this project: can a re-ranker keep calibrated lists stable across updates, "
    + "without retraining and at a small cost in accuracy?",
  { x: M, y: 5.85, w: W - 2 * M, h: 0.8, fontSize: 18, italic: true, color: C.accent1 });
  s.addNotes("Explain the two goals with a simple example: a user who likes niche films should not get only "
    + "blockbusters, and the user should not see a completely new list every time the model is retrained. "
    + "Popularity groups: head (H) movies hold the top 20% of all ratings, tail (T) the bottom 20%, mid (M) the rest.");
}

// ------------------------------------------------------------------ 3 motivation
{
  const s = content("Calibrating popularity made lists less stable", "Introduction");
  txt(s, "ALS consensus vs. CP re-ranking, five chained six-monthly test updates (MovieLens 25M)",
    { x: M, y: 1.35, w: W - 2 * M, h: 0.4, fontSize: 16, color: C.accent3 });
  const bw = 5.6;
  card(s, M, 2.0, bw, 3.6);
  txt(s, "Miscalibration (JS, lower is better)", { x: M + 0.4, y: 2.2, w: bw - 0.8, h: 0.4, fontSize: 17, bold: true,
    color: C.text2 });
  stat(s, "0.172 → 0.068", "CP fixes the popularity mix: miscalibration falls by about 60%.", M + 0.4, 2.75,
    bw - 0.8, C.accent2, 44);
  const x2 = W - M - bw;
  card(s, x2, 2.0, bw, 3.6);
  txt(s, "Update stability (Jaccard@10, higher is better)", { x: x2 + 0.4, y: 2.2, w: bw - 0.8, h: 0.4, fontSize: 17,
    bold: true, color: C.text2 });
  stat(s, "0.703 → 0.666", "But lists keep fewer of their movies after each update, lower in all five updates.",
    x2 + 0.4, 2.75, bw - 0.8, C.accent1, 44);
  s.addShape(pres.shapes.RIGHT_ARROW, { x: M + bw + 0.2, y: 3.5, w: W - 2 * M - 2 * bw - 0.4, h: 0.5,
    fill: { color: C.accent6 }, line: { color: C.accent6, width: 0 }, objectName: nm("arrow") });
  txt(s, "The two goals conflict, so they have to be handled together.",
    { x: M, y: 5.95, w: W - 2 * M, h: 0.5, fontSize: 18, italic: true, color: C.accent1 });
  s.addNotes("This measurement motivated the study. Update stability is the overlap (Jaccard) between a user's "
    + "top-10 list before and after the update. CP lowered it from 0.703 to 0.666, and it was lower in every one "
    + "of the five updates. A likely reason is that calibration promotes mid-popular and niche movies, whose "
    + "scores move most between retrainings, but we did not test this mechanism.");
}

// ------------------------------------------------------------------ 4 related work
pres.addSection({ title: "Literature" });
{
  const s = content("Existing methods solve one goal at a time", "Literature");
  const cw = (W - 2 * M - 2 * 0.4) / 3;
  [["Calibrated re-ranking", "CP, Chi-Square CP, DUoR, time- and entropy-based profiles",
    "Work on one trained model; do not measure how lists change after retraining."],
   ["In-training debiasing", "EquiRate, DualPop",
    "Change the data, the loss or the model, so every setting needs retraining."],
   ["Stability methods", "Bagging, anchoring, distillation, FINEST",
    "Act on model training and ignore popularity calibration."]]
    .forEach(([head, ex, lim], i) => {
      const x = M + i * (cw + 0.4);
      card(s, x, 1.55, cw, 3.75);
      badge(s, String(i + 1), x + 0.3, 1.8, 0.5, C.accent2);
      txt(s, head, { x: x + 0.9, y: 1.8, w: cw - 1.05, h: 0.5, fontSize: 19, bold: true, color: C.text2,
        valign: "middle" });
      txt(s, ex, { x: x + 0.3, y: 2.55, w: cw - 0.6, h: 0.9, fontSize: 15, italic: true, color: C.accent3 });
      txt(s, "Limitation", { x: x + 0.3, y: 3.5, w: cw - 0.6, h: 0.35, fontSize: 15, bold: true, color: C.accent1 });
      txt(s, lim, { x: x + 0.3, y: 3.9, w: cw - 0.6, h: 1.3, fontSize: 16 });
    });
  card(s, M, 5.6, W - 2 * M, 1.0, "FFFFFF");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y: 5.6, w: W - 2 * M, h: 1.0, rectRadius: 0.08,
    fill: { color: C.background1 }, line: { color: C.accent1, width: 1.25 }, objectName: nm("gap") });
  txt(s, [
    { text: "Gap:  ", options: { bold: true, color: C.accent1 } },
    { text: "no method keeps calibrated lists stable across model updates without retraining. SAPR does this at "
      + "the re-ranking stage, for any scoring model." }],
  { x: M + 0.35, y: 5.6, w: W - 2 * M - 0.7, h: 1.0, fontSize: 17, valign: "middle" });
  s.addNotes("We reviewed recent work in three groups. Calibrated re-rankers such as Chi-Square CP (Yalçın 2025) "
    + "and DUoR (Gulsoy et al. 2025) fix the popularity mix but look at one model version only. In-training "
    + "debiasing like EquiRate and DualPop needs retraining for every setting. Stability methods such as bagging "
    + "(Adomavicius and Zhang), anchoring (Milani Fard et al.), distillation (Jiang et al.) and FINEST (Oh et al. "
    + "2024) change training and do not consider popularity calibration.");
}

// ------------------------------------------------------------------ 5 SAPR objective
pres.addSection({ title: "Method" });
{
  const s = content("SAPR adds a continuity bonus to calibrated re-ranking", "Method");
  card(s, M, 1.5, W - 2 * M, 1.25);
  txt(s, [
    { text: "S(i)  =  " },
    { text: "r(i)", options: { color: C.accent2, bold: true } },
    { text: "  −  " },
    { text: "λ · JS(p", options: { color: C.accent4, bold: true } },
    { text: "u", options: { color: C.accent4, bold: true, subscript: true } },
    { text: ", q(L ∪ {i}))", options: { color: C.accent4, bold: true } },
    { text: "  +  " },
    { text: "η · 1[i ∈ L", options: { color: C.accent1, bold: true } },
    { text: "prev", options: { color: C.accent1, bold: true, subscript: true } },
    { text: "(u)]", options: { color: C.accent1, bold: true } }],
  { x: M, y: 1.5, w: W - 2 * M, h: 1.25, fontSize: 30, align: "center", valign: "middle" });
  const cw = (W - 2 * M - 2 * 0.4) / 3;
  [[C.accent2, "Relevance r(i)", "How much the user is likely to enjoy movie i (consensus score scaled to the range 0 to 1)."],
   [C.accent4, "Calibration penalty", "Subtracted when adding i moves the list's popular / mid / niche mix away "
     + "from the user's own mix (Jensen–Shannon divergence, weight λ)."],
   [C.accent1, "Continuity bonus", "Extra η if the previous model already recommended i to this user."]]
    .forEach(([col, head, body], i) => {
      const x = M + i * (cw + 0.4);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.05, w: cw, h: 2.15, rectRadius: 0.08,
        fill: { color: C.background1 }, line: { color: col, width: 1.5 }, objectName: nm("term") });
      txt(s, head, { x: x + 0.3, y: 3.2, w: cw - 0.6, h: 0.45, fontSize: 19, bold: true, color: col });
      txt(s, body, { x: x + 0.3, y: 3.7, w: cw - 0.6, h: 1.4, fontSize: 15 });
    });
  card(s, M, 5.45, W - 2 * M, 1.25);
  txt(s, [
    { text: "Example (η = 0.1, equal penalties):  ", options: { bold: true, color: C.text2 } },
    { text: "a movie from the previous list with r = 0.80 stays ahead of a new movie with r = 0.85, because "
      + "0.80 + 0.1 > 0.85. A kept movie is replaced only when a new one is clearly better." }],
  { x: M + 0.35, y: 5.45, w: W - 2 * M - 0.7, h: 1.25, fontSize: 16, valign: "middle" });
  s.addNotes("This is the core idea. With eta = 0 SAPR is plain CP; with lambda = 0 it is continuity-only "
    + "re-ranking. The bonus is a list-level form of anchoring the new model to the old one. Users with fewer "
    + "than five positive ratings skip the calibration term, and users without a previous list skip the "
    + "continuity term.");
}

// ------------------------------------------------------------------ 6 architecture
{
  const s = content("System architecture", "Method");
  const iw = W - 2 * M, ih = iw / (4610 / 1757);
  s.addImage({ path: path.join(ROOT, "results/figures/v3/fig_architecture_paper.png"), x: M, y: 1.45, w: iw, h: ih,
    altText: "SAPR architecture: Spark preprocessing, three ALS models for the old and the updated version, "
      + "consensus candidates and the SAPR re-ranker that also receives the previous list.",
    objectName: "architecture" });
  txt(s, "The dashed arrow carries the list the old model recommended to each user into the re-ranker.",
    { x: M, y: 1.45 + ih + 0.15, w: iw, h: 0.4, fontSize: 14, italic: true, color: C.accent3 });
  s.addNotes("Walk through the figure from left to right. Spark preprocesses the 25 million ratings into "
    + "chronological splits, popularity groups and user profiles. Spark MLlib trains three implicit ALS models "
    + "for the old and for the updated model; their averaged (consensus) scores give 100 candidates per user. "
    + "The SAPR re-ranker then picks each user's top-10 list by relevance, popularity calibration and continuity "
    + "with the previous list.");
}

// ------------------------------------------------------------------ 7 algorithm
{
  const s = content("Greedy re-ranking for one user", "Method");
  const steps = [
    ["Set up", "No previous list:\u00A0η\u00A0=\u00A00. Fewer than five positive ratings:\u00A0λ\u00A0=\u00A00. Start with an empty list."],
    ["Three penalties", "Adding a movie changes the mix only through its group, so compute JS once for H, M and T."],
    ["Pick the best", "Score every remaining candidate with S(i) and append the highest (ties: lowest movie ID)."],
    ["Repeat", "Repeat until the list holds K = 10 movies, then return it."]];
  const cw = (W - 2 * M - 3 * 0.35) / 4;
  steps.forEach(([head, body], i) => {
    const x = M + i * (cw + 0.35);
    card(s, x, 1.7, cw, 3.5);
    badge(s, String(i + 1), x + 0.3, 1.95);
    txt(s, head, { x: x + 0.3, y: 2.7, w: cw - 0.6, h: 0.5, fontSize: 20, bold: true, color: C.text2 });
    txt(s, body, { x: x + 0.3, y: 3.25, w: cw - 0.6, h: 1.85, fontSize: 16 });
  });
  stat(s, "O(K · |C|)", "operations per user, with K = 10 list positions and |C| = 100 candidates", M, 5.35, 7.5,
    C.accent1, 34);
  s.addNotes("This is Algorithm 1 in the report. Because adding a movie changes the popularity mix only through "
    + "its group (head, mid or tail), each step needs just three penalty values instead of one per candidate. "
    + "That keeps the cost at O(K times |C|) per user, which is why the re-ranking is so fast.");
}

// ------------------------------------------------------------------ 8 data
pres.addSection({ title: "Experiments" });
{
  const s = content("MovieLens 25M, processed with Apache Spark", "Experiments");
  const sw = (W - 2 * M) / 4;
  [["25,000,095", "ratings (0.5–5 stars)"], ["59,047", "movies"], ["162,541", "users, 1995–2019"],
   ["48%", "of all ratings go to the top 1% of movies"]]
    .forEach(([v, l], i) => stat(s, v, l, M + i * sw, 1.3, sw - 0.3, i === 3 ? C.accent1 : C.text2, 40));
  txt(s, "Chronological split at the 70th and 85th percentile timestamps", { x: M, y: 3.5, w: W - 2 * M, h: 0.4,
    fontSize: 17, bold: true, color: C.text2 });
  const bx = M, bw = W - 2 * M, by = 4.0;
  [[0.70, C.accent2, "Training  17,500,066 ratings (to 2015-01-22)"],
   [0.15, C.accent5, "Validation  3,750,014"], [0.15, C.accent1, "Test  3,750,015"]]
    .reduce((x, [f, col, l]) => {
      s.addShape(pres.shapes.RECTANGLE, { x, y: by, w: bw * f - 0.04, h: 0.6, fill: { color: col },
        line: { color: col, width: 0 }, objectName: nm("split") });
      txt(s, l, { x: x + 0.15, y: by, w: bw * f - 0.3, h: 0.6, fontSize: 15, color: C.background1,
        valign: "middle" });
      return x + bw * f;
    }, bx);
  card(s, M, 5.0, W - 2 * M, 1.6);
  txt(s, [
    { text: "Popularity groups (as in CP): ", options: { bold: true, color: C.text2 } },
    { text: "head movies hold the top 20% of all ratings, tail movies the bottom 20%, mid movies the rest. "
      + "In the test phase that is 123 head, 1,998 mid and 36,598 tail movies. A user's profile is their share of "
      + "H, M and T among positive ratings (≥ 4 stars), on average 23%, 56% and 21%.", options: {} }],
  { x: M + 0.35, y: 5.0, w: W - 2 * M - 0.7, h: 1.6, fontSize: 16, valign: "middle" });
  s.addNotes("This is the big data part of the project. Spark reads the ratings with an explicit schema, checks "
    + "for duplicates (none were found) and splits them by time, so no future information enters training. "
    + "Popularity is very long-tailed: the top 1% of movies receive about 48% of all ratings.");
}

// ------------------------------------------------------------------ 9 protocol
{
  const s = content("Five chained six-monthly model updates", "Experiments");
  const tx = M, tw = W - 2 * M, ty = 2.35;
  s.addShape(pres.shapes.LINE, { x: tx, y: ty, w: tw, h: 0, line: { color: C.accent6, width: 3 },
    objectName: "timeline" });
  const eras = [["Validation era: choose settings", "2014-09 to 2016-09", C.accent5, 0],
    ["Test era: settings frozen", "2017-03 to 2019-03", C.accent1, tw / 2]];
  eras.forEach(([head, dates, col, off]) => {
    for (let k = 0; k < 5; k++) {
      const x = tx + off + 0.35 + k * ((tw / 2 - 0.9) / 4);
      s.addShape(pres.shapes.OVAL, { x: x - 0.14, y: ty - 0.14, w: 0.28, h: 0.28, fill: { color: col },
        line: { color: col, width: 0 }, objectName: nm("update") });
    }
    txt(s, head, { x: tx + off, y: 1.45, w: tw / 2 - 0.2, h: 0.45, fontSize: 19, bold: true, color: col });
    txt(s, `Five updates, ${dates}`, { x: tx + off, y: 2.65, w: tw / 2 - 0.2, h: 0.4, fontSize: 15,
      color: C.accent3 });
  });
  const rows = [
    ["Chained lists", "Each method's previous list is its own list from the preceding model."],
    ["Frozen protocol", "Selection rules were committed before any test-era model was trained."],
    ["Matched accuracy", "Methods are compared at NDCG@10 floors of 97% and 98% of the consensus."],
    ["Repeats and statistics", "3 test repeats with fresh seeds; user-level bootstrap 95% confidence intervals."],
    ["Users", "9,357 users evaluated in the test era, 7,489 of them returning with a previous list."]];
  rows.forEach(([h, b], i) => {
    const y = 3.35 + i * 0.68;
    txt(s, h, { x: M, y, w: 3.2, h: 0.55, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    txt(s, b, { x: M + 3.3, y, w: W - 2 * M - 3.3, h: 0.55, fontSize: 17, valign: "middle" });
  });
  s.addNotes("The test imitates a platform that retrains every six months. Settings for SAPR and score blending "
    + "were chosen only on the validation era: at least 97% of the consensus accuracy and at least 40% less "
    + "miscalibration, then the highest update stability. The same rule with a 98% floor gives SAPR98. The "
    + "matched comparisons and the published re-rankers were added later in an amendment, but their settings "
    + "were still chosen on validation.");
}

// ------------------------------------------------------------------ 10 baselines + metrics
{
  const s = content("Methods compared and what we measure", "Experiments");
  const lw = 5.3;
  card(s, M, 1.5, lw, 5.1);
  txt(s, "Compared methods", { x: M + 0.35, y: 1.7, w: lw - 0.7, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
  txt(s, [
    ["ALS consensus", "three ALS models averaged, no re-ranking"],
    ["CP", "calibrated popularity re-ranking"],
    ["Chi-Square CP", "CP with a Chi-Square divergence (Yalçın, 2025)"],
    ["DUoR", "dynamic user-oriented re-ranking (Gulsoy et al., 2025)"],
    ["Score blending", "mixes old and updated model scores, then CP"],
    ["Continuity only", "SAPR without the calibration term"]]
    .flatMap(([a, b], i, arr) => [
      { text: a, options: { bold: true, bullet: true } },
      { text: `  ${b}`, options: { breakLine: i < arr.length - 1 } }]),
  { x: M + 0.35, y: 2.3, w: lw - 0.7, h: 4.1, fontSize: 16, paraSpaceAfter: 10 });
  const gx = M + lw + 0.4, gw = (W - M - gx - 0.3) / 2;
  [["Accuracy", "NDCG@10, Recall@10", "↑"], ["Miscalibration", "JS between profile and list", "↓"],
   ["Update stability", "Jaccard@10 and RBO, old vs. new list", "↑"],
   ["Retrain stability", "Jaccard@10 across seeds", "↑"],
   ["Unnecessary churn", "new movies that are not relevant", "↓"],
   ["New releases", "share of list slots, entry delay", ""]]
    .forEach(([h, b, dir], i) => {
      const x = gx + (i % 2) * (gw + 0.3), y = 1.5 + Math.floor(i / 2) * 1.75;
      card(s, x, y, gw, 1.55);
      txt(s, dir, { x: x + gw - 0.7, y: y + 0.15, w: 0.5, h: 0.5, fontSize: 24, bold: true, align: "right",
        color: dir === "↑" ? C.accent5 : dir === "↓" ? C.accent1 : C.accent3 });
      txt(s, h, { x: x + 0.3, y: y + 0.2, w: gw - 0.85, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
      txt(s, b, { x: x + 0.3, y: y + 0.75, w: gw - 0.6, h: 0.7, fontSize: 15 });
    });
  s.addNotes("Arrows show which direction is better. Update stability is the main target: how much of a "
    + "returning user's top-10 list survives a model update. Retrain stability compares two runs of the same "
    + "updated model with different random seeds. Unnecessary churn counts new movies after the update that are "
    + "not relevant to the user.");
}

// ------------------------------------------------------------------ 11 main result chart
pres.addSection({ title: "Results" });
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent3, dataLabelColor: HEX.dk1,
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 12, dataLabelFontSize: 14, titleFontSize: 16, titleColor: HEX.dk2 };
const barChart = (s, labels, values, colors, title, x, y, w, h, max) => s.addChart(pres.charts.BAR, [
  { name: title, labels, values }], {
  x, y, w, h, barDir: "bar", chartColors: colors, showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.000", showTitle: true, title, showLegend: false, valAxisMinVal: 0, valAxisMaxVal: max,
  valAxisLabelFormatCode: "0.0", valGridLine: { color: HEX.accent6, size: 0.5 }, catGridLine: { style: "none" },
  barGapWidthPct: 45, objectName: nm("chart"), ...chartText });
{
  const s = content("SAPR keeps lists most stable at matched accuracy", "Results");
  barChart(s, ["ALS consensus (reference)", "CP", "Chi-Square CP", "Score blending", "SAPR"],
    [0.703, 0.657, 0.667, 0.722, 0.837],
    [HEX.accent3, HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent1],
    "Update stability (Jaccard@10, higher is better), 97% accuracy floor", M, 1.4, 8.0, 5.2, 1.0);
  const x = M + 8.4, w = W - M - x;
  stat(s, "+0.115", "update stability over score blending, higher in all five updates", x, 1.5, w, C.accent1, 48);
  stat(s, "−46%", "miscalibration relative to the ALS consensus (0.172 → 0.092)", x, 3.25, w, C.accent1, 48);
  stat(s, "97.1%", "of the consensus NDCG@10; no paired accuracy difference was significant", x, 5.0, w, C.text2, 40);
  s.addNotes("Main result, test era, mean of three repeats. At the same accuracy budget SAPR kept 0.837 of the "
    + "list on average, against 0.722 for score blending, 0.667 for Chi-Square CP and 0.657 for CP. "
    + "Continuity-only re-ranking was even more stable (0.890) but left lists about as miscalibrated as the "
    + "consensus. DUoR, which has no parameter, reached 0.684. Part of SAPR's gain holds by construction, "
    + "because the bonus rewards exactly the movies that update Jaccard counts.");
}

// ------------------------------------------------------------------ 12 trade-off
{
  const s = content("The price: a trade-off, not a gain in everything", "Results");
  barChart(s, ["ALS consensus (reference)", "CP", "Chi-Square CP", "Score blending", "SAPR"],
    [0.172, 0.058, 0.069, 0.090, 0.092],
    [HEX.accent3, HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent1],
    "Miscalibration (JS, lower is better), 97% accuracy floor", M, 1.4, 7.0, 5.2, 0.2);
  const x = M + 7.4, w = W - M - x;
  [["Calibration", "CP (0.058) and Chi-Square CP (0.069) stayed better calibrated than SAPR (0.092)."],
   ["Retrain stability", "Score blending was more stable between seeds (0.852 vs. 0.827 for SAPR)."],
   ["New releases", "SAPR filled 0.82% of slots with new releases vs. 1.01% without continuity: 18% fewer."],
   ["Accuracy budget", "At the stricter 98% floor only a small bonus was chosen (η = 0.05)."]]
    .forEach(([h, b], i) => {
      const y = 1.45 + i * 1.3;
      card(s, x, y, w, 1.15);
      txt(s, [{ text: `${h}:  `, options: { bold: true, color: C.accent1 } }, { text: b }],
        { x: x + 0.3, y, w: w - 0.6, h: 1.15, fontSize: 15, valign: "middle" });
    });
  s.addNotes("Be honest about the costs. SAPR trades some calibration for stability rather than winning on both. "
    + "Of the new releases SAPR0 recommended to a returning user, SAPR showed 68% at the same update and 8% one "
    + "update later. On the secondary single long update (about 2.2 years), the 98% rule selected standard "
    + "calibrated re-ranking, so continuity pays off mainly when 2–3% of accuracy can be spent.");
}

// ------------------------------------------------------------------ 13 figure 2
{
  const s = content("Sensitivity on validation and stability per update", "Results");
  const iw = W - 2 * M, ih = iw / (2066 / 786);
  s.addImage({ path: path.join(ROOT, "results/figures/multi/fig_multi.png"), x: M, y: 1.45, w: iw, h: ih,
    altText: "(a) Validation: accuracy against update stability for every setting with at least 40% less "
      + "miscalibration. (b) Test update stability at each of the five updates.",
    objectName: "fig-multi" });
  txt(s, "(a) Every λ, η and α setting with at least 40% less miscalibration: at each accuracy level the SAPR "
    + "family reaches higher update stability than score blending.  (b) The same ordering holds in every test "
    + "update; SAPR stays between 0.828 and 0.844.",
  { x: M, y: 1.45 + ih + 0.15, w: iw, h: 0.75, fontSize: 14, italic: true, color: C.accent3 });
  s.addNotes("Panel (a) is the sensitivity analysis on the validation updates; the large circles are the "
    + "settings selected at the 98% and 97% floors. No blending setting that passed the calibration cut exceeded "
    + "0.721 update stability, even with alpha = 0.9. Panel (b) shows the test result update by update.");
}

// ------------------------------------------------------------------ 14 ablation
{
  const s = content("Ablation: each component does its own job", "Results");
  const cw = (W - 2 * M - 2 * 0.4) / 3;
  [["Remove continuity (η = 0)", "−0.160", "update stability"],
   ["Remove calibration (λ = 0)", "+0.082", "miscalibration (JS)"],
   ["Remove the 3-model consensus", "−0.076", "retrain stability"]]
    .forEach(([head, v, l], i) => {
      const x = M + i * (cw + 0.4);
      card(s, x, 1.6, cw, 2.9);
      txt(s, head, { x: x + 0.35, y: 1.85, w: cw - 0.7, h: 0.5, fontSize: 19, bold: true, color: C.text2 });
      stat(s, v, l, x + 0.35, 2.5, cw - 0.7, C.accent1, 56);
    });
  txt(s, "All three differences are significant: the user-level 95% bootstrap interval excludes zero and all three "
    + "repeats agree in sign. The consensus is a known ensemble technique and is not claimed as new.",
  { x: M, y: 4.85, w: W - 2 * M, h: 0.9, fontSize: 17 });
  s.addNotes("Each number is a paired difference against full SAPR. Without the continuity term SAPR loses 0.160 "
    + "update stability; without the calibration term the lists are 0.082 more miscalibrated; with a single ALS "
    + "model instead of the consensus, retrain stability drops by 0.076.");
}

// ------------------------------------------------------------------ 15 compute
{
  const s = content("Cheap enough to add to an existing recommender", "Results");
  const sw = (W - 2 * M) / 3;
  [["0.331\u00A0ms", "per user to re-rank with SAPR, vs. 0.327 ms for CP"],
   ["11\u00A0s\u00A0→\u00A0214\u00A0s", "Spark preparation from 1 million to 25 million ratings, close to linear"],
   ["≈\u00A079\u00A0s", "to train each implicit ALS member (peak memory 2.2 GB in preparation)"]]
    .forEach(([v, l], i) => {
      const x = M + i * sw;
      card(s, x, 1.7, sw - 0.4, 2.9);
      stat(s, v, l, x + 0.35, 1.95, sw - 1.1, i === 0 ? C.accent1 : C.text2, 40);
    });
  card(s, M, 4.95, W - 2 * M, 1.5);
  txt(s, [
    { text: "Setup:  ", options: { bold: true, color: C.text2 } },
    { text: "Spark in local mode on 8 cores of an Apple M-series laptop (8 GB RAM); NumPy and pandas for "
      + "re-ranking, metrics and bootstrap. SAPR needs no retraining. All runs were single-node; a cluster was "
      + "not tested." }],
  { x: M + 0.35, y: 4.95, w: W - 2 * M - 0.7, h: 1.5, fontSize: 16, valign: "middle" });
  s.addNotes("The continuity term adds almost nothing to serving time. The pipeline also has 68 automated tests "
    + "and a frozen validation-then-test protocol, so the results can be reproduced.");
}

// ------------------------------------------------------------------ 16 conclusion
pres.addSection({ title: "Conclusion" });
{
  const s = content("Conclusion", "Conclusion");
  const lw = 7.2;
  txt(s, [
    "Standard popularity calibration made lists less stable over five six-monthly updates.",
    "SAPR restored stability without retraining: 0.837 update stability vs. 0.657–0.722 for CP, Chi-Square CP "
      + "and score blending at matched accuracy, with 46% less miscalibration than the consensus.",
    "It is a trade-off: CP stayed better calibrated, blending more stable across seeds, and SAPR showed 18% "
      + "fewer new releases.",
    "Re-ranking takes under one millisecond per user."]
    .map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
  { x: M, y: 1.5, w: lw, h: 5.0, fontSize: 18, paraSpaceAfter: 14 });
  const x = M + lw + 0.4, w = W - M - x;
  card(s, x, 1.5, w, 2.3);
  txt(s, "Limitations", { x: x + 0.3, y: 1.65, w: w - 0.6, h: 0.45, fontSize: 19, bold: true, color: C.accent1 });
  txt(s, "One dataset, one model family (ALS) and offline evaluation only; previous lists are reconstructed, so "
    + "users do not react to them.", { x: x + 0.3, y: 2.15, w: w - 0.6, h: 1.55, fontSize: 15 });
  card(s, x, 4.1, w, 2.4);
  txt(s, "Future work", { x: x + 0.3, y: 4.25, w: w - 0.6, h: 0.45, fontSize: 19, bold: true, color: C.accent5 });
  txt(s, "A continuity bonus that decays with a movie's age, daily refreshes, other datasets and user studies of "
    + "how stable the lists feel.", { x: x + 0.3, y: 4.75, w: w - 0.6, h: 1.65, fontSize: 15 });
  s.addNotes("Summarise in one sentence: SAPR keeps calibrated lists stable across model updates, without "
    + "retraining, at a known price in calibration and new releases.");
}

// ------------------------------------------------------------------ 17 thanks
{
  const s = pres.addSlide({ masterName: "SAPR Title", sectionTitle: "Conclusion" });
  s.addText("Thank you", { placeholder: "title" });
  s.addText("Questions and discussion", { placeholder: "subtitle" });
  s.addText([
    { text: "Kadiyala Rajesh  ·  Matta Vikas  ·  Nallapathi Rashmika", options: { breakLine: true } },
    { text: "Guide: Dr. Rajiv Senapati", options: { italic: true } }], { placeholder: "people" });
  const R = HEX.accent1, N = HEX.accent2;
  txt(s, "Stable lists, the right popularity mix", { x: 8.75, y: 2.6, w: 4.1, h: 0.4, fontSize: 16, bold: true,
    color: C.text2 });
  slots(s, 8.75, 3.15, [R, R, N, R, N, R, R, N, R, R]);
  slots(s, 8.75, 3.65, [R, R, N, R, N, R, R, N, R, R]);
  s.addNotes("Invite questions. Likely questions: why not just retrain less often (users then miss new ratings); "
    + "is the stability gain only by construction (part of it is, which is why score blending is the fair "
    + "comparison); and what happens with new releases (18% fewer, most still shown at the same update).");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
