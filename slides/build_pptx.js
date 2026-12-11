// Builds slides/CPSC1710_final_presentation.pptx (6 slides, editable, theme-based).
// Run: NODE_PATH=<dir with pptxgenjs> node slides/build_pptx.js  [apply_theme.js path optional as argv[2]]
// Numbers come from results/tables (detector v2 = the tool's detector).
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "slides", "CPSC1710_final_presentation.pptx");
const SHOT = path.join(ROOT, "results", "figures", "app_screenshot.png");

const THEME = {
  name: "Essay Detector Audit",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "191919", lt1: "FFFFFF", dk2: "1E2761", lt2: "F2F4F8",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "C2410C",
    accent5: "6A4CE2", accent6: "8A8A8A", hlink: "257DE0", folHlink: "6A4CE2",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Can a laptop fool an AI-text detector?";
pres.author = "Maximilian Glasmacher";
const C = pres.SchemeColor;
const W = 13.33;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.6,
      fontSize: 44, bold: true, color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.0, h: 1.9,
      fontSize: 20, color: "CADCFC", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.5, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.8,
      fontSize: 36, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "8A8A8A" },
});

const box = (slide, name, x, y, w, h, fill, opts = {}) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.12,
    fill: { color: fill }, line: { color: fill }, ...opts });
const txt = (slide, name, text, o) => slide.addText(text, { objectName: name, isTextBox: true, margin: 0.08, ...o });

// ---------- 1 · title ----------
pres.addSection({ title: "Intro" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Intro" });
s.addText("Can a laptop fool an AI-text detector?", { placeholder: "title" });
s.addText([
  { text: "We built our own detector for student essays, tried to fool it,", options: { breakLine: true } },
  { text: "and compared it with the commercial detector Pangram.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Maximilian Glasmacher · CPSC 1710 · 8 December 2026", options: { fontSize: 16, color: "FFFFFF" } },
], { placeholder: "body" });
s.addNotes("One sentence: we wanted to know how cheaply AI essays can pass as human, and how often detectors wrongly accuse real students.");

// ---------- 2 · how we did it (flow) ----------
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("How we did it", { placeholder: "title" });
box(s, "goal", 0.6, 1.3, 12.1, 0.85, "FDECE4", {});
txt(s, "goal text", [
  { text: "Original end goal: ", options: { bold: true, color: THEME.colors.accent4 } },
  { text: "a “humanizer” that makes AI text look human.  " },
  { text: "Not possible: ", options: { bold: true, color: THEME.colors.accent4 } },
  { text: "Claude, our AI coding assistant, declined under its guidelines.  " },
  { text: "So we built and tested a detector instead.", options: { bold: true } },
], { x: 0.8, y: 1.33, w: 11.7, h: 0.8, fontSize: 16, color: C.text1, valign: "middle" });

const cols = [
  { head: "1 · Models", sub: "free, open source", cards: [
    ["Qwen3.5-4B", "writes the AI essays"],
    ["DistilBERT", "our detector + essay grader"],
    ["Llama 3.2", "extra AI writer, for testing only"],
    ["Pangram (paid)", "commercial detector, for comparison"],
  ] },
  { head: "2 · Training data", sub: "what the models learned from", cards: [
    ["Real essays", "US students, grades 6–12"],
    ["AI essays", "Qwen, same assignments and length"],
    ["AI essays with tricks", "typos, more randomness"],
    ["Graded essays", "teacher grades 1–6, for the grader"],
  ] },
  { head: "3 · Test data", sub: "never seen in training", cards: [
    ["Real essays", "students on new topics + a second dataset"],
    ["AI essays", "Qwen and Llama on the new topics"],
    ["Disguised AI essays", "typos, randomness, rewording"],
    ["Outside school", "non-native and college essays"],
  ] },
];
const colW = 3.62, gap = 0.62, top = 2.5;
cols.forEach((c, i) => {
  const x = 0.6 + i * (colW + gap);
  box(s, `col${i} head`, x, top, colW, 0.75, C.text2);
  txt(s, `col${i} head text`, [
    { text: c.head, options: { bold: true, fontSize: 18, color: "FFFFFF", breakLine: true } },
    { text: c.sub, options: { fontSize: 12, color: "CADCFC" } },
  ], { x: x + 0.15, y: top, w: colW - 0.3, h: 0.75, valign: "middle" });
  c.cards.forEach(([k, v], j) => {
    const y = top + 0.9 + j * 0.88;
    box(s, `col${i} card${j}`, x, y, colW, 0.76, THEME.colors.lt2);
    txt(s, `col${i} card${j} text`, [
      { text: k, options: { bold: true, fontSize: 14, color: C.text1, breakLine: true } },
      { text: v, options: { fontSize: 13, color: "5C5C5C" } },
    ], { x: x + 0.15, y, w: colW - 0.3, h: 0.76, valign: "middle" });
  });
  if (i < 2) {
    s.addShape(pres.shapes.RIGHT_ARROW, { objectName: `arrow${i}`, x: x + colW + 0.12, y: top + 0.17, w: 0.38, h: 0.4,
      fill: { color: THEME.colors.accent1 }, line: { color: THEME.colors.accent1 } });
  }
});
s.addNotes([
  "Models: Qwen3.5-4B (4-bit, MLX) writes AI essays; DistilBERT is fine-tuned as the detector and, separately, as the grade predictor; Llama 3.2 3B writes test-only essays (never trained on); Pangram is the paid commercial comparison (148 checks, ~$20).",
  "Training: v1 = 672 student + 672 Qwen essays (PERSUADE 2.0, grades 6-12, 11 prompts). v2 (used in the tool) adds 900 AI essays with typos / higher temperature + 900 students. Grader: 12,378 teacher-graded essays.",
  "Test: 2 prompts never used in training: 1,165 student essays; 200 Qwen + 200 Llama essays; 1,200 disguised essays (typos, temperature, paraphrase). Second student dataset: 600 ASAP essays (grades 8 and 10). Outside scope: 91 TOEFL essays (non-native writers) and 70 college admission essays, plus AI versions.",
].join("\n\n"));

// ---------- 3 · results ----------
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Results", { placeholder: "title" });
const stats = [
  ["98%", "correct", "on 1,565 school essays it had never seen"],
  ["1.2%", "real students wrongly flagged", "14 of 1,165 · second dataset: 2 of 600"],
  ["97%", "AI essays caught", "incl. 95% from Llama, a model it never saw"],
];
stats.forEach(([big, label, small], i) => {
  const x = 0.6 + i * 4.12;
  box(s, `stat${i}`, x, 1.55, 3.86, 3.0, THEME.colors.lt2);
  txt(s, `stat${i} number`, big, { x: x + 0.3, y: 1.75, w: 3.3, h: 1.3, fontSize: 66, bold: true,
    color: i === 1 ? THEME.colors.accent3 : C.text2, valign: "bottom" });
  txt(s, `stat${i} label`, [
    { text: label, options: { bold: true, fontSize: 18, color: C.text1, breakLine: true } },
    { text: small, options: { fontSize: 14, color: "5C5C5C" } },
  ], { x: x + 0.3, y: 3.1, w: 3.3, h: 1.3, valign: "top" });
});
box(s, "grader", 0.6, 4.85, 12.1, 1.35, "EAF2FD");
txt(s, "grader text", [
  { text: "Essay grader:  ", options: { bold: true, color: C.text2 } },
  { text: "agrees with teachers at 0.74 (1 = perfect); essay length alone already gets 0.69. A rough guide, not a teacher.", options: { breakLine: true } },
  { text: "By its grades, the AI essays score higher than the average student (4.8 vs. 3.5 of 6).", options: { color: "5C5C5C" } },
], { x: 0.85, y: 4.9, w: 11.6, h: 1.25, fontSize: 16, color: C.text1, valign: "middle" });
s.addNotes("Detector v2 (the one in the tool), threshold set for 1% false alarms on separate validation essays. Accuracy 98.4% on 1,565 test essays (1,165 students + 200 Qwen + 200 Llama). AUROC 0.999. v1 and v3 are in the report. Grader: quadratic weighted kappa 0.74 on 1,629 essays from unseen prompts; length-only baseline 0.69.");

// ---------- 4 · attacks (simple native chart) ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Simple tricks don’t fool it", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Our detector", labels: ["No trick", "Typos", "More randomness", "Rewording"], values: [99.5, 99.5, 98.5, 98.5] },
  { name: "Pangram", labels: ["No trick", "Typos", "More randomness", "Rewording"], values: [100, 100, 100, 100] },
], {
  objectName: "attack chart", x: 0.6, y: 1.35, w: 8.0, h: 5.2, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: [THEME.colors.accent1, THEME.colors.dk2],
  valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: "0\"%\"",
  valAxisLabelColor: "5C5C5C", catAxisLabelColor: "191919", catAxisLabelFontSize: 14, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  valGridLine: { color: "E4E4E4", size: 1 }, catGridLine: { style: "none" },
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"%\"", dataLabelFontSize: 12, dataLabelColor: "191919",
  showLegend: true, legendPos: "t", legendFontSize: 14,
  showTitle: true, title: "AI essays caught (%)", titleFontSize: 14, titleColor: "5C5C5C", titleFontFace: "+mn-lt",
});
box(s, "takeaway", 9.0, 1.6, 3.7, 4.6, THEME.colors.lt2);
txt(s, "takeaway text", [
  { text: "Every trick still gets caught", options: { bold: true, fontSize: 20, color: C.text2, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Our detector: 98–100% of disguised AI essays.", options: { fontSize: 16, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Pangram: all of them.", options: { fontSize: 16, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "And the trick that sounds most human (rewording) costs two-thirds of a grade point.", options: { fontSize: 16, color: "5C5C5C" } },
], { x: 9.25, y: 1.8, w: 3.25, h: 4.2, color: C.text1, valign: "top" });
s.addNotes("Strongest dose of each trick shown: typos in 2% of words, sampling temperature 1.3, strong paraphrase ('rewrite like a real grade-10 student'). Our detector v2 on 200 essays per condition; Pangram on 15 per condition (small sample), every one flagged with fraction_ai = 1.0. Rewording costs 0.67 points of predicted teacher grade.");

// ---------- 5 · tool ----------
pres.addSection({ title: "Tool" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Tool" });
s.addText("Our tool: AI check + writing grade", { placeholder: "title" });
s.addImage({ path: SHOT, objectName: "app screenshot", x: 0.6, y: 1.35, w: 6.9, h: 5.6,
  sizing: { type: "crop", w: 6.9, h: 5.6 }, altText: "Screenshot of the local web page: verdict, AI probability, writing grade, indicators, highlighted AI-looking sections." });
const feats = [
  ["Verdict", "AI, partly AI, human, or “can’t judge” for short or non-essay text"],
  ["Highlights", "marks which paragraphs look AI-written"],
  ["Writing grade", "predicted teacher grade 1–6, with plain indicators"],
  ["Private", "runs only on the laptop; nothing is uploaded"],
];
feats.forEach(([k, v], j) => {
  const y = 1.5 + j * 1.3;
  s.addShape(pres.shapes.OVAL, { objectName: `feat${j} dot`, x: 7.95, y: y + 0.12, w: 0.42, h: 0.42,
    fill: { color: THEME.colors.accent1 }, line: { color: THEME.colors.accent1 } });
  txt(s, `feat${j} num`, String(j + 1), { x: 7.95, y: y + 0.12, w: 0.42, h: 0.42, fontSize: 14, bold: true,
    color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
  txt(s, `feat${j} text`, [
    { text: k, options: { bold: true, fontSize: 18, color: C.text1, breakLine: true } },
    { text: v, options: { fontSize: 15, color: "5C5C5C" } },
  ], { x: 8.55, y, w: 4.2, h: 1.1, valign: "top" });
});
s.addNotes("Live demo: python scripts/13_serve_app.py, then http://127.0.0.1:8017. Paste the ASAP demo essay (data/human/asap/demo_essay.txt) -> human, grade 2.9 (teacher 3). Then click 'Llama (AI, unseen)' -> likely AI with highlighted sections. Spliced-paragraph test: about 60% of an inserted AI paragraph gets highlighted.");

// ---------- 6 · limitations ----------
pres.addSection({ title: "Limitations" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Limitations" });
s.addText("Limitations", { placeholder: "title" });
const lims = [
  ["Trained on a very narrow dataset", "Only valid for school essays (grades 6–12). It wrongly flags 100% of real college essays and 53% of short essays by non-native writers. Pangram: 0 of 11 and 0 of 20."],
  ["Only simple tricks tested", "We could not build the humanizer, so we don’t know if it stops advanced disguises. Same for Pangram."],
  ["Learned from one small AI model", "It caught Llama too, but big chatbots like ChatGPT writing school essays were not tested."],
];
lims.forEach(([k, v], j) => {
  const y = 1.45 + j * 1.8;
  box(s, `lim${j}`, 0.6, y, 12.1, 1.55, j === 0 ? "FDECE4" : THEME.colors.lt2);
  txt(s, `lim${j} num`, String(j + 1), { x: 0.85, y: y + 0.2, w: 0.8, h: 1.1, fontSize: 48, bold: true,
    color: j === 0 ? THEME.colors.accent4 : C.text2, valign: "middle" });
  txt(s, `lim${j} text`, [
    { text: k, options: { bold: true, fontSize: 20, color: C.text1, breakLine: true } },
    { text: v, options: { fontSize: 16, color: "3C3C3C" } },
  ], { x: 1.75, y: y + 0.1, w: 10.7, h: 1.35, valign: "middle" });
});
s.addNotes("1: detector v2 at its default threshold: college admission essays 70/70 flagged, TOEFL 48/91; v1 and v3 behave the same. A TOEFL-specific threshold helps (5% false alarms, 60-72% caught); for college essays the detector cannot even rank them (AUROC 0.63-0.73). 2: the AI assistant (Claude) declined to build evasion tooling, so only cheap attacks were tested. 3: trained on Qwen3.5-4B only; also tested on Llama 3.2 (95% caught) and out-of-scope GPT-3/GPT-4 samples.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  const applyThemePath = process.argv[2];
  if (applyThemePath) {
    const { applyTheme } = require(applyThemePath);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote " + OUT);
})();
