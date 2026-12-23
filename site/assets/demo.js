// Interactive demo: forced and possible links inside one household.
//
// Costs use the m/u weights fitted in the simulation study (assets/model.json,
// written by experiments/build_site.py).  Every partial matching of the two
// rosters is enumerated, which is exact and instant for households of up to
// seven people on each side.

const REL = ["Head", "Spouse", "Child", "Grandchild", "Parent", "Other relative", "Non-relative"];
const SEX = ["M", "F"];
const MAX_PEOPLE = 7;

const PRESETS = {
  brothers: {
    label: "Two sons in the same age band",
    w1: [[0, 47, 0], [1, 42, 1], [0, 23, 2], [0, 21, 2], [1, 16, 2], [1, 71, 4]],
    w2: [[0, 47, 0], [1, 42, 1], [0, 24, 2], [0, 21, 2], [1, 16, 2], [0, 0, 3]],
  },
  twins: {
    label: "Twins",
    w1: [[1, 38, 0], [0, 9, 2], [0, 9, 2], [1, 6, 2]],
    w2: [[1, 38, 0], [0, 9, 2], [0, 9, 2], [1, 6, 2]],
  },
  heaping: {
    label: "Rounded ages and a new lodger",
    w1: [[0, 60, 0], [1, 55, 1], [1, 30, 2], [1, 28, 2], [0, 25, 6]],
    w2: [[0, 60, 0], [1, 55, 1], [1, 30, 2], [1, 30, 2], [0, 31, 6]],
  },
};

const state = { scenario: null, w1: [], w2: [], model: null };

function el(tag, attrs = {}, ...children) {
  const node = document.createElementNS(
    tag === "svg" || attrs.svg ? "http://www.w3.org/2000/svg" : "http://www.w3.org/1999/xhtml",
    tag,
  );
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "svg") continue;
    if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

function levels(p1, p2, banded) {
  const sex = p1[0] !== p2[0] ? 1 : 0;
  let age;
  if (banded) {
    const d = Math.floor(p2[1] / 5) - Math.floor(p1[1] / 5);
    age = d === 0 ? 0 : d === 1 ? 1 : d === -1 ? 2 : 3;
  } else {
    const d = p2[1] - p1[1];
    age = d === 0 || d === 1 ? 0 : d === -1 || d === 2 ? 1 : d === -2 || d === 3 ? 2 : d >= -6 && d <= 7 ? 3 : 4;
  }
  const rel = p1[2] !== p2[2] ? 1 : 0;
  return { sex, age, rel };
}

function costMatrix(w1, w2, m) {
  return w1.map((p1) => w2.map((p2) => {
    const lv = levels(p1, p2, m.banded);
    return -(m.log_rho + m.weights.sex[lv.sex] + m.weights.age[lv.age] + m.weights.rel[lv.rel]);
  }));
}

// Enumerate all partial matchings: exact minimum-cost set and Gibbs posterior.
function analyse(C) {
  const n1 = C.length;
  const n2 = n1 ? C[0].length : 0;
  let best = Infinity;
  const all = [];
  const pick = new Array(n1).fill(-1);
  (function rec(i, used, cost) {
    if (i === n1) {
      all.push([cost, pick.slice()]);
      if (cost < best) best = cost;
      return;
    }
    pick[i] = -1;
    rec(i + 1, used, cost);
    for (let j = 0; j < n2; j++) {
      if (used & (1 << j)) continue;
      pick[i] = j;
      rec(i + 1, used | (1 << j), cost + C[i][j]);
    }
    pick[i] = -1;
  })(0, 0, 0);

  const zero = () => Array.from({ length: n1 }, () => new Array(n2).fill(0));
  const optCount = zero();
  const prob = zero();
  const rowFreeOpt = new Array(n1).fill(0);
  const colFreeOpt = new Array(n2).fill(0);
  let count = 0;
  let Z = 0;
  for (const [cost, m] of all) {
    const w = Math.exp(-(cost - best) / 1000);
    Z += w;
    const opt = cost === best;
    if (opt) count += 1;
    const usedCols = new Set();
    m.forEach((j, i) => {
      if (j >= 0) {
        prob[i][j] += w;
        usedCols.add(j);
        if (opt) optCount[i][j] += 1;
      } else if (opt) rowFreeOpt[i] += 1;
    });
    if (opt) for (let j = 0; j < n2; j++) if (!usedCols.has(j)) colFreeOpt[j] += 1;
  }
  prob.forEach((row) => row.forEach((_, j) => { row[j] /= Z; }));
  return { count, optCount, prob, rowFreeOpt, colFreeOpt, nMatchings: all.length };
}

function describe(p) {
  return `${REL[p[2]]}, ${SEX[p[0]]} ${p[1]}`;
}

function draw() {
  const m = state.model.scenarios[state.scenario];
  const C = costMatrix(state.w1, state.w2, m);
  const a = analyse(C);
  const svg = document.getElementById("demoGraph");
  svg.replaceChildren();
  const rows = Math.max(state.w1.length, state.w2.length, 1);
  const H = 70 + rows * 58;
  svg.setAttribute("viewBox", `0 0 720 ${H}`);
  const xl = 250;
  const xr = 470;
  const y = (k) => 62 + k * 58;
  svg.append(el("text", { svg: 1, x: xl, y: 26, "text-anchor": "middle", class: "g-head", text: "Wave 1" }));
  svg.append(el("text", { svg: 1, x: xr, y: 26, "text-anchor": "middle", class: "g-head", text: "Wave 2" }));

  const labels = [];
  state.w1.forEach((_, i) => state.w2.forEach((__, j) => {
    const p = a.prob[i][j];
    const forced = a.optCount[i][j] === a.count;
    const possible = a.optCount[i][j] > 0;
    if (!forced && !possible && p < 0.02) return;
    const cls = forced ? "g-forced" : possible ? "g-possible" : "g-near";
    svg.append(el("line", { svg: 1, x1: xl, y1: y(i), x2: xr, y2: y(j), class: cls }));
    if (!forced) {
      const t = i === j ? 0.8 : 0.24;
      labels.push([xl + t * (xr - xl), y(i) + t * (y(j) - y(i)), p]);
    }
  }));
  for (const [lx, ly, p] of labels) {
    svg.append(el("rect", { svg: 1, x: lx - 17, y: ly - 10, width: 34, height: 20, rx: 6, class: "g-chip" }));
    svg.append(el("text", { svg: 1, x: lx, y: ly + 4, "text-anchor": "middle", class: "g-num", text: p.toFixed(2) }));
  }
  let ambiguous = 0;
  state.w1.forEach((p, i) => {
    const forcedAny = a.optCount[i].some((c) => c === a.count);
    const leaves = a.rowFreeOpt[i] === a.count;
    if (!forcedAny && !leaves) ambiguous += 1;
    svg.append(el("circle", { svg: 1, cx: xl, cy: y(i), r: 6, class: "g-node" }));
    svg.append(el("text", { svg: 1, x: xl - 14, y: y(i) + 4, "text-anchor": "end", class: "g-label", text: describe(p) }));
    const note = leaves ? "left (forced)" : forcedAny ? "" : "ambiguous";
    if (note) svg.append(el("text", { svg: 1, x: xl - 14, y: y(i) + 20, "text-anchor": "end", class: "g-note", text: note }));
  });
  state.w2.forEach((p, j) => {
    svg.append(el("circle", { svg: 1, cx: xr, cy: y(j), r: 6, class: "g-node" }));
    svg.append(el("text", { svg: 1, x: xr + 14, y: y(j) + 4, class: "g-label", text: describe(p) }));
    if (a.colFreeOpt[j] === a.count) {
      svg.append(el("text", { svg: 1, x: xr + 14, y: y(j) + 20, class: "g-note", text: "entrant (forced)" }));
    }
  });
  document.getElementById("demoSummary").textContent =
    `${a.count.toLocaleString()} minimum-cost matching${a.count === 1 ? "" : "s"} out of ` +
    `${a.nMatchings.toLocaleString()} possible. ` +
    (ambiguous ? `${ambiguous} wave-1 ${ambiguous === 1 ? "person has" : "people have"} an ambiguous link.`
      : "Every link is determined.");
}

function rosterTable(key) {
  const wrap = document.getElementById(key === "w1" ? "roster1" : "roster2");
  wrap.replaceChildren();
  const list = state[key];
  list.forEach((p, idx) => {
    const sex = el("select", { "aria-label": `Person ${idx + 1} sex`, onchange: (e) => { p[0] = +e.target.value; draw(); } },
      ...SEX.map((s, v) => el("option", { value: v, text: s })));
    sex.value = p[0];
    const age = el("input", { type: "number", min: 0, max: 99, value: p[1], "aria-label": `Person ${idx + 1} age`,
      oninput: (e) => { const v = Math.max(0, Math.min(99, parseInt(e.target.value || "0", 10))); p[1] = v; draw(); } });
    const rel = el("select", { "aria-label": `Person ${idx + 1} relationship`, onchange: (e) => { p[2] = +e.target.value; draw(); } },
      ...REL.map((r, v) => el("option", { value: v, text: r })));
    rel.value = p[2];
    const del = el("button", { type: "button", class: "icon", "aria-label": `Remove person ${idx + 1}`, text: "×",
      onclick: () => { list.splice(idx, 1); rosterTable(key); draw(); } });
    wrap.append(el("div", { class: "person" }, rel, sex, age, del));
  });
  const add = el("button", { type: "button", class: "add", text: "+ Add person",
    onclick: () => { if (list.length < MAX_PEOPLE) { list.push([0, 30, 2]); rosterTable(key); draw(); } } });
  add.disabled = list.length >= MAX_PEOPLE;
  wrap.append(add);
}

function loadPreset(name) {
  const p = PRESETS[name];
  state.w1 = p.w1.map((r) => r.slice());
  state.w2 = p.w2.map((r) => r.slice());
  rosterTable("w1");
  rosterTable("w2");
  draw();
}

async function init() {
  const root = document.getElementById("demo");
  if (!root) return;
  try {
    state.model = await fetch("assets/model.json").then((r) => r.json());
  } catch {
    root.querySelector(".demo-status").textContent = "The demo could not load its model file.";
    return;
  }
  const scen = document.getElementById("demoScenario");
  for (const [key, m] of Object.entries(state.model.scenarios)) scen.append(el("option", { value: key, text: m.label }));
  state.scenario = scen.value = state.model.default;
  scen.addEventListener("change", () => { state.scenario = scen.value; draw(); });
  const presets = document.getElementById("demoPreset");
  for (const [key, p] of Object.entries(PRESETS)) presets.append(el("option", { value: key, text: p.label }));
  presets.addEventListener("change", () => loadPreset(presets.value));
  root.querySelector(".demo-status").remove();
  loadPreset("brothers");
}

init();
