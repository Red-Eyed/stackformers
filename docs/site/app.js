import {
  packingStats, ropeSimilarity, axialDirections, directionalDirections,
  headDivisors, headGroups, erf, sigmoid, depthRead, vectorNorms,
} from "./math.js";

const byId = id => document.getElementById(id);
const number = id => Number(byId(id).value);
const show = (id, value) => { byId(id).textContent = value; };
const percent = value => (value * 100).toFixed(1) + "%";
const format = value => value.toFixed(3);
const sequences = ["a", "b", "c"];

function bindDemo(name, render, reset = () => {}) {
  const root = document.querySelector('[data-demo="' + name + '"]');
  const inputs = [...root.querySelectorAll("input, select")];
  const initial = inputs.map(input => input.value);
  const update = () => {
    for (const output of root.querySelectorAll("output[for]")) {
      output.textContent = byId(output.getAttribute("for")).value;
    }
    render();
  };
  root.addEventListener("input", update);
  root.querySelector("[data-reset]").addEventListener("click", () => {
    inputs.forEach((input, i) => { input.value = initial[i]; });
    reset();
    update();
  });
  update();
}

function token(kind) {
  const element = document.createElement("span");
  element.className = "token " + kind;
  element.setAttribute("aria-hidden", "true");
  return element;
}

function drawPacking() {
  const lengths = sequences.map(key => number("len-" + key));
  const stats = packingStats(lengths);
  const paddedGrid = byId("padded-grid");
  const packedGrid = byId("packed-grid");
  paddedGrid.style.setProperty("--columns", stats.max);
  packedGrid.style.setProperty("--columns", stats.tokens);
  paddedGrid.replaceChildren();
  packedGrid.replaceChildren();
  lengths.forEach((length, i) => {
    for (let j = 0; j < stats.max; j++) {
      paddedGrid.append(token(j < length ? "seq-" + sequences[i] : "padding"));
    }
    for (let j = 0; j < length; j++) packedGrid.append(token("seq-" + sequences[i]));
  });
  paddedGrid.setAttribute("aria-label", "Padded rows of lengths " + lengths.join(", ")
    + " padded to " + stats.max);
  packedGrid.setAttribute("aria-label", "Packed buffer of " + stats.tokens
    + " tokens, from sequences of lengths " + lengths.join(", "));
  show("padded-shape", "(" + lengths.length + ", " + stats.max + ", d)");
  show("packed-shape", "(" + stats.tokens + ", d)");
  show("offsets", "cu_seqlens = [" + stats.offsets.join(", ") + "]");
  show("pack-slots", stats.tokens + " / " + stats.padded);
  show("pack-util", percent(stats.tokens / stats.padded));
  show("pack-pairs", stats.validPairs + " / " + stats.paddedPairs);
}

const fieldRadius = 8;
const fieldColors = [[21, 74, 154], [233, 238, 246], [191, 69, 28]];

function fieldColor(value) {
  const t = Math.max(-1, Math.min(1, value));
  const [start, end, weight] = t < 0
    ? [fieldColors[0], fieldColors[1], t + 1]
    : [fieldColors[1], fieldColors[2], t];
  return start.map((channel, i) => Math.round(channel + weight * (end[i] - channel)));
}

function drawField(canvas, position, scales, frequency, directions) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  const image = ctx.createImageData(width, height);
  for (let iy = 0; iy < height; iy++) {
    const y = fieldRadius - 2 * fieldRadius * iy / (height - 1);
    for (let ix = 0; ix < width; ix++) {
      const x = 2 * fieldRadius * ix / (width - 1) - fieldRadius;
      const color = fieldColor(ropeSimilarity([x, y], scales, frequency, directions));
      image.data.set([...color, 255], 4 * (iy * width + ix));
    }
  }
  ctx.putImageData(image, 0, 0);
  ctx.strokeStyle = "#263345";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(width / 2, 0); ctx.lineTo(width / 2, height);
  ctx.moveTo(0, height / 2); ctx.lineTo(width, height / 2);
  ctx.stroke();
  ctx.fillStyle = "#17253b";
  ctx.font = "12px system-ui";
  // Axis labels use a light background to remain legible throughout the field.
  for (const [label, x, y] of [
    ["+X", width - 27, height / 2 - 8], ["+Y", width / 2 + 7, 17],
  ]) {
    ctx.fillStyle = "#edf2fb";
    ctx.fillRect(x - 2, y - 12, 23, 15);
    ctx.fillStyle = "#17253b";
    ctx.fillText(label, x, y);
  }
  const x = (position[0] + fieldRadius) / (2 * fieldRadius) * (width - 1);
  const y = (fieldRadius - position[1]) / (2 * fieldRadius) * (height - 1);
  ctx.beginPath();
  ctx.arc(x, y, 6, 0, 2 * Math.PI);
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#fff";
  ctx.stroke();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#17253b";
  ctx.stroke();
}

function drawRope() {
  const position = [number("rope-x"), number("rope-y")];
  const scales = [number("rope-rx"), number("rope-ry")];
  const frequency = number("rope-freq");
  const entries = [["axial", axialDirections], ["directional", directionalDirections]];
  for (const [id, directions] of entries) {
    drawField(byId(id), position, scales, frequency, directions);
    const score = format(ropeSimilarity(position, scales, frequency, directions));
    show(id + "-score", score);
    byId(id).setAttribute("aria-label", id + " similarity field; similarity at ("
      + position.join(", ") + ") is " + score);
  }
}

function fillHeadOptions(selected) {
  const query = number("query-heads");
  const divisors = headDivisors(query);
  const select = byId("kv-heads");
  select.replaceChildren(...divisors.map(count => new Option(String(count), String(count))));
  select.value = String(divisors.includes(selected) ? selected : query);
}

function drawGqa() {
  const q = number("query-heads");
  const kv = number("kv-heads");
  const groups = headGroups(q, kv);
  const root = byId("head-groups");
  root.replaceChildren(...groups.map((queries, i) => {
    const group = document.createElement("div");
    group.className = "head-group";
    for (const index of queries) {
      const head = document.createElement("span");
      head.textContent = "Q" + (index + 1);
      group.append(head);
    }
    const shared = document.createElement("strong");
    shared.textContent = "KV" + (i + 1);
    group.append(shared);
    return group;
  }));
  show("queries-per-head", q / kv);
  show("kv-ratio", kv + " / " + q + " · " + percent(kv / q));
}

function drawNorm() {
  const canvas = byId("norm-curve");
  const { width, height } = canvas;
  const ctx = canvas.getContext("2d");
  const alpha = number("norm-alpha");
  const beta = number("norm-beta");
  const pad = 36;
  const xMax = 5;
  const yMax = 1.2;
  const px = x => pad + (x + xMax) / (2 * xMax) * (width - 2 * pad);
  const py = y => pad + (yMax - y) / (2 * yMax) * (height - 2 * pad);
  ctx.fillStyle = "#142237";
  ctx.fillRect(0, 0, width, height);
  ctx.font = "14px system-ui";
  ctx.fillStyle = "#bcc9da";
  ctx.strokeStyle = "#42516a";
  ctx.lineWidth = 1;
  for (const y of [-1, -.5, 0, .5, 1]) {
    ctx.beginPath();
    ctx.moveTo(px(-xMax), py(y)); ctx.lineTo(px(xMax), py(y)); ctx.stroke();
    ctx.fillText(String(y), 4, py(y) + 4);
  }
  for (const x of [-5, -2.5, 0, 2.5, 5]) {
    ctx.beginPath();
    ctx.moveTo(px(x), py(-1)); ctx.lineTo(px(x), py(1)); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(String(x), px(x), height - 12);
  }
  ctx.textAlign = "left";
  for (const [fn, color] of [[x => Math.tanh(alpha * x), "#62dcea"], [x => erf(alpha * x + beta), "#ffae7c"]]) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    for (let i = 0; i <= 300; i++) {
      const x = -xMax + 2 * xMax * i / 300;
      if (i === 0) ctx.moveTo(px(x), py(fn(x)));
      else ctx.lineTo(px(x), py(fn(x)));
    }
    ctx.stroke();
  }
  canvas.setAttribute("aria-label", "DyT and Derf response curves, alpha " + alpha + ", shift " + beta);
}

function drawVectorNorm() {
  const values = [-2, -1, 1, 2].map(value => value + number("vector-shift"));
  const { layer, rms } = vectorNorms(values);
  for (const [id, vector] of [["raw-vector", values], ["layer-vector", layer], ["rms-vector", rms]]) {
    show(id, "[" + vector.map(value => value.toFixed(2)).join(", ") + "]");
  }
}

function bar(id, fraction) {
  byId(id + "-bar").style.width = percent(fraction);
  show(id + "-value", percent(fraction));
}

function drawSoftmax() {
  bar("sink", sigmoid(number("sink-lse") - number("sink-logit")));
  bar("gate", sigmoid(number("gate-logit")));
}

function drawDepth() {
  const logits = sequences.map(key => number("depth-" + key));
  const { weights, readout } = depthRead(logits, [-1, .5, 2]);
  const root = byId("depth-weights");
  root.replaceChildren(...weights.map((weight, i) => {
    const group = document.createElement("div");
    const label = document.createElement("div");
    label.className = "bar-label";
    const name = document.createElement("span");
    name.textContent = i === 0 ? "Input" : "Branch " + i;
    const value = document.createElement("strong");
    value.textContent = percent(weight);
    label.append(name, value);
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = percent(weight);
    track.append(fill);
    group.append(label, track);
    return group;
  }));
  show("depth-result", format(readout));
  show("depth-sum", format(weights.reduce((total, weight) => total + weight, 0)));
}

bindDemo("packing", drawPacking);
bindDemo("rope", drawRope);
fillHeadOptions(2);
byId("query-heads").addEventListener("input", () => fillHeadOptions(number("kv-heads")));
bindDemo("gqa", drawGqa, () => fillHeadOptions(2));
bindDemo("norm", drawNorm);
bindDemo("vector-norm", drawVectorNorm);
bindDemo("softmax", drawSoftmax);
bindDemo("depth", drawDepth);

byId("copy-code").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(byId("quickstart").textContent);
    show("copy-code", "Copied");
  } catch {
    show("copy-code", "Select code to copy");
  }
});
