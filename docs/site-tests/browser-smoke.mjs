// Exercise the published static assets under a GitHub Pages project subpath.
// The runner image provides Google Chrome; no browser package is downloaded.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);
const base = "/stackformers/";
const assets = new Map([
  ["index.html", "text/html"],
  ["styles.css", "text/css"],
  ["app.js", "text/javascript"],
  ["math.js", "text/javascript"],
]);
const assertions = `<script type="module">
  import "./app.js";
  const read = id => document.getElementById(id).textContent.trim();
  const set = (id, value) => {
    const element = document.getElementById(id);
    element.value = value;
    element.dispatchEvent(new Event("input", { bubbles: true }));
  };
  const check = (condition, message) => {
    if (!condition) throw new Error(message);
  };
  try {
    check(read("pack-slots") === "25 / 36", "initial packed metrics");
    set("len-a", 8);
    check(read("pack-slots") === "21 / 24", "packing slider");
    set("rope-x", 0);
    set("rope-y", 0);
    check(read("axial-score") === "1.000" && read("directional-score") === "1.000", "RoPE sliders");
    set("query-heads", 12);
    set("kv-heads", 3);
    check(read("queries-per-head") === "4", "GQA selection");
    document.querySelector('[data-demo="gqa"] [data-reset]').click();
    check(read("queries-per-head") === "4" && document.getElementById("query-heads").value === "8", "GQA reset");
    set("vector-shift", 0);
    check(read("raw-vector") === "[-2.00, -1.00, 1.00, 2.00]", "normalization slider");
    set("norm-alpha", 1);
    check(document.getElementById("norm-curve").getContext("2d").getImageData(100, 100, 1, 1).data[3] === 255, "norm canvas");
    set("sink-logit", 2);
    check(read("sink-value") === "50.0%", "sink control");
    set("gate-logit", 0);
    check(read("gate-value") === "50.0%", "gate control");
    set("depth-b", 0);
    set("depth-c", 0);
    check(read("depth-result") === "0.500", "depth control");
    document.body.dataset.smoke = "pass";
  } catch (error) {
    document.body.dataset.smoke = error.message;
  }
</script>`;

const server = createServer(async (request, response) => {
  const name = request.url === base ? "index.html" : request.url.slice(base.length);
  if (!request.url.startsWith(base) || !assets.has(name)) {
    response.writeHead(404).end();
    return;
  }
  let contents = await readFile(new URL("../site/" + name, import.meta.url), "utf8");
  if (name === "index.html") contents = contents.replace("</body>", assertions + "</body>");
  response.writeHead(200, { "Content-Type": assets.get(name) + "; charset=utf-8" });
  response.end(contents);
});

const profile = await mkdtemp(join(tmpdir(), "stackformers-docs-"));
try {
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const { stdout } = await run(process.env.CHROME_BIN || "google-chrome", [
    "--headless", "--no-sandbox", "--disable-gpu",
    "--no-first-run", "--no-default-browser-check",
    "--user-data-dir=" + profile, "--window-size=390,900",
    "--virtual-time-budget=10000", "--dump-dom",
    "http://127.0.0.1:" + port + base,
  ], { timeout: 45_000, maxBuffer: 2 * 1024 * 1024 });
  const result = stdout.match(/<body[^>]*data-smoke="([^"]+)"/)?.[1];
  assert.equal(result, "pass", "browser smoke result: " + result);
  console.log("Browser smoke checks passed.");
} finally {
  server.close();
  await rm(profile, { recursive: true, force: true });
}
