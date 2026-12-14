"use strict";
const $ = id => document.getElementById(id);
const number = n => n.toLocaleString("en-US");
const usd = (n, digits = 2) => n.toLocaleString("en-US", {
  style: "currency", currency: "USD", minimumFractionDigits: digits, maximumFractionDigits: digits
});

function group(id, select) {
  const buttons = [...$(id).children];
  buttons.forEach((button, index) => {
    button.onclick = () => {
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      select(index);
    };
  });
  buttons[0].click();
}

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const diagram = document.querySelector("figure img");
const frame = document.createElement("canvas");
frame.width = 1280;
frame.height = 920;
frame.setAttribute("role", "img");
frame.setAttribute("aria-label", diagram.alt);
frame.hidden = true;
diagram.after(frame);
function resetMotion() {
  $("motion").hidden = reduced.matches;
  $("motion").textContent = "Pause motion";
  diagram.hidden = false;
  frame.hidden = true;
}
reduced.addEventListener("change", resetMotion);
resetMotion();
$("motion").onclick = () => {
  if (diagram.hidden) return resetMotion();
  if (!diagram.naturalWidth) return;
  frame.getContext("2d").drawImage(diagram, 0, 0, frame.width, frame.height);
  diagram.hidden = true;
  frame.hidden = false;
  $("motion").textContent = "Play motion";
};

// USD per million tokens from src/pricing.rs, with zero incremental input.
const opus = { read: 1.5, output: 75, input: 3, targetOutput: 15 };
const sonnet = { read: 0.3, output: 15, input: 0.8, targetOutput: 4 };
let scenario;
function simulate() {
  const fleet = scenario === 1;
  const guard = scenario === 2;
  const prefix = +$("prefix").value;
  const output = +$("tokens").value;
  const requests = +$("requests").value;
  const local = +$("offload").value;
  $("p").textContent = number(prefix);
  $("t").textContent = number(output);
  $("r").textContent = number(requests);
  $("o").textContent = local + "%";
  const rate = guard ? sonnet : opus;
  const threshold = Math.floor(output * (rate.output - rate.targetOutput) / (rate.input - rate.read));
  const blocked = guard && prefix > 98000;
  const pin = blocked || prefix > threshold;
  const unit = (fleet ? requests : 1) / 1e6;
  const warm = (prefix * rate.read + output * rate.output) * unit;
  const cold = (prefix * rate.input + output * rate.targetOutput) * unit;
  const routed = (pin ? warm : cold) * (fleet ? 1 - local / 100 : 1);
  const money = n => usd(n, fleet ? 2 : 6);
  $("metric").textContent = fleet ? "Estimated monthly provider spend" : "Estimated routed cost / turn";
  $("cost").textContent = money(routed);
  $("bars").replaceChildren();
  for (const [label, value] of [["Keep cache", warm], ["Switch model", cold], ["Routed", routed]]) {
    const row = document.createElement("div");
    row.className = "row";
    row.textContent = label;
    const amount = document.createElement("strong");
    amount.textContent = money(value);
    row.append(amount);
    const bar = document.createElement("progress");
    bar.max = Math.max(warm, cold);
    bar.value = value;
    bar.setAttribute("aria-label", label + " relative cost");
    $("bars").append(row, bar);
  }
  $("assumptions").textContent = (guard ? "Sonnet → Haiku · 98,000-token guard" : "Opus → Sonnet") +
    " · Example rates from the Rust catalogue. Break-even at " + number(threshold) + " prefix tokens.";
  $("verdict").textContent = fleet && local === 100 ? "All requests run locally. Hardware costs are excluded." :
    blocked ? "Context guard active. Haiku exceeds the configured limit, so Sonnet stays selected." :
    pin ? "Gear 2 · Keep the warm cache and lower effort. Reprocessing the prefix would cost more." :
    "Gear 1 · Switch models. The new input cost fits within the output savings.";
}
group("presets", i => {
  scenario = i;
  $("prefix").value = [50000, 38000, 105000][i];
  $("tokens").value = 125;
  for (const id of ["requests", "offload"]) $(id).parentElement.hidden = i !== 1;
  simulate();
});
document.querySelectorAll("input[type=range]").forEach(input => input.oninput = simulate);

group("commands", i => {
  $("command").textContent = [
    "cargo run --locked -- start --dry-run",
    "export OPENAI_BASE_URL=http://127.0.0.1:8080/v1",
    "export ANTHROPIC_BASE_URL=http://127.0.0.1:8080",
    "cargo run --locked -- status"
  ][i];
});
function copy(id, content) {
  const button = $(id);
  const label = button.textContent;
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(content());
      button.textContent = "Copied ✓";
    } catch {
      window.prompt("Copy this text", content());
    }
    setTimeout(() => button.textContent = label, 1500);
  };
}
copy("copy", () => $("command").textContent);

let markdown;
function receipt(data, sample = false) {
  // Only validated numbers and fixed labels may enter the SVG or Markdown.
  function numeric(value, integer = true) {
    if (!Number.isFinite(value) || value < 0 || (integer && !Number.isSafeInteger(value))) throw Error();
    return value;
  }
  function spend(key) {
    const micro = data[key + "_micro_usd"];
    return micro === undefined ? numeric(Math.round(numeric(data[key + "_usd"], false) * 1e6)) : numeric(micro);
  }
  const base = spend("baseline"), actual = spend("actual");
  const diff = base - actual;
  const title = sample ? "Sample receipt" : "Imported receipt";
  const rows = [
    ["Requests", number(numeric(data.total_requests))],
    ["Baseline", usd(base / 1e6)], ["Actual", usd(actual / 1e6)],
    [diff < 0 ? "Over baseline" : "Savings", usd(Math.abs(diff) / 1e6) +
      (base ? " (" + (Math.abs(diff) / base * 100).toFixed(1) + "%)" : "")],
  ];
  for (const [field, label] of [["cache_breaks_prevented", "Cache breaks avoided"],
    ["gear1_diverts", "Gear 1 switches"], ["gear2_effort_downgrades", "Gear 2 pins"],
    ["p99_overhead_ms", "P99 overhead (ms)"]]) {
    if (field in data) rows.push([label, number(numeric(data[field], field !== "p99_overhead_ms"))]);
  }
  const height = 88 + 36 * rows.length;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="${height}" viewBox="0 0 640 ${height}">
    <rect width="640" height="${height}" rx="14" fill="#1b201d"/>
    <g font-family="monospace" font-size="20" fill="#fff">
    <text x="24" y="40" fill="#ff956b">token-router / ${title}</text>
    ${rows.map(([key, value], i) => `<g transform="translate(24 ${82 + i * 36})"><text>${key}</text><text x="592" text-anchor="end">${value}</text></g>`).join("")}
    </g></svg>`;
  markdown = ["### token-router · " + title, "| Metric | Value |", "|---|---:|",
    ...rows.map(row => "| " + row.join(" | ") + " |")].join("\n");
  if ($("download").hasAttribute("href")) URL.revokeObjectURL($("download").href);
  $("download").href = $("receipt").src = URL.createObjectURL(new Blob([svg], {type:"image/svg+xml"}));
  $("receipt").alt = title + ". " + rows.map(row => row.join(" ")).join(". ");
  $("status").textContent = sample ? "Showing sample data." : "Summary loaded locally.";
}
copy("markdown", () => markdown);
let generation = 0;
async function load(file) {
  if (!file) return;
  const current = ++generation;
  try {
    if (file.size > 1048576) throw Error();
    const data = JSON.parse(await file.text());
    if (current === generation) receipt(data);
  } catch {
    if (current === generation) $("status").textContent = "Invalid or oversized summary. Previous receipt retained.";
  }
}
$("sample").onclick = () => {
  generation++;
  receipt({total_requests:100000, baseline_usd:1840, actual_usd:885.04, cache_breaks_prevented:18420,
    gear1_diverts:41200, gear2_effort_downgrades:29850, p99_overhead_ms:0.78}, true);
};
$("sample").click();
$("pick").onclick = () => $("file").click();
$("file").onchange = e => { load(e.target.files[0]); e.target.value = ""; };
$("drop").ondragover = e => { e.preventDefault(); $("drop").classList.add("drag"); };
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = e => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  load(e.dataTransfer.files[0]);
};
$("seats").oninput = () => {
  const n = +$("seats").value;
  $("total").textContent = n && $("seats").validity.valid ? usd(n * 29, 0) + " / month" : "Enter 1–500 seats";
};
$("seats").oninput();
