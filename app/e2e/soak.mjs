// Holds one long meeting in the real window and watches whether anything grows or glitches.
//
// Start Tacet in demonstration mode exactly as for smoke.mjs (see the top of that file; switch
// automatic notes off in the settings file unless a language model should summarise the whole
// thing at the end), then run:
//
//   node e2e/soak.mjs [minutes] [port]
//
// Once a minute it prints: the memory, handles and threads of Tacet itself, the window's own
// memory and the number of elements on the page, how long the page takes to answer, the
// engine's glitch counters, delay and processor share, and how many lines the meeting has.
// At the end it ends the meeting and says whether it was kept whole.

import { execFileSync } from "node:child_process";

const minutes = Number(process.argv[2] ?? 30);
const port = Number(process.argv[3] ?? 9333);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const ws = new WebSocket(pages.find((p) => p.type === "page").webSocketDebuggerUrl);
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
let next = 0;
const pending = new Map();
ws.onmessage = (message) => {
  const data = JSON.parse(message.data);
  if (data.id && pending.has(data.id)) { pending.get(data.id)(data); pending.delete(data.id); }
};
const send = (method, params = {}) => new Promise((resolve) => { const id = ++next; pending.set(id, resolve); ws.send(JSON.stringify({ id, method, params })); });
async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description ?? "the window refused");
  return r.result.result.value;
}
const invoke = (command, args = {}) => evaluate(`window.__TAURI_INTERNALS__.invoke(${JSON.stringify(command)}, ${JSON.stringify(args)})`);
const click = (text, selector = "button") =>
  evaluate(`(() => { const el = [...document.querySelectorAll(${JSON.stringify(selector)})].find((e) => !e.disabled && e.textContent.trim().startsWith(${JSON.stringify(text)})); if (!el) return false; el.click(); return true; })()`);
async function until(check, seconds) {
  const end = Date.now() + seconds * 1000;
  for (;;) {
    const value = await check();
    if (value || Date.now() > end) return value;
    await sleep(300);
  }
}

/** Tacet's own process: megabytes it alone holds, megabytes in memory, handles, threads. */
function process_now() {
  const line = execFileSync("powershell", ["-NoProfile", "-Command", "$p = Get-Process tacet-desktop | Select-Object -First 1; \"$($p.PrivateMemorySize64) $($p.WorkingSet64) $($p.HandleCount) $($p.Threads.Count)\""], { encoding: "utf8" }).trim();
  const [own, held, handles, threads] = line.split(" ").map(Number);
  return { own: own / 1048576, held: held / 1048576, handles, threads };
}
/** The page: megabytes of script memory, elements. */
async function page_now() {
  const { result } = await send("Performance.getMetrics");
  const metric = (name) => result.metrics.find((m) => m.name === name)?.value ?? 0;
  return { heap: metric("JSHeapUsedSize") / 1048576, nodes: metric("Nodes") };
}

await send("Performance.enable");
await invoke("set_engine", { on: true });
await until(async () => (await invoke("get_state")).engine_running, 20);
await invoke("reset_statistics").catch(() => {});
await click("Meetings", "nav button");
await sleep(500);
if (!(await invoke("get_state")).meeting) await click("Start meeting");
if (!(await until(async () => !!(await invoke("get_state")).meeting, 90))) {
  console.log("The meeting did not start.");
  process.exit(1);
}

console.log("min   own MB  held MB handles threads  page MB  elements  answer ms  lines  mic under/over  mic delay  mic cpu  spk under/over");
const rows = [];
const started = Date.now();
for (let minute = 0; minute <= minutes; minute++) {
  const wait = started + minute * 60000 - Date.now();
  if (wait > 0) await sleep(wait);
  const asked = performance.now();
  await evaluate(`document.querySelectorAll("main *").length`);
  const answer = performance.now() - asked;
  const state = await invoke("get_state");
  const row = { minute, ...process_now(), ...(await page_now()), answer, lines: state.meeting?.status.segments ?? 0, mic: state.engine?.microphone, spk: state.engine?.speaker };
  rows.push(row);
  const pad = (v, n, d = 0) => (typeof v === "number" ? v.toFixed(d) : String(v ?? "-")).padStart(n);
  console.log(
    `${pad(minute, 3)} ${pad(row.own, 8, 1)} ${pad(row.held, 8, 1)} ${pad(row.handles, 7)} ${pad(row.threads, 7)} ${pad(row.heap, 8, 1)} ${pad(row.nodes, 9)} ${pad(row.answer, 10, 1)} ${pad(row.lines, 6)} ` +
      `${pad(`${row.mic?.underruns ?? "-"}/${row.mic?.overruns ?? "-"}`, 15)} ${pad(row.mic?.latency_ms, 8, 1)}ms ${pad((row.mic?.cpu_load ?? 0) * 100, 7, 1)}% ${pad(`${row.spk?.underruns ?? "-"}/${row.spk?.overruns ?? "-"}`, 15)}`,
  );
}

// A running meeting is written to disk along the way, so it is in the list already: what
// counts is that it is there, whole, once it has ended.
const running = (await invoke("get_state")).meeting.meeting.id;
const ending = performance.now();
await click("End meeting");
const ended = await until(async () => !(await invoke("get_state")).meeting, 120);
const seconds = (performance.now() - ending) / 1000;
const kept = (await invoke("meetings")).find((m) => m.id === running);
if (!ended || !kept) {
  console.log("\nThe meeting did not end, or was not kept.");
  process.exit(1);
}
const [whole] = await invoke("meeting", { id: running });
const last = rows[rows.length - 1].lines;
console.log(`\nThe meeting ended in ${seconds.toFixed(1)} s and was kept: "${kept.title}", ${Math.round(kept.seconds / 60)} minutes, ${kept.words} words, ${whole.transcript.segments.length} lines.`);
if (whole.transcript.segments.length < last * 0.9) {
  console.log(`Lines are missing: ${last} were written during the meeting.`);
  process.exit(1);
}

// Verdict: compare the last minute with minute 5 (things settle in the first minutes).
const from = rows[Math.min(5, rows.length - 1)];
const to = rows[rows.length - 1];
const span = Math.max(1, to.minute - from.minute);
console.log(`From minute ${from.minute} to minute ${to.minute}:`);
console.log(`  Tacet's own memory ${from.own.toFixed(0)} -> ${to.own.toFixed(0)} MB (${((to.own - from.own) / span).toFixed(2)} MB a minute), handles ${from.handles} -> ${to.handles}, threads ${from.threads} -> ${to.threads}`);
console.log(`  the page ${from.heap.toFixed(1)} -> ${to.heap.toFixed(1)} MB, ${from.nodes} -> ${to.nodes} elements, answering in ${from.answer.toFixed(0)} -> ${to.answer.toFixed(0)} ms`);
console.log(`  glitches: microphone ${(to.mic?.underruns ?? 0) - (from.mic?.underruns ?? 0)} short, ${(to.mic?.overruns ?? 0) - (from.mic?.overruns ?? 0)} discarded; hearing side ${(to.spk?.underruns ?? 0) - (from.spk?.underruns ?? 0)} short, ${(to.spk?.overruns ?? 0) - (from.spk?.overruns ?? 0)} discarded`);
console.log(`  lines written: ${from.lines} -> ${to.lines}`);
process.exit(0);
