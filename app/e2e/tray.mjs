// Checks what cannot be reached from inside the window: the tray icon, its menu, and a hotkey
// pressed on the keyboard. Windows only.
//
// Start Tacet in demonstration mode exactly as for smoke.mjs (see the top of that file), then run:
//
//   node e2e/tray.mjs [port]
//
// The tray icon is told about clicks the way Windows tells it; its menu really opens (for a
// moment, wherever the mouse pointer is) and each item is clicked in it by its place in the
// list, so that a mouse moved meanwhile does not change the choice. A click elsewhere on the
// screen still closes an open menu, as it does for a person: leave the computer alone for the
// minute this takes. The hotkey step presses Ctrl+Alt+Shift+F11 for the whole computer to see,
// so run this when nothing else is listening for that. The last step quits Tacet.

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const port = Number(process.argv[2] ?? 9333);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const poker = path.join(path.dirname(fileURLToPath(import.meta.url)), "tray_poke.ps1");

/** One poke from outside; what it reports. */
function poke(...args) {
  const run = spawnSync("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", poker, ...args], { encoding: "utf8" });
  const line = run.stdout.trim().split(/\r?\n/).pop() ?? "";
  try {
    return JSON.parse(line);
  } catch {
    throw new Error((run.stderr || run.stdout).trim().split(/\r?\n/)[0] ?? "the poke said nothing");
  }
}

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
/** Ask the application behind the window. */
async function invoke(command, args = {}) {
  const r = await send("Runtime.evaluate", { expression: `window.__TAURI_INTERNALS__.invoke(${JSON.stringify(command)}, ${JSON.stringify(args)})`, awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description ?? "the window refused");
  return r.result.result.value;
}
async function until(check, seconds) {
  const end = Date.now() + seconds * 1000;
  for (;;) {
    const value = await check();
    if (value || Date.now() > end) return value;
    await sleep(200);
  }
}

let failed = 0;
async function step(name, work) {
  try {
    const detail = await work();
    if (!detail) throw new Error("not as expected");
    console.log(`ok    ${name}${typeof detail === "string" ? `: ${detail}` : ""}`);
  } catch (e) {
    failed++;
    console.log(`FAIL  ${name}: ${e.message}`);
  }
}

const settings = () => invoke("get_settings");
const state = () => invoke("get_state");
const menu = () => poke("menu-list").items.filter((i) => !i.separator);
const item = (text) => menu().find((i) => i.text === text);
const pick = (text) => {
  if (!poke("menu-pick", text).menu_closed) throw new Error("the menu stayed open");
  return true;
};
/** Wait for something, and say what was waited for when it does not come. */
async function expect(what, check, seconds) {
  const began = Date.now();
  const value = await until(check, seconds);
  if (!value) throw new Error(`${what}, not within ${seconds} s`);
  if (Date.now() - began > 2000) console.log(`      (${what}: took ${((Date.now() - began) / 1000).toFixed(1)} s)`);
  return value;
}

// From a known beginning: on, not muted, noise cancellation on, no hotkey.
{
  const s = await settings();
  s.engine.microphone.muted = false;
  s.engine.microphone.pipeline.noise_cancellation = true;
  s.general.mute_hotkey = "";
  await invoke("set_settings", { settings: s });
}
await invoke("set_engine", { on: true });
await until(async () => (await state()).engine_running, 20);
await sleep(1000);

await step("the tray menu opens and lists everything", () => {
  const texts = menu().map((i) => i.text).join(" | ");
  return texts === "Open Tacet | Tacet on | Noise cancellation | Mute microphone | Start meeting | Quit Tacet" ? texts : false;
});
await step("its check marks show how things are", async () => {
  const s = await settings();
  return item("Tacet on").checked && item("Noise cancellation").checked === s.engine.microphone.pipeline.noise_cancellation && item("Mute microphone").checked === s.engine.microphone.muted;
});

await step("\"Mute microphone\" mutes", async () => pick("Mute microphone") && (await expect("the microphone is muted", async () => (await settings()).engine.microphone.muted, 5)) && expect("the item is ticked", () => item("Mute microphone").checked, 5));
await step("and silences what goes out", () => expect("nothing goes out", async () => (await state()).engine?.microphone?.output_level_db < -100, 5));
await step("\"Mute microphone\" again unmutes", async () => pick("Mute microphone") && (await expect("the microphone is not muted", async () => !(await settings()).engine.microphone.muted, 5)) && expect("the tick is gone", () => !item("Mute microphone").checked, 5));

await step("\"Noise cancellation\" switches it off", async () => pick("Noise cancellation") && (await expect("noise cancellation is off", async () => !(await settings()).engine.microphone.pipeline.noise_cancellation, 5)) && expect("the tick is gone", () => !item("Noise cancellation").checked, 5));
await step("and on again", async () => pick("Noise cancellation") && expect("noise cancellation is on", async () => (await settings()).engine.microphone.pipeline.noise_cancellation, 5));

await step("\"Tacet on\" switches Tacet off", async () => pick("Tacet on") && (await expect("the engine is off", async () => !(await state()).engine_running, 10)) && expect("the tick is gone", () => !item("Tacet on").checked, 5));
await step("and on again", async () => pick("Tacet on") && (await expect("the engine is on", async () => (await state()).engine_running, 20)) && expect("the item is ticked", () => item("Tacet on").checked, 5));

await step("\"Start meeting\" starts a meeting", async () => pick("Start meeting") && (await expect("a meeting is running", async () => !!(await state()).meeting, 60)) && expect("the item reads \"End meeting\"", () => !!item("End meeting"), 5));
await step("\"End meeting\" ends it, and it is kept", async () => {
  // A meeting in which nothing was said is not kept: wait for the first finished line.
  if (!(await until(async () => (await state()).meeting?.status.segments >= 1, 60))) throw new Error("nothing was written down");
  const before = (await invoke("meetings")).length;
  pick("End meeting");
  if (!(await until(async () => !(await state()).meeting, 30))) throw new Error("the meeting went on");
  const kept = await until(async () => ((await invoke("meetings")).length > before ? (await invoke("meetings")).length : 0), 10);
  if (!kept) throw new Error("the meeting was not kept");
  return !!(await until(() => !!item("Start meeting"), 5)) && `${kept} kept`;
});

await step("closing the window keeps Tacet in the tray", async () => {
  poke("hide");
  return until(() => !poke("visible").visible, 5);
});
await step("a click on the tray icon brings the window back", async () => {
  poke("left");
  return until(() => poke("visible").visible, 5);
});
await step("so does \"Open Tacet\"", async () => {
  poke("hide");
  if (!(await until(() => !poke("visible").visible, 5))) return false;
  return pick("Open Tacet") && until(() => poke("visible").visible, 5);
});

await step("a hotkey pressed on the keyboard mutes", async () => {
  const s = await settings();
  s.general.mute_hotkey = "Ctrl+Alt+Shift+F11";
  await invoke("set_settings", { settings: s });
  await sleep(800);
  poke("hotkey");
  return (await until(async () => (await settings()).engine.microphone.muted, 5)) && until(() => item("Mute microphone").checked, 5);
});
await step("and pressed again unmutes", async () => {
  poke("hotkey");
  const unmuted = await until(async () => !(await settings()).engine.microphone.muted, 5);
  const s = await settings();
  s.general.mute_hotkey = "";
  await invoke("set_settings", { settings: s });
  return unmuted;
});
await step("with the hotkey cleared, the keys do nothing", async () => {
  await sleep(500);
  poke("hotkey");
  await sleep(1500);
  return !(await settings()).engine.microphone.muted;
});

await step("\"Quit Tacet\" quits", async () => {
  poke("menu-pick", "Quit Tacet");
  return until(() => {
    try {
      poke("visible");
      return false;
    } catch {
      return true;
    }
  }, 15);
});

console.log(failed ? `\n${failed} step(s) failed.` : "\nEverything passed.");
process.exit(failed ? 1 : 0);
