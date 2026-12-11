// Drives the real Tacet window from start to finish and checks what it shows.
//
// Start Tacet in demonstration mode with its window open to inspection:
//
//   TACET_DEMO_CALL=<stereo call.wav>  TACET_DATA_DIR=<an empty folder>
//   WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS="--remote-debugging-port=9333 --mute-audio"
//
// (--mute-audio keeps the window silent: the walk-through plays a voice sample, and nobody
// should have to hear a test.)
//
// then run:  node e2e/smoke.mjs <folder for screenshots> [port]
//
// It walks through every page, holds a meeting with the demonstration call, waits for the
// notes, asks a question, lets the interpreter speak, and changes settings. Every step
// prints a line; the exit code says whether all of them passed.

import fs from "node:fs";
import path from "node:path";

const out = process.argv[2] ?? "e2e-out";
const port = Number(process.argv[3] ?? 9333);
fs.mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function connect() {
  for (let i = 0; i < 120; i++) {
    try {
      const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = pages.find((p) => p.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(500);
  }
  throw new Error("Tacet's window did not appear");
}

const ws = new WebSocket(await connect());
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
let next = 0;
const pending = new Map();
const errors = [];
ws.onmessage = (message) => {
  const data = JSON.parse(message.data);
  if (data.id && pending.has(data.id)) {
    const { resolve, reject } = pending.get(data.id);
    pending.delete(data.id);
    data.error ? reject(new Error(data.error.message)) : resolve(data.result);
  } else if (data.method === "Runtime.exceptionThrown") {
    errors.push(data.params.exceptionDetails.exception?.description ?? data.params.exceptionDetails.text);
  } else if (data.method === "Log.entryAdded" && data.params.entry.level === "error") {
    errors.push(data.params.entry.text);
  } else if (data.method === "Runtime.consoleAPICalled" && data.params.type === "error") {
    errors.push(data.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => { const id = ++next; pending.set(id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params })); });
await send("Runtime.enable");
await send("Log.enable");
await send("Page.enable");

async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result.value;
}
async function shot(name) {
  const r = await send("Page.captureScreenshot", { format: "png" });
  fs.writeFileSync(path.join(out, `${name}.png`), Buffer.from(r.data, "base64"));
}
const q = (s) => JSON.stringify(s);
/** Click the first element of `selector` whose text starts with `text` or whose label is `text`. */
const click = (text, selector = "button") =>
  evaluate(`(() => { const el = [...document.querySelectorAll(${q(selector)})].find((e) => !e.disabled && (e.textContent.trim().startsWith(${q(text)}) || e.getAttribute("aria-label") === ${q(text)})); if (!el) return false; el.click(); return true; })()`);
/** Type into a field the way a person would, so that the page notices. */
const type = (label, value, leave = true) =>
  evaluate(`(() => { const el = document.querySelector('[aria-label=${q(label)}]'); if (!el) return false; const proto = el.tagName === "SELECT" ? HTMLSelectElement.prototype : el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype; el.focus(); Object.getOwnPropertyDescriptor(proto, "value").set.call(el, ${q(value)}); el.dispatchEvent(new Event(el.tagName === "SELECT" ? "change" : "input", { bubbles: true })); if (${leave}) { el.dispatchEvent(new FocusEvent("focusout", { bubbles: true })); el.blur(); } return true; })()`);
async function until(expression, seconds) {
  const end = Date.now() + seconds * 1000;
  for (;;) {
    const value = await evaluate(expression);
    if (value) return value;
    if (Date.now() > end) return value;
    await sleep(250);
  }
}

let failed = 0;
async function step(name, work) {
  const began = Date.now();
  try {
    const detail = await work();
    if (detail === false || detail === null || detail === undefined) throw new Error("not as expected");
    console.log(`ok    ${name}${typeof detail === "string" ? `: ${detail}` : ""}  (${((Date.now() - began) / 1000).toFixed(1)} s)`);
  } catch (e) {
    failed++;
    console.log(`FAIL  ${name}: ${e.message}`);
    await shot(`failed-${name.replace(/[^a-z0-9]+/gi, "-")}`).catch(() => {});
  }
}
const text = (selector) => `(document.querySelector(${q(selector)})?.textContent ?? "")`;

// ---------------------------------------------------------------------------- Sound
await step("the window opens on the Sound page", () => until(`${text(".power h1")}.startsWith("Tacet is")`, 30));
await step("Tacet can be switched on", async () => {
  if ((await evaluate(text(".power h1"))) !== "Tacet is on") await click("Switch Tacet on");
  return until(`${text(".power h1")} === "Tacet is on"`, 15);
});
await step("the microphone is heard: the level meter moves", () => until(`[...document.querySelectorAll(".meter-fill")].some((m) => parseFloat(m.style.width) > 5)`, 20));
await step("devices are listed", () => until(`document.querySelector('[aria-label="Microphone"]').options.length >= 2`, 10));
await step("a setting changes and is kept", async () => {
  await click("Background voice cancellation", "button.toggle");
  await sleep(600);
  const on = await evaluate(`window.__TAURI_INTERNALS__.invoke("get_settings").then((s) => s.engine.microphone.pipeline.voice_focus)`);
  await click("Background voice cancellation", "button.toggle");
  await sleep(400);
  const off = await evaluate(`window.__TAURI_INTERNALS__.invoke("get_settings").then((s) => s.engine.microphone.pipeline.voice_focus)`);
  return on === true && off === false;
});
await step("mute silences what goes out", async () => {
  // Wait for a moment in which the microphone is speaking, mute, and see that moment go silent.
  const state = `window.__TAURI_INTERNALS__.invoke("get_state").then((s) => s.engine.microphone)`;
  if (!(await until(`${state}.then((m) => m.output_level_db > -50)`, 30))) return false;
  await click("Mute microphone", "button.toggle");
  const quiet = await until(`${state}.then((m) => m.input_level_db > -50 && m.output_level_db < -100)`, 30);
  await click("Mute microphone", "button.toggle");
  return quiet && until(`${state}.then((m) => m.output_level_db > -50)`, 30);
});
await step("the microphone test records before and after", async () => {
  await click("Record 6 seconds");
  return until(`document.querySelectorAll(".compare audio").length === 2`, 20);
});
await step("the recordings can be played", () => until(`Promise.all([...document.querySelectorAll(".compare audio")].map((a) => new Promise((r) => { if (a.readyState >= 1) r(a.duration); else { a.onloadedmetadata = () => r(a.duration); a.onerror = () => r(0); } }))).then((d) => d.every((s) => s > 5))`, 10));
await sleep(500);
await shot("1-sound");

// ---------------------------------------------------------------------------- A meeting
await step("the Meetings page opens", async () => (await click("Meetings", "nav button")) && until(`!!document.querySelector(".live-start")`, 5));
await step("a meeting starts", async () => (await click("Start meeting")) && until(`${text(".live h2")}.includes("Meeting in progress")`, 30));
await step("words appear while they are said", () => until(`document.querySelectorAll(".live-lines p.interim").length > 0`, 30));
await step("finished lines appear, from both sides", () => until(`document.querySelectorAll(".live-lines p.me:not(.interim)").length >= 2 && document.querySelectorAll(".live-lines p:not(.me):not(.interim):not(.quiet)").length >= 2`, 60));
await step("talk time is shown during the meeting", () => until(`document.querySelectorAll(".talk-bars > div").length >= 2`, 10));
await shot("2-live");
await step("the meeting ends and is kept", async () => (await click("End meeting")) && until(`document.querySelectorAll(".meeting-list li").length >= 1 && !!document.querySelector(".live-start")`, 60));
await step("the kept meeting opens", async () => (await evaluate(`(document.querySelector(".meeting-list li button")?.click(), true)`)) && until(`!!document.querySelector(".meeting-head")`, 10));
await step("notes are written by themselves", () => until(`${text(".notes")}.length > 40 ? ${text(".notes")} : ""`, 300).then((t) => (t ? String(t).slice(0, 90) + "…" : false)));
await sleep(300);
await shot("3-notes");
await step("an action item can be ticked off", async () => {
  if (!(await evaluate(`!!document.querySelector(".actions input")`))) return "none in these notes";
  await evaluate(`document.querySelector(".actions input").click()`);
  return until(`!!document.querySelector(".actions li.done")`, 5);
});
await step("a question about the meeting is answered", async () => {
  await type("Your question", "What was decided about travel costs?", false);
  await click("Ask");
  const answer = await until(`(() => { const all = document.querySelectorAll(".chat p.assistant"); const last = all[all.length - 1]; return last && last.textContent.length > 8 && !document.querySelector(".chat-form button[type=button]") ? last.textContent : ""; })()`, 240);
  return answer ? String(answer).slice(0, 110) : false;
});
await shot("4-answer");
await step("the transcript shows who said what", async () => {
  await click("Transcript", "[role=tab]");
  return until(`document.querySelectorAll(".transcript p").length >= 4 && ${text(".transcript")}.toLowerCase().includes("budget") && document.querySelectorAll(".speakers .pill").length >= 2`, 10);
});
await step("a speaker can be renamed", async () => {
  await evaluate(`[...document.querySelectorAll(".speakers .pill")].find((p) => p.textContent.includes("Speaker 1"))?.click()`);
  await sleep(200);
  await evaluate(`(() => { const el = document.querySelector(".speakers input"); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(el, "Anna"); el.dispatchEvent(new Event("input", { bubbles: true })); el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })); })()`);
  return until(`${text(".transcript")}.includes("Anna")`, 5);
});
await step("the transcript is translated", async () => {
  await type("Translate into", "es");
  await click("Translate");
  return until(`document.querySelectorAll(".transcript .translation").length >= 4`, 240);
});
await shot("5-transcript");
await step("the meeting can be copied as text", () => evaluate(`window.__TAURI_INTERNALS__.invoke("meetings").then((l) => window.__TAURI_INTERNALS__.invoke("meeting_text", { id: l[0].id, format: "srt" })).then((t) => t.includes("-->") )`));
await step("search finds what was said", async () => {
  await click("← Meetings");
  await until(`!!document.querySelector('[aria-label="Search meetings"]')`, 5);
  await type("Search meetings", "travel costs", false);
  const found = await until(`document.querySelectorAll(".meeting-list .meeting-preview").length >= 1`, 5);
  await type("Search meetings", "", false);
  return found;
});

// ---------------------------------------------------------------------------- The interpreter
await step("the Interpreter page opens and lists voices", async () => (await click("Interpreter", "nav button")) && until(`document.querySelector('[aria-label="Voice"]')?.options.length >= 2`, 30));
await step("a voice can be heard before choosing it", async () => (await click("Hear this voice")) && until(`!!document.querySelector(".job-line audio")`, 30));
await step("the interpreter speaks for the user (same language)", async () => {
  if ((await evaluate(`document.querySelector('[aria-label="Translate"]').getAttribute("aria-checked")`)) === "true") await click("Translate", "button.toggle");
  await sleep(500);
  await click("Start");
  const said = await until(`[...document.querySelectorAll(".transcript p .translation")].map((e) => e.textContent)[0] ?? ""`, 90);
  return said ? String(said).slice(0, 90) : false;
});
await shot("6-interpreter");
await step("the interpreter stops", async () => (await click("Stop")) && until(`${text(".live-start h2")} === "Let Tacet speak for you"`, 15));

// A sample of one's own voice: only reading the sentences shown makes one. The demonstration
// "microphone" says other things, so the recording must be refused.
await step("sentences to read are shown for a voice sample", async () => {
  const card = `[...document.querySelectorAll(".card")].find((c) => c.textContent.includes("A voice modelled on yours"))`;
  if (!(await until(`!!${card}`, 5))) return false;
  if (await evaluate(`${card}.textContent.includes("Install it on the Models page")`)) return "skipped: the voice-copying model is not installed";
  if (!(await click("Record a sample of my voice")) && !(await click("Record again"))) return false;
  const sentences = await until(`document.querySelectorAll(".own-voice ol li").length`, 10);
  return sentences === 3 ? `${sentences} sentences` : false;
});
await step("speech that is not those sentences is refused", async () => {
  if (!(await evaluate(`!!document.querySelector(".own-voice")`))) return "skipped";
  if (!(await click("Start recording"))) return false;
  if (!(await until(`${text(".own-voice")}.includes("Read the sentences now")`, 30))) return false;
  const refused = await until(`[...document.querySelectorAll(".card p.warn")].map((e) => e.textContent).find((t) => t.includes("did not sound like")) ?? ""`, 60);
  const kept = await evaluate(`window.__TAURI_INTERNALS__.invoke("voice_sample")`);
  return refused && kept === null ? String(refused).slice(0, 60) : false;
});
await shot("6b-own-voice");

// ---------------------------------------------------------------------------- Models and settings
await step("the Models page lists what is installed", async () => (await click("Models", "nav button")) && until(`document.querySelectorAll(".pill.ok").length >= 4`, 10));
await shot("7-models");
await step("the Settings page finds the language model", async () => (await click("Settings", "nav button")) && until(`document.querySelector('[aria-label="Model"]')?.options.length >= 2`, 20));
await step("names and special words are kept", async () => {
  await type("Names and special words", "Kubernetes\nPriya Raman");
  await sleep(800);
  const kept = await evaluate(`window.__TAURI_INTERNALS__.invoke("get_settings").then((s) => s.assistant.vocabulary.join("|"))`);
  return kept === "Kubernetes|Priya Raman" ? kept : false;
});
await step("a hotkey can be set, and cleared again", async () => {
  await type("Hotkey for mute", "Ctrl+Alt+Shift+F11");
  await sleep(800);
  const kept = await evaluate(`window.__TAURI_INTERNALS__.invoke("get_settings").then((s) => s.general.mute_hotkey)`);
  if (kept !== "Ctrl+Alt+Shift+F11") return false;
  const complained = await evaluate(`${text(".messages")}.includes("hotkey")`);
  await type("Hotkey for mute", "");
  await sleep(300);
  return !complained;
});
await step("the appearance changes to dark", async () => {
  await type("Appearance", "dark");
  return until(`document.documentElement.dataset.theme === "dark"`, 5);
});
await sleep(300);
await shot("8-settings-dark");
await click("Sound", "nav button");
await sleep(500);
await shot("9-sound-dark");
await click("Settings", "nav button");
await sleep(300);
await type("Appearance", "system");
await step("nothing went wrong inside the window", () => {
  const distinct = [...new Set(errors.map((e) => String(e).split("\n")[0].slice(0, 200)))];
  return distinct.length === 0 ? true : Promise.reject(new Error(distinct.slice(0, 5).join(" | ")));
});
// ---------------------------------------------------------------------------- With the system
// These two touch things outside the window, so they run only when asked for:
//   TACET_CLI=<path of tacet.exe>   a meeting starts by itself when a "call app" uses the microphone
//                                   (the command-line tool measuring the microphone stands in for one)
//   TACET_E2E_AUTOSTART=1           starting with Windows is switched on, checked, and switched off again
const invoke = (command, args = {}) => evaluate(`window.__TAURI_INTERNALS__.invoke(${q(command)}, ${JSON.stringify(args)})`);
const withSettings = async (edit) => { const settings = await invoke("get_settings"); edit(settings); await invoke("set_settings", { settings }); };
if (process.env.TACET_CLI) {
  const { spawn } = await import("node:child_process");
  await withSettings((s) => { s.assistant.start_with_calls = true; s.assistant.more_call_apps = ["tacet"]; s.assistant.notes_automatically = false; });
  await step("a meeting starts by itself when a call begins", async () => {
    spawn(process.env.TACET_CLI, ["meter", "--seconds", "14"], { stdio: "ignore" });
    return until(`window.__TAURI_INTERNALS__.invoke("get_state").then((s) => !!s.meeting && s.meeting.automatic)`, 14);
  });
  await step("and ends by itself when the call is over", () => until(`window.__TAURI_INTERNALS__.invoke("get_state").then((s) => !s.meeting)`, 45));
  await step("the meeting it held was kept", () => invoke("meetings").then((list) => list.length >= 2));
  await withSettings((s) => { s.assistant.start_with_calls = false; s.assistant.more_call_apps = []; s.assistant.notes_automatically = true; });
}
if (process.env.TACET_E2E_AUTOSTART) {
  const { execSync } = await import("node:child_process");
  const registered = () => { try { return /Tacet/i.test(execSync('reg query "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run"', { encoding: "utf8" })); } catch { return false; } };
  const before = registered();
  try {
    await step("starting with Windows can be switched on", async () => { await withSettings((s) => { s.general.start_with_system = true; }); await sleep(500); return registered(); });
  } finally {
    await step("and off again", async () => { await withSettings((s) => { s.general.start_with_system = false; }); await sleep(500); return !registered() || before; });
  }
}

await step("Tacet can be switched off", async () => {
  await click("Sound", "nav button");
  await sleep(300);
  await click("Switch Tacet off");
  return until(`${text(".power h1")} === "Tacet is off"`, 15);
});

console.log(failed === 0 ? "\nEverything passed." : `\n${failed} step(s) failed.`);
ws.close();
process.exit(failed === 0 ? 0 : 1);
