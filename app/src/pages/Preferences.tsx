// Models and settings: what Tacet has downloaded, and how it behaves.

import { useCallback, useEffect, useState } from "react";
import { api, megabytes, type Found, type KnownPerson, type ModelStatus, type NoteStyle } from "../api";
import { useEvents, useTacet } from "../store";
import { Card, Progress, Row, Select, Toggle } from "../ui";
import { isLocalUrl } from "./MeetingView";

const KINDS: [string, string][] = [
  ["noise_suppressor", "Noise cancellation engines"],
  ["voice_isolator", "Background voice isolation"],
  ["transcriber", "Turning speech into text"],
  ["voice_detector", "Finding speech"],
  ["speaker_segmenter", "Telling speakers apart"],
  ["speaker_encoder", "Telling speakers apart"],
  ["voice", "Speaking"],
];
const STYLES: [NoteStyle, string][] = [["general", "General"], ["stand_up", "Stand-up"], ["one_on_one", "One-on-one"], ["sales", "Sales call"], ["interview", "Interview"], ["lecture", "Lecture"]];

export function Models() {
  const { attempt, state, say } = useTacet();
  const [models, setModels] = useState<ModelStatus[]>([]);
  const load = useCallback(() => api.models().then(setModels).catch(() => {}), []);
  useEffect(() => { load(); }, [load]);
  useEvents((event) => {
    if (event.kind === "models") load();
    if (event.kind === "job_done" && event.job.what === "models") {
      load();
      if (event.error) say(event.error, true);
    }
  });
  const job = state?.jobs.find((j) => j.what === "models");
  const installedCount = models.filter((m) => m.installed).length;
  const missing = models.filter((m) => m.recommended && !m.installed);
  const kinds = [...new Set(models.map((m) => m.kind))].sort((a, b) => KINDS.findIndex((k) => k[0] === a) - KINDS.findIndex((k) => k[0] === b));

  return (
    <div className="page">
      <Card
        title="Models"
        aside={
          <>
            {models.length > 0 && <span className={`pill ${installedCount > 0 ? "ok" : ""}`}>{installedCount} of {models.length} installed</span>}
            {missing.length > 0 && (
              <button className="primary" disabled={!!job} onClick={() => attempt(api.installModels(missing.map((m) => m.id)))}>
                Install the recommended set ({megabytes(missing.reduce((s, m) => s + m.bytes, 0))})
              </button>
            )}
          </>
        }
      >
        <p className="quiet">
          DPDFNet2 48kHz noise cancellation and Hybrid Neural AEC work out of the box. Install optional upgrades (DPDFNet8 Ultra, VoxLock Voice Isolation)
          and models for the meeting assistant and interpreter below. Every download is verified by SHA-256 and runs locally.
        </p>
        {job && (
          <>
            <div className="job-line"><span>Installing {job.target}: {job.stage}</span><button className="link" onClick={() => api.cancelJob(job.job)}>Cancel</button></div>
            <Progress done={job.done} label="Installing models" />
          </>
        )}
      </Card>
      {kinds.map((kind) => (
        <Card key={kind} title={KINDS.find((k) => k[0] === kind)?.[1] ?? kind}>
          {models.filter((m) => m.kind === kind).map((m) => (
            <Row
              key={m.id}
              title={<>{m.name} {m.recommended && <span className="pill">recommended</span>} {m.installed && <span className="pill ok">installed</span>}</>}
              hint={
                <>
                  <span>{m.about}</span>
                  <div className="model-meta">{megabytes(m.bytes)} · {m.languages} · {m.author} · {m.licence}</div>
                </>
              }
            >
              {m.installed ? (
                <button onClick={() => window.confirm(`Remove ${m.name}?`) && attempt(api.removeModel(m.id)).then(load)}>Remove</button>
              ) : (
                <button disabled={!!job} onClick={() => attempt(api.installModels([m.id]))}>{m.partial_bytes > 0 ? "Continue" : "Install"}</button>
              )}
            </Row>
          ))}
        </Card>
      ))}
    </div>
  );
}

export function Preferences() {
  const { settings, change, attempt, about, say } = useTacet();
  const [transcribers, setTranscribers] = useState<ModelStatus[]>([]);
  const [knownPeople, setKnownPeople] = useState<KnownPerson[]>([]);
  const [found, setFound] = useState<Found[] | null>(null);
  const [offered, setOffered] = useState<string[]>([]);
  const loadVoices = useCallback(() => api.knownVoices().then(setKnownPeople).catch(() => {}), []);
  useEffect(() => {
    api.models().then((m) => setTranscribers(m.filter((x) => x.kind === "transcriber" && x.installed))).catch(() => {});
    loadVoices();
  }, [loadVoices]);
  const llm = settings?.assistant.llm;
  const look = useCallback(async () => {
    const programs = await attempt(api.detectLlm());
    if (programs) setFound(programs);
  }, [attempt]);
  useEffect(() => { look(); }, [look]);
  useEffect(() => {
    if (!llm) return;
    const timer = window.setTimeout(() => api.llmModels(llm).then(setOffered).catch(() => setOffered([])), 400);
    return () => window.clearTimeout(timer);
  }, [llm?.url, llm?.api, llm?.key]);
  if (!settings || !llm) return null;
  const a = settings.assistant;
  const g = settings.general;
  const languages = [{ value: "", label: "Detect automatically" }, ...(about?.languages ?? []).map(([code, name]) => ({ value: code, label: name }))];
  const local = isLocalUrl(llm.url);

  return (
    <div className="page">
      <Card title="Meetings">
        <Row title="Your name" hint="What you are called in transcripts and notes.">
          <input aria-label="Your name" key={a.my_name} defaultValue={a.my_name} onBlur={(e) => change((s) => (s.assistant.my_name = e.target.value.trim() || "Me"))} />
        </Row>
        <Row title="Start with calls" hint="Start a meeting when a call app begins to use the microphone, and end it when the call is over.">
          <Toggle label="Start meetings with calls" on={a.start_with_calls} onChange={(on) => change((s) => (s.assistant.start_with_calls = on))} />
        </Row>
        <Row title="Tell speakers apart" hint="Give each voice on the other side its own name (Speaker 1, Speaker 2…). Once you rename someone, Tacet remembers their voice locally for future calls.">
          <Toggle label="Tell speakers apart" on={a.label_speakers} onChange={(on) => change((s) => (s.assistant.label_speakers = on))} />
        </Row>
        {knownPeople.length > 0 && (
          <Row
            title={`Remembered voices (${knownPeople.length})`}
            hint="Voices learned locally when you renamed speakers. Nothing leaves this computer."
          >
            <div className="voice-list">
              {knownPeople.map((p) => (
                <span key={p.name} className="speaker-chip">
                  <span className="voice-name">{p.name} <small className="quiet">({p.samples})</small></span>
                  <button
                    className="speaker-edit-btn"
                    title={`Forget ${p.name}'s voice`}
                    aria-label={`Forget ${p.name}`}
                    onClick={async () => {
                      await attempt(api.forgetKnownVoice(p.name));
                      loadVoices();
                      say(`Forgot ${p.name}'s voice.`);
                    }}
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          </Row>
        )}
        <Row title="Names and special words" hint="One on each line, spelled as it should be: people, products, terms of your trade. When a transcript holds something that sounds like one of them, Tacet writes it your way.">
          <textarea
            aria-label="Names and special words"
            rows={4}
            placeholder={"Kubernetes\nPriya Raman"}
            key={a.vocabulary.join("\n")}
            defaultValue={a.vocabulary.join("\n")}
            onBlur={(e) => {
              const words = [...new Set(e.target.value.split("\n").map((w) => w.trim()).filter(Boolean))];
              change((s) => (s.assistant.vocabulary = words));
            }}
          />
        </Row>
        <Row title="Show words while they are said">
          <Toggle label="Show words while they are said" on={a.interim} onChange={(on) => change((s) => (s.assistant.interim = on))} />
        </Row>
        <Row title="Keep the sound" hint="Keep a recording of each meeting beside its words. Tell the others before you record them; in many places the law requires it.">
          <Toggle label="Keep recordings" on={a.record_audio} onChange={(on) => change((s) => (s.assistant.record_audio = on))} />
        </Row>
        <Row title="Transcription model">
          <Select label="Transcription model" value={a.transcriber ?? ""} options={[{ value: "", label: "Best one installed" }, ...transcribers.map((m) => ({ value: m.id, label: m.name }))]} onChange={(v) => change((s) => (s.assistant.transcriber = v || null))} />
        </Row>
        <Row title="Language spoken" hint="Only for models that cannot tell by themselves.">
          <Select label="Language spoken" value={a.language ?? ""} options={languages} onChange={(v) => change((s) => (s.assistant.language = v || null))} />
        </Row>
        <Row title="Translate what the others say" hint="Shows each line of the other side in this language during the meeting. Needs a language model.">
          <Select label="Caption language" value={a.translate_captions_to ?? ""} options={[{ value: "", label: "Off" }, ...languages.slice(1)]} onChange={(v) => change((s) => (s.assistant.translate_captions_to = v || null))} />
        </Row>
        <Row title="Calendar (.ics link or file)" hint="Read-only local .ics file or private Google/Outlook/iCloud ICS URL. Shows upcoming calls and auto-names meetings — no cloud account needed.">
          <div className="inline">
            <input
              aria-label="Calendar ICS path or URL"
              placeholder="https://…/basic.ics or C:\calendar.ics"
              key={a.calendar_ics}
              defaultValue={a.calendar_ics}
              onBlur={(e) => change((s) => (s.assistant.calendar_ics = e.target.value.trim()))}
            />
            <button
              onClick={async () => {
                const picked = await attempt(api.pickCalendarFile());
                if (picked) change((s) => (s.assistant.calendar_ics = picked));
              }}
            >
              Browse…
            </button>
            {a.calendar_ics.trim() && (
              <button
                onClick={async () => {
                  const evs = await attempt(api.calendarEvents());
                  if (evs) say(`Calendar OK: ${evs.length} upcoming event${evs.length === 1 ? "" : "s"} in the next 24 hours.`);
                }}
              >
                Check
              </button>
            )}
          </div>
        </Row>
        <Row title="Meeting webhook (optional)" hint="Slack, Discord, Teams, or JSON webhook URL. Nothing is ever sent automatically — only when you click Send to webhook on a meeting.">
          <input
            aria-label="Meeting webhook URL"
            placeholder="https://hooks.slack.com/services/…"
            key={a.webhook_url}
            defaultValue={a.webhook_url}
            onBlur={(e) => change((s) => (s.assistant.webhook_url = e.target.value.trim()))}
          />
        </Row>
      </Card>

      <Card title="Notes">
        <Row title="Write notes when a meeting ends">
          <Toggle label="Write notes automatically" on={a.notes_automatically} onChange={(on) => change((s) => (s.assistant.notes_automatically = on))} />
        </Row>
        <Row title="Kind of meeting">
          <Select label="Kind of meeting" value={a.note_style} options={STYLES.map(([value, label]) => ({ value, label }))} onChange={(v) => change((s) => (s.assistant.note_style = v as NoteStyle))} />
        </Row>
        <Row title="Language of the notes">
          <Select label="Language of the notes" value={a.notes_language ?? ""} options={[{ value: "", label: "The meeting's own" }, ...languages.slice(1)]} onChange={(v) => change((s) => (s.assistant.notes_language = v || null))} />
        </Row>
        <Row title="Your wishes" hint="In your own words, for example: “Keep it short. List prices that were mentioned.”">
          <textarea aria-label="Wishes for the notes" rows={2} key={a.note_instructions} defaultValue={a.note_instructions} onBlur={(e) => change((s) => (s.assistant.note_instructions = e.target.value))} />
        </Row>
      </Card>

      <Card title="Language model" aside={<button onClick={look}>Look again</button>}>
        <p className="quiet">
          Notes, answers and translation are written by a language model that you run yourself, for example with Ollama or LM Studio. Without one, Tacet
          still makes simple notes by itself.
        </p>
        {found && found.length === 0 && <p className="warn">No language-model program is running on this computer right now.</p>}
        {found && found.length > 0 && (
          <div className="speakers">
            {found.map((f) => (
              <button key={f.url} className={`pill ${f.url === llm.url ? "ok" : ""}`} onClick={() => change((s) => { s.assistant.llm.url = f.url; s.assistant.llm.api = f.api; })}>
                {f.name} · {f.models.length} models
              </button>
            ))}
          </div>
        )}
        <Row title="Address">
          <input aria-label="Address of the language model" defaultValue={llm.url} key={llm.url} onBlur={(e) => change((s) => (s.assistant.llm.url = e.target.value.trim()))} />
        </Row>
        {!local && <p className="warn">This address is outside your local network: the words of your meetings will be sent there when notes are written.</p>}
        <Row title="Speaks">
          <Select label="Interface" value={llm.api} options={[{ value: "ollama", label: "Ollama" }, { value: "open_ai", label: "OpenAI-compatible (LM Studio, llama.cpp, …)" }]} onChange={(v) => change((s) => (s.assistant.llm.api = v as "ollama" | "open_ai"))} />
        </Row>
        <Row title="Model" hint={offered.length === 0 ? "Nothing answers at this address." : undefined}>
          <Select label="Model" value={llm.model} options={[{ value: "", label: "First one offered" }, ...[...new Set([llm.model, ...offered])].filter(Boolean).map((m) => ({ value: m, label: m }))]} onChange={(v) => change((s) => (s.assistant.llm.model = v))} />
        </Row>
        <Row title="Key" hint="Only for services that ask for one.">
          <input type="password" aria-label="Key" key={llm.key ?? ""} defaultValue={llm.key ?? ""} onBlur={(e) => change((s) => (s.assistant.llm.key = e.target.value.trim() || null))} />
        </Row>
        <Row title="Keep it off the graphics card" hint="Slower, but leaves the graphics card to your other programs (Ollama only).">
          <Toggle label="Processor only" on={llm.cpu_only} onChange={(on) => change((s) => (s.assistant.llm.cpu_only = on))} />
        </Row>
      </Card>

      <Card
        title="AI assistants (MCP)"
        aside={
          <button
            onClick={() => {
              const snippet = JSON.stringify({ mcpServers: { tacet: { command: "tacet", args: ["mcp"] } } }, null, 2);
              navigator.clipboard?.writeText(snippet).then(() => say("MCP config copied.")).catch(() => say("Could not copy to clipboard.", true));
            }}
          >
            Copy MCP config
          </button>
        }
      >
        <p className="quiet">
          Connect Claude Desktop, Cursor, Windsurf, or Antigravity to your local meeting transcripts, notes, action items, and vocabulary with <code>tacet mcp</code>.
          Everything stays 100% local on disk — no cloud account required.
        </p>
        <pre className="mcp-snippet">{JSON.stringify({ mcpServers: { tacet: { command: "tacet", args: ["mcp"] } } }, null, 2)}</pre>
      </Card>

      <Card title="Tacet">
        <Row title="Start with Windows">
          <Toggle label="Start with Windows" on={g.start_with_system} onChange={(on) => change((s) => (s.general.start_with_system = on))} />
        </Row>
        <Row title="Start in the notification area" hint="Without opening this window.">
          <Toggle label="Start hidden" on={g.start_hidden} onChange={(on) => change((s) => (s.general.start_hidden = on))} />
        </Row>
        <Row title="Switch on when Tacet starts">
          <Toggle label="Switch on at start" on={g.start_engine} onChange={(on) => change((s) => (s.general.start_engine = on))} />
        </Row>
        <Row title="Keep running when the window is closed">
          <Toggle label="Close to the notification area" on={g.close_to_tray} onChange={(on) => change((s) => (s.general.close_to_tray = on))} />
        </Row>
        <Row title="Hotkey: mute" hint="Works in every program. Empty for none.">
          <input aria-label="Hotkey for mute" key={g.mute_hotkey} defaultValue={g.mute_hotkey} onBlur={(e) => change((s) => (s.general.mute_hotkey = e.target.value.trim()))} />
        </Row>
        <Row title="Hotkey: noise cancellation">
          <input aria-label="Hotkey for noise cancellation" key={g.toggle_hotkey} defaultValue={g.toggle_hotkey} onBlur={(e) => change((s) => (s.general.toggle_hotkey = e.target.value.trim()))} />
        </Row>
        <Row title="Hotkey: pin moment" hint="Pins the current timestamp during a live meeting from any app. Empty for none.">
          <input aria-label="Hotkey for pin moment" key={g.pin_hotkey} defaultValue={g.pin_hotkey} onBlur={(e) => change((s) => (s.general.pin_hotkey = e.target.value.trim()))} />
        </Row>
        <Row title="Appearance">
          <Select label="Appearance" value={g.theme} options={[{ value: "system", label: "As the system" }, { value: "light", label: "Light" }, { value: "dark", label: "Dark" }]} onChange={(v) => change((s) => (s.general.theme = v as "system" | "light" | "dark"))} />
        </Row>
        <Row title="Where things are kept" hint={about?.data_folder}>
          <span className="inline">
            <button onClick={() => attempt(api.openPlace("meetings"))}>Meetings</button>
            <button onClick={() => attempt(api.openPlace("models"))}>Models</button>
          </span>
        </Row>
        <p className="quiet small card-foot">Tacet {about?.version} · free and open source · <button className="link" onClick={() => say("Tacet sends nothing anywhere. The only connections it makes are the model downloads you start, and the language model you point it at.")}>What leaves this computer?</button></p>
      </Card>
    </div>
  );
}
