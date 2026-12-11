// The interpreter: Tacet speaks for you in a call, in another language or a clearer voice.
// Also manages the Personal Voice Profile shared by VoxLock Voice Isolation and Pocket TTS.

import { useEffect, useRef, useState } from "react";
import { api, type ModelStatus, type VoiceInfo, type VoiceSample } from "../api";
import { useEvents, useTacet } from "../store";
import { Card, Progress, Row, Select, Slider, Toggle } from "../ui";

/** The voice model that speaks in a voice modelled on the user's own. */
const OWN_VOICE = "pocket-tts";

const SAMPLE: Record<string, string> = {
  en: "Hello, this is how I will sound in your call.",
  es: "Hola, así es como sonaré en tu llamada.",
  fr: "Bonjour, voici comment je parlerai pendant votre appel.",
  de: "Hallo, so werde ich in deinem Anruf klingen.",
  pt: "Olá, é assim que vou soar na sua chamada.",
  it: "Ciao, ecco come suonerò nella tua chiamata.",
};

/** Recording a Personal Voice Profile, used by VoxLock Voice Isolation and Pocket TTS. */
function OwnVoice({ running, english, chosen, choose }: { running: boolean; english: boolean; chosen: boolean; choose: (on: boolean) => void }) {
  const { attempt, state } = useTacet();
  const [pocketInstalled, setPocketInstalled] = useState<boolean | null>(null);
  const [voxlockInstalled, setVoxlockInstalled] = useState(false);
  const [sample, setSample] = useState<VoiceSample | null>(null);
  const [sentences, setSentences] = useState<string[] | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const jobRef = useRef<number | null>(null);
  const [done, setDone] = useState(0);
  const [stage, setStage] = useState("");
  const [failure, setFailure] = useState<string | null>(null);

  const load = () => {
    api.models()
      .then((all) => {
        setPocketInstalled(all.some((m) => m.id === OWN_VOICE && m.installed));
        setVoxlockInstalled(all.some((m) => m.id === "voxlock-int8" && m.installed));
      })
      .catch(() => setPocketInstalled(false));
    api.voiceSample().then(setSample).catch(() => setSample(null));
  };
  useEffect(load, []);
  useEvents((event) => {
    if (event.kind === "models") load();
    const active = jobRef.current;
    if (active !== null && event.kind === "job" && event.job.job === active) {
      setDone(event.job.done);
      setStage(event.job.stage);
    }
    if (active !== null && event.kind === "job_done" && event.job.job === active) {
      jobRef.current = null;
      setJob(null);
      setSentences(null);
      setFailure(event.error);
      load();
    }
  });
  const prepare = async () => {
    setFailure(null);
    const text = await attempt(api.voiceSampleText());
    if (text) setSentences(text);
  };
  const record = async () => {
    setDone(0);
    setStage("");
    const started = await attempt(api.recordVoiceSample());
    if (started !== undefined) {
      jobRef.current = started;
      setJob(started);
    }
  };
  const remove = async () => {
    await attempt(api.deleteVoiceSample());
    choose(false);
    load();
  };
  const engineOn = state?.engine_running ?? false;
  const readyForPocket = pocketInstalled === true && sample !== null;

  return (
    <Card
      title="Personal Voice Profile"
      aside={
        pocketInstalled ? (
          <Toggle label="Speak in a voice modelled on mine" on={chosen} disabled={running || !readyForPocket || !english} onChange={choose} />
        ) : undefined
      }
    >
      <p className="quiet">
        Record a short live sample of your voice. Tacet uses it to lock{" "}
        <b>VoxLock Background Voice Cancellation</b> onto your voice from frame 1{pocketInstalled ? " and to speak in a voice modelled on yours (English only)" : ""}.
      </p>
      {voxlockInstalled && sample && <p className="quiet small">Active for VoxLock Voice Isolation on the Sound page.</p>}
      {pocketInstalled === false && <p className="quiet small">Install “Pocket TTS” (98 MB) on the Models page to also speak in a voice modelled on yours.</p>}
      {pocketInstalled && !english && <p className="quiet small">Choose English as the language to use Pocket TTS.</p>}
      {sentences === null && sample && (
        <div className="job-line">
          <span>Profile of {sample.seconds.toFixed(0)} s, recorded {new Date(sample.recorded * 1000).toLocaleDateString()}.</span>
          <button onClick={prepare} disabled={running}>Record again</button>
          <button className="danger" onClick={remove} disabled={running}>Delete</button>
        </div>
      )}
      {sentences === null && !sample && <button onClick={prepare}>Record my voice profile</button>}
      {sentences !== null && (
        <div className="own-voice">
          <p>
            {job === null
              ? "Press the button, then read these sentences aloud at your normal pace. Recording stops by itself when you have finished."
              : stage === "recording"
                ? "Recording. Read the sentences now."
                : stage === "checking"
                  ? "Checking what was read…"
                  : "Getting ready. Wait a moment before you read…"}
          </p>
          <ol>{sentences.map((s) => <li key={s}>{s}</li>)}</ol>
          {job !== null && <Progress done={done} label="Recording a sample of your voice" />}
          {job === null && (
            <div className="job-line">
              <button className="primary" onClick={record} disabled={!engineOn}>Start recording</button>
              <button onClick={() => setSentences(null)}>Cancel</button>
              {!engineOn && <span className="quiet">Switch Tacet on first (Sound page).</span>}
            </div>
          )}
          <p className="quiet small">Record only your own voice. Tacet verifies that these sentences are read aloud live; a recording of someone else cannot be used.</p>
        </div>
      )}
      {failure && <p className="warn">{failure}</p>}
    </Card>
  );
}

export function Interpreter() {
  const { settings, state, change, attempt, about, interpreterLog, clearInterpreterLog } = useTacet();
  const [voices, setVoices] = useState<VoiceInfo[] | null>(null);
  const [voiceModels, setVoiceModels] = useState<ModelStatus[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const to = settings?.interpreter.to ?? "en";

  const voiceModel = settings?.interpreter.voice_model ?? null;
  useEffect(() => {
    api.models().then((all) => setVoiceModels(all.filter((m) => m.kind === "voice" && m.installed))).catch(() => {});
  }, []);
  useEvents((event) => {
    if (event.kind === "models") {
      api.models().then((all) => setVoiceModels(all.filter((m) => m.kind === "voice" && m.installed))).catch(() => {});
    }
  });
  useEffect(() => {
    setVoices(null);
    setProblem(null);
    api.voices(to).then(setVoices).catch((e) => { setVoices([]); setProblem(String(e)); });
  }, [to, voiceModel]);

  if (!settings) return null;
  const options = settings.interpreter;
  const running = state?.interpreter_running ?? false;
  const cable = state?.engine?.virtual_microphone?.source.name;
  const languages = (about?.languages ?? []).map(([code, name]) => ({ value: code, label: name }));
  const isPocket = options.voice_model === OWN_VOICE;

  const toggle = async () => {
    setBusy(true);
    await attempt(api.setInterpreter(!running));
    setBusy(false);
  };
  const listen = async () => {
    const path = await attempt(api.previewVoice(to, options.voice, options.speed, SAMPLE[to.split("-")[0]] ?? SAMPLE.en));
    if (path) setPreview(api.fileUrl(path));
  };

  return (
    <div className="page">
      <Card className={`live-start ${running ? "active" : ""}`}>
        <div>
          <h2>{running ? "Tacet is speaking for you" : "Let Tacet speak for you"}</h2>
          <p className="quiet">
            {options.translate
              ? "You talk in your own language. After each sentence the other side hears it in theirs, in a synthetic voice. Your own voice is held back meanwhile."
              : "The other side hears your own words in a clear synthetic voice instead of yours: for a strong accent, a bad microphone, or a voice that needs rest."}
            {" "}Expect a pause of a few seconds after each sentence, like with a human interpreter.
          </p>
          {running && !cable && <p className="warn">No virtual microphone was found, so nobody can hear the interpreter yet. See the Sound page.</p>}
          {running && state && state.interpreter_waiting > 0.2 && <p className="quiet">Speaking… {state.interpreter_waiting.toFixed(0)} s to go.</p>}
        </div>
        <button className={running ? "danger" : "primary"} disabled={busy || (!running && !!problem)} onClick={toggle}>{busy ? "One moment…" : running ? "Stop" : "Start"}</button>
      </Card>

      {problem && <Card className="notice"><p>{problem}</p><p className="quiet">Voices are installed on the Models page.</p></Card>}

      <div className="columns">
        <Card title="How">
          <Row title="Translate" hint="Off: your own words are spoken again in the other voice, without translation and without a language model.">
            <Toggle label="Translate" on={options.translate} disabled={running} onChange={(on) => change((s) => (s.interpreter.translate = on))} />
          </Row>
          <Row title={options.translate ? "The other side hears" : "Language you speak"}>
            <Select label="Language to speak" value={to} options={languages} onChange={(v) => !running && change((s) => {
              s.interpreter.to = v;
              s.interpreter.voice = null;
              if (!v.startsWith("en") && s.interpreter.voice_model === OWN_VOICE) s.interpreter.voice_model = null;
            })} />
          </Row>
          {options.translate && (
            <Row title="You speak" hint="Needed only when Tacet guesses your language wrong.">
              <Select label="Language you speak" value={options.from ?? ""} options={[{ value: "", label: "Auto-detect" }, ...languages]} onChange={(v) => !running && change((s) => (s.interpreter.from = v || null))} />
            </Row>
          )}
          {voiceModels.length > 1 && (
            <Row title="Voice engine" hint="Choose Kokoro for natural English/Chinese voices, or Supertonic for 31 languages.">
              <Select
                label="Voice engine"
                value={options.voice_model ?? ""}
                options={[
                  { value: "", label: "Automatic" },
                  ...voiceModels.map((m) => ({ value: m.id, label: m.name })),
                ]}
                onChange={(v) => !running && change((s) => {
                  s.interpreter.voice_model = v || null;
                  s.interpreter.voice = null;
                })}
              />
            </Row>
          )}
          <Row title="Voice">
            <Select
              label="Voice"
              value={options.voice === null ? "" : String(options.voice)}
              options={[{ value: "", label: "Automatic" }, ...(voices ?? []).map((v) => ({ value: String(v.id), label: v.description ? `${v.name} (${v.description})` : v.name }))]}
              onChange={(v) => !running && change((s) => (s.interpreter.voice = v === "" ? null : Number(v)))}
            />
          </Row>
          <Row title="Pace" hint={isPocket ? "Pocket TTS always speaks at the natural pace of your recorded sample." : undefined}>
            <Slider
              label="Speaking pace"
              min={0.7}
              max={1.5}
              step={0.05}
              value={isPocket ? 1.0 : options.speed}
              unit="×"
              onChange={(v) => !running && !isPocket && change((s) => (s.interpreter.speed = v))}
            />
          </Row>
          <div className="job-line">
            <button onClick={listen} disabled={!!problem}>Hear this voice</button>
            {preview && <audio controls autoPlay src={preview} />}
          </div>
          {running && <p className="quiet small">Stop the interpreter to change these.</p>}
        </Card>

        <div>
          <OwnVoice
            running={running}
            english={to.startsWith("en")}
            chosen={isPocket}
            choose={(on) => !running && change((s) => { s.interpreter.voice_model = on ? OWN_VOICE : null; s.interpreter.voice = null; })}
          />

          <Card
            title="What was said for you"
            aside={interpreterLog.length > 0 ? <button className="link" onClick={clearInterpreterLog}>Clear</button> : undefined}
          >
            {interpreterLog.length === 0 && <p className="quiet">Nothing yet.</p>}
            <div className="transcript">
              {interpreterLog.map((e, i) =>
                e.kind === "spoken" ? (
                  <p key={i}><b>You</b> {e.original}<span className="translation">{e.spoken} <small>({e.took.toFixed(1)} s)</small></span></p>
                ) : (
                  <p key={i} className="warn">{e.message}</p>
                ),
              )}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
