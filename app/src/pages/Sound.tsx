// The sound: what Tacet does to the microphone and to what is heard, and how well.

import { useEffect, useRef, useState } from "react";
import {
  api,
  clock,
  type DeviceInfo,
  type DeviceSelector,
  type JobInfo,
  type ModelStatus,
  type NoiseModel,
  type Pipeline,
  type PipelinePreset,
  type RouteStatus,
  type VoiceSample,
} from "../api";
import { useEvents, useTacet } from "../store";
import { Card, Meter, Progress, Row, Select, Slider, Toggle } from "../ui";

const selectorValue = (s: DeviceSelector | null): string => (!s ? "" : s.by === "id" ? `id:${s.value}` : s.by === "name" ? `name:${s.value}` : s.by);
const selectorFrom = (value: string): DeviceSelector =>
  value.startsWith("id:") ? { by: "id", value: value.slice(3) } : value.startsWith("name:") ? { by: "name", value: value.slice(5) } : value === "communications" ? { by: "communications" } : { by: "default" };

function deviceOptions(devices: DeviceInfo[], direction: "capture" | "render", selected: string, systemChoice = true) {
  const options = systemChoice ? [{ value: "default", label: "System default" }, { value: "communications", label: "System default for calls" }] : [];
  for (const d of devices.filter((d) => d.direction === direction)) options.push({ value: `id:${d.id}`, label: d.name });
  const isDevice = selected.startsWith("id:") || selected.startsWith("name:");
  if (isDevice && !options.some((o) => o.value === selected)) options.push({ value: selected, label: selected.startsWith("name:") ? selected.slice(5) : "A device that is not connected" });
  return options;
}

const PRESETS: { id: PipelinePreset; label: string; hint: string }[] = [
  { id: "balanced", label: "Balanced", hint: "DPDFNet2 48kHz HR for clean everyday calls." },
  { id: "noisy_office", label: "Noisy Office", hint: "Adds background voice removal, pause gate, and auto volume." },
  { id: "echoey_room", label: "Echoey Room", hint: "Hybrid neural echo cancellation and room-echo removal." },
  { id: "studio_voice", label: "Studio Voice", hint: "Broadcast clarity EQ, de-esser, vocal compressor, and auto volume." },
  { id: "low_latency", label: "Low Latency", hint: "30 ms DeepFilterNet3 mode for gaming or older laptops." },
];

function activePreset(p: Pipeline): PipelinePreset | null {
  if (p.noise_model === "deep_filter_net3" && !p.voice_focus && !p.echo_cancellation && !p.dereverb && !p.studio_voice && !p.noise_gate) return "low_latency";
  if (p.studio_voice && p.noise_gate && p.auto_gain && !p.voice_focus && !p.echo_cancellation && !p.dereverb) return "studio_voice";
  if (p.echo_cancellation && p.dereverb && p.auto_gain && !p.voice_focus && !p.studio_voice) return "echoey_room";
  if (p.voice_focus && p.noise_gate && p.auto_gain && !p.echo_cancellation && !p.dereverb && !p.studio_voice) return "noisy_office";
  if (p.noise_cancellation && !p.voice_focus && !p.echo_cancellation && !p.dereverb && !p.studio_voice && !p.noise_gate && !p.auto_gain) return "balanced";
  return null;
}

interface LevelPoint {
  inDb: number;
  outDb: number;
  speech: boolean;
}

const HISTORY_LEN = 60;
const normLevel = (db: number) => Math.max(0, Math.min(1, (db + 72) / 72));
const formatDb = (db: number) => (db <= -68 ? "−∞" : `${Math.round(db)} dB`);

/** Real-time 12-second SVG sparkline comparing Raw Input vs Cleaned Output levels. */
function NoiseGraph({ points, reductionDb }: { points: LevelPoint[]; reductionDb?: number }) {
  if (points.length < 2) return null;
  const w = 320;
  const h = 52;
  const x = (i: number) => (i / (HISTORY_LEN - 1)) * w;
  const y = (db: number) => h - 4 - normLevel(db) * (h - 8);
  const start = HISTORY_LEN - points.length;
  const inPts = points.map((p, i) => `${x(start + i).toFixed(1)},${y(p.inDb).toFixed(1)}`);
  const outPts = points.map((p, i) => `${x(start + i).toFixed(1)},${y(p.outDb).toFixed(1)}`);
  const area = `${inPts.join(" ")} ${[...outPts].reverse().join(" ")}`;
  const cut = Math.max(0, Math.round(reductionDb ?? 0));
  return (
    <div className="spark-wrap" aria-label="Live input versus cleaned microphone level">
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="spark">
        <line x1={0} y1={14} x2={w} y2={14} className="spark-grid" />
        <line x1={0} y1={34} x2={w} y2={34} className="spark-grid" />
        <polygon points={area} className="spark-diff" />
        <polyline points={inPts.join(" ")} className="spark-in" />
        <polyline points={outPts.join(" ")} className="spark-out" />
      </svg>
      <div className="spark-legend">
        <span><i className="swatch-in" /> Raw mic</span>
        <span><i className="swatch-out" /> Cleaned</span>
        <span><i className="swatch-diff" /> Noise removed</span>
        {cut >= 2 && <span className="spark-badge">−{cut} dB</span>}
      </div>
    </div>
  );
}

interface MicCoachProps {
  muted: boolean;
  autoGain: boolean;
  noiseCancellation: boolean;
  onEnableAutoGain: () => void;
  onEnableNoiseCancellation: () => void;
}

function RouteLine({ status, history, coach }: { status: RouteStatus | undefined; history?: LevelPoint[]; coach?: MicCoachProps }) {
  if (!status || status.state === "off") return <p className="quiet">Off.</p>;
  if (status.state !== "running") return <p className={status.state === "error" ? "warn" : "quiet"}>{status.message ?? "Starting…"}</p>;

  let tip: { text: string; action: string; onClick: () => void } | null = null;
  if (coach && !coach.muted && !status.clipping && history && history.length >= 8) {
    const speechPts = history.filter((p) => p.speech && p.outDb > -75);
    const pausePts = history.filter((p) => !p.speech && p.inDb > -85);
    if (!coach.autoGain && speechPts.length >= 6) {
      const avgSpeech = speechPts.reduce((sum, p) => sum + p.outDb, 0) / speechPts.length;
      if (avgSpeech < -40) {
        tip = {
          text: `Your voice is quiet (${Math.round(avgSpeech)} dBFS) — move closer to the mic or turn on Even volume.`,
          action: "Turn on Even volume",
          onClick: coach.onEnableAutoGain,
        };
      }
    }
    if (!tip && !coach.noiseCancellation && pausePts.length >= 8) {
      const avgNoise = pausePts.reduce((sum, p) => sum + p.inDb, 0) / pausePts.length;
      if (avgNoise > -38) {
        tip = {
          text: `Background noise detected (${Math.round(avgNoise)} dBFS) — switch on Noise cancellation for a cleaner call.`,
          action: "Turn on NC",
          onClick: coach.onEnableNoiseCancellation,
        };
      }
    }
  }

  return (
    <>
      <div className="meters">
        <span>In</span>
        <Meter db={status.input_level_db} peak={status.input_peak_db} label="Input level" />
        <span className="meter-db">{formatDb(status.input_level_db)}</span>
        <span>Out</span>
        <Meter db={status.output_level_db} peak={status.output_peak_db} label="Output level" />
        <span className="meter-db">{formatDb(status.output_level_db)}</span>
      </div>
      {history && history.length >= 2 && <NoiseGraph points={history} reductionDb={status.reduction_db} />}
      {status.clipping && <p className="warn">Microphone input is clipping — lower your input volume slightly in Windows Sound settings.</p>}
      {tip && (
        <div className="coach-tip" role="status">
          <span>{tip.text}</span>
          <button className="mini-btn active" onClick={tip.onClick}>{tip.action}</button>
        </div>
      )}
      {status.message && <p className="warn">{status.message}</p>}
    </>
  );
}

/** Inline Personal Voice Profile enrollment right inside Background Voices on the Sound page. */
function InlineVoiceProfile({
  running,
  sample,
  onUpdated,
}: {
  running: boolean;
  sample: VoiceSample | null;
  onUpdated: () => void;
}) {
  const { attempt } = useTacet();
  const [sentences, setSentences] = useState<string[] | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const jobRef = useRef<number | null>(null);
  const [done, setDone] = useState(0);
  const [stage, setStage] = useState("");
  const [failure, setFailure] = useState<string | null>(null);

  useEvents((event) => {
    const active = jobRef.current;
    if (active === null) return;
    if (event.kind === "job" && event.job.job === active) {
      setDone(event.job.done);
      setStage(event.job.stage);
    }
    if (event.kind === "job_done" && event.job.job === active) {
      jobRef.current = null;
      setJob(null);
      setSentences(null);
      setFailure(event.error);
      onUpdated();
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
    onUpdated();
  };

  return (
    <div className="inline-enroll">
      {sentences === null ? (
        <div className="job-line">
          <span className="quiet small">
            {sample
              ? `Personal Voice Profile active (${sample.seconds.toFixed(0)} s) — VoxLock locks onto you from frame 1.`
              : "No Personal Voice Profile yet — VoxLock auto-locks in 3 s, or record your voice for instant lock."}
          </span>
          <span className="inline">
            <button onClick={prepare}>{sample ? "Re-record profile" : "Create Voice Profile"}</button>
            {sample && <button className="link small" onClick={remove}>Delete</button>}
          </span>
        </div>
      ) : (
        <div className="own-voice">
          <p className="small">
            {job === null
              ? "Press Start recording, then read these sentences aloud at your normal pace:"
              : stage === "recording"
                ? "Recording — read the sentences now."
                : stage === "checking"
                  ? "Verifying your voice sample…"
                  : "Preparing microphone…"}
          </p>
          <ol>{sentences.map((s) => <li key={s}>{s}</li>)}</ol>
          {job !== null && <Progress done={done} label="Recording voice profile" />}
          {job === null && (
            <div className="job-line">
              <button className="primary" onClick={record} disabled={!running}>Start recording</button>
              <button onClick={() => setSentences(null)}>Cancel</button>
              {!running && <span className="quiet small">Switch Tacet on first.</span>}
            </div>
          )}
        </div>
      )}
      {failure && <p className="warn">{failure}</p>}
    </div>
  );
}

function PipelineControls({
  pipeline,
  edit,
  speaker,
  running,
  status,
  hasDpdf8,
  hasVoxLock,
  voiceSample,
  modelJob,
  onInstallModel,
  onVoiceUpdated,
}: {
  pipeline: Pipeline;
  edit: (change: (p: Pipeline) => void) => void;
  speaker?: boolean;
  running: boolean;
  status?: RouteStatus;
  hasDpdf8: boolean;
  hasVoxLock: boolean;
  voiceSample: VoiceSample | null;
  modelJob?: JobInfo;
  onInstallModel: (id: string) => void;
  onVoiceUpdated: () => void;
}) {
  const modelOptions: { value: NoiseModel; label: string }[] = [
    { value: "dpdf_net2", label: "DPDFNet2 48kHz HR" },
    { value: "dpdf_net8", label: hasDpdf8 ? "DPDFNet8 48kHz Ultra" : "DPDFNet8 Ultra (14 MB)" },
    { value: "deep_filter_net3", label: "DeepFilterNet3 (30 ms)" },
  ];

  const isolatorBadge = !speaker
    ? status?.voice_isolator ?? (hasVoxLock ? (voiceSample ? "VoxLock · Personal Voice Profile" : "VoxLock · Auto-Lock") : "Built-in Hush")
    : "Built-in Hush";

  return (
    <>
      <Row title="Noise cancellation" hint={speaker ? "Removes noise from what the others send." : "Removes keyboard, fans, traffic, dogs and other noise around you."}>
        <Toggle on={pipeline.noise_cancellation} onChange={(on) => edit((p) => (p.noise_cancellation = on))} label="Noise cancellation" />
      </Row>
      {pipeline.noise_cancellation && (
        <>
          <Row
            title="Noise engine"
            hint={
              pipeline.noise_model === "dpdf_net8" && !hasDpdf8
                ? "Using DPDFNet2 until DPDFNet8 Ultra (14 MB) is installed."
                : "DPDFNet2 gives full-band 48 kHz clarity; DeepFilterNet3 uses minimal CPU and 30 ms delay."
            }
          >
            <Select
              label="Noise cancellation engine"
              value={pipeline.noise_model}
              options={modelOptions}
              onChange={(v) => edit((p) => (p.noise_model = v as NoiseModel))}
            />
          </Row>
          {pipeline.noise_model === "dpdf_net8" && !hasDpdf8 && (
            <div className="inline-enroll">
              {modelJob && modelJob.target.includes("dpdfnet8") ? (
                <>
                  <div className="job-line"><span className="small">Installing DPDFNet8 Ultra: {modelJob.stage}</span></div>
                  <Progress done={modelJob.done} label="Installing DPDFNet8 Ultra" />
                </>
              ) : (
                <div className="job-line">
                  <span className="quiet small">Install the 14 MB DPDFNet8 Ultra model for maximum noise removal in loud rooms.</span>
                  <button className="primary" disabled={!!modelJob} onClick={() => onInstallModel("dpdfnet8-48khz-hr")}>Install DPDFNet8</button>
                </div>
              )}
            </div>
          )}
          <Row title="How much" hint="How far noise is turned down. 100 removes it completely; less keeps some natural room ambience.">
            <Slider value={pipeline.noise_attenuation_db} min={6} max={100} step={1} unit=" dB" label="Noise reduction limit" onChange={(v) => edit((p) => (p.noise_attenuation_db = v))} />
          </Row>
        </>
      )}

      <Row
        title={
          <>
            Background voices
            {pipeline.voice_focus && <span className="pill ok">{isolatorBadge}</span>}
          </>
        }
        hint={
          speaker
            ? "Keeps the main talker and removes people talking behind them."
            : hasVoxLock
              ? "Powered by VoxLock neural voice isolation (40 dB background talker rejection)."
              : "Keeps your voice and removes nearby talkers. Upgrade to VoxLock (72 MB) for studio-grade isolation."
        }
      >
        <Toggle on={pipeline.voice_focus} onChange={(on) => edit((p) => (p.voice_focus = on))} label="Background voice cancellation" />
      </Row>
      {pipeline.voice_focus && (
        <>
          <Row title="Voice isolation strength" hint="Higher removes more nearby speech; lower blends gently.">
            <Slider
              value={Math.round(pipeline.voice_focus_strength * 100)}
              min={20}
              max={100}
              step={5}
              unit="%"
              label="Voice isolation strength"
              onChange={(v) => edit((p) => (p.voice_focus_strength = v / 100))}
            />
          </Row>
          {!speaker && !hasVoxLock && (
            <div className="inline-enroll">
              {modelJob && modelJob.target.includes("voxlock") ? (
                <>
                  <div className="job-line"><span className="small">Installing VoxLock: {modelJob.stage}</span></div>
                  <Progress done={modelJob.done} label="Installing VoxLock" />
                </>
              ) : (
                <div className="job-line">
                  <span className="quiet small">Upgrade to VoxLock (72 MB, Apache-2.0) for target-speaker locking and 40 dB rejection of nearby talkers.</span>
                  <button className="primary" disabled={!!modelJob} onClick={() => onInstallModel("voxlock-int8")}>Install VoxLock</button>
                </div>
              )}
            </div>
          )}
          {!speaker && hasVoxLock && (
            <InlineVoiceProfile running={running} sample={voiceSample} onUpdated={onVoiceUpdated} />
          )}
        </>
      )}

      <Row
        title={speaker ? "Voice clarity (Studio)" : "Studio Voice"}
        hint={
          speaker
            ? "Broadcast clarity EQ, dynamic de-esser, and vocal compressor to make quiet or muddy colleagues clear."
            : "Zero-latency broadcast clarity EQ, dynamic de-esser, and smooth vocal compressor."
        }
      >
        <Toggle on={pipeline.studio_voice} onChange={(on) => edit((p) => (p.studio_voice = on))} label={speaker ? "Speaker voice clarity" : "Studio Voice"} />
      </Row>
      {pipeline.studio_voice && (
        <Row title="Studio intensity" hint="How strongly broadcast vocal shaping is blended in.">
          <Slider
            value={Math.round(pipeline.studio_voice_strength * 100)}
            min={10}
            max={100}
            step={5}
            unit="%"
            label="Studio Voice intensity"
            onChange={(v) => edit((p) => (p.studio_voice_strength = v / 100))}
          />
        </Row>
      )}
      {!speaker && (
        <Row title="Pause noise gate" hint="Gently ducks residual room sound between sentences without clipping word onsets.">
          <Toggle on={pipeline.noise_gate} onChange={(on) => edit((p) => (p.noise_gate = on))} label="Pause noise gate" />
        </Row>
      )}

      <Row title="Room echo" hint="Removes reverberation so a voice in a bare or large room sounds close and dry.">
        <Toggle on={pipeline.dereverb} onChange={(on) => edit((p) => (p.dereverb = on))} label="Room echo removal" />
      </Row>
      {pipeline.dereverb && (
        <Row title="Room echo strength">
          <Slider
            value={Math.round(pipeline.dereverb_strength * 100)}
            min={20}
            max={100}
            step={5}
            unit="%"
            label="Room echo removal strength"
            onChange={(v) => edit((p) => (p.dereverb_strength = v / 100))}
          />
        </Row>
      )}

      {!speaker && (
        <>
          <Row
            title={
              <>
                Echo cancellation
                {pipeline.echo_cancellation && status?.echo?.delay_ms != null && (
                  <span className="pill ok">
                    {status.echo.delay_ms} ms
                    {status.echo.echo_return_loss_enhancement_db != null ? ` · ${status.echo.echo_return_loss_enhancement_db.toFixed(0)} dB` : ""}
                  </span>
                )}
              </>
            }
            hint="Stops your loudspeakers from feeding back into your microphone. Not needed with headphones."
          >
            <Toggle on={pipeline.echo_cancellation} onChange={(on) => edit((p) => (p.echo_cancellation = on))} label="Acoustic echo cancellation" />
          </Row>
          {pipeline.echo_cancellation && (
            <Row title="Neural double-talk AEC" hint="Pairs AEC3's linear filter with DTLN-aec so your voice stays clear even while both sides speak at once (+35 ms).">
              <Toggle on={pipeline.neural_echo} onChange={(on) => edit((p) => (p.neural_echo = on))} label="Neural double-talk echo cancellation" />
            </Row>
          )}
        </>
      )}

      <Row title="Even volume" hint="Brings quiet and loud speech to a consistent call level.">
        <Toggle on={pipeline.auto_gain} onChange={(on) => edit((p) => (p.auto_gain = on))} label="Automatic volume" />
      </Row>
      {pipeline.auto_gain && (
        <Row title="Target loudness" hint="Recommended: -20 dBFS for calls, -18 dBFS for broadcast.">
          <Slider
            value={Math.round(pipeline.target_level_db)}
            min={-28}
            max={-12}
            step={1}
            unit=" dBFS"
            label="Target loudness"
            onChange={(v) => edit((p) => (p.target_level_db = v))}
          />
        </Row>
      )}

      <details className="advanced">
        <summary>Advanced audio controls</summary>
        <Row title="Output gain" hint="Fixed boost or trim applied after noise cancellation.">
          <Slider
            value={Math.round(pipeline.output_gain_db)}
            min={-12}
            max={18}
            step={1}
            unit=" dB"
            label="Output gain"
            onChange={(v) => edit((p) => (p.output_gain_db = v))}
          />
        </Row>
        <Row title="Sub-bass rumble filter" hint="Cuts DC offset, wind pops, and desk thumps before neural processing without smearing vocal phase.">
          <Toggle on={pipeline.high_pass} onChange={(on) => edit((p) => (p.high_pass = on))} label="Sub-bass rumble filter" />
        </Row>
        <Row title="Soft-knee limiter" hint="Prevents digital clipping on sudden loud peaks.">
          <Toggle on={pipeline.limiter} onChange={(on) => edit((p) => (p.limiter = on))} label="Output limiter" />
        </Row>
      </details>
    </>
  );
}

/** Synced A/B Before/After recorder (both tracks play locked in time for instant comparison). */
function TestRecorder({ running }: { running: boolean }) {
  const { attempt } = useTacet();
  const [job, setJob] = useState<number | null>(null);
  const jobRef = useRef<number | null>(null);
  const [done, setDone] = useState(0);
  const [files, setFiles] = useState<{ original: string; cleaned: string; original_db: number; cleaned_db: number } | null>(null);
  const [mode, setMode] = useState<"cleaned" | "original">("cleaned");
  const [playing, setPlaying] = useState(false);
  const [pos, setPos] = useState(0);
  const [duration, setDuration] = useState(6);
  const origAudio = useRef<HTMLAudioElement>(null);
  const cleanAudio = useRef<HTMLAudioElement>(null);

  useEvents((event) => {
    const active = jobRef.current;
    if (active === null) return;
    if (event.kind === "job" && event.job.job === active) setDone(event.job.done);
    if (event.kind === "job_done" && event.job.job === active) {
      jobRef.current = null;
      setJob(null);
      if (!event.error) {
        setMode("cleaned");
        setPlaying(false);
        setPos(0);
        setFiles({ ...event.result, original: api.fileUrl(event.result.original), cleaned: api.fileUrl(event.result.cleaned) });
      }
    }
  });

  useEffect(() => {
    if (origAudio.current) origAudio.current.muted = mode !== "original";
    if (cleanAudio.current) cleanAudio.current.muted = mode !== "cleaned";
  }, [mode, files]);

  const record = async () => {
    setFiles(null);
    setDone(0);
    setPlaying(false);
    const started = await attempt(api.recordTest(6));
    if (started !== undefined) {
      jobRef.current = started;
      setJob(started);
    }
  };

  const togglePlay = async () => {
    const a = origAudio.current;
    const b = cleanAudio.current;
    if (!a || !b) return;
    if (playing) {
      a.pause();
      b.pause();
      setPlaying(false);
    } else {
      if (a.ended || b.ended) {
        a.currentTime = 0;
        b.currentTime = 0;
      } else {
        b.currentTime = a.currentTime;
      }
      a.muted = mode !== "original";
      b.muted = mode !== "cleaned";
      await Promise.all([a.play().catch(() => {}), b.play().catch(() => {})]);
      setPlaying(true);
    }
  };

  const seek = (t: number) => {
    if (origAudio.current) origAudio.current.currentTime = t;
    if (cleanAudio.current) cleanAudio.current.currentTime = t;
    setPos(t);
  };

  const deltaDb = files ? Math.max(0, files.original_db - files.cleaned_db) : 0;

  return (
    <Card
      className="ab-card"
      title={
        <>
          <svg className="card-icon" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M4 12v3a8 8 0 0 1 16 0v-3M4 15a2 2 0 0 0 2 2h1v-5H6a2 2 0 0 0-2 2zM20 15a2 2 0 0 1-2 2h-1v-5h1a2 2 0 0 1 2 2z" />
          </svg>
          Hear the difference
        </>
      }
      aside={<button className={!files ? "primary" : ""} onClick={record} disabled={!running || job !== null}>{job !== null ? "Recording…" : "Record 6 seconds"}</button>}
    >
      {job !== null && <Progress done={done} label="Recording" />}
      {!files && job === null && <p className="quiet">Make some noise and talk. Tacet records your microphone before and after so you can flip live between Original and Cleaned.</p>}
      {files && (
        <div className="ab-player">
          <audio
            ref={origAudio}
            src={files.original}
            onLoadedMetadata={(e) => setDuration((e.target as HTMLAudioElement).duration || 6)}
            onTimeUpdate={(e) => setPos((e.target as HTMLAudioElement).currentTime)}
            onEnded={() => setPlaying(false)}
          />
          <audio ref={cleanAudio} src={files.cleaned} />
          <div className="ab-controls">
            <button className="primary" onClick={togglePlay}>{playing ? "Pause" : "Play"}</button>
            <div className="tabs" role="tablist" aria-label="Compare before and after">
              <button role="tab" aria-selected={mode === "original"} onClick={() => setMode("original")}>
                Before <small>{files.original_db.toFixed(0)} dB</small>
              </button>
              <button role="tab" aria-selected={mode === "cleaned"} onClick={() => setMode("cleaned")}>
                After <small>{files.cleaned_db.toFixed(0)} dB</small>
              </button>
            </div>
            {deltaDb >= 1 && <span className="pill ok">−{deltaDb.toFixed(0)} dB noise</span>}
          </div>
          <div className="ab-scrub">
            <input
              type="range"
              aria-label="Playback position"
              min={0}
              max={duration}
              step={0.05}
              value={Math.min(pos, duration)}
              onChange={(e) => seek(Number(e.target.value))}
            />
            <span className="quiet small">{pos.toFixed(1)}s / {duration.toFixed(1)}s</span>
          </div>
        </div>
      )}
    </Card>
  );
}

export function Sound() {
  const { settings, state, change, attempt, say } = useTacet();
  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [cable, setCable] = useState<string | null | undefined>(undefined);
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [voiceSample, setVoiceSample] = useState<VoiceSample | null>(null);
  const [micHistory, setMicHistory] = useState<LevelPoint[]>([]);
  const [installingCable, setInstallingCable] = useState(false);
  const [showSetup, setShowSetup] = useState(false);
  const [setupApp, setSetupApp] = useState<"zoom" | "teams" | "discord" | "meet" | "obs">("zoom");

  const loadMeta = () => {
    api.models().then(setModels).catch(() => {});
    api.voiceSample().then(setVoiceSample).catch(() => setVoiceSample(null));
  };

  useEffect(() => {
    const load = () => api.devices().then((d) => { setDevices(d.devices); setCable(d.virtual_microphone); }).catch(() => {});
    load();
    loadMeta();
    const timer = window.setInterval(load, 4000);
    return () => window.clearInterval(timer);
  }, []);
  useEvents((event) => {
    if (event.kind === "models" || (event.kind === "job_done" && (event.job.what === "voice_sample" || event.job.what === "models"))) {
      loadMeta();
    }
  });

  // Append live input/output level points for the real-time noise suppression graph.
  const micStatus = state?.engine?.microphone;
  const micRunning = state?.engine_running && micStatus?.state === "running";
  useEffect(() => {
    if (!micRunning || !micStatus) {
      setMicHistory([]);
      return;
    }
    setMicHistory((prev) => [
      ...prev.slice(-(HISTORY_LEN - 1)),
      { inDb: micStatus.input_level_db, outDb: micStatus.output_level_db, speech: micStatus.speech },
    ]);
  }, [micRunning, micStatus?.seconds, micStatus?.input_level_db, micStatus?.output_level_db, micStatus?.speech]);

  if (!settings) return null;
  const engine = state?.engine ?? null;
  const running = state?.engine_running ?? false;
  const mic = settings.engine.microphone;
  const spk = settings.engine.speaker;
  const micOut = mic.output.to === "device" ? selectorValue(mic.output.device) : mic.output.to;
  const virtual = engine?.virtual_microphone?.source.name ?? cable ?? null;
  const share = engine && engine.microphone.seconds > 0 ? engine.microphone.talk_seconds / engine.microphone.seconds : 0;
  const hasDpdf8 = models.some((m) => m.id === "dpdfnet8-48khz-hr" && m.installed);
  const hasVoxLock = models.some((m) => m.id === "voxlock-int8" && m.installed);
  const currentPreset = activePreset(mic.pipeline);
  const glitches = engine ? engine.microphone.underruns + engine.microphone.overruns + engine.speaker.underruns + engine.speaker.overruns : 0;
  const modelJob = state?.jobs.find((j) => j.what === "models");
  const installModel = (id: string) => {
    attempt(api.installModels([id]));
  };

  const swallowed = devices.find((d) => d.direction === "render" && d.is_default && d.virtual_kind !== null && d.virtual_kind !== "other" && d.virtual_kind !== "steam-streaming-speakers");
  const onPurpose = !!swallowed && spk.enabled && [`id:${swallowed.id}`, `name:${swallowed.name}`].includes(selectorValue(spk.source));
  const primarySinkId = engine?.virtual_microphone?.sink.id ?? null;
  const secondaryVirtualRender = devices.find(
    (d) => d.direction === "render" && d.virtual_kind !== null && d.virtual_kind !== "other" && d.id !== primarySinkId,
  );
  const toggleSpeaker = (on: boolean) => {
    change((s) => {
      s.engine.speaker.enabled = on;
      if (on && !s.engine.speaker.source && secondaryVirtualRender) {
        s.engine.speaker.source = { by: "id", value: secondaryVirtualRender.id };
      }
    });
  };
  const installCable = async () => {
    setInstallingCable(true);
    const msg = await attempt(api.installVirtualCable());
    setInstallingCable(false);
    if (msg) say(msg);
    api.devices().then((d) => { setDevices(d.devices); setCable(d.virtual_microphone); }).catch(() => {});
  };
  const appSteps: Record<typeof setupApp, string> = {
    zoom: `Open Zoom → Settings → Audio → Microphone → pick "${virtual ?? "CABLE Output (VB-Audio Virtual Cable)"}". Turn Zoom's built-in noise suppression to Low.`,
    teams: `Open Microsoft Teams → Settings → Devices → Microphone → pick "${virtual ?? "CABLE Output (VB-Audio Virtual Cable)"}".`,
    discord: `Open Discord → User Settings → Voice & Video → Input Device → pick "${virtual ?? "CABLE Output (VB-Audio Virtual Cable)"}". Turn off Krisp/Noise Suppression inside Discord.`,
    meet: `In Google Meet → More options (⋮) → Settings → Audio → Microphone → pick "${virtual ?? "CABLE Output (VB-Audio Virtual Cable)"}".`,
    obs: `In OBS Studio → Settings → Audio → Mic/Auxiliary Audio → pick "${virtual ?? "CABLE Output (VB-Audio Virtual Cable)"}".`,
  };

  const speaking = Boolean(running && engine?.microphone.speech && !mic.muted);
  const reduction = Math.max(0, Math.round(engine?.microphone.reduction_db ?? 0));
  const cpuPct = engine ? Math.round((engine.microphone.cpu_load + engine.speaker.cpu_load) * 100) : 0;

  return (
    <div className="page">
      <div className={`power ${running ? "on" : ""} ${speaking ? "speaking" : ""}`}>
        <button className="power-button" aria-pressed={running} aria-label={running ? "Switch Tacet off" : "Switch Tacet on"} onClick={() => attempt(api.setEngine(!running))}>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v9M6.3 6.8a8 8 0 1 0 11.4 0" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>
        </button>
        <div className="power-copy">
          <h1>{running ? "Tacet is on" : "Tacet is off"}</h1>
          {running && virtual && <p>In your call app, choose the microphone <b>{virtual}</b>.</p>}
          {running && !virtual && <p>Your voice is being cleaned, but call apps cannot pick it up yet. See below.</p>}
          {!running && <p>Your microphone and loudspeakers are untouched.</p>}
          {running && engine && (
            <div className="hero-stats" aria-label="Live audio telemetry">
              {mic.muted ? (
                <span className="hero-stat danger">Mic muted</span>
              ) : (
                <span className={`hero-stat ${reduction >= 2 ? "accent" : ""}`}>
                  {reduction >= 2 ? `−${reduction} dB noise` : speaking ? "Voice active" : "Listening"}
                </span>
              )}
              <span className="hero-stat">{engine.microphone.latency_ms.toFixed(0)} ms</span>
              <span className="hero-stat">{cpuPct}% CPU</span>
              <span className="hero-stat">48 kHz</span>
            </div>
          )}
        </div>
        <div className="power-aside">
          {running && engine && engine.listeners.length > 0 && <span className="pill ok">Connected: {engine.listeners.map((l) => l.name).join(", ")}</span>}
          {virtual && (
            <button onClick={() => setShowSetup((v) => !v)}>
              {showSetup ? "Hide setup guide" : "Setup call app"}
            </button>
          )}
        </div>
      </div>

      {showSetup && virtual && (
        <Card
          title="Connect your call app"
          aside={
            running && engine && engine.listeners.length > 0
              ? <span className="pill ok">Receiving audio in {engine.listeners.map((l) => l.name).join(", ")}</span>
              : <span className="pill">Waiting for call app…</span>
          }
        >
          <div className="setup-guide">
            <div className="tabs" role="tablist" aria-label="Call app">
              {(["zoom", "teams", "discord", "meet", "obs"] as const).map((k) => (
                <button key={k} role="tab" aria-selected={setupApp === k} onClick={() => setSetupApp(k)}>
                  {k === "zoom" ? "Zoom" : k === "teams" ? "Teams" : k === "discord" ? "Discord" : k === "meet" ? "Google Meet" : "OBS"}
                </button>
              ))}
            </div>
            <p>{appSteps[setupApp]}</p>
            <p className="quiet small">Tip: keep Tacet's own microphone set to your real physical microphone (not VB-CABLE). This badge turns green automatically as soon as your call app opens Tacet's microphone.</p>
          </div>
        </Card>
      )}

      {swallowed && !onPurpose && (
        <Card title="Windows is playing all sound into the virtual cable" className="notice">
          <p>
            The output Windows uses is <b>{swallowed.name}</b>. That is the virtual cable, not loudspeakers: you will hear nothing, and everything your computer plays
            ends up in the virtual microphone. Installing a cable sometimes leaves Windows like this.
          </p>
          <p className="quiet">In the Windows sound settings, choose your loudspeakers or headphones as the output. This notice goes away by itself.</p>
          <button onClick={() => attempt(api.openPlace("sound-settings"))}>Open the Windows sound settings</button>
        </Card>
      )}

      {cable === null && (
        <Card title="One thing is missing: a virtual microphone" className="notice">
          <p>
            Call apps take sound from a microphone, so Tacet needs a microphone of its own to hand them your cleaned-up voice. Windows has none built in.
            The free <b>VB-CABLE</b> driver adds one; Tacet finds it by itself once it is installed (it needs a restart of Tacet, sometimes of Windows).
          </p>
          <p className="quiet">Everything else works without it: cleaning what you hear, writing down meetings, notes, translation.</p>
          <div className="inline">
            <button className="primary" disabled={installingCable} onClick={installCable}>
              {installingCable ? "Installing VB-CABLE…" : "Install VB-CABLE (1-click)"}
            </button>
            <button onClick={() => attempt(api.openPlace("https://vb-audio.com/Cable/"))}>Open download page</button>
          </div>
        </Card>
      )}

      <div className="preset-bar" role="group" aria-label="Quick sound presets">
        <span className="preset-label">Presets</span>
        {PRESETS.map((p) => (
          <button
            key={p.id}
            title={p.hint}
            className={`pill ${currentPreset === p.id ? "ok" : ""}`}
            onClick={() => attempt(api.applyPreset(p.id))}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="columns">
        <div>
          <Card
            title={
              <>
                <svg className="card-icon" viewBox="0 0 24 24" aria-hidden="true">
                  <rect x="9" y="3" width="6" height="11" rx="3" />
                  <path d="M5 11a7 7 0 0 0 14 0M12 18v3M9 21h6" />
                </svg>
                Your microphone
              </>
            }
            aside={<label className="inline"><span>Mute</span><Toggle on={mic.muted} onChange={(on) => change((s) => (s.engine.microphone.muted = on))} label="Mute microphone" /></label>}
          >
            <RouteLine
              status={running && mic.enabled ? engine?.microphone : undefined}
              history={micHistory}
              coach={{
                muted: mic.muted,
                autoGain: mic.pipeline.auto_gain,
                noiseCancellation: mic.pipeline.noise_cancellation,
                onEnableAutoGain: () => change((s) => (s.engine.microphone.pipeline.auto_gain = true)),
                onEnableNoiseCancellation: () => change((s) => (s.engine.microphone.pipeline.noise_cancellation = true)),
              }}
            />
            <Row title="Microphone">
              <Select label="Microphone" value={selectorValue(mic.device)} options={deviceOptions(devices, "capture", selectorValue(mic.device))} onChange={(v) => change((s) => (s.engine.microphone.device = selectorFrom(v)))} />
            </Row>
            <Row title="Send the result to" hint="Normally the virtual microphone, found automatically.">
              <Select
                label="Where the cleaned-up voice goes"
                value={micOut}
                options={[{ value: "auto", label: "Virtual mic (auto)" }, ...deviceOptions(devices, "render", micOut, false), { value: "none", label: "Nowhere (measure only)" }]}
                onChange={(v) => change((s) => (s.engine.microphone.output = v === "auto" ? { to: "auto" } : v === "none" ? { to: "none" } : { to: "device", device: selectorFrom(v) }))}
              />
            </Row>
            <PipelineControls
              pipeline={mic.pipeline}
              edit={(f) => change((s) => f(s.engine.microphone.pipeline))}
              running={running && mic.enabled}
              status={engine?.microphone}
              hasDpdf8={hasDpdf8}
              hasVoxLock={hasVoxLock}
              voiceSample={voiceSample}
              modelJob={modelJob}
              onInstallModel={installModel}
              onVoiceUpdated={loadMeta}
            />
          </Card>
        </div>

        <div>
          <Card
            title={
              <>
                <svg className="card-icon" viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M11 5L6 9H3v6h3l5 4V5zM15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13" />
                </svg>
                What you hear
              </>
            }
            aside={<Toggle on={spk.enabled} onChange={toggleSpeaker} label="Clean up what I hear" />}
          >
            {spk.enabled ? <RouteLine status={running ? engine?.speaker : undefined} /> : <p className="quiet">Switch this on to remove noise from the people you talk to as well.</p>}
            {spk.enabled && (
              <>
                <Row title="Call apps play into" hint="Choose this device as the speaker in your call app. It should be a virtual cable, not your real loudspeakers.">
                  <Select
                    label="The device call apps play into"
                    value={selectorValue(spk.source)}
                    options={[{ value: "", label: "Choose a device…" }, ...deviceOptions(devices, "render", selectorValue(spk.source), false)]}
                    onChange={(v) => change((s) => (s.engine.speaker.source = v ? selectorFrom(v) : null))}
                  />
                </Row>
                <Row title="Play the result on">
                  <Select label="Loudspeakers or headphones" value={selectorValue(spk.output)} options={deviceOptions(devices, "render", selectorValue(spk.output))} onChange={(v) => change((s) => (s.engine.speaker.output = selectorFrom(v)))} />
                </Row>
                <PipelineControls
                  speaker
                  pipeline={spk.pipeline}
                  edit={(f) => change((s) => f(s.engine.speaker.pipeline))}
                  running={running}
                  status={engine?.speaker}
                  hasDpdf8={hasDpdf8}
                  hasVoxLock={false}
                  voiceSample={null}
                  modelJob={modelJob}
                  onInstallModel={installModel}
                  onVoiceUpdated={loadMeta}
                />
              </>
            )}
          </Card>

          <TestRecorder running={running && mic.enabled} />

          <Card
            title={
              <>
                <svg className="card-icon" viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M3 12h4l3-7 4 14 3-7h4" />
                </svg>
                This session
              </>
            }
            aside={<button className="link" onClick={() => attempt(api.resetStatistics())}>Start again</button>}
          >
            {running && engine ? (
              <dl className="facts">
                <div><dt>Time on</dt><dd>{clock(engine.microphone.seconds)}</dd></div>
                <div>
                  <dt>You talked {engine.microphone.speech && <span className="pill ok">speaking</span>}</dt>
                  <dd>{clock(engine.microphone.talk_seconds)} <small>{Math.round(share * 100)}%</small></dd>
                </div>
                <div><dt>Noise removed</dt><dd>{Math.max(0, engine.microphone.reduction_db).toFixed(0)} dB</dd></div>
                <div><dt>Delay added</dt><dd>{engine.microphone.latency_ms.toFixed(0)} ms</dd></div>
                <div><dt>Processor</dt><dd>{Math.round((engine.microphone.cpu_load + engine.speaker.cpu_load) * 100)}% <small>of one core</small></dd></div>
                {mic.pipeline.auto_gain && <div><dt>Auto gain</dt><dd>{engine.microphone.gain_db >= 0 ? "+" : ""}{engine.microphone.gain_db.toFixed(1)} dB</dd></div>}
                {engine.microphone.limiter_reduction_db > 0.2 && <div><dt>Limiter</dt><dd>−{engine.microphone.limiter_reduction_db.toFixed(1)} dB</dd></div>}
                <div><dt>Clock drift</dt><dd>{engine.microphone.drift_ppm >= 0 ? "+" : ""}{engine.microphone.drift_ppm.toFixed(0)} <small>ppm</small></dd></div>
                <div><dt>Glitches</dt><dd>{glitches}</dd></div>
              </dl>
            ) : (
              <p className="quiet">Numbers appear while Tacet is on.</p>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
