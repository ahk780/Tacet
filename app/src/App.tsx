import { Component, useEffect, useState, type ReactNode } from "react";
import { api, clock } from "./api";
import { useTacet } from "./store";
import { Interpreter } from "./pages/Interpreter";
import { Meetings } from "./pages/Meetings";
import { Models, Preferences } from "./pages/Preferences";
import { Sound } from "./pages/Sound";

type Page = "sound" | "meetings" | "interpreter" | "models" | "settings";
const PAGES: { id: Page; label: string; icon: string }[] = [
  { id: "sound", label: "Sound", icon: "M4 10v4M8 6v12M12 3v18M16 8v8M20 11v2" },
  { id: "meetings", label: "Meetings", icon: "M5 5h14v10H9l-4 4z" },
  { id: "interpreter", label: "Interpreter", icon: "M4 6h8M8 4v2M6 6c0 4 3 7 6 8M11 6c0 3-3 7-7 8M13 20l4-9 4 9M14.5 17h5" },
  { id: "models", label: "Models", icon: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9" },
  { id: "settings", label: "Settings", icon: "M4 7h10M18 7h2M4 17h2M10 17h10M16 5v4M8 15v4" },
];

/** If a page fails, say so and offer a way back, without taking the whole window down. */
class Safely extends Component<{ children: ReactNode }, { failure: string | null }> {
  state = { failure: null as string | null };
  static getDerivedStateFromError(error: unknown) {
    return { failure: String(error) };
  }
  render() {
    if (this.state.failure === null) return this.props.children;
    return (
      <div className="page">
        <div className="card notice">
          <h2>This page ran into a problem</h2>
          <p className="quiet">{this.state.failure}</p>
          <p>Tacet itself keeps running: your call and your meeting are not affected.</p>
          <button onClick={() => this.setState({ failure: null })}>Try again</button>
        </div>
      </div>
    );
  }
}

function MiniWidget({ onExpand }: { onExpand: () => void }) {
  const { state, settings, change, attempt } = useTacet();
  const [pinnedFlash, setPinnedFlash] = useState(false);
  const running = state?.engine_running ?? false;
  const mic = settings?.engine.microphone;
  const route = state?.engine?.microphone;
  const muted = Boolean(mic?.muted);
  const mutedAlert = Boolean(running && route?.speaking_while_muted);
  const inMeeting = Boolean(state?.meeting);
  const reduction = Math.max(0, Math.round(route?.reduction_db ?? 0));
  const outPct = route ? Math.max(0, Math.min(100, ((route.output_level_db + 66) / 66) * 100)) : 0;

  const pinMoment = async () => {
    const bm = await attempt(api.pinLiveMoment());
    if (bm) {
      setPinnedFlash(true);
      window.setTimeout(() => setPinnedFlash(false), 1600);
    }
  };

  return (
    <div className={`mini-widget ${mutedAlert ? "mini-alert" : ""}`}>
      <div className="mini-top">
        <div className="mini-brand">
          <span className={`mini-dot ${running ? (mutedAlert ? "alert" : route?.speech ? "speaking" : "on") : ""}`} />
          <strong>Tacet</strong>
          <span className="quiet small">
            {!running
              ? "Off"
              : mutedAlert
                ? "Muted — speaking!"
                : muted
                  ? "Muted"
                  : reduction >= 2
                    ? `−${reduction} dB noise`
                    : route?.speech
                      ? "Voice active"
                      : "Ready"}
          </span>
        </div>
        <div className="mini-actions">
          <button
            className={`mini-btn ${running ? "active" : ""}`}
            title={running ? "Switch Tacet off" : "Switch Tacet on"}
            onClick={() => attempt(api.setEngine(!running))}
          >
            {running ? "On" : "Off"}
          </button>
          <button className="mini-btn" title="Return to full window" onClick={onExpand}>
            Expand
          </button>
        </div>
      </div>

      {mic && (
        <div className="mini-chips" role="group" aria-label="Quick call controls">
          <button
            className={`mini-chip ${muted ? "danger" : ""} ${mutedAlert ? "pulse-chip" : ""}`}
            onClick={() => change((s) => (s.engine.microphone.muted = !s.engine.microphone.muted))}
          >
            {mutedAlert ? "Unmute!" : muted ? "Muted" : "Mute"}
          </button>
          <button
            className={`mini-chip ${mic.pipeline.noise_cancellation ? "active" : ""}`}
            onClick={() => change((s) => (s.engine.microphone.pipeline.noise_cancellation = !s.engine.microphone.pipeline.noise_cancellation))}
          >
            NC
          </button>
          <button
            className={`mini-chip ${mic.pipeline.voice_focus ? "active" : ""}`}
            onClick={() => change((s) => (s.engine.microphone.pipeline.voice_focus = !s.engine.microphone.pipeline.voice_focus))}
          >
            Voices
          </button>
          <button
            className={`mini-chip ${mic.pipeline.echo_cancellation ? "active" : ""}`}
            onClick={() => change((s) => (s.engine.microphone.pipeline.echo_cancellation = !s.engine.microphone.pipeline.echo_cancellation))}
          >
            Echo
          </button>
          <button
            className={`mini-chip ${mic.pipeline.studio_voice ? "active" : ""}`}
            onClick={() => change((s) => (s.engine.microphone.pipeline.studio_voice = !s.engine.microphone.pipeline.studio_voice))}
          >
            Studio
          </button>
        </div>
      )}

      <div className="mini-foot">
        <div className="mini-meter" aria-label="Cleaned voice level">
          <div style={{ width: `${running && !muted ? outPct : 0}%` }} />
        </div>
        {inMeeting && (
          <button
            className={`mini-btn ${pinnedFlash ? "active" : ""}`}
            title="Pin this moment in the live meeting"
            onClick={pinMoment}
          >
            {pinnedFlash ? "Pinned!" : "Pin"}
          </button>
        )}
        <button
          className={`mini-btn ${inMeeting ? "danger" : ""}`}
          onClick={() => attempt(inMeeting ? api.stopMeeting() : api.startMeeting())}
        >
          {inMeeting ? `End · ${clock(state?.meeting?.seconds ?? 0)}` : "Start meeting"}
        </button>
      </div>
    </div>
  );
}

export function App() {
  const [page, setPage] = useState<Page>("sound");
  const [mini, setMini] = useState(false);
  const { state, messages, dismiss, settings, change, attempt } = useTacet();

  useEffect(() => {
    let stop: (() => void) | undefined;
    api.onMiniMode(setMini).then((unlisten) => (stop = unlisten)).catch(() => {});
    return () => stop?.();
  }, []);

  if (mini) {
    return <MiniWidget onExpand={() => attempt(api.setMiniMode(false))} />;
  }

  const running = state?.engine_running ?? false;
  const route = state?.engine?.microphone;
  const muted = Boolean(settings?.engine.microphone.muted);
  const mutedAlert = Boolean(running && route?.speaking_while_muted);
  const reduction = Math.max(0, Math.round(route?.reduction_db ?? 0));
  const dockLevel = running && route && !muted ? Math.max(0, Math.min(100, ((route.output_level_db + 66) / 66) * 100)) : 0;

  return (
    <div className="shell">
      <nav className="side" aria-label="Sections">
        <div className="brand">
          <svg viewBox="0 0 28 28" aria-hidden="true">
            <rect x="1" y="1" width="26" height="26" rx="7" className="brand-tile" />
            <path d="M6 14v0M9.5 10.5v7M13 8v12M16.5 11.5v5M20 13.5v1M23 14v0" className="brand-wave" />
          </svg>
          <div className="brand-text">
            <span className="brand-name">Tacet</span>
            <span className="brand-sub">Local Audio Studio</span>
          </div>
        </div>
        {PAGES.map((p) => (
          <button key={p.id} className={page === p.id ? "current" : ""} aria-current={page === p.id ? "page" : undefined} onClick={() => setPage(p.id)}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d={p.icon} /></svg>
            <span>{p.label}</span>
            {p.id === "meetings" && state?.meeting && <span className="dot" title="A meeting is in progress" />}
            {p.id === "interpreter" && state?.interpreter_running && <span className="dot" title="The interpreter is on" />}
          </button>
        ))}
        <div className={`side-dock ${running ? "on" : ""} ${mutedAlert ? "alert" : ""}`}>
          <div className="side-dock-top">
            <span className={`status ${running ? (muted ? "muted" : "on") : ""}`}>
              {!running
                ? "Off"
                : mutedAlert
                  ? "Muted!"
                  : muted
                    ? "Muted"
                    : reduction >= 2
                      ? `On · −${reduction} dB`
                      : "On"}
            </span>
            {running && <span className="quiet small">48 kHz</span>}
          </div>
          {running && (
            <div className="side-dock-meter" aria-hidden="true">
              <div style={{ width: `${dockLevel}%` }} />
            </div>
          )}
          <div className="side-dock-actions">
            {running ? (
              <button
                className={muted ? "danger" : ""}
                title={muted ? "Unmute microphone" : "Mute microphone"}
                onClick={() => change((s) => (s.engine.microphone.muted = !s.engine.microphone.muted))}
              >
                {muted ? "Unmute" : "Mute"}
              </button>
            ) : (
              <button
                title="Switch Tacet on"
                onClick={() => attempt(api.setEngine(true))}
              >
                Turn on
              </button>
            )}
            <button className="mini-launch" title="Switch to always-on-top compact call widget" onClick={() => attempt(api.setMiniMode(true))}>
              Compact
            </button>
          </div>
        </div>
      </nav>
      <main>
        {mutedAlert && (
          <div className="mute-alert" role="alert">
            <span>You are muted while speaking.</span>
            <button className="primary" onClick={() => change((s) => (s.engine.microphone.muted = false))}>Unmute</button>
          </div>
        )}
        <Safely key={page}>
          {page === "sound" && <Sound />}
          {page === "meetings" && <Meetings />}
          {page === "interpreter" && <Interpreter />}
          {page === "models" && <Models />}
          {page === "settings" && <Preferences />}
        </Safely>
      </main>
      <div className="messages" role="status">
        {messages.map((m) => (
          <div key={m.id} className={m.bad ? "bad" : ""}>
            <span>{m.text}</span>
            <button aria-label="Dismiss" onClick={() => dismiss(m.id)}>×</button>
          </div>
        ))}
      </div>
    </div>
  );
}
