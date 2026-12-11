// Meetings: the one in progress, the ones kept, finding one, bringing one in.

import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  clock,
  when,
  type Bookmark,
  type CalendarEvent,
  type ChatMessage,
  type GlobalActionItem,
  type Meeting,
  type MeetingHit,
  type MeetingInfo,
  type Segment,
  type Speaker,
} from "../api";
import { useEvents, useTacet } from "../store";
import { Card, Empty, Progress } from "../ui";
import { MeetingChat, MeetingView } from "./MeetingView";

interface InterimState {
  text: string;
  settled: string;
}

const EMPTY_INTERIM: InterimState = { text: "", settled: "" };

/** The meeting in progress: what is being said, as it is said, plus live Q&A and moment pins. */
function Live() {
  const { state, attempt, say, settings } = useTacet();
  const [speakers, setSpeakers] = useState<Speaker[]>([]);
  const [lines, setLines] = useState<Segment[]>([]);
  const [interim, setInterim] = useState<{ me: InterimState; them: InterimState }>({ me: EMPTY_INTERIM, them: EMPTY_INTERIM });
  const [ending, setEnding] = useState(false);
  const [showAsk, setShowAsk] = useState(false);
  const [pinNote, setPinNote] = useState("");
  const [localPins, setLocalPins] = useState<Bookmark[]>([]);
  const end = useRef<HTMLDivElement>(null);
  const live = state?.meeting ?? null;
  const id = live?.meeting.id;

  // What was said before this page was opened.
  useEffect(() => {
    if (!id) return;
    api.liveMeeting().then((meeting: Meeting | null) => {
      if (meeting) {
        setSpeakers(meeting.transcript.speakers);
        setLines([...meeting.transcript.segments].sort((a, b) => a.start - b.start || a.id - b.id));
        setLocalPins(meeting.bookmarks ?? []);
      }
    });
  }, [id]);

  useEffect(() => {
    if (live?.bookmarks) setLocalPins(live.bookmarks);
  }, [live?.bookmarks]);

  useEvents((event) => {
    if (event.kind === "live" && event.meeting === id) {
      const e = event.event;
      if (e.kind === "speaker") setSpeakers((all) => [...all.filter((s) => s.key !== e.speaker.key), e.speaker]);
      if (e.kind === "interim" && e.channel !== "file") {
        setInterim((now) => ({ ...now, [e.channel]: { text: e.text, settled: e.settled } }));
      }
      if (e.kind === "segment") {
        setLines((all) =>
          all.some((l) => l.id === e.segment.id)
            ? all
            : [...all, e.segment].sort((a, b) => a.start - b.start || a.id - b.id),
        );
      }
    }
    if (event.kind === "translation" && event.meeting === id) setLines((all) => all.map((l) => (l.id === event.segment ? { ...l, translation: event.text } : l)));
    if (event.kind === "meeting_ended") {
      setLines([]);
      setSpeakers([]);
      setLocalPins([]);
      setPinNote("");
      setInterim({ me: EMPTY_INTERIM, them: EMPTY_INTERIM });
      setEnding(false);
      setShowAsk(false);
    }
  });
  // In braces on purpose: newer browsers return a promise from scrollIntoView, and an effect may only return a clean-up.
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [lines.length, interim.me.text, interim.them.text]);

  if (!live) {
    return (
      <Card className="live-start">
        <div>
          <h2>Start a meeting</h2>
          <p className="quiet">
            Tacet writes down what you and the others say, tells the speakers apart, and makes notes at the end.
            {settings?.assistant.start_with_calls ? " It also starts by itself when a call begins." : ""} Nothing leaves this computer.
          </p>
        </div>
        <button className="primary" onClick={() => attempt(api.startMeeting())}>Start meeting</button>
      </Card>
    );
  }
  const name = (key: string) => speakers.find((s) => s.key === key)?.name ?? key;
  const stop = async () => {
    setEnding(true);
    await attempt(api.stopMeeting());
    setEnding(false);
  };
  const pinNow = async (custom?: string) => {
    const bm = await attempt(api.pinLiveMoment(custom));
    if (bm) {
      setLocalPins((prev) => [...prev, bm].sort((a, b) => a.start - b.start));
      setPinNote("");
      say(`Pinned moment at ${clock(bm.start)}.`);
    }
  };
  const renderInterim = (entry: InterimState, mine: boolean) => {
    if (!entry.text) return null;
    const settled = entry.settled && entry.text.startsWith(entry.settled) ? entry.settled : "";
    const tentative = settled ? entry.text.slice(settled.length) : entry.text;
    return (
      <p className={`interim ${mine ? "me" : ""}`.trim()}>
        <span className="time">…</span>
        {settled && <span className="settled">{settled}</span>}
        {tentative}
      </p>
    );
  };

  return (
    <>
      <Card
        className="live"
        title={
          <>
            <span className="dot" /> Meeting in progress{" "}
            <small>
              {clock(live.seconds)}
              {live.meeting.app ? ` · ${live.meeting.app}` : ""}
              {live.meeting.words > 0 ? ` · ${live.meeting.words} words` : ""}
            </small>
          </>
        }
        aside={
          <>
            <button onClick={() => pinNow()} title="Pin the current moment and latest spoken line">
              Pin moment{localPins.length > 0 ? ` (${localPins.length})` : ""}
            </button>
            <button onClick={() => setShowAsk((v) => !v)}>{showAsk ? "Hide Q&A" : "Ask live"}</button>
            <button className="danger" disabled={ending} onClick={stop}>{ending ? "Finishing…" : "End meeting"}</button>
          </>
        }
      >
        <div className="talk-bars">
          {live.talk_time.map((t) => (
            <div key={t.speaker} title={`${t.name}: ${clock(t.seconds)}`} style={{ flexGrow: Math.max(0.02, t.share) }} className={t.speaker === "me" ? "me" : ""}>
              <span>{t.name} {Math.round(t.share * 100)}%</span>
            </div>
          ))}
        </div>
        <div className="transcript live-lines" aria-live="polite">
          {lines.length === 0 && !interim.me.text && !interim.them.text && <p className="quiet">Listening… say something.</p>}
          {lines.map((l) => (
            <p key={l.id} className={l.channel === "me" ? "me" : ""}>
              <span className="time">{clock(l.start)}</span>
              <b>{name(l.speaker)}</b> {l.text}
              {l.translation && <span className="translation">{l.translation}</span>}
            </p>
          ))}
          {renderInterim(interim.them, false)}
          {renderInterim(interim.me, true)}
          <div ref={end} />
        </div>
        <form
          className="pin-bar"
          onSubmit={(e) => {
            e.preventDefault();
            pinNow(pinNote);
          }}
        >
          <input
            aria-label="Optional note for pinned moment"
            placeholder="Pin a note at this timestamp (or press Enter to capture the latest line)…"
            value={pinNote}
            onChange={(e) => setPinNote(e.target.value)}
          />
          <button type="submit">Pin</button>
        </form>
        {localPins.length > 0 && (
          <ul className="bookmark-strip">
            {localPins.map((b, i) => (
              <li key={`${b.start}-${i}`}>
                <span className="time">{clock(b.start)}</span> {b.note || "Pinned moment"}
              </li>
            ))}
          </ul>
        )}
      </Card>
      {showAsk && <MeetingChat id={live.meeting.id} title="Ask about this live meeting" />}
    </>
  );
}

function relTime(startUnix: number, endUnix: number): string {
  const now = Math.floor(Date.now() / 1000);
  if (now >= startUnix && now <= endUnix) return "Now";
  const mins = Math.round((startUnix - now) / 60);
  if (mins <= 0) return "Just started";
  if (mins < 60) return `In ${mins} min`;
  const hrs = Math.floor(mins / 60);
  const rem = mins % 60;
  return rem > 0 ? `In ${hrs}h ${rem}m` : `In ${hrs}h`;
}

/** Upcoming meetings from the user's configured read-only .ics calendar file or feed. */
function UpcomingCalendar({ inMeeting }: { inMeeting: boolean }) {
  const { settings, attempt } = useTacet();
  const [events, setEvents] = useState<CalendarEvent[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const source = settings?.assistant.calendar_ics?.trim() ?? "";

  const refresh = useCallback(() => {
    if (!source) {
      setEvents([]);
      setErr(null);
      return;
    }
    api
      .calendarEvents()
      .then((list) => {
        setEvents(list);
        setErr(null);
      })
      .catch((e) => setErr(String(e)));
  }, [source]);

  useEffect(() => {
    refresh();
    if (!source) return;
    const timer = window.setInterval(refresh, 60_000);
    return () => window.clearInterval(timer);
  }, [refresh, source]);

  if (!source) return null;
  if (err) {
    return (
      <Card title="Upcoming from calendar" aside={<button className="link small" onClick={refresh}>Retry</button>}>
        <p className="warn">{err}</p>
      </Card>
    );
  }
  if (events.length === 0) return null;

  return (
    <Card title="Upcoming from calendar" aside={<button className="link small" onClick={refresh}>Refresh</button>}>
      <ul className="cal-list">
        {events.slice(0, 5).map((ev) => (
          <li key={`${ev.uid}-${ev.start_unix}`}>
            <div className="cal-info">
              <span className="meeting-title">
                {ev.title} <span className={`pill ${relTime(ev.start_unix, ev.end_unix) === "Now" ? "ok" : ""}`}>{ev.all_day ? "All day" : relTime(ev.start_unix, ev.end_unix)}</span>
              </span>
              <span className="meeting-meta">
                {when(ev.start)}
                {ev.attendees.length > 0 ? ` · ${ev.attendees.slice(0, 4).join(", ")}${ev.attendees.length > 4 ? ` +${ev.attendees.length - 4}` : ""}` : ""}
              </span>
            </div>
            <div className="cal-actions">
              {ev.meeting_url && <button onClick={() => attempt(api.openPlace(ev.meeting_url!))}>Join</button>}
              {!inMeeting && <button className="primary" onClick={() => attempt(api.startMeeting(ev.title))}>Start meeting</button>}
            </div>
          </li>
        ))}
      </ul>
    </Card>
  );
}

const CROSS_PROMPTS = [
  "What open commitments do I have across all meetings?",
  "What key decisions did we make recently?",
  "Summarize my most recent meetings.",
];

/** 100% local cross-meeting AI Q&A ("Ask all meetings"). */
function AskAllChat({ count }: { count: number }) {
  const { attempt } = useTacet();
  const [history, setHistory] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<string | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const jobRef = useRef<number | null>(null);
  const pendingChunks = useRef<Map<number, string>>(new Map());
  const pendingDone = useRef<Map<number, { error: string | null; result: any }>>(new Map());

  const finishJob = (error: string | null, result: any) => {
    const text = error ? `Could not answer: ${error}` : String(result?.answer ?? "");
    setHistory((h) => [...h, { role: "assistant", content: text }]);
    setAnswer(null);
    jobRef.current = null;
    setJob(null);
  };

  useEvents((event) => {
    if (event.kind === "job_text") {
      if (event.job === jobRef.current) {
        setAnswer((a) => (a ?? "") + event.text);
      } else {
        pendingChunks.current.set(event.job, (pendingChunks.current.get(event.job) ?? "") + event.text);
      }
    }
    if (event.kind === "job_done" && event.job.what === "ask_all") {
      if (event.job.job === jobRef.current) {
        finishJob(event.error, event.result);
      } else {
        pendingDone.current.set(event.job.job, { error: event.error, result: event.result });
      }
    }
  });

  const send = async (override?: string) => {
    const q = (override ?? question).trim();
    if (!q || jobRef.current !== null) return;
    setQuestion("");
    const before = history;
    setHistory([...before, { role: "user", content: q }]);
    setAnswer("");
    const started = await attempt(api.askAllMeetings(q, before.filter((m) => !m.content.startsWith("Could not answer"))));
    if (started === undefined) {
      setAnswer(null);
      return;
    }
    const alreadyDone = pendingDone.current.get(started);
    pendingDone.current.delete(started);
    const buffered = pendingChunks.current.get(started);
    pendingChunks.current.delete(started);
    if (alreadyDone) {
      finishJob(alreadyDone.error, alreadyDone.result);
    } else {
      jobRef.current = started;
      setJob(started);
      if (buffered) setAnswer((a) => (a ?? "") + buffered);
    }
  };

  if (count === 0) {
    return (
      <Empty title="No meetings to ask across yet">
        <p>Once you record or import meetings, you can ask questions across all of them 100% locally.</p>
      </Empty>
    );
  }

  return (
    <Card
      title={
        <>
          <svg className="card-icon" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 3l1.8 4.8L18.5 9.5l-4.7 1.7L12 16l-1.8-4.8-4.7-1.7 4.7-1.7zM5 17l.9 2.1L8 20l-2.1.9L5 23l-.9-2.1L2 20l2.1-.9z" />
          </svg>
          Ask across all {count} meetings
        </>
      }
      aside={history.length > 0 ? <button className="link small" onClick={() => setHistory([])}>Clear</button> : <span className="pill ok">100% local</span>}
    >
      <p className="quiet small">
        Searches notes, decisions, action items, pinned moments, and transcripts across every meeting on this computer — citing each meeting and date. Works with your local LLM or offline without one.
      </p>
      {history.length === 0 && answer === null && (
        <div className="prompt-chips">
          {CROSS_PROMPTS.map((p) => (
            <button key={p} className="pill" onClick={() => send(p)}>{p}</button>
          ))}
        </div>
      )}
      <div className="chat">
        {history.map((m, i) => <p key={i} className={m.role}>{m.content}</p>)}
        {answer !== null && <p className="assistant">{answer || "Searching meetings…"}</p>}
      </div>
      <form className="chat-form" onSubmit={(e) => { e.preventDefault(); send(); }}>
        <input aria-label="Question across all meetings" placeholder="Ask anything across all your meetings…" value={question} onChange={(e) => setQuestion(e.target.value)} />
        {job !== null ? <button type="button" onClick={() => api.cancelJob(job)}>Stop</button> : <button type="submit" className="primary" disabled={!question.trim()}>Ask all</button>}
      </form>
    </Card>
  );
}

export function Meetings() {
  const { attempt, say, state } = useTacet();
  const [list, setList] = useState<MeetingInfo[] | null>(null);
  const [tasks, setTasks] = useState<GlobalActionItem[]>([]);
  const [view, setView] = useState<"meetings" | "tasks" | "ask">("meetings");
  const [onlyOpen, setOnlyOpen] = useState(true);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<MeetingHit[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [stereo, setStereo] = useState(false);

  const load = useCallback(() => {
    api.meetings().then(setList).catch(() => setList([]));
    api.actionItems().then(setTasks).catch(() => setTasks([]));
  }, []);
  useEffect(() => { load(); }, [load]);
  useEvents((event) => {
    if (event.kind === "meetings_changed" || event.kind === "meeting_ended") load();
    if (event.kind === "job_done" && event.job.what === "import") {
      if (event.error) say(event.error, true);
      else setOpen(event.result.meeting);
    }
  });
  useEffect(() => {
    const q = query.trim();
    if (!q || view !== "meetings") { setHits(null); return; }
    const timer = window.setTimeout(() => api.searchMeetings(q).then(setHits).catch(() => setHits([])), 200);
    return () => window.clearTimeout(timer);
  }, [query, list, view]);

  if (open) return <MeetingView id={open} back={() => { setOpen(null); load(); }} />;
  const importing = state?.jobs.find((j) => j.what === "import");
  const liveId = state?.meeting?.meeting.id;
  const kept = (list ?? []).filter((m) => m.id !== liveId);
  const openCount = tasks.filter((t) => !t.done).length;
  const qLow = query.trim().toLowerCase();
  const shownTasks = tasks.filter((t) => {
    if (onlyOpen && t.done) return false;
    if (!qLow) return true;
    return (
      t.task.toLowerCase().includes(qLow) ||
      (t.owner ?? "").toLowerCase().includes(qLow) ||
      t.meeting_title.toLowerCase().includes(qLow)
    );
  });

  const toggleTask = async (item: GlobalActionItem, done: boolean) => {
    await attempt(api.changeMeeting(item.meeting_id, { change: "action_done", index: item.index, done }));
    load();
  };

  return (
    <div className="page">
      <Live />
      <UpcomingCalendar inMeeting={Boolean(liveId)} />
      <div className="toolbar">
        <div className="tabs" role="tablist" aria-label="Meetings view">
          <button role="tab" aria-selected={view === "meetings"} onClick={() => setView("meetings")}>Meetings</button>
          <button role="tab" aria-selected={view === "tasks"} onClick={() => setView("tasks")}>
            To do{openCount > 0 ? ` (${openCount})` : ""}
          </button>
          <button role="tab" aria-selected={view === "ask"} onClick={() => setView("ask")}>
            Ask all
          </button>
        </div>
        {view !== "ask" && (
          <input
            type="search"
            placeholder={view === "tasks" ? "Filter action items by task, owner or meeting…" : "Search everything that was said…"}
            aria-label={view === "tasks" ? "Filter action items" : "Search meetings"}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        )}
        {view === "meetings" ? (
          <>
            <label className="inline" title="For stereo recordings (WAV, MP3, M4A, FLAC, OGG/Opus) with you on the left channel and the others on the right">
              <input type="checkbox" checked={stereo} onChange={(e) => setStereo(e.target.checked)} /> I am on the left channel
            </label>
            <button disabled={!!importing} onClick={() => attempt(api.importRecording(stereo))}>Bring in a recording…</button>
          </>
        ) : view === "tasks" ? (
          <label className="inline">
            <input type="checkbox" checked={onlyOpen} onChange={(e) => setOnlyOpen(e.target.checked)} /> Open only
          </label>
        ) : null}
      </div>
      {importing && (
        <Card>
          <div className="job-line"><span>Bringing in a recording: {importing.stage}</span><button className="link" onClick={() => api.cancelJob(importing.job)}>Cancel</button></div>
          <Progress done={importing.done} label="Bringing in a recording" />
        </Card>
      )}
      {view === "ask" ? (
        <AskAllChat count={kept.length + (liveId ? 1 : 0)} />
      ) : view === "tasks" ? (
        shownTasks.length === 0 ? (
          <Empty title={onlyOpen ? "No open action items" : "No action items yet"}>
            <p>Action items extracted from your meetings appear here automatically.</p>
          </Empty>
        ) : (
          <Card>
            <ul className="task-list">
              {shownTasks.map((t) => (
                <li key={`${t.meeting_id}-${t.index}`} className={t.done ? "done" : ""}>
                  <label>
                    <input type="checkbox" checked={t.done} onChange={(e) => toggleTask(t, e.target.checked)} />
                    <span>
                      {t.task}
                      {t.owner && <b> — {t.owner}</b>}
                      {t.due && <small> · {t.due}</small>}
                    </span>
                  </label>
                  <button className="pill" title="Open meeting" onClick={() => setOpen(t.meeting_id)}>
                    {t.meeting_title}
                  </button>
                </li>
              ))}
            </ul>
          </Card>
        )
      ) : hits ? (
        hits.length === 0 ? <Empty title="Nothing found" /> : (
          <ul className="meeting-list">
            {hits.map((h) => (
              <li key={h.meeting.id}>
                <button onClick={() => setOpen(h.meeting.id)}>
                  <span className="meeting-title">
                    <span>{h.meeting.title}</span>
                    <span className="meeting-arrow" aria-hidden="true">→</span>
                  </span>
                  <span className="meeting-meta">{when(h.meeting.started)} · {clock(h.meeting.seconds)}</span>
                  {h.places.slice(0, 3).map((p) => <span key={p.segment} className="meeting-preview">[{clock(p.start)}] {p.speaker}: {p.excerpt}</span>)}
                </button>
              </li>
            ))}
          </ul>
        )
      ) : kept.length === 0 ? (
        list && <Empty title="No meetings yet"><p>Start one above, or bring in a recording you already have.</p></Empty>
      ) : (
        <ul className="meeting-list">
          {kept.map((m) => (
            <li key={m.id}>
              <button onClick={() => setOpen(m.id)}>
                <span className="meeting-title">
                  <span>{m.title}</span>
                  <span className="meeting-arrow" aria-hidden="true">→</span>
                </span>
                <span className="meeting-meta">
                  {when(m.started)} · {clock(m.seconds)} · {m.speakers.join(", ")}
                  {m.open_actions > 0 && <span className="pill">{m.open_actions} to do</span>}
                  {m.bookmarks > 0 && <span className="pill">{m.bookmarks} pinned</span>}
                  {m.has_recording && <span className="pill">recording</span>}
                </span>
                <span className="meeting-preview">{m.preview}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
