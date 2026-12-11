// One meeting: its notes, what was said, who talked how much, and questions about it.

import { useCallback, useEffect, useRef, useState } from "react";
import { api, clock, when, type ChatMessage, type Meeting, type NoteStyle, type TalkShare } from "../api";
import { useEvents, useTacet } from "../store";
import { Card, Progress, Select } from "../ui";

/** Check if an LLM endpoint URL points to this computer or a private LAN host (matching Rust llm::is_local). */
export function isLocalUrl(raw: string): boolean {
  const url = raw.trim();
  if (!url) return true;
  try {
    const host = new URL(url).hostname.toLowerCase().replace(/^\[|\]$/g, "");
    if (host === "localhost" || host === "127.0.0.1" || host === "::1" || host.endsWith(".local")) return true;
    const m = host.match(/^(\d+)\.(\d+)\.(\d+)\.(\d+)$/);
    if (m) {
      const [a, b] = [Number(m[1]), Number(m[2])];
      if (a === 10 || (a === 192 && b === 168) || (a === 172 && b >= 16 && b <= 31)) return true;
    }
    return false;
  } catch {
    return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])([:/]|$)/.test(url);
  }
}

/** Word count matching Rust's CJK-aware counting. */
function countWords(text: string): number {
  let words = 0;
  let inWord = false;
  for (const ch of text) {
    const code = ch.codePointAt(0) ?? 0;
    const isCjk =
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0x3400 && code <= 0x4dbf) ||
      (code >= 0x3040 && code <= 0x30ff) ||
      (code >= 0xac00 && code <= 0xd7af);
    if (isCjk) {
      words += 1;
      inWord = false;
    } else if (/\s/.test(ch)) {
      inWord = false;
    } else if (!inWord) {
      words += 1;
      inWord = true;
    }
  }
  return words;
}

const SINGLE_FILLERS = new Set(["um", "uh", "uhm", "umm", "uhh", "erm", "hmm", "basically", "literally", "actually"]);

function countFillers(text: string): number {
  const tokens = text
    .split(/\s+/)
    .map((raw) => ({ raw, clean: raw.toLowerCase().replace(/^[^a-z0-9']+|[^a-z0-9']+$/g, "") }))
    .filter((t) => t.clean.length > 0);
  let count = 0;
  for (let i = 0; i < tokens.length; i++) {
    const w = tokens[i].clean;
    const next = tokens[i + 1]?.clean;
    if (
      (w === "you" && next === "know") ||
      (w === "i" && next === "mean") ||
      (w === "sort" && next === "of") ||
      (w === "kind" && next === "of")
    ) {
      count += 1;
      i += 1;
      continue;
    }
    if (SINGLE_FILLERS.has(w)) {
      count += 1;
    } else if (w === "like") {
      const prevComma = i > 0 && tokens[i - 1].raw.endsWith(",");
      const selfComma = tokens[i].raw.endsWith(",");
      if ((prevComma && selfComma) || next === "like") count += 1;
    }
  }
  return count;
}

function countQuestions(text: string): number {
  let n = 0;
  for (const ch of text) if (ch === "?" || ch === "？") n += 1;
  return n;
}

function talkTime(meeting: Meeting): TalkShare[] {
  const totals = new Map<string, { seconds: number; words: number; longest: number; fillers: number; questions: number }>();
  let runSpeaker = "";
  let runLen = 0;
  for (const s of meeting.transcript.segments) {
    const dur = Math.max(0, s.end - s.start);
    const t = totals.get(s.speaker) ?? { seconds: 0, words: 0, longest: 0, fillers: 0, questions: 0 };
    t.seconds += dur;
    t.words += countWords(s.text);
    t.fillers += countFillers(s.text);
    t.questions += countQuestions(s.text);
    if (s.speaker === runSpeaker) {
      runLen += dur;
    } else {
      runSpeaker = s.speaker;
      runLen = dur;
    }
    if (runLen > t.longest) t.longest = runLen;
    totals.set(s.speaker, t);
  }
  const all = [...totals.values()].reduce((sum, t) => sum + t.seconds, 0) || 1;
  return [...totals.entries()]
    .map(([speaker, t]) => ({
      speaker,
      name: meeting.transcript.speakers.find((s) => s.key === speaker)?.name ?? speaker,
      seconds: t.seconds,
      share: t.seconds / all,
      words: t.words,
      pace: t.seconds >= 5.0 ? (t.words / t.seconds) * 60 : 0,
      longest_monologue: t.longest,
      fillers: t.fillers,
      questions: t.questions,
    }))
    .sort((a, b) => b.seconds - a.seconds);
}

function paceBadge(wpm: number): { label: string; ok: boolean } | null {
  if (wpm <= 0) return null;
  if (wpm < 110) return { label: "Calm pace", ok: true };
  if (wpm <= 165) return { label: "Clear pace", ok: true };
  return { label: "Fast pace", ok: false };
}

function speakingInsights(shares: TalkShare[]): string[] {
  if (shares.length === 0) return [];
  const tips: string[] = [];
  const me = shares.find((s) => s.speaker === "me");
  if (me && shares.length >= 2) {
    const pct = Math.round(me.share * 100);
    if (pct >= 68) tips.push(`You spoke ${pct}% of the call — leaving a little more room can draw out quieter voices.`);
    else if (pct <= 18 && me.seconds >= 10) tips.push(`You listened for ${100 - pct}% of the call (${pct}% speaking time).`);
    else tips.push(`Balanced talk ratio (${pct}% you / ${100 - pct}% others).`);
  }
  const focus = me ?? shares[0];
  if (focus.pace > 170) tips.push(`${focus.name} averaged ${Math.round(focus.pace)} wpm — slowing slightly can boost clarity.`);
  if (focus.longest_monologue >= 90) tips.push(`Longest uninterrupted turn: ${clock(focus.longest_monologue)} (${focus.name}).`);
  const fillers = focus.fillers ?? 0;
  if (focus.seconds >= 30) {
    const perMin = fillers / (focus.seconds / 60);
    if (fillers === 0) tips.push(`Clean delivery: 0 filler words detected for ${focus.name}.`);
    else if (perMin >= 4) tips.push(`${fillers} filler words for ${focus.name} (${perMin.toFixed(1)}/min).`);
  }
  return tips.slice(0, 3);
}

/** A text that can be changed in place. Enter or leaving the field keeps the change; Escape drops it. */
function EditableText({ value, label, className, autoFocus, onDone }: { value: string; label: string; className?: string; autoFocus?: boolean; onDone: (changed: string | null) => void }) {
  const [text, setText] = useState(value);
  const finished = useRef(false);
  useEffect(() => { setText(value); finished.current = false; }, [value]);
  const finish = (keep: boolean) => {
    if (finished.current) return;
    finished.current = true;
    const changed = text.trim();
    onDone(keep && changed && changed !== value ? changed : null);
    if (!keep) setText(value);
    window.setTimeout(() => (finished.current = false), 0);
  };
  return (
    <input
      className={className}
      aria-label={label}
      autoFocus={autoFocus}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => finish(true)}
      onKeyDown={(e) => {
        if (e.key === "Enter") { finish(true); (e.target as HTMLInputElement).blur(); }
        if (e.key === "Escape") { finish(false); (e.target as HTMLInputElement).blur(); }
      }}
    />
  );
}

const MEETING_PROMPTS = [
  "What were the key decisions?",
  "List all action items and owners.",
  "Summarize this meeting in 3 bullets.",
];

/** Question-answering panel usable for both finished meetings and live meetings in progress. */
export function MeetingChat({ id, title = "Ask about this meeting" }: { id: string; title?: string }) {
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
    if (event.kind === "job_done" && event.job.what === "ask" && event.job.target === id) {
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
    const started = await attempt(api.ask(id, q, before.filter((m) => !m.content.startsWith("Could not answer"))));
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

  return (
    <Card
      title={
        <>
          <svg className="card-icon" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 3l1.8 4.8L18.5 9.5l-4.7 1.7L12 16l-1.8-4.8-4.7-1.7 4.7-1.7z" />
          </svg>
          {title}
        </>
      }
      aside={history.length > 0 ? <button className="link small" onClick={() => setHistory([])}>Clear</button> : undefined}
    >
      {history.length === 0 && answer === null && (
        <div className="prompt-chips">
          {MEETING_PROMPTS.map((p) => (
            <button key={p} className="pill" onClick={() => send(p)}>{p}</button>
          ))}
        </div>
      )}
      <div className="chat">
        {history.map((m, i) => <p key={i} className={m.role}>{m.content}</p>)}
        {answer !== null && <p className="assistant">{answer || "…"}</p>}
      </div>
      <form className="chat-form" onSubmit={(e) => { e.preventDefault(); send(); }}>
        <input aria-label="Your question" placeholder="Ask a question…" value={question} onChange={(e) => setQuestion(e.target.value)} />
        {job !== null ? <button type="button" onClick={() => api.cancelJob(job)}>Stop</button> : <button type="submit" className="primary" disabled={!question.trim()}>Ask</button>}
      </form>
    </Card>
  );
}

const NOTE_TEMPLATES: { value: NoteStyle; label: string }[] = [
  { value: "general", label: "General" },
  { value: "stand_up", label: "Stand-up" },
  { value: "one_on_one", label: "One-to-one" },
  { value: "sales", label: "Sales call" },
  { value: "interview", label: "Interview" },
  { value: "lecture", label: "Lecture" },
];

export function MeetingView({ id, back }: { id: string; back: () => void }) {
  const { attempt, say, about, state, settings } = useTacet();
  const [meeting, setMeeting] = useState<Meeting | null>(null);
  const [recording, setRecording] = useState<string | null>(null);
  const [tab, setTab] = useState<"notes" | "transcript">("notes");
  const [noteStyle, setNoteStyle] = useState<NoteStyle>(settings?.assistant.note_style ?? "general");
  const [language, setLanguage] = useState("es");
  const [showTranslation, setShowTranslation] = useState(true);
  const [naming, setNaming] = useState<string | null>(null);
  const [merging, setMerging] = useState(false);
  const [mergeFrom, setMergeFrom] = useState("");
  const [mergeInto, setMergeInto] = useState("");
  const [scrollToSec, setScrollToSec] = useState<number | null>(null);
  const [highlightId, setHighlightId] = useState<number | null>(null);
  const [sendingWebhook, setSendingWebhook] = useState(false);
  const [transcriptQuery, setTranscriptQuery] = useState("");
  const [speakerFilter, setSpeakerFilter] = useState<string | null>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const segRefs = useRef<Map<number, HTMLParagraphElement>>(new Map());

  const load = useCallback(async () => {
    const loaded = await attempt(api.meeting(id));
    if (loaded) {
      setMeeting(loaded[0]);
      setRecording((now) => (loaded[1] ? now ?? api.fileUrl(loaded[1]) : null));
    }
  }, [id, attempt]);
  useEffect(() => { load(); }, [load]);
  useEvents((event) => {
    if (event.kind === "meetings_changed" && event.id === id) load();
    if (event.kind === "job_done" && event.job.target === id) {
      if (event.error && event.job.what !== "ask") say(event.error, true);
      if (event.job.what === "notes" && event.result?.simple) say(`No language model answered, so these are simple notes. (${event.result.reason})`, true);
    }
  });

  // When a topic timestamp is clicked, switch to Transcript and scroll directly to the matching line.
  useEffect(() => {
    if (tab !== "transcript" || scrollToSec === null || !meeting) return;
    const target =
      meeting.transcript.segments.find((s) => s.end >= scrollToSec) ??
      meeting.transcript.segments[meeting.transcript.segments.length - 1];
    if (target) {
      const el = segRefs.current.get(target.id);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
      setHighlightId(target.id);
      window.setTimeout(() => setHighlightId((cur) => (cur === target.id ? null : cur)), 2500);
    }
    setScrollToSec(null);
  }, [tab, scrollToSec, meeting]);

  if (!meeting) return <div className="page"><button className="link" onClick={back}>← Meetings</button></div>;

  const jobs = (state?.jobs ?? []).filter((j) => j.target === id && j.what !== "ask");
  const notes = meeting.notes;
  const name = (key: string) => meeting.transcript.speakers.find((s) => s.key === key)?.name ?? key;
  const apply = async (work: Promise<Meeting>) => { const changed = await attempt(work); if (changed) setMeeting(changed); };
  const jump = (seconds: number) => {
    if (audio.current) {
      audio.current.currentTime = seconds;
      audio.current.play().catch(() => {});
    }
    setScrollToSec(seconds);
  };
  const translatedCount = meeting.transcript.segments.filter((s) => s.translation).length;
  const translated = translatedCount > 0;
  const partiallyTranslated = translated && translatedCount < meeting.transcript.segments.length;
  const localLlm = isLocalUrl(settings?.assistant.llm.url ?? "");
  const hasWebhook = Boolean(settings?.assistant.webhook_url?.trim());

  const pushWebhook = async () => {
    setSendingWebhook(true);
    const ok = await attempt(api.sendMeetingWebhook(id).then(() => true));
    setSendingWebhook(false);
    if (ok) say("Sent meeting recap to webhook.");
  };

  const copy = async (format: string) => {
    const text = await attempt(api.meetingText(id, format));
    if (text !== undefined) { await navigator.clipboard.writeText(text); say("Copied."); }
  };
  const save = async (format: string) => {
    const path = await attempt(api.exportMeeting(id, format));
    if (path) say(`Saved as ${path}`);
  };
  const remove = async () => {
    if (!window.confirm(`Delete “${meeting.title}” for good? Its transcript, notes and recording are removed from this computer.`)) return;
    if ((await attempt(api.deleteMeeting(id).then(() => true))) === true) back();
  };
  const doMerge = async () => {
    if (!mergeFrom || !mergeInto || mergeFrom === mergeInto) return;
    await apply(api.changeMeeting(id, { change: "merge_speakers", from: mergeFrom, into: mergeInto }));
    setMerging(false);
    setMergeFrom("");
    setMergeInto("");
  };
  const pinLine = async (start: number, speakerName: string, text: string) => {
    const raw = `${speakerName}: ${text.trim()}`;
    const note = raw.length <= 120 ? raw : `${raw.slice(0, 119)}…`;
    await apply(api.changeMeeting(id, { change: "add_bookmark", start, note }));
    say(`Pinned moment at ${clock(start)}.`);
  };
  const tQueryLow = transcriptQuery.trim().toLowerCase();
  const filteredSegments = meeting.transcript.segments.filter((s) => {
    if (speakerFilter && s.speaker !== speakerFilter) return false;
    if (!tQueryLow) return true;
    return (
      s.text.toLowerCase().includes(tQueryLow) ||
      (s.translation ?? "").toLowerCase().includes(tQueryLow) ||
      name(s.speaker).toLowerCase().includes(tQueryLow)
    );
  });

  return (
    <div className="page">
      <button className="link" onClick={back}>← Meetings</button>
      <header className="meeting-head">
        <EditableText className="title-input" label="Title" value={meeting.title} onDone={(title) => title && apply(api.changeMeeting(id, { change: "rename", title }))} />
        <p className="quiet">
          {when(meeting.started)} · {clock(meeting.seconds)}
          {meeting.app ? ` · ${meeting.app}` : ""}{meeting.file_name ? ` · from ${meeting.file_name}` : ""}
        </p>
      </header>

      <div className="toolbar">
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={tab === "notes"} onClick={() => setTab("notes")}>Notes</button>
          <button role="tab" aria-selected={tab === "transcript"} onClick={() => setTab("transcript")}>Transcript</button>
        </div>
        <span className="spacer" />
        <button onClick={() => copy("email")} title="Copy a ready-to-send follow-up email with summary, decisions and next steps">Copy email</button>
        <button onClick={() => copy("slack")} title="Copy a concise Slack / Teams recap">Copy recap</button>
        {hasWebhook && (
          <button disabled={sendingWebhook} onClick={pushWebhook} title="Push summary, decisions and action items to your configured Slack/Discord/Teams/JSON webhook">
            {sendingWebhook ? "Sending…" : "Send to webhook"}
          </button>
        )}
        <button onClick={() => copy("markdown")}>Copy</button>
        <Select label="Save as" value="" options={[{ value: "", label: "Save as…" }, ...(about?.export_formats ?? []).map((f) => ({ value: f, label: `.${f}` }))]} onChange={(f) => f && save(f)} />
        <button className="danger" onClick={remove}>Delete</button>
      </div>

      {jobs.map((j) => (
        <Card key={j.job}>
          <div className="job-line"><span>{j.what === "notes" ? "Writing notes" : j.what === "translate" ? "Translating" : j.what}: {j.stage}</span><button className="link" onClick={() => api.cancelJob(j.job)}>Cancel</button></div>
          <Progress done={j.done} label={j.what} />
        </Card>
      ))}

      {recording && (
        <Card>
          <div className="job-line">
            <audio ref={audio} controls src={recording} />
            <button className="link" onClick={() => window.confirm("Delete the recording and keep the words?") && apply(api.changeMeeting(id, { change: "delete_recording" }))}>Delete recording</button>
          </div>
        </Card>
      )}

      {tab === "notes" && (
        <div className="columns wide-left">
          <div>
            <Card
              title="Notes"
              aside={
                <div className="notes-controls">
                  <Select label="Note template" value={noteStyle} options={NOTE_TEMPLATES} onChange={(v) => setNoteStyle(v as NoteStyle)} />
                  <button onClick={() => attempt(api.writeNotes(id, noteStyle))} disabled={jobs.some((j) => j.what === "notes")}>
                    {notes ? "Write again" : "Write notes"}
                  </button>
                </div>
              }
            >
              {!notes && <p className="quiet">No notes yet.</p>}
              {notes && (
                <div className="notes">
                  <p>{notes.summary}</p>
                  {notes.key_points.length > 0 && (<><h4>Key points</h4><ul>{notes.key_points.map((p, i) => <li key={i}>{p}</li>)}</ul></>)}
                  {notes.decisions.length > 0 && (<><h4>Decisions</h4><ul>{notes.decisions.map((p, i) => <li key={i}>{p}</li>)}</ul></>)}
                  {notes.action_items.length > 0 && (
                    <>
                      <h4>To do</h4>
                      <ul className="actions">
                        {notes.action_items.map((a, i) => (
                          <li key={i} className={a.done ? "done" : ""}>
                            <label>
                              <input type="checkbox" checked={a.done} onChange={(e) => apply(api.changeMeeting(id, { change: "action_done", index: i, done: e.target.checked }))} />
                              <span>{a.task}{a.owner && <b> — {a.owner}</b>}{a.due && <small> · {a.due}</small>}</span>
                            </label>
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                  {notes.questions.length > 0 && (<><h4>Open questions</h4><ul>{notes.questions.map((p, i) => <li key={i}>{p}</li>)}</ul></>)}
                  {notes.topics.length > 0 && (
                    <>
                      <h4>Topics</h4>
                      <ul className="topics">
                        {notes.topics.map((t, i) => (
                          <li key={i}>
                            {t.start !== null && <button className="time" onClick={() => { setTab("transcript"); jump(t.start ?? 0); }}>{clock(t.start)}</button>}
                            <b>{t.title}</b> {t.summary}
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                  <p className="quiet small">
                    {notes.made_with === "built-in"
                      ? "Simple notes made by Tacet itself, without a language model."
                      : localLlm
                        ? `Written by ${notes.made_with} on this computer.`
                        : `Written by ${notes.made_with}.`}{" "}
                    Check anything important against the transcript.
                  </p>
                </div>
              )}
            </Card>
            <MeetingChat id={id} />
          </div>
          <div>
            {(meeting.bookmarks?.length ?? 0) > 0 && (
              <Card title={`Pinned moments (${meeting.bookmarks.length})`}>
                <ul className="topics">
                  {meeting.bookmarks.map((b, i) => (
                    <li key={`${b.start}-${i}`} className="bookmark-item">
                      <button className="time" onClick={() => { setTab("transcript"); setSpeakerFilter(null); setTranscriptQuery(""); jump(b.start); }}>
                        {clock(b.start)}
                      </button>
                      <span>{b.note || "Pinned moment"}</span>
                      <button
                        className="link small"
                        aria-label="Remove pinned moment"
                        title="Remove pinned moment"
                        onClick={() => apply(api.changeMeeting(id, { change: "remove_bookmark", index: i }))}
                      >
                        ×
                      </button>
                    </li>
                  ))}
                </ul>
              </Card>
            )}
            {(() => {
              const shares = talkTime(meeting);
              const tips = speakingInsights(shares);
              return (
                <Card title="Talk time & insights">
                  {tips.length > 0 && (
                    <ul className="insights-box">
                      {tips.map((tip, i) => <li key={i}>{tip}</li>)}
                    </ul>
                  )}
                  <ul className="talk-list">
                    {shares.map((t) => {
                      const badge = paceBadge(t.pace);
                      const fillers = t.fillers ?? 0;
                      const qs = t.questions ?? 0;
                      return (
                        <li key={t.speaker}>
                          <div className="talk-name">
                            <span>
                              {t.name}
                              {badge && <span className={`pill ${badge.ok ? "ok" : ""}`}>{badge.label}</span>}
                            </span>
                            <span>{clock(t.seconds)} · {Math.round(t.share * 100)}%</span>
                          </div>
                          <div className="bar"><div style={{ width: `${t.share * 100}%` }} className={t.speaker === "me" ? "me" : ""} /></div>
                          <small className="quiet">
                            {t.pace > 0 ? `${Math.round(t.pace)} wpm` : `${t.words} words`}
                            {t.longest_monologue >= 10 ? ` · longest ${clock(t.longest_monologue)}` : ""}
                            {fillers > 0 ? ` · ${fillers} filler${fillers === 1 ? "" : "s"}` : ""}
                            {qs > 0 ? ` · ${qs} question${qs === 1 ? "" : "s"}` : ""}
                          </small>
                        </li>
                      );
                    })}
                  </ul>
                </Card>
              );
            })()}
          </div>
        </div>
      )}

      {tab === "transcript" && (
        <Card
          title="What was said"
          aside={
            <span className="inline">
              {translated && <label className="inline"><input type="checkbox" checked={showTranslation} onChange={(e) => setShowTranslation(e.target.checked)} /> Show translation</label>}
              <Select label="Translate into" value={language} options={(about?.languages ?? []).map(([code, label]) => ({ value: code, label }))} onChange={setLanguage} />
              {partiallyTranslated && (
                <button disabled={jobs.some((j) => j.what === "translate")} onClick={() => attempt(api.translateMeeting(id, language, false))}>
                  Translate remaining
                </button>
              )}
              <button disabled={jobs.some((j) => j.what === "translate")} onClick={() => attempt(api.translateMeeting(id, language, true))}>
                {translated ? "Re-translate" : "Translate"}
              </button>
            </span>
          }
        >
          <div className="transcript-filter">
            <input
              type="search"
              aria-label="Filter transcript"
              placeholder="Filter transcript by keyword…"
              value={transcriptQuery}
              onChange={(e) => setTranscriptQuery(e.target.value)}
            />
            {(speakerFilter || transcriptQuery.trim()) && (
              <>
                <span className="quiet small">
                  {filteredSegments.length} of {meeting.transcript.segments.length} lines
                </span>
                <button className="link small" onClick={() => { setSpeakerFilter(null); setTranscriptQuery(""); }}>
                  Clear filter
                </button>
              </>
            )}
          </div>
          <div className="speakers">
            {meeting.transcript.speakers.map((s) =>
              naming === s.key ? (
                <EditableText key={s.key} autoFocus label={`Name of ${s.name}`} value={s.name} onDone={(name) => { setNaming(null); if (name) apply(api.changeMeeting(id, { change: "rename_speaker", speaker: s.key, name })); }} />
              ) : (
                <span key={s.key} className={`speaker-chip ${speakerFilter === s.key ? "active" : ""}`}>
                  <button
                    className="speaker-filter-btn"
                    title={speakerFilter === s.key ? "Show all speakers" : `Filter transcript to ${s.name}`}
                    onClick={() => setSpeakerFilter((cur) => (cur === s.key ? null : s.key))}
                  >
                    {s.name}
                  </button>
                  <button className="speaker-edit-btn" title={`Rename ${s.name}`} aria-label={`Rename ${s.name}`} onClick={() => setNaming(s.key)}>
                    ✎
                  </button>
                </span>
              ),
            )}
            {meeting.transcript.speakers.length >= 2 && (
              <button className="link small" onClick={() => setMerging((v) => !v)}>
                {merging ? "Done merging" : "Merge duplicate speakers"}
              </button>
            )}
          </div>
          {merging && meeting.transcript.speakers.length >= 2 && (
            <div className="merge-bar">
              <span className="small quiet">Merge</span>
              <Select
                label="Speaker to merge from"
                value={mergeFrom}
                options={[{ value: "", label: "Select speaker…" }, ...meeting.transcript.speakers.map((s) => ({ value: s.key, label: s.name }))]}
                onChange={setMergeFrom}
              />
              <span className="small quiet">into</span>
              <Select
                label="Speaker to merge into"
                value={mergeInto}
                options={[{ value: "", label: "Select target…" }, ...meeting.transcript.speakers.filter((s) => s.key !== mergeFrom).map((s) => ({ value: s.key, label: s.name }))]}
                onChange={setMergeInto}
              />
              <button className="primary" disabled={!mergeFrom || !mergeInto || mergeFrom === mergeInto} onClick={doMerge}>Merge</button>
            </div>
          )}
          <div className="transcript">
            {filteredSegments.length === 0 && (
              <p className="quiet">No transcript lines match the current filter.</p>
            )}
            {filteredSegments.map((l) => (
              <p
                key={l.id}
                ref={(el) => {
                  if (el) segRefs.current.set(l.id, el);
                  else segRefs.current.delete(l.id);
                }}
                className={`${l.speaker === "me" ? "me" : ""} ${highlightId === l.id ? "highlight" : ""}`.trim()}
              >
                <button className="time" disabled={!recording} onClick={() => jump(l.start)}>{clock(l.start)}</button>
                <b>{name(l.speaker)}</b> {l.text}
                <button
                  className="pin-line"
                  title="Pin this moment"
                  onClick={() => pinLine(l.start, name(l.speaker), l.text)}
                >
                  Pin
                </button>
                {showTranslation && l.translation && <span className="translation">{l.translation}</span>}
              </p>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
