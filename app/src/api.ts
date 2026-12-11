// Everything the window knows about Tacet comes through here: the shapes of what the
// application sends, and one function for each thing the window can ask of it.

import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type DeviceSelector = { by: "default" } | { by: "communications" } | { by: "id"; value: string } | { by: "name"; value: string };
export type MicrophoneOutput = { to: "auto" } | { to: "none" } | { to: "device"; device: DeviceSelector };
export type NoiseModel = "dpdf_net2" | "deep_filter_net3" | "dpdf_net8";
export type PipelinePreset = "balanced" | "noisy_office" | "echoey_room" | "studio_voice" | "low_latency";

export interface Pipeline {
  high_pass: boolean;
  echo_cancellation: boolean;
  neural_echo: boolean;
  noise_cancellation: boolean;
  noise_model: NoiseModel;
  noise_attenuation_db: number;
  voice_focus: boolean;
  voice_focus_strength: number;
  dereverb: boolean;
  dereverb_strength: number;
  studio_voice: boolean;
  studio_voice_strength: number;
  noise_gate: boolean;
  auto_gain: boolean;
  target_level_db: number;
  output_gain_db: number;
  limiter: boolean;
}

export interface EngineConfig {
  microphone: { enabled: boolean; device: DeviceSelector; output: MicrophoneOutput; muted: boolean; pipeline: Pipeline };
  speaker: { enabled: boolean; source: DeviceSelector | null; output: DeviceSelector; pipeline: Pipeline; monitor: boolean };
}

export interface LlmSettings {
  api: "ollama" | "open_ai";
  url: string;
  model: string;
  key: string | null;
  context: number;
  temperature: number;
  cpu_only: boolean;
}

export type NoteStyle = "general" | "stand_up" | "one_on_one" | "sales" | "interview" | "lecture";

export interface Settings {
  engine: EngineConfig;
  assistant: {
    my_name: string;
    transcriber: string | null;
    language: string | null;
    label_speakers: boolean;
    interim: boolean;
    record_audio: boolean;
    notes_automatically: boolean;
    note_style: NoteStyle;
    note_instructions: string;
    notes_language: string | null;
    llm: LlmSettings;
    translate_captions_to: string | null;
    start_with_calls: boolean;
    more_call_apps: string[];
    vocabulary: string[];
    calendar_ics: string;
    webhook_url: string;
  };
  interpreter: { to: string; from: string | null; translate: boolean; voice_model: string | null; voice: number | null; speed: number };
  general: {
    start_with_system: boolean;
    start_hidden: boolean;
    start_engine: boolean;
    close_to_tray: boolean;
    mute_hotkey: string;
    toggle_hotkey: string;
    pin_hotkey: string;
    theme: "system" | "light" | "dark";
  };
}

export interface DeviceInfo {
  id: string;
  name: string;
  direction: "capture" | "render";
  is_default: boolean;
  is_default_communications: boolean;
  sample_rate: number;
  channels: number;
  virtual_kind: string | null;
}

export interface EchoStats {
  echo_return_loss_db: number | null;
  echo_return_loss_enhancement_db: number | null;
  delay_ms: number | null;
}

export interface RouteStatus {
  state: "off" | "starting" | "running" | "error";
  message: string | null;
  input_device: string | null;
  output_device: string | null;
  processing: boolean;
  input_level_db: number;
  input_peak_db: number;
  output_level_db: number;
  output_peak_db: number;
  reduction_db: number;
  speech: boolean;
  speaking_while_muted: boolean;
  clipping: boolean;
  talk_seconds: number;
  seconds: number;
  gain_db: number;
  limiter_reduction_db: number;
  latency_ms: number;
  drift_ppm: number;
  cpu_load: number;
  underruns: number;
  overruns: number;
  echo: EchoStats | null;
  voice_isolator: string | null;
}

export interface EngineStatus {
  microphone: RouteStatus;
  speaker: RouteStatus;
  virtual_microphone: { kind: string; sink: DeviceInfo; source: DeviceInfo } | null;
  listeners: { pid: number; name: string }[];
}

export type Channel = "me" | "them" | "file";
export interface Speaker { key: string; name: string }
export interface Segment { id: number; channel: Channel; speaker: string; start: number; end: number; text: string; translation?: string }
export interface Transcript { speakers: Speaker[]; segments: Segment[] }
export interface ActionItem { task: string; owner: string | null; due: string | null; done: boolean }
export interface GlobalActionItem {
  meeting_id: string;
  meeting_title: string;
  started: string;
  index: number;
  task: string;
  owner: string | null;
  due: string | null;
  done: boolean;
}
export interface CalendarEvent {
  uid: string;
  title: string;
  start: string;
  end: string;
  start_unix: number;
  end_unix: number;
  location: string | null;
  meeting_url: string | null;
  attendees: string[];
  all_day: boolean;
}
export interface Notes {
  title: string | null;
  summary: string;
  key_points: string[];
  decisions: string[];
  action_items: ActionItem[];
  questions: string[];
  topics: { title: string; start: number | null; summary: string }[];
  made_with: string;
  made_at: string;
}
export interface Bookmark {
  start: number;
  note: string;
}
export interface Meeting {
  id: string;
  title: string;
  started: string;
  seconds: number;
  app: string | null;
  source: "live" | "file";
  file_name: string | null;
  transcript: Transcript;
  notes: Notes | null;
  bookmarks: Bookmark[];
  recording: string | null;
}
export interface MeetingInfo {
  id: string;
  title: string;
  started: string;
  seconds: number;
  app: string | null;
  source: "live" | "file";
  speakers: string[];
  words: number;
  has_notes: boolean;
  has_recording: boolean;
  open_actions: number;
  bookmarks: number;
  preview: string;
}
export interface MeetingHit { meeting: MeetingInfo; in_title: boolean; in_notes: boolean; places: { segment: number; start: number; speaker: string; excerpt: string }[] }
export interface KnownPerson { name: string; samples: number }
export interface TalkShare {
  speaker: string;
  name: string;
  seconds: number;
  share: number;
  words: number;
  pace: number;
  longest_monologue: number;
  fillers?: number;
  questions?: number;
}

export interface LiveState {
  meeting: MeetingInfo;
  seconds: number;
  status: { seconds: [number, number]; segments: number; backlog_seconds: number; me_speaking: boolean; them_speaking: boolean; load: number };
  talk_time: TalkShare[];
  bookmarks: Bookmark[];
  automatic: boolean;
}
export interface JobInfo { job: number; what: string; target: string; stage: string; done: number }
export interface AppState {
  engine_running: boolean;
  engine: EngineStatus | null;
  meeting: LiveState | null;
  interpreter_running: boolean;
  interpreter_waiting: number;
  jobs: JobInfo[];
}

export type LiveEvent =
  | { kind: "interim"; channel: Channel; start: number; end: number; text: string; settled: string }
  | { kind: "segment"; segment: Segment }
  | { kind: "speaker"; speaker: Speaker };
export type InterpreterEvent =
  | { kind: "spoken"; id: number; original: string; spoken: string; seconds: number; took: number }
  | { kind: "failed"; id: number; message: string };
export type AppEvent =
  | { kind: "settings" }
  | { kind: "engine"; running: boolean }
  | { kind: "meeting_started"; meeting: MeetingInfo }
  | { kind: "live"; meeting: string; event: LiveEvent }
  | { kind: "translation"; meeting: string; segment: number; text: string }
  | { kind: "meeting_ended"; id: string; meeting: MeetingInfo | null }
  | { kind: "meetings_changed"; id: string }
  | { kind: "job"; job: JobInfo }
  | { kind: "job_text"; job: number; text: string }
  | { kind: "job_done"; job: JobInfo; error: string | null; result: any }
  | { kind: "interpreter"; running: boolean }
  | { kind: "interpreted"; event: InterpreterEvent }
  | { kind: "models" }
  | { kind: "problem"; message: string };

/** The kept sample of the user's own voice. */
export interface VoiceSample { seconds: number; recorded: number }

export interface ModelStatus {
  id: string;
  name: string;
  kind: string;
  bytes: number;
  licence: string;
  author: string;
  languages: string;
  about: string;
  recommended: boolean;
  installed: boolean;
  partial_bytes: number;
}
export interface About {
  version: string;
  data_folder: string;
  meetings_folder: string;
  models_folder: string;
  languages: [string, string][];
  export_formats: string[];
}
export interface Found { api: "ollama" | "open_ai"; url: string; name: string; models: string[] }
export interface VoiceInfo { id: number; name: string; description: string; languages: string[] }
export interface ChatMessage { role: "system" | "user" | "assistant"; content: string }
export type MeetingChange =
  | { change: "rename"; title: string }
  | { change: "rename_speaker"; speaker: string; name: string }
  | { change: "merge_speakers"; from: string; into: string }
  | { change: "action_done"; index: number; done: boolean }
  | { change: "add_bookmark"; start: number; note: string }
  | { change: "remove_bookmark"; index: number }
  | { change: "delete_recording" };

export const api = {
  about: () => invoke<About>("about"),
  state: () => invoke<AppState>("get_state"),
  settings: () => invoke<Settings>("get_settings"),
  setSettings: (settings: Settings) => invoke<void>("set_settings", { settings }),
  applyPreset: (preset: PipelinePreset) => invoke<void>("apply_preset", { preset }),
  devices: () => invoke<{ devices: DeviceInfo[]; virtual_microphone: string | null }>("devices"),
  setEngine: (on: boolean) => invoke<void>("set_engine", { on }),
  resetStatistics: () => invoke<void>("reset_statistics"),
  startMeeting: (title?: string) => invoke<MeetingInfo>("start_meeting", { title: title ?? null }),
  pinLiveMoment: (note?: string) => invoke<Bookmark>("pin_live_moment", { note: note ?? null }),
  knownVoices: () => invoke<KnownPerson[]>("known_voices"),
  forgetKnownVoice: (name: string) => invoke<boolean>("forget_known_voice", { name }),
  actionItems: () => invoke<GlobalActionItem[]>("action_items"),
  calendarEvents: () => invoke<CalendarEvent[]>("calendar_events"),
  pickCalendarFile: () => invoke<string | null>("pick_calendar_file"),
  sendMeetingWebhook: (id: string) => invoke<void>("send_meeting_webhook", { id }),
  installVirtualCable: () => invoke<string>("install_virtual_cable"),
  stopMeeting: () => invoke<MeetingInfo | null>("stop_meeting"),
  liveMeeting: () => invoke<Meeting | null>("live_meeting"),
  meetings: () => invoke<MeetingInfo[]>("meetings"),
  meeting: (id: string) => invoke<[Meeting, string | null]>("meeting", { id }),
  searchMeetings: (query: string) => invoke<MeetingHit[]>("search_meetings", { query }),
  changeMeeting: (id: string, change: MeetingChange) => invoke<Meeting>("change_meeting", { id, change }),
  deleteMeeting: (id: string) => invoke<void>("delete_meeting", { id }),
  meetingText: (id: string, format: string) => invoke<string>("meeting_text", { id, format }),
  exportMeeting: (id: string, format: string) => invoke<string | null>("export_meeting", { id, format }),
  importRecording: (meOnTheLeft: boolean) => invoke<number | null>("import_recording", { meOnTheLeft }),
  writeNotes: (id: string, style?: NoteStyle) => invoke<number>("write_notes", { id, style: style ?? null }),
  ask: (id: string, question: string, history: ChatMessage[]) => invoke<number>("ask", { id, question, history }),
  askAllMeetings: (question: string, history: ChatMessage[]) => invoke<number>("ask_all_meetings", { question, history }),
  translateMeeting: (id: string, to: string, again = true) => invoke<number>("translate_meeting", { id, to, again }),
  cancelJob: (job: number) => invoke<void>("cancel_job", { job }),
  models: () => invoke<ModelStatus[]>("models"),
  installModels: (ids: string[]) => invoke<number>("install_models", { ids }),
  removeModel: (id: string) => invoke<void>("remove_model", { id }),
  detectLlm: () => invoke<Found[]>("detect_llm"),
  llmModels: (settings: LlmSettings) => invoke<string[]>("llm_models", { settings }),
  setInterpreter: (on: boolean) => invoke<void>("set_interpreter", { on }),
  voices: (language: string) => invoke<VoiceInfo[]>("voices", { language }),
  voiceSample: () => invoke<VoiceSample | null>("voice_sample"),
  voiceSampleText: () => invoke<string[]>("voice_sample_text"),
  recordVoiceSample: () => invoke<number>("record_voice_sample"),
  deleteVoiceSample: () => invoke<void>("delete_voice_sample"),
  previewVoice: (language: string, voice: number | null, speed: number, text: string) => invoke<string>("preview_voice", { language, voice, speed, text }),
  recordTest: (seconds: number) => invoke<number>("record_test", { seconds }),
  setMiniMode: (mini: boolean) => invoke<boolean>("set_mini_mode", { mini }),
  openPlace: (place: string) => invoke<void>("open_place", { place }),
  /** The address the window can play a file of Tacet's from. */
  fileUrl: (path: string) => `${convertFileSrc(path)}?t=${Date.now()}`,
  /** Hear what the application announces. Returns how to stop listening. */
  onEvent: (handler: (event: AppEvent) => void) => listen<AppEvent>("tacet", (e) => handler(e.payload)),
  onMiniMode: (handler: (mini: boolean) => void) => listen<boolean>("tacet-mini", (e) => handler(e.payload)),
};

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rest = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${rest}` : `${m}:${rest}`;
}

export function megabytes(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

export function when(started: string): string {
  const date = new Date(started);
  if (isNaN(date.getTime())) return started;
  return date.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}
