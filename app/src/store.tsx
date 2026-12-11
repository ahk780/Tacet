// What the whole window shares: the settings, what Tacet is doing right now, and the
// messages for the user. Pages read it with useTacet().

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, type About, type AppEvent, type AppState, type InterpreterEvent, type Settings } from "./api";

interface Tacet {
  about: About | null;
  settings: Settings | null;
  state: AppState | null;
  /** Change the settings: the window shows the change at once, Tacet follows. */
  change: (edit: (settings: Settings) => void) => void;
  /** Hear what Tacet announces while a page is open. */
  subscribe: (handler: (event: AppEvent) => void) => () => void;
  /** Show a message at the bottom of the window. */
  say: (text: string, bad?: boolean) => void;
  /** Do something that may fail; the failure is shown to the user. */
  attempt: <T>(work: Promise<T>) => Promise<T | undefined>;
  messages: { id: number; text: string; bad: boolean }[];
  dismiss: (id: number) => void;
  /** Persistent history of what the interpreter said while the app is open. */
  interpreterLog: InterpreterEvent[];
  clearInterpreterLog: () => void;
}

const Context = createContext<Tacet | null>(null);

export function useTacet(): Tacet {
  const value = useContext(Context);
  if (!value) throw new Error("useTacet outside the provider");
  return value;
}

/** Run a handler for every event while the calling page is shown. */
export function useEvents(handler: (event: AppEvent) => void) {
  const { subscribe } = useTacet();
  const latest = useRef(handler);
  latest.current = handler;
  useEffect(() => subscribe((event) => latest.current(event)), [subscribe]);
}

export function Provider({ children }: { children: ReactNode }) {
  const [about, setAbout] = useState<About | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [state, setState] = useState<AppState | null>(null);
  const [messages, setMessages] = useState<Tacet["messages"]>([]);
  const [interpreterLog, setInterpreterLog] = useState<InterpreterEvent[]>([]);
  const handlers = useRef(new Set<(event: AppEvent) => void>());
  const nextMessage = useRef(1);
  const latestSettings = useRef<Settings | null>(null);
  latestSettings.current = settings;
  const saveTimer = useRef<number | null>(null);
  const savesInFlight = useRef(0);
  const clearInterpreterLog = useCallback(() => setInterpreterLog([]), []);

  const say = useCallback((text: string, bad = false) => {
    const id = nextMessage.current++;
    setMessages((all) => [...all.slice(-3), { id, text, bad }]);
    window.setTimeout(() => setMessages((all) => all.filter((m) => m.id !== id)), bad ? 12000 : 5000);
  }, []);
  const dismiss = useCallback((id: number) => setMessages((all) => all.filter((m) => m.id !== id)), []);

  const attempt = useCallback(
    async <T,>(work: Promise<T>): Promise<T | undefined> => {
      try {
        return await work;
      } catch (e) {
        const text = String(e);
        // Say where the missing piece is to be had.
        say(/installed yet/.test(text) ? `${text} Install one on the Models page.` : text, true);
        return undefined;
      }
    },
    [say],
  );

  const subscribe = useCallback((handler: (event: AppEvent) => void) => {
    handlers.current.add(handler);
    return () => {
      handlers.current.delete(handler);
    };
  }, []);

  const change = useCallback(
    (edit: (settings: Settings) => void) => {
      const current = latestSettings.current;
      if (!current) return;
      const next: Settings = structuredClone(current);
      edit(next);
      latestSettings.current = next;
      setSettings(next);
      // Debounce rapid slider drags so settings.json is not rewritten on every pixel and stale
      // settings events never overwrite an in-progress drag.
      if (saveTimer.current !== null) window.clearTimeout(saveTimer.current);
      saveTimer.current = window.setTimeout(() => {
        saveTimer.current = null;
        const snapshot = latestSettings.current;
        if (!snapshot) return;
        savesInFlight.current += 1;
        api
          .setSettings(snapshot)
          .catch((e) => {
            say(String(e), true);
            api.settings().then((fresh) => {
              latestSettings.current = fresh;
              setSettings(fresh);
            }).catch(() => {});
          })
          .finally(() => {
            savesInFlight.current = Math.max(0, savesInFlight.current - 1);
          });
      }, 120);
    },
    [say],
  );

  // Once: who we are, the settings, and Tacet's announcements.
  useEffect(() => {
    api.about().then(setAbout).catch(() => {});
    api.settings().then(setSettings).catch((e) => say(String(e), true));
    const stop = api.onEvent((event) => {
      if (event.kind === "settings" && saveTimer.current === null && savesInFlight.current === 0) {
        api.settings().then(setSettings).catch(() => {});
      }
      if (event.kind === "interpreted") {
        setInterpreterLog((all) => [...all.slice(-49), event.event]);
      }
      if (event.kind === "problem") say(event.message, true);
      handlers.current.forEach((handler) => handler(event));
    });
    return () => {
      if (saveTimer.current !== null) window.clearTimeout(saveTimer.current);
      stop.then((off) => off());
    };
  }, [say]);

  // What Tacet is doing, five times a second while the window is visible (for the meters).
  useEffect(() => {
    let alive = true;
    const tick = () => {
      if (document.visibilityState === "visible") {
        api.state().then((s) => alive && setState(s)).catch(() => {});
      }
    };
    tick();
    const timer = window.setInterval(tick, 200);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  // Light or dark, as chosen or following live OS appearance changes.
  useEffect(() => {
    const theme = settings?.general.theme ?? "system";
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      const dark = theme === "dark" || (theme === "system" && media.matches);
      document.documentElement.dataset.theme = dark ? "dark" : "light";
    };
    apply();
    if (theme === "system") {
      media.addEventListener("change", apply);
      return () => media.removeEventListener("change", apply);
    }
  }, [settings?.general.theme]);

  const value = useMemo<Tacet>(
    () => ({ about, settings, state, change, subscribe, say, attempt, messages, dismiss, interpreterLog, clearInterpreterLog }),
    [about, settings, state, change, subscribe, say, attempt, messages, dismiss, interpreterLog, clearInterpreterLog],
  );
  return <Context.Provider value={value}>{children}</Context.Provider>;
}
