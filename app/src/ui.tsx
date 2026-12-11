// The few building blocks every page uses.

import type { ReactNode } from "react";

export function Card({ title, aside, children, className }: { title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${className ?? ""}`}>
      {(title || aside) && (
        <header className="card-head">
          <h2>{title}</h2>
          <div className="card-aside">{aside}</div>
        </header>
      )}
      {children}
    </section>
  );
}

export function Toggle({ on, onChange, label, disabled }: { on: boolean; onChange: (on: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button type="button" role="switch" aria-checked={on} aria-label={label} disabled={disabled} className={`toggle ${on ? "on" : ""}`} onClick={() => onChange(!on)}>
      <span />
    </button>
  );
}

/** A setting on one line: what it is, a word about it, and the control. */
export function Row({ title, hint, children }: { title: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="row">
      <div className="row-text">
        <div className="row-title">{title}</div>
        {hint && <div className="row-hint">{hint}</div>}
      </div>
      <div className="row-control">{children}</div>
    </div>
  );
}

export function Slider({ value, min, max, step, onChange, label, unit }: { value: number; min: number; max: number; step: number; onChange: (v: number) => void; label: string; unit?: string }) {
  return (
    <span className="slider">
      <input type="range" aria-label={label} min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <output>
        {Math.round(value * 100) / 100}
        {unit}
      </output>
    </span>
  );
}

/** A level meter from -60 dBFS to full scale, with glowing peak hold. */
export function Meter({ db, peak, label }: { db: number; peak?: number; label: string }) {
  const part = (v: number) => Math.max(0, Math.min(1, (v + 60) / 60));
  return (
    <div className="meter" role="meter" aria-label={label} aria-valuemin={-60} aria-valuemax={0} aria-valuenow={Math.round(Math.max(-60, db))}>
      <div className="meter-fill" style={{ width: `${part(db) * 100}%` }} />
      {peak !== undefined && peak > -60 && <div className="meter-peak" style={{ left: `${part(peak) * 100}%` }} />}
    </div>
  );
}

export function Progress({ done, label }: { done: number; label?: string }) {
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(done * 100)}>
      <div style={{ width: `${Math.max(2, done * 100)}%` }} />
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <div className="empty-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24">
          <path d="M5 5h14v10H9l-4 4z" />
        </svg>
      </div>
      <h3>{title}</h3>
      {children}
    </div>
  );
}

/** A choice from a list. `value` of "" stands for "none". */
export function Select({ value, options, onChange, label }: { value: string; options: { value: string; label: string }[]; onChange: (value: string) => void; label: string }) {
  return (
    <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  );
}
