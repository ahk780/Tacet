//! Read-only iCalendar (`.ics`) calendar integration.
//!
//! Reads either a local `.ics` file or any read-only `https://` / `webcal://` ICS feed
//! (Google Calendar private link, Outlook/Office 365 ICS, Apple iCloud, Nextcloud, Proton).
//! Zero OAuth tokens, zero Tacet cloud servers: everything is parsed locally on this computer.

use anyhow::{anyhow, bail, Context, Result};
use chrono::{Datelike, Days, Local, NaiveDate, NaiveDateTime, TimeZone, Utc, Weekday};
use serde::{Deserialize, Serialize};

/// One upcoming or in-progress calendar event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalendarEvent {
    pub uid: String,
    pub title: String,
    /// RFC 3339 local start timestamp.
    pub start: String,
    /// RFC 3339 local end timestamp.
    pub end: String,
    pub start_unix: i64,
    pub end_unix: i64,
    pub location: Option<String>,
    /// Video call link found in `LOCATION`, `DESCRIPTION`, or `URL` (Zoom, Meet, Teams, Webex, Jitsi).
    pub meeting_url: Option<String>,
    pub attendees: Vec<String>,
    pub all_day: bool,
}

/// Load upcoming events within `[now - 15 min .. now + horizon_hours]` from a local `.ics` path
/// or a read-only `https://` / `webcal://` ICS feed URL.
pub fn load_upcoming(source: &str, horizon_hours: i64) -> Result<Vec<CalendarEvent>> {
    let raw = read_source(source)?;
    Ok(parse_ics(&raw, Local::now().timestamp(), horizon_hours))
}

/// Pick the non-all-day event currently happening (or starting within the next 10 minutes),
/// preferring the one whose start time is closest to `now_unix`.
pub fn active_event(events: &[CalendarEvent], now_unix: i64) -> Option<&CalendarEvent> {
    events
        .iter()
        .filter(|e| !e.all_day && e.start_unix <= now_unix + 600 && e.end_unix >= now_unix - 300)
        .min_by_key(|e| (e.start_unix - now_unix).abs())
}

fn read_source(source: &str) -> Result<String> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if let Some(rest) = trimmed.strip_prefix("webcal://").or_else(|| trimmed.strip_prefix("WEBCAL://")) {
        return fetch_url(&format!("https://{rest}"));
    }
    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        return fetch_url(trimmed);
    }
    std::fs::read_to_string(trimmed).with_context(|| format!("Could not read calendar file \"{trimmed}\""))
}

fn fetch_url(url: &str) -> Result<String> {
    use std::io::Read;
    let timeouts = crate::http::Timeouts {
        connect: std::time::Duration::from_secs(5),
        idle: std::time::Duration::from_secs(10),
        total: Some(std::time::Duration::from_secs(15)),
    };
    let response = crate::http::agent(timeouts)
        .get(url)
        .call()
        .map_err(|e| anyhow!("Could not load calendar feed: {e}"))?;
    let mut text = String::new();
    response
        .into_body()
        .into_reader()
        .take(4 * 1024 * 1024)
        .read_to_string(&mut text)
        .context("Could not read calendar feed body")?;
    if !text.contains("BEGIN:VCALENDAR") {
        bail!("That address did not return an iCalendar (.ics) file.");
    }
    Ok(text)
}

/// Parse RFC 5545 `.ics` text into concrete events overlapping `[now_unix - 900 .. now_unix + horizon_hours * 3600]`.
pub fn parse_ics(ics: &str, now_unix: i64, horizon_hours: i64) -> Vec<CalendarEvent> {
    let window_start = now_unix - 900;
    let window_end = now_unix + horizon_hours.max(1) * 3600;
    let lines = unfold(ics);

    let mut events = Vec::new();
    let mut in_event = false;
    let mut cur = RawEvent::default();

    for line in lines {
        let upper = line.to_ascii_uppercase();
        if upper == "BEGIN:VEVENT" {
            in_event = true;
            cur = RawEvent::default();
            continue;
        }
        if upper == "END:VEVENT" {
            if in_event {
                expand_event(&cur, window_start, window_end, &mut events);
            }
            in_event = false;
            continue;
        }
        if !in_event {
            continue;
        }
        let Some((left, value)) = line.split_once(':') else { continue };
        let mut parts = left.split(';');
        let prop = parts.next().unwrap_or("").to_ascii_uppercase();
        let params: Vec<&str> = parts.collect();
        match prop.as_str() {
            "UID" => cur.uid = value.trim().to_string(),
            "SUMMARY" => cur.summary = unescape(value.trim()),
            "LOCATION" => {
                let s = unescape(value.trim());
                if !s.is_empty() {
                    cur.location = Some(s);
                }
            }
            "DESCRIPTION" => cur.description = Some(unescape(value.trim())),
            "URL" => cur.url = Some(value.trim().to_string()),
            "STATUS" => cur.cancelled = value.trim().eq_ignore_ascii_case("CANCELLED"),
            "DTSTART" => cur.start = parse_datetime(value.trim(), &params),
            "DTEND" => cur.end = parse_datetime(value.trim(), &params),
            "DURATION" => cur.duration_secs = parse_duration(value.trim()),
            "RRULE" => cur.rrule = Some(value.trim().to_string()),
            "EXDATE" => {
                for item in value.split(',') {
                    if let Some((ts, _)) = parse_datetime(item.trim(), &params) {
                        cur.exdates.push(ts);
                    }
                }
            }
            "ATTENDEE" => {
                if let Some(name) = parse_attendee(&params, value) {
                    if !cur.attendees.iter().any(|a| a.eq_ignore_ascii_case(&name)) {
                        cur.attendees.push(name);
                    }
                }
            }
            _ => {}
        }
    }

    events.sort_by(|a, b| a.start_unix.cmp(&b.start_unix).then(a.title.cmp(&b.title)));
    events.dedup_by(|a, b| a.uid == b.uid && a.start_unix == b.start_unix);
    events
}

#[derive(Default)]
struct RawEvent {
    uid: String,
    summary: String,
    location: Option<String>,
    description: Option<String>,
    url: Option<String>,
    cancelled: bool,
    start: Option<(i64, bool)>,
    end: Option<(i64, bool)>,
    duration_secs: Option<i64>,
    rrule: Option<String>,
    exdates: Vec<i64>,
    attendees: Vec<String>,
}

fn expand_event(raw: &RawEvent, window_start: i64, window_end: i64, out: &mut Vec<CalendarEvent>) {
    if raw.cancelled || raw.summary.trim().is_empty() {
        return;
    }
    let Some((start_ts, all_day)) = raw.start else { return };
    let default_dur = if all_day { 86_400 } else { 1800 };
    let dur = raw
        .end
        .map(|(e, _)| (e - start_ts).max(60))
        .or(raw.duration_secs)
        .unwrap_or(default_dur);

    let meeting_url = raw
        .url
        .as_deref()
        .and_then(extract_meeting_url)
        .or_else(|| raw.location.as_deref().and_then(extract_meeting_url))
        .or_else(|| raw.description.as_deref().and_then(extract_meeting_url));

    let make = |s: i64| -> CalendarEvent {
        let e = s + dur;
        CalendarEvent {
            uid: if raw.uid.is_empty() { format!("ev-{s}") } else { raw.uid.clone() },
            title: raw.summary.trim().to_string(),
            start: fmt_local(s),
            end: fmt_local(e),
            start_unix: s,
            end_unix: e,
            location: raw.location.clone(),
            meeting_url: meeting_url.clone(),
            attendees: raw.attendees.clone(),
            all_day,
        }
    };

    let Some(rule_str) = raw.rrule.as_deref() else {
        if start_ts + dur >= window_start && start_ts <= window_end {
            out.push(make(start_ts));
        }
        return;
    };

    // Expand DAILY and WEEKLY recurrences into the requested window.
    let rule = parse_rrule(rule_str);
    let interval = rule.interval.max(1) as u64;
    let Some(base_dt) = Local.timestamp_opt(start_ts, 0).single() else { return };
    let base_date = base_dt.date_naive();
    let base_time = base_dt.time();

    match rule.freq.as_str() {
        "DAILY" => {
            let mut emitted = 0usize;
            // Fast-forward near the window if no COUNT cap is set.
            let mut step: u64 = if rule.count.is_none() && start_ts < window_start {
                ((window_start - start_ts) as u64 / (86_400 * interval)).saturating_sub(1)
            } else {
                0
            };
            while step < 20_000 {
                let Some(d) = base_date.checked_add_days(Days::new(step * interval)) else { break };
                let ts = local_timestamp(d, base_time);
                if rule.until.is_some_and(|u| ts > u) || ts > window_end {
                    break;
                }
                emitted += 1;
                if rule.count.is_some_and(|c| emitted > c) {
                    break;
                }
                if !is_excluded(&raw.exdates, ts) && ts + dur >= window_start && ts <= window_end {
                    out.push(make(ts));
                }
                step += 1;
            }
        }
        "WEEKLY" => {
            let days = if rule.byday.is_empty() { vec![base_date.weekday()] } else { rule.byday.clone() };
            let mut emitted = 0usize;
            // Start of the week (Monday) containing base_date.
            let base_mon = base_date - chrono::Duration::days(base_date.weekday().num_days_from_monday() as i64);
            let mut week: u64 = if rule.count.is_none() && start_ts < window_start {
                ((window_start - start_ts) as u64 / (7 * 86_400 * interval)).saturating_sub(1)
            } else {
                0
            };
            while week < 3000 {
                let Some(mon) = base_mon.checked_add_days(Days::new(week * 7 * interval)) else { break };
                let mut any_before_end = false;
                for offset in 0..7i64 {
                    let d = mon + chrono::Duration::days(offset);
                    if !days.contains(&d.weekday()) {
                        continue;
                    }
                    let ts = local_timestamp(d, base_time);
                    if ts < start_ts {
                        continue;
                    }
                    if rule.until.is_some_and(|u| ts > u) || ts > window_end {
                        continue;
                    }
                    any_before_end = true;
                    emitted += 1;
                    if rule.count.is_some_and(|c| emitted > c) {
                        return;
                    }
                    if !is_excluded(&raw.exdates, ts) && ts + dur >= window_start && ts <= window_end {
                        out.push(make(ts));
                    }
                }
                if !any_before_end && local_timestamp(mon, base_time) > window_end {
                    break;
                }
                week += 1;
            }
        }
        _ => {
            // Other frequencies (MONTHLY/YEARLY): at least show the base occurrence if in range.
            if start_ts + dur >= window_start && start_ts <= window_end {
                out.push(make(start_ts));
            }
        }
    }
}

fn is_excluded(exdates: &[i64], ts: i64) -> bool {
    exdates.iter().any(|&ex| (ex - ts).abs() < 60)
}

fn local_timestamp(date: NaiveDate, time: chrono::NaiveTime) -> i64 {
    let ndt = date.and_time(time);
    Local
        .from_local_datetime(&ndt)
        .earliest()
        .map(|dt| dt.timestamp())
        .unwrap_or_else(|| ndt.and_utc().timestamp())
}

fn fmt_local(unix: i64) -> String {
    Local
        .timestamp_opt(unix, 0)
        .single()
        .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, false))
        .unwrap_or_default()
}

struct RRule {
    freq: String,
    interval: usize,
    count: Option<usize>,
    until: Option<i64>,
    byday: Vec<Weekday>,
}

fn parse_rrule(raw: &str) -> RRule {
    let mut rule = RRule { freq: String::new(), interval: 1, count: None, until: None, byday: Vec::new() };
    for part in raw.split(';') {
        let Some((k, v)) = part.split_once('=') else { continue };
        match k.to_ascii_uppercase().as_str() {
            "FREQ" => rule.freq = v.to_ascii_uppercase(),
            "INTERVAL" => rule.interval = v.parse().unwrap_or(1).max(1),
            "COUNT" => rule.count = v.parse().ok(),
            "UNTIL" => rule.until = parse_datetime(v, &[]).map(|(ts, _)| ts),
            "BYDAY" => {
                for tok in v.split(',') {
                    let code = tok.trim().trim_start_matches(|c: char| c.is_ascii_digit() || c == '+' || c == '-');
                    let wd = match code.to_ascii_uppercase().as_str() {
                        "MO" => Some(Weekday::Mon),
                        "TU" => Some(Weekday::Tue),
                        "WE" => Some(Weekday::Wed),
                        "TH" => Some(Weekday::Thu),
                        "FR" => Some(Weekday::Fri),
                        "SA" => Some(Weekday::Sat),
                        "SU" => Some(Weekday::Sun),
                        _ => None,
                    };
                    if let Some(wd) = wd {
                        rule.byday.push(wd);
                    }
                }
            }
            _ => {}
        }
    }
    rule
}

/// Unfold RFC 5545 folded lines (`CRLF` / `LF` followed by a single space or tab).
fn unfold(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(cont) = line.strip_prefix(' ').or_else(|| line.strip_prefix('\t')) {
            if let Some(prev) = out.last_mut() {
                prev.push_str(cont);
            }
        } else if !line.is_empty() {
            out.push(line.to_string());
        }
    }
    out
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') | Some('N') => out.push('\n'),
                Some(',') => out.push(','),
                Some(';') => out.push(';'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parse an iCalendar date/datetime value into `(unix_seconds, is_all_day)`.
fn parse_datetime(val: &str, params: &[&str]) -> Option<(i64, bool)> {
    let v = val.trim();
    let date_only = params.iter().any(|p| p.eq_ignore_ascii_case("VALUE=DATE")) || v.len() == 8;
    if date_only {
        let date = NaiveDate::parse_from_str(v.get(..8)?, "%Y%m%d").ok()?;
        return Some((local_timestamp(date, chrono::NaiveTime::MIN), true));
    }
    if let Some(utc_str) = v.strip_suffix('Z').or_else(|| v.strip_suffix('z')) {
        let ndt = NaiveDateTime::parse_from_str(utc_str, "%Y%m%dT%H%M%S").ok()?;
        return Some((Utc.from_utc_datetime(&ndt).timestamp(), false));
    }
    let ndt = NaiveDateTime::parse_from_str(v, "%Y%m%dT%H%M%S").ok()?;
    Some((local_timestamp(ndt.date(), ndt.time()), false))
}

/// Parse an RFC 5545 duration such as `PT30M`, `PT1H15M`, `P1D`.
fn parse_duration(val: &str) -> Option<i64> {
    let mut s = val.trim();
    let neg = s.starts_with('-');
    s = s.trim_start_matches(['+', '-']);
    let s = s.strip_prefix('P')?;
    let mut total = 0i64;
    let mut num = String::new();
    let mut in_time = false;
    for ch in s.chars() {
        if ch == 'T' {
            in_time = true;
            continue;
        }
        if ch.is_ascii_digit() {
            num.push(ch);
            continue;
        }
        let n: i64 = num.parse().ok()?;
        num.clear();
        total += match (in_time, ch) {
            (false, 'W') => n * 7 * 86_400,
            (false, 'D') => n * 86_400,
            (true, 'H') => n * 3600,
            (true, 'M') => n * 60,
            (true, 'S') => n,
            _ => return None,
        };
    }
    Some(if neg { -total } else { total })
}

fn parse_attendee(params: &[&str], value: &str) -> Option<String> {
    for p in params {
        if let Some((k, v)) = p.split_once('=') {
            if k.eq_ignore_ascii_case("CN") {
                let name = unescape(v.trim().trim_matches('"'));
                if !name.is_empty() && !name.contains('@') {
                    return Some(name);
                }
            }
        }
    }
    let email = value.trim().strip_prefix("mailto:").or_else(|| value.trim().strip_prefix("MAILTO:")).unwrap_or(value.trim());
    let local = email.split('@').next()?.trim();
    if local.is_empty() {
        None
    } else {
        Some(local.replace(['.', '_', '-'], " "))
    }
}

/// Pull out a known video conferencing join link from event text.
fn extract_meeting_url(text: &str) -> Option<String> {
    const HOSTS: &[&str] = &[
        "zoom.us/",
        "meet.google.com/",
        "teams.microsoft.com/",
        "teams.live.com/",
        "webex.com/",
        "meet.jit.si/",
        "discord.gg/",
        "app.gather.town/",
        "whereby.com/",
    ];
    for token in text.split(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\'' | '(' | ')')) {
        let clean = token.trim_end_matches([',', '.', ';']);
        if clean.starts_with("https://") {
            let low = clean.to_ascii_lowercase();
            if HOSTS.iter().any(|h| low.contains(h)) {
                return Some(clean.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_folded_events_recurrences_links_and_active_match() {
        // Fixed reference: 2026-12-11 10:00:00 UTC (a Friday)
        let now = Utc.with_ymd_and_hms(2026, 12, 11, 10, 0, 0).unwrap().timestamp();
        let ics = concat!(
            "BEGIN:VCALENDAR\r\n",
            "VERSION:2.0\r\n",
            "BEGIN:VEVENT\r\n",
            "UID:standup-1\r\n",
            "SUMMARY:Engineering \r\n",
            " Stand-up\r\n",
            "DTSTART:20261207T100500Z\r\n",
            "DURATION:PT30M\r\n",
            "RRULE:FREQ=WEEKLY;BYDAY=MO,WE,FR\r\n",
            "ATTENDEE;CN=\"Priya Raman\":mailto:priya@example.com\r\n",
            "ATTENDEE;CN=Ben:mailto:ben@example.com\r\n",
            "DESCRIPTION:Join here: https://meet.google.com/abc-defg-hij tomorrow\r\n",
            "END:VEVENT\r\n",
            "BEGIN:VEVENT\r\n",
            "UID:cancelled-1\r\n",
            "SUMMARY:Cancelled sync\r\n",
            "STATUS:CANCELLED\r\n",
            "DTSTART:20261211T101500Z\r\n",
            "DTEND:20261211T104500Z\r\n",
            "END:VEVENT\r\n",
            "BEGIN:VEVENT\r\n",
            "UID:later-1\r\n",
            "SUMMARY:Design Review\\, Q1\r\n",
            "DTSTART:20261211T140000Z\r\n",
            "DTEND:20261211T150000Z\r\n",
            "LOCATION:https://us05web.zoom.us/j/123456789\r\n",
            "END:VEVENT\r\n",
            "END:VCALENDAR\r\n",
        );

        let events = parse_ics(ics, now, 24);
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(events[0].title, "Engineering Stand-up");
        assert_eq!(events[0].attendees, vec!["Priya Raman", "Ben"]);
        assert_eq!(events[0].meeting_url.as_deref(), Some("https://meet.google.com/abc-defg-hij"));
        assert_eq!(events[1].title, "Design Review, Q1");
        assert_eq!(events[1].meeting_url.as_deref(), Some("https://us05web.zoom.us/j/123456789"));

        // Stand-up begins in 5 minutes -> active_event matches it automatically.
        let active = active_event(&events, now).expect("should match stand-up");
        assert_eq!(active.title, "Engineering Stand-up");
    }

    #[test]
    fn exdate_skips_excluded_occurrence() {
        let now = Utc.with_ymd_and_hms(2026, 12, 11, 9, 0, 0).unwrap().timestamp();
        let ics = "\
BEGIN:VCALENDAR\n\
BEGIN:VEVENT\n\
UID:daily-1\n\
SUMMARY:Daily Sync\n\
DTSTART:20261210T100000Z\n\
DTEND:20261210T101500Z\n\
RRULE:FREQ=DAILY;COUNT=5\n\
EXDATE:20261211T100000Z\n\
END:VEVENT\n\
END:VCALENDAR\n";
        let events = parse_ics(ics, now, 36);
        assert_eq!(events.len(), 1);
        // Dec 11 was excluded, so Dec 12 is returned.
        let dec12 = Utc.with_ymd_and_hms(2026, 12, 12, 10, 0, 0).unwrap().timestamp();
        assert_eq!(events[0].start_unix, dec12);
    }
}
