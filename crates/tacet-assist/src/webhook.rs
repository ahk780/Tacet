//! Optional user-configured webhook push (Slack, Discord, Microsoft Teams, or generic JSON).
//!
//! Off by default: nothing is ever sent unless the user enters a webhook URL in Settings and
//! explicitly clicks "Send to webhook" on a meeting.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::export::{export, ExportFormat};
use crate::meetings::Meeting;

/// Build the JSON payload appropriate for the destination webhook URL.
pub fn build_payload(url: &str, meeting: &Meeting) -> Result<Value> {
    let low = url.trim().to_ascii_lowercase();
    let recap = export(meeting, ExportFormat::Slack)?;
    if low.contains("hooks.slack.com/") {
        return Ok(json!({ "text": recap }));
    }
    if low.contains("discord.com/api/webhooks/") || low.contains("discordapp.com/api/webhooks/") {
        // Discord enforces a 2000-character message limit.
        let content: String = recap.chars().take(1950).collect();
        return Ok(json!({ "content": content }));
    }
    if low.contains("webhook.office.com/") || low.contains("logic.azure.com/") {
        return Ok(json!({
            "title": meeting.title,
            "text": recap,
        }));
    }
    // Generic JSON webhook (Notion automations, n8n, Zapier, Make, custom local endpoints).
    let markdown = export(meeting, ExportFormat::Markdown)?;
    Ok(json!({
        "meeting_id": meeting.id,
        "title": meeting.title,
        "started": meeting.started,
        "seconds": meeting.seconds,
        "app": meeting.app,
        "speakers": meeting.transcript.speakers.iter().map(|s| &s.name).collect::<Vec<_>>(),
        "notes": meeting.notes,
        "recap": recap,
        "markdown": markdown,
    }))
}

/// POST a meeting's summary and action items to the user's configured webhook URL.
pub fn send_meeting(url: &str, meeting: &Meeting) -> Result<()> {
    let url = url.trim();
    if url.is_empty() {
        bail!("Set a webhook URL in Settings first.");
    }
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        bail!("Webhook URL must start with https:// or http://.");
    }
    let payload = build_payload(url, meeting)?;
    let timeouts = crate::http::Timeouts {
        connect: std::time::Duration::from_secs(5),
        idle: std::time::Duration::from_secs(10),
        total: Some(std::time::Duration::from_secs(15)),
    };
    let response = crate::http::agent(timeouts)
        .post(url)
        .send_json(&payload)
        .map_err(|e| anyhow!("Webhook request failed: {e}"))?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        bail!("Webhook returned HTTP {status}.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::{ActionItem, Notes};

    #[test]
    fn formats_payload_for_slack_discord_teams_and_generic_webhooks() {
        let m = Meeting {
            id: "20261211-100000".into(),
            title: "Sprint Review".into(),
            started: "2026-12-11T10:00:00+00:00".into(),
            seconds: 600.0,
            notes: Some(Notes {
                summary: "Shipped local calendar sync.".into(),
                action_items: vec![ActionItem { task: "Update changelog".into(), owner: Some("Alex".into()), due: None, done: false }],
                ..Default::default()
            }),
            ..Default::default()
        };

        let slack = build_payload("https://hooks.slack.com/services/T/B/X", &m).unwrap();
        assert!(slack["text"].as_str().unwrap().contains("*Sprint Review*"));

        let discord = build_payload("https://discord.com/api/webhooks/123/abc", &m).unwrap();
        assert!(discord["content"].as_str().unwrap().contains("Update changelog"));

        let teams = build_payload("https://contoso.webhook.office.com/webhookb2/abc", &m).unwrap();
        assert_eq!(teams["title"], "Sprint Review");

        let generic = build_payload("http://127.0.0.1:5678/webhook/tacet", &m).unwrap();
        assert_eq!(generic["meeting_id"], "20261211-100000");
        assert!(generic["markdown"].as_str().unwrap().contains("# Sprint Review"));
    }
}
