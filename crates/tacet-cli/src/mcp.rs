//! 100% local, zero-cloud Model Context Protocol (MCP) server over stdio (`tacet mcp`).
//!
//! Lets external AI assistants (Claude Desktop, Cursor, Windsurf, VS Code, Antigravity)
//! search and read local meeting transcripts/notes and perform bi-directional updates
//! (completing or adding action items, renaming meetings, expanding custom vocabulary)
//! without sending audio or transcripts to any cloud service.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use tacet_app::Settings;
use tacet_assist::export::{export, ExportFormat};
use tacet_assist::meetings::{now, MeetingStore};
use tacet_assist::models::ModelStore;
use tacet_assist::notes::{cross_meeting_evidence, ActionItem, Notes};
use tacet_assist::paths;

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];

/// Local MCP server operating directly on Tacet's data directory.
pub struct McpServer {
    data_dir: PathBuf,
    meetings: MeetingStore,
    models: ModelStore,
}

impl McpServer {
    pub fn standard() -> Self {
        Self {
            data_dir: paths::data_dir(),
            meetings: MeetingStore::standard(),
            models: ModelStore::standard(),
        }
    }

    #[cfg(test)]
    pub fn within(root: impl Into<PathBuf>) -> Self {
        let data_dir = root.into();
        Self {
            meetings: MeetingStore::new(data_dir.join("meetings")),
            models: ModelStore::new(data_dir.join("models")),
            data_dir,
        }
    }

    fn settings_path(&self) -> PathBuf {
        self.data_dir.join("settings.json")
    }

    /// Run the JSON-RPC 2.0 loop over `reader` and `writer` until EOF.
    pub fn serve<R: BufRead, W: Write>(&self, mut reader: R, mut writer: W) -> Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let read = reader.read_line(&mut line)?;
            if read == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let response = match serde_json::from_str::<Value>(trimmed) {
                Ok(msg) => self.handle_message(&msg),
                Err(e) => Some(json_error(Value::Null, -32700, format!("Parse error: {e}"))),
            };
            if let Some(reply) = response {
                serde_json::to_writer(&mut writer, &reply)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    /// Handle a single JSON-RPC 2.0 request or notification. Returns `None` for notifications.
    pub fn handle_message(&self, msg: &Value) -> Option<Value> {
        let id = msg.get("id").cloned();
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            return id.map(|id| json_error(id, -32600, "Invalid Request: missing method".into()));
        };
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        // Notifications have no `id` and must not receive a response.
        if id.is_none() || method.starts_with("notifications/") {
            return None;
        }
        let id = id.unwrap();

        let result = match method {
            "initialize" => Ok(self.handle_initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => self.handle_tools_call(&params),
            other => return Some(json_error(id, -32601, format!("Method not found: {other}"))),
        };

        Some(match result {
            Ok(value) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": value,
            }),
            Err(RpcError { code, message }) => json_error(id, code, message),
        })
    }

    fn handle_initialize(&self, params: &Value) -> Value {
        let requested = params.get("protocolVersion").and_then(Value::as_str);
        let protocol_version = requested
            .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
            .unwrap_or(DEFAULT_PROTOCOL_VERSION);
        json!({
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "tacet",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": "Tacet local meeting memory. Read and search meetings, inspect transcripts and notes, manage action items across meetings, and update custom transcription vocabulary — 100% locally on disk."
        })
    }

    fn handle_tools_call(&self, params: &Value) -> std::result::Result<Value, RpcError> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| RpcError::invalid_params("missing tool name"))?;
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

        let outcome = match name {
            "list_meetings" => self.tool_list_meetings(&args),
            "search_meetings" => self.tool_search_meetings(&args),
            "get_meeting" => self.tool_get_meeting(&args),
            "list_action_items" => self.tool_list_action_items(&args),
            "complete_action_item" => self.tool_complete_action_item(&args),
            "add_action_item" => self.tool_add_action_item(&args),
            "rename_meeting" => self.tool_rename_meeting(&args),
            "add_bookmark" => self.tool_add_bookmark(&args),
            "ask_all_meetings" => self.tool_ask_all_meetings(&args),
            "add_vocabulary" => self.tool_add_vocabulary(&args),
            "get_status" => self.tool_get_status(),
            other => return Err(RpcError::invalid_params(format!("unknown tool: {other}"))),
        };

        Ok(match outcome {
            Ok(text) => json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }),
            Err(err) => json!({
                "content": [{ "type": "text", "text": format!("{err:#}") }],
                "isError": true
            }),
        })
    }

    fn tool_list_meetings(&self, args: &Value) -> Result<String> {
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(20).clamp(1, 100) as usize;
        let meetings: Vec<_> = self.meetings.list().into_iter().take(limit).collect();
        Ok(serde_json::to_string_pretty(&meetings)?)
    }

    fn tool_search_meetings(&self, args: &Value) -> Result<String> {
        let query = req_str(args, "query")?;
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(10).clamp(1, 50) as usize;
        let hits = self.meetings.search(query, limit);
        Ok(serde_json::to_string_pretty(&hits)?)
    }

    fn tool_get_meeting(&self, args: &Value) -> Result<String> {
        let id = req_str(args, "id")?;
        let include_transcript = args.get("include_transcript").and_then(Value::as_bool).unwrap_or(true);
        let format_name = args.get("format").and_then(Value::as_str).unwrap_or("markdown");
        let mut meeting = self.meetings.load(id)?;
        if !include_transcript {
            meeting.transcript.segments.clear();
        }
        let format = ExportFormat::from_name(format_name)
            .ok_or_else(|| anyhow!("unknown format \"{format_name}\"; use markdown, html, json, text, email, slack, srt, or vtt"))?;
        export(&meeting, format)
    }

    fn tool_list_action_items(&self, args: &Value) -> Result<String> {
        let only_open = args.get("only_open").and_then(Value::as_bool).unwrap_or(true);
        let owner_filter = args
            .get("owner")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());

        let mut items = Vec::new();
        for info in self.meetings.list() {
            let Ok(meeting) = self.meetings.load(&info.id) else { continue };
            let Some(notes) = &meeting.notes else { continue };
            for (index, item) in notes.action_items.iter().enumerate() {
                if only_open && item.done {
                    continue;
                }
                if let Some(ref filter) = owner_filter {
                    let matches_owner = item
                        .owner
                        .as_deref()
                        .is_some_and(|o| o.to_lowercase().contains(filter));
                    if !matches_owner {
                        continue;
                    }
                }
                items.push(json!({
                    "meeting_id": meeting.id,
                    "meeting_title": meeting.title,
                    "started": meeting.started,
                    "index": index,
                    "task": item.task,
                    "owner": item.owner,
                    "due": item.due,
                    "done": item.done,
                }));
            }
        }
        Ok(serde_json::to_string_pretty(&items)?)
    }

    fn tool_complete_action_item(&self, args: &Value) -> Result<String> {
        let meeting_id = req_str(args, "meeting_id")?;
        let index = args
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("missing integer parameter \"index\""))? as usize;
        let done = args.get("done").and_then(Value::as_bool).unwrap_or(true);

        let mut meeting = self.meetings.load(meeting_id)?;
        let notes = meeting
            .notes
            .as_mut()
            .ok_or_else(|| anyhow!("meeting \"{meeting_id}\" has no notes"))?;
        let count = notes.action_items.len();
        let item = notes
            .action_items
            .get_mut(index)
            .ok_or_else(|| anyhow!("action item index {index} out of range (meeting has {count} action items)"))?;
        item.done = done;
        let updated = item.clone();
        self.meetings.save(&meeting)?;
        Ok(serde_json::to_string_pretty(&json!({
            "meeting_id": meeting.id,
            "index": index,
            "action_item": updated,
        }))?)
    }

    fn tool_add_action_item(&self, args: &Value) -> Result<String> {
        let meeting_id = req_str(args, "meeting_id")?;
        let task = req_str(args, "task")?.trim();
        if task.is_empty() {
            bail!("task cannot be empty");
        }
        let owner = args
            .get("owner")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let due = args
            .get("due")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let mut meeting = self.meetings.load(meeting_id)?;
        let notes = meeting.notes.get_or_insert_with(|| Notes {
            made_with: "mcp".to_string(),
            made_at: now(),
            ..Default::default()
        });
        let item = ActionItem { task: task.to_string(), owner, due, done: false };
        notes.action_items.push(item.clone());
        let index = notes.action_items.len() - 1;
        self.meetings.save(&meeting)?;
        Ok(serde_json::to_string_pretty(&json!({
            "meeting_id": meeting.id,
            "index": index,
            "action_item": item,
        }))?)
    }

    fn tool_rename_meeting(&self, args: &Value) -> Result<String> {
        let meeting_id = req_str(args, "meeting_id")?;
        let title = req_str(args, "title")?.trim();
        if title.is_empty() {
            bail!("title cannot be empty");
        }
        let mut meeting = self.meetings.load(meeting_id)?;
        meeting.rename(title);
        self.meetings.save(&meeting)?;
        Ok(serde_json::to_string_pretty(&json!({
            "meeting_id": meeting.id,
            "title": meeting.title,
        }))?)
    }

    fn tool_add_bookmark(&self, args: &Value) -> Result<String> {
        let meeting_id = req_str(args, "meeting_id")?;
        let start = args.get("start").and_then(Value::as_f64).unwrap_or(0.0);
        let note = req_str(args, "note")?.trim();
        if note.is_empty() {
            bail!("note cannot be empty");
        }
        let mut meeting = self.meetings.load(meeting_id)?;
        let bookmark = meeting.add_bookmark(start, note);
        self.meetings.save(&meeting)?;
        Ok(serde_json::to_string_pretty(&json!({
            "meeting_id": meeting.id,
            "bookmark": bookmark,
            "count": meeting.bookmarks.len(),
        }))?)
    }

    fn tool_ask_all_meetings(&self, args: &Value) -> Result<String> {
        let question = req_str(args, "question")?.trim();
        if question.is_empty() {
            bail!("question cannot be empty");
        }
        let budget = args.get("max_tokens").and_then(Value::as_u64).unwrap_or(1400).clamp(200, 4000) as usize;
        let meetings: Vec<_> = self
            .meetings
            .list()
            .into_iter()
            .filter_map(|info| self.meetings.load(&info.id).ok())
            .collect();
        if meetings.is_empty() {
            return Ok("No stored meetings found.".to_string());
        }
        let evidence = cross_meeting_evidence(&meetings, &[], question, budget);
        if evidence.trim().is_empty() {
            return Ok("No matching moments found across stored meetings.".to_string());
        }
        Ok(format!("Cited evidence across {} local meetings:\n\n{}", meetings.len(), evidence.trim()))
    }

    fn tool_add_vocabulary(&self, args: &Value) -> Result<String> {
        let mut incoming: Vec<String> = Vec::new();
        if let Some(single) = args.get("term").and_then(Value::as_str) {
            incoming.push(single.to_string());
        }
        if let Some(list) = args.get("terms").and_then(Value::as_array) {
            for v in list {
                if let Some(s) = v.as_str() {
                    incoming.push(s.to_string());
                }
            }
        }
        let cleaned: Vec<String> = incoming
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if cleaned.is_empty() {
            bail!("provide \"term\" (string) or \"terms\" (array of strings)");
        }

        let path = self.settings_path();
        let mut settings = Settings::load(&path);
        for word in &cleaned {
            settings
                .assistant
                .vocabulary
                .retain(|known| !known.trim().eq_ignore_ascii_case(word));
            settings.assistant.vocabulary.push(word.clone());
        }
        settings.save(&path)?;
        Ok(serde_json::to_string_pretty(&json!({
            "added": cleaned,
            "vocabulary": settings.assistant.vocabulary,
        }))?)
    }

    fn tool_get_status(&self) -> Result<String> {
        let settings = Settings::load(&self.settings_path());
        let meetings = self.meetings.list();
        let open_actions: usize = meetings.iter().map(|m| m.open_actions).sum();
        let installed_models: Vec<_> = self
            .models
            .list()
            .into_iter()
            .filter(|m| m.installed)
            .map(|m| m.spec.id)
            .collect();
        Ok(serde_json::to_string_pretty(&json!({
            "version": env!("CARGO_PKG_VERSION"),
            "local_only": true,
            "data_dir": self.data_dir,
            "meetings_dir": self.meetings.root(),
            "meetings_count": meetings.len(),
            "open_action_items": open_actions,
            "vocabulary": settings.assistant.vocabulary,
            "installed_models": installed_models,
        }))?)
    }
}

/// Entry point for `tacet mcp`.
pub fn serve_stdio() -> Result<()> {
    let server = McpServer::standard();
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    server.serve(stdin.lock(), stdout.lock())
}

struct RpcError {
    code: i64,
    message: String,
}

impl RpcError {
    fn invalid_params(message: impl Into<String>) -> Self {
        Self { code: -32602, message: message.into() }
    }
}

fn json_error(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing string parameter \"{key}\""))
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "list_meetings",
            "description": "List locally stored Tacet meetings (newest first) with IDs, titles, timestamps, durations, speakers, open action item counts, and previews.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100, "description": "Maximum number of meetings to return (default 20)." }
                }
            }
        },
        {
            "name": "search_meetings",
            "description": "Full-text search across all local meeting titles, notes, summaries, and transcripts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Words to search for (all words must appear in the meeting)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "description": "Maximum matching meetings to return (default 10)." }
                },
                "required": ["query"]
            }
        },
        {
            "name": "get_meeting",
            "description": "Retrieve a stored meeting's notes, action items, decisions, and optionally its full timestamped transcript.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Meeting ID returned by list_meetings or search_meetings." },
                    "include_transcript": { "type": "boolean", "description": "Whether to include the full transcript (default true)." },
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "html", "json", "text", "email", "slack", "srt", "vtt"],
                        "description": "Output format (default markdown)."
                    }
                },
                "required": ["id"]
            }
        },
        {
            "name": "list_action_items",
            "description": "Aggregate action items across all local Tacet meetings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "only_open": { "type": "boolean", "description": "Return only incomplete action items (default true)." },
                    "owner": { "type": "string", "description": "Optional case-insensitive owner name filter." }
                }
            }
        },
        {
            "name": "complete_action_item",
            "description": "Mark an action item in a local Tacet meeting as done or undone.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "meeting_id": { "type": "string", "description": "Meeting ID containing the action item." },
                    "index": { "type": "integer", "minimum": 0, "description": "Zero-based index of the action item from list_action_items." },
                    "done": { "type": "boolean", "description": "New completion state (default true)." }
                },
                "required": ["meeting_id", "index"]
            }
        },
        {
            "name": "add_action_item",
            "description": "Add a new action item to a local Tacet meeting.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "meeting_id": { "type": "string", "description": "Meeting ID to add the action item to." },
                    "task": { "type": "string", "description": "Description of the action item." },
                    "owner": { "type": "string", "description": "Optional owner name." },
                    "due": { "type": "string", "description": "Optional due date or timeframe." }
                },
                "required": ["meeting_id", "task"]
            }
        },
        {
            "name": "rename_meeting",
            "description": "Rename a local Tacet meeting.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "meeting_id": { "type": "string", "description": "Meeting ID to rename." },
                    "title": { "type": "string", "description": "New meeting title." }
                },
                "required": ["meeting_id", "title"]
            }
        },
        {
            "name": "add_bookmark",
            "description": "Pin a key moment (timestamp + note) on a local Tacet meeting so it appears in highlights, notes, and exports.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "meeting_id": { "type": "string", "description": "Meeting ID to bookmark." },
                    "start": { "type": "number", "minimum": 0, "description": "Timestamp in seconds from the start of the meeting (default 0)." },
                    "note": { "type": "string", "description": "Short description of why this moment matters." }
                },
                "required": ["meeting_id", "note"]
            }
        },
        {
            "name": "ask_all_meetings",
            "description": "Search across ALL local Tacet meetings using BM25 retrieval over notes, decisions, action items, pinned moments, and transcripts, returning cited [Title · Date · Time] excerpts for synthesis.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "Natural-language question to answer across past meetings." },
                    "max_tokens": { "type": "integer", "minimum": 200, "maximum": 4000, "description": "Approximate token budget for returned cited evidence (default 1400)." }
                },
                "required": ["question"]
            }
        },
        {
            "name": "add_vocabulary",
            "description": "Add custom names, acronyms, or domain terms to Tacet's local transcription vocabulary so future calls spell them accurately.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "term": { "type": "string", "description": "A single custom word or phrase to add." },
                    "terms": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Multiple custom words or phrases to add."
                    }
                }
            }
        },
        {
            "name": "get_status",
            "description": "Return local Tacet version, meeting count, open action item count, custom vocabulary, and installed local models.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tacet_assist::meetings::Source;
    use tacet_assist::transcript::{Channel, Segment};

    fn setup(name: &str) -> (McpServer, PathBuf) {
        let dir = std::env::temp_dir().join(format!("tacet-mcp-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let server = McpServer::within(&dir);

        let mut meeting = server.meetings.create(Source::Live, Some("Zoom"), None).unwrap();
        meeting.rename("Q4 Launch Sync");
        meeting.transcript.ensure_speaker("me", "Alex");
        meeting.transcript.add(Segment {
            id: 0,
            channel: Channel::Me,
            speaker: "me".into(),
            start: 1.0,
            end: 5.0,
            text: "Let's ship the local MCP server before Friday.".into(),
            words: Vec::new(),
            language: None,
            translation: None,
        });
        meeting.notes = Some(Notes {
            summary: "Aligned on shipping the local MCP server.".into(),
            action_items: vec![
                ActionItem {
                    task: "Write MCP documentation".into(),
                    owner: Some("Alex".into()),
                    due: Some("Friday".into()),
                    done: false,
                },
                ActionItem {
                    task: "Benchmark noise cancellation".into(),
                    owner: Some("Sam".into()),
                    due: None,
                    done: true,
                },
            ],
            ..Default::default()
        });
        server.meetings.save(&meeting).unwrap();
        (server, dir)
    }

    fn call(server: &McpServer, tool: &str, arguments: Value) -> (String, bool) {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": tool, "arguments": arguments }
        });
        let resp = server.handle_message(&req).unwrap();
        let result = &resp["result"];
        let text = result["content"][0]["text"].as_str().unwrap().to_string();
        let is_err = result["isError"].as_bool().unwrap();
        (text, is_err)
    }

    #[test]
    fn mcp_handshake_and_bidirectional_tools_work() {
        let (server, dir) = setup("roundtrip");

        // 1. Initialize & notification handling.
        let init = server
            .handle_message(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2024-11-05" }
            }))
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(init["result"]["serverInfo"]["name"], "tacet");

        // Notifications must not emit a response.
        assert!(server
            .handle_message(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
            .is_none());

        // 2. Tool discovery.
        let tools = server
            .handle_message(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
            .unwrap();
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"list_meetings"));
        assert!(names.contains(&"complete_action_item"));
        assert!(names.contains(&"add_vocabulary"));

        // 3. List & search meetings.
        let (listed, err) = call(&server, "list_meetings", json!({ "limit": 5 }));
        assert!(!err);
        let list_json: Value = serde_json::from_str(&listed).unwrap();
        assert_eq!(list_json.as_array().unwrap().len(), 1);
        let id = list_json[0]["id"].as_str().unwrap().to_string();
        assert_eq!(list_json[0]["title"], "Q4 Launch Sync");

        let (hits, err) = call(&server, "search_meetings", json!({ "query": "Friday" }));
        assert!(!err);
        assert!(hits.contains(&id));

        // 4. Read meeting as follow-up email.
        let (email, err) = call(&server, "get_meeting", json!({ "id": id, "format": "email" }));
        assert!(!err);
        assert!(email.contains("Subject: Follow-up: Q4 Launch Sync"));

        // 5. List open action items, add one, complete the first one.
        let (open, err) = call(&server, "list_action_items", json!({ "only_open": true, "owner": "alex" }));
        assert!(!err);
        let open_arr: Value = serde_json::from_str(&open).unwrap();
        assert_eq!(open_arr.as_array().unwrap().len(), 1);
        assert_eq!(open_arr[0]["task"], "Write MCP documentation");

        let (_, err) = call(
            &server,
            "add_action_item",
            json!({ "meeting_id": id, "task": "Publish release notes", "owner": "Alex", "due": "Monday" }),
        );
        assert!(!err);

        let (_, err) = call(
            &server,
            "complete_action_item",
            json!({ "meeting_id": id, "index": 0, "done": true }),
        );
        assert!(!err);

        let (open_after, err) = call(&server, "list_action_items", json!({ "only_open": true }));
        assert!(!err);
        let open_after_arr: Value = serde_json::from_str(&open_after).unwrap();
        assert_eq!(open_after_arr.as_array().unwrap().len(), 1);
        assert_eq!(open_after_arr[0]["task"], "Publish release notes");

        // 6. Rename meeting, add bookmark, query across all meetings & add custom vocabulary.
        let (_, err) = call(&server, "rename_meeting", json!({ "meeting_id": id, "title": "Q4 Launch Complete" }));
        assert!(!err);
        assert_eq!(server.meetings.load(&id).unwrap().title, "Q4 Launch Complete");

        let (bm_out, err) = call(
            &server,
            "add_bookmark",
            json!({ "meeting_id": id, "start": 12.5, "note": "Ship Friday milestone confirmed" }),
        );
        assert!(!err, "{bm_out}");
        assert_eq!(server.meetings.load(&id).unwrap().bookmarks.len(), 1);

        let (cross_out, err) = call(
            &server,
            "ask_all_meetings",
            json!({ "question": "What did we confirm about Friday and release notes?" }),
        );
        assert!(!err, "{cross_out}");
        assert!(cross_out.contains("Q4 Launch Complete") && cross_out.contains("Friday"), "{cross_out}");

        let (_, err) = call(&server, "add_vocabulary", json!({ "terms": ["Tacet", "DPDFNet2"] }));
        assert!(!err);
        let (status, err) = call(&server, "get_status", json!({}));
        assert!(!err);
        let status_json: Value = serde_json::from_str(&status).unwrap();
        assert_eq!(status_json["local_only"], true);
        assert_eq!(status_json["open_action_items"], 1);
        assert_eq!(status_json["vocabulary"], json!(["Tacet", "DPDFNet2"]));

        // 7. Serve loop over stdio buffers.
        let input = "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}\n";
        let mut out = Vec::new();
        server.serve(std::io::Cursor::new(input), &mut out).unwrap();
        let line: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(line["id"], 9);
        assert_eq!(line["result"], json!({}));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
