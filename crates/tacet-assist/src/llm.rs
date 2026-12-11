//! Talking to a language model.
//!
//! Tacet does not contain a language model. It talks to one the user runs: Ollama, or anything
//! that speaks the widely copied "chat completions" interface (llama.cpp's server, LM Studio,
//! Jan, vLLM, and hosted services). By default that is a server on this machine, and then
//! nothing leaves it; [`is_local`] tells the user interface when that is not so.

use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::http::{agent, Timeouts};

/// Which interface a server speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmApi {
    /// Ollama's own interface.
    Ollama,
    /// The "chat completions" interface.
    OpenAi,
}

/// Where the language model is and how to use it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmSettings {
    pub api: LlmApi,
    /// The server's address, such as `http://127.0.0.1:11434`.
    pub url: String,
    /// The model to use. Empty: the first one the server offers.
    pub model: String,
    /// A key, for servers that want one. A server on this machine never does.
    pub key: Option<String>,
    /// How much text the model may be given at once, in tokens.
    pub context: u32,
    /// 0 for the most predictable answers.
    pub temperature: f32,
    /// Ollama only: keep the model off the graphics card.
    pub cpu_only: bool,
}

impl Default for LlmSettings {
    fn default() -> Self {
        Self {
            api: LlmApi::Ollama,
            url: "http://127.0.0.1:11434".to_string(),
            model: String::new(),
            key: None,
            context: 8192,
            temperature: 0.2,
            cpu_only: false,
        }
    }
}

/// Who said something in a conversation with the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// One turn of a conversation with the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: Role::System, content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self { role: Role::User, content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: content.into() }
    }
}

/// What kind of answer is wanted.
#[derive(Clone, Debug, Default)]
pub struct Want {
    /// The answer must be JSON of this shape (a JSON schema).
    pub json: Option<Value>,
    /// The longest answer, in tokens.
    pub max_tokens: Option<u32>,
}

/// The model's answer.
#[derive(Clone, Debug, Default)]
pub struct Reply {
    pub text: String,
    /// Which model answered.
    pub model: String,
    pub prompt_tokens: Option<u64>,
    pub reply_tokens: Option<u64>,
    pub seconds: f64,
}

/// A language-model server found on this machine.
#[derive(Clone, Debug, Serialize)]
pub struct Found {
    pub api: LlmApi,
    pub url: String,
    /// What it is usually, going by the port.
    pub name: String,
    pub models: Vec<String>,
}

/// A connection to a language model.
pub struct Llm {
    settings: LlmSettings,
}

impl Llm {
    pub fn new(settings: LlmSettings) -> Self {
        Self { settings }
    }

    pub fn settings(&self) -> &LlmSettings {
        &self.settings
    }

    /// The address without a trailing slash; for the chat-completions interface, with `/v1`.
    fn base(&self) -> String {
        let url = self.settings.url.trim().trim_end_matches('/');
        match self.settings.api {
            LlmApi::Ollama => url.trim_end_matches("/api").to_string(),
            LlmApi::OpenAi if url.ends_with("/v1") => url.to_string(),
            LlmApi::OpenAi => format!("{url}/v1"),
        }
    }

    fn authorised<B>(&self, request: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        match self.settings.key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
            Some(key) => request.header("Authorization", format!("Bearer {key}")),
            None => request,
        }
    }

    /// The models the server offers. An error means the server cannot be reached.
    pub fn models(&self) -> Result<Vec<String>> {
        let client = agent(Timeouts::PROBE);
        let (url, list, name) = match self.settings.api {
            LlmApi::Ollama => (format!("{}/api/tags", self.base()), "models", "name"),
            LlmApi::OpenAi => (format!("{}/models", self.base()), "data", "id"),
        };
        let mut response = self
            .authorised(client.get(&url))
            .call()
            .map_err(|e| anyhow!("No language-model server answers at {}: {e}", self.settings.url))?;
        let status = response.status().as_u16();
        let body = response.body_mut().read_to_string().unwrap_or_default();
        if status >= 400 {
            bail!("The server at {} answered with an error ({status}): {}", self.settings.url, error_text(&body));
        }
        let value: Value = serde_json::from_str(&body)
            .map_err(|_| anyhow!("{} does not look like a language-model server.", self.settings.url))?;
        let mut names: Vec<String> = value
            .get(list)
            .and_then(|l| l.as_array())
            .ok_or_else(|| anyhow!("{} does not look like a language-model server.", self.settings.url))?
            .iter()
            .filter_map(|m| m.get(name).and_then(|n| n.as_str()).map(str::to_string))
            // Models that turn text into numbers cannot hold a conversation.
            .filter(|n| !n.to_lowercase().contains("embed"))
            .collect();
        names.dedup();
        Ok(names)
    }

    /// The model to use: the configured one, or the first the server offers.
    pub fn model(&self) -> Result<String> {
        let wanted = self.settings.model.trim();
        if !wanted.is_empty() {
            return Ok(wanted.to_string());
        }
        self.models()?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("The server at {} has no models installed.", self.settings.url))
    }

    /// Ask the model. `on_text` is given the answer piece by piece as it is written; setting
    /// `cancel` stops it.
    pub fn chat(
        &self,
        messages: &[Message],
        want: &Want,
        on_text: &mut dyn FnMut(&str),
        cancel: &AtomicBool,
    ) -> Result<Reply> {
        let model = self.model()?;
        let began = Instant::now();
        // Servers differ in what they accept: start with everything asked for and, when a
        // server says no, ask again more plainly.
        let mut last_error = anyhow!("The language model gave no answer.");
        for plainness in 0..3 {
            let body = self.request_body(&model, messages, want, plainness);
            match self.send(&body, on_text, cancel) {
                Ok(mut reply) => {
                    reply.model = model;
                    reply.seconds = began.elapsed().as_secs_f64();
                    reply.text = without_thinking(&reply.text);
                    return Ok(reply);
                }
                Err(Failure::Refused(message)) => {
                    log::debug!("the language-model server refused the request ({message}); asking more plainly");
                    last_error = anyhow!("The language model refused the request: {message}");
                }
                Err(Failure::Other(e)) => return Err(e),
            }
        }
        Err(last_error)
    }

    /// The same, for an answer that must be JSON. Returns the parsed value.
    pub fn chat_json(&self, messages: &[Message], want: &Want, cancel: &AtomicBool) -> Result<(Value, Reply)> {
        let reply = self.chat(messages, want, &mut |_| {}, cancel)?;
        let value = find_json(&reply.text)
            .ok_or_else(|| anyhow!("The language model did not answer in the form asked for."))?;
        Ok((value, reply))
    }

    fn request_body(&self, model: &str, messages: &[Message], want: &Want, plainness: u32) -> Value {
        let messages: Vec<Value> = messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                };
                json!({ "role": role, "content": m.content })
            })
            .collect();
        match self.settings.api {
            LlmApi::Ollama => {
                let mut options = json!({
                    "temperature": self.settings.temperature,
                    "num_ctx": self.settings.context,
                });
                if self.settings.cpu_only {
                    options["num_gpu"] = json!(0);
                }
                if let Some(max) = want.max_tokens {
                    options["num_predict"] = json!(max);
                }
                let mut body = json!({ "model": model, "messages": messages, "stream": true, "options": options });
                if plainness == 0 {
                    // Models that "think out loud" first are told not to: notes need no
                    // deliberation, and the wait would be several times longer.
                    body["think"] = json!(false);
                }
                if let Some(schema) = &want.json {
                    body["format"] = if plainness <= 1 { schema.clone() } else { json!("json") };
                }
                body
            }
            LlmApi::OpenAi => {
                let mut body = json!({
                    "model": model,
                    "messages": messages,
                    "stream": true,
                    "temperature": self.settings.temperature,
                });
                if let Some(max) = want.max_tokens {
                    body["max_tokens"] = json!(max);
                }
                if let Some(schema) = &want.json {
                    match plainness {
                        0 => {
                            body["response_format"] = json!({
                                "type": "json_schema",
                                "json_schema": { "name": "answer", "schema": schema },
                            })
                        }
                        1 => body["response_format"] = json!({ "type": "json_object" }),
                        _ => {}
                    }
                }
                body
            }
        }
    }

    fn send(&self, body: &Value, on_text: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<Reply, Failure> {
        let client = agent(Timeouts::GENERATE);
        let url = match self.settings.api {
            LlmApi::Ollama => format!("{}/api/chat", self.base()),
            LlmApi::OpenAi => format!("{}/chat/completions", self.base()),
        };
        let mut response = self
            .authorised(client.post(&url))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| Failure::Other(anyhow!("No language-model server answers at {}: {e}", self.settings.url)))?;
        let status = response.status().as_u16();
        if status >= 400 {
            let mut text = String::new();
            let _ = response.body_mut().as_reader().take(64 * 1024).read_to_string(&mut text);
            let message = error_text(&text);
            // "Bad request" is what a server says when it does not know an option; the others
            // mean something is wrong that asking differently will not fix.
            return Err(if status == 400 || status == 422 || status == 501 {
                Failure::Refused(message)
            } else if status == 404 {
                Failure::Other(anyhow!("The language model \"{}\" was not found on the server: {message}", body["model"].as_str().unwrap_or_default()))
            } else if status == 401 || status == 403 {
                Failure::Other(anyhow!("The server at {} did not accept the key: {message}", self.settings.url))
            } else {
                Failure::Other(anyhow!("The language-model server answered with an error ({status}): {message}"))
            });
        }

        let mut reply = Reply::default();
        let reader = BufReader::new(response.body_mut().as_reader());
        for line in reader.lines() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Failure::Other(anyhow!("Cancelled.")));
            }
            let line = line.map_err(|e| Failure::Other(anyhow!("The connection to the language model broke: {e}")))?;
            let line = line.trim();
            // The chat-completions interface prefixes each piece with "data:".
            let data = line.strip_prefix("data:").map(str::trim).unwrap_or(line);
            if data.is_empty() || data.starts_with(':') || line.starts_with("event:") {
                continue;
            }
            if data == "[DONE]" {
                break;
            }
            let Ok(value) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(error) = value.get("error") {
                let message = error.get("message").and_then(|m| m.as_str()).or(error.as_str()).unwrap_or("unknown error");
                return Err(Failure::Other(anyhow!("The language model stopped with an error: {message}")));
            }
            let piece = match self.settings.api {
                LlmApi::Ollama => value.pointer("/message/content").and_then(|c| c.as_str()),
                LlmApi::OpenAi => value
                    .pointer("/choices/0/delta/content")
                    .or_else(|| value.pointer("/choices/0/message/content"))
                    .and_then(|c| c.as_str()),
            };
            if let Some(piece) = piece {
                if !piece.is_empty() {
                    reply.text.push_str(piece);
                    on_text(piece);
                }
            }
            match self.settings.api {
                LlmApi::Ollama => {
                    if let Some(n) = value.get("prompt_eval_count").and_then(|n| n.as_u64()) {
                        reply.prompt_tokens = Some(n);
                    }
                    if let Some(n) = value.get("eval_count").and_then(|n| n.as_u64()) {
                        reply.reply_tokens = Some(n);
                    }
                    if value.get("done").and_then(|d| d.as_bool()) == Some(true) {
                        break;
                    }
                }
                LlmApi::OpenAi => {
                    if let Some(n) = value.pointer("/usage/prompt_tokens").and_then(|n| n.as_u64()) {
                        reply.prompt_tokens = Some(n);
                    }
                    if let Some(n) = value.pointer("/usage/completion_tokens").and_then(|n| n.as_u64()) {
                        reply.reply_tokens = Some(n);
                    }
                }
            }
        }
        Ok(reply)
    }
}

enum Failure {
    /// The server did not accept the request as it was put.
    Refused(String),
    Other(anyhow::Error),
}

/// The message inside a server's error answer.
fn error_text(body: &str) -> String {
    let message = serde_json::from_str::<Value>(body).ok().and_then(|v| {
        let e = v.get("error")?;
        e.get("message").and_then(|m| m.as_str()).or(e.as_str()).map(str::to_string)
    });
    let text = message.unwrap_or_else(|| body.trim().to_string());
    let mut short: String = text.chars().take(300).collect();
    if short.is_empty() {
        short = "no explanation given".to_string();
    }
    short
}

/// Remove a model's "thinking out loud" (`<think>…</think>`) from its answer.
pub fn without_thinking(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        match rest.find("<think>") {
            Some(open) => {
                out.push_str(&rest[..open]);
                match rest[open..].find("</think>") {
                    Some(close) => rest = &rest[open + close + "</think>".len()..],
                    // Never closed: everything after it was thinking.
                    None => break,
                }
            }
            None => {
                out.push_str(rest);
                break;
            }
        }
    }
    // Some servers send only the closing tag, the opening one having been in the prompt.
    let out = match out.rfind("</think>") {
        Some(close) => out[close + "</think>".len()..].to_string(),
        None => out,
    };
    out.trim().to_string()
}

/// Find the JSON object in an answer that may have words or a code fence around it.
pub fn find_json(text: &str) -> Option<Value> {
    let text = without_thinking(text);
    if let Ok(value) = serde_json::from_str::<Value>(&text) {
        return Some(value);
    }
    // Try every opening brace until one starts a complete value.
    for (at, c) in text.char_indices() {
        if c != '{' && c != '[' {
            continue;
        }
        let mut stream = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        if let Some(Ok(value)) = stream.next() {
            if value.is_object() || value.is_array() {
                return Some(value);
            }
        }
    }
    None
}

/// Roughly how many tokens a text takes. Errs on the high side.
pub fn estimate_tokens(text: &str) -> usize {
    let mut wide = 0usize;
    let mut other = 0usize;
    for c in text.chars() {
        if matches!(c as u32, 0x2E80..=0x9FFF | 0xAC00..=0xD7AF | 0x0E00..=0x0E7F | 0x0600..=0x06FF | 0x0900..=0x097F) {
            wide += 1;
        } else {
            other += 1;
        }
    }
    wide + other.div_ceil(3)
}

/// Whether an address is on this machine or this local network, so that what is sent to it
/// stays in the building.
pub fn is_local(url: &str) -> bool {
    let rest = url.trim().split("://").nth(1).unwrap_or(url.trim());
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(v6) = authority.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host = host.to_lowercase();
    if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
        Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback() || (ip.segments()[0] & 0xfe00) == 0xfc00 || (ip.segments()[0] & 0xffc0) == 0xfe80,
        // A bare name without dots is a machine on the local network.
        Err(_) => !host.is_empty() && !host.contains('.'),
    }
}

/// Look for language-model servers on this machine, at the addresses the usual programs use.
pub fn detect() -> Vec<Found> {
    const PLACES: &[(LlmApi, u16, &str)] = &[
        (LlmApi::Ollama, 11434, "Ollama"),
        (LlmApi::OpenAi, 1234, "LM Studio"),
        (LlmApi::OpenAi, 8080, "llama.cpp server"),
        (LlmApi::OpenAi, 1337, "Jan"),
        (LlmApi::OpenAi, 5001, "KoboldCpp"),
        (LlmApi::OpenAi, 4891, "GPT4All"),
    ];
    let handles: Vec<_> = PLACES
        .iter()
        .map(|&(api, port, name)| {
            std::thread::spawn(move || {
                let url = format!("http://127.0.0.1:{port}");
                // Nothing listening is the usual case: find out quickly.
                let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
                std::net::TcpStream::connect_timeout(&address, std::time::Duration::from_millis(300)).ok()?;
                let llm = Llm::new(LlmSettings { api, url: url.clone(), ..Default::default() });
                let models = llm.models().ok()?;
                Some(Found { api, url, name: name.to_string(), models })
            })
        })
        .collect();
    handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
}

/// A stand-in language-model server for tests: it answers every request with what a function
/// says, in either interface, and remembers what it was asked. It listens on this machine
/// only, on a port of its own.
#[doc(hidden)]
pub mod mock {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    use serde_json::{json, Value};

    use super::{LlmApi, LlmSettings};

    /// What the stand-in answers: a status and, for 200, the text of the model's answer.
    pub type Answer = dyn Fn(&str, &Value) -> (u16, String) + Send + Sync;

    pub struct MockServer {
        pub url: String,
        pub api: LlmApi,
        /// Every request body received, with its path.
        pub requests: Arc<Mutex<Vec<(String, Value)>>>,
    }

    impl MockServer {
        pub fn start(api: LlmApi, answer: Box<Answer>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let requests = Arc::new(Mutex::new(Vec::new()));
            let seen = requests.clone();
            let answer: Arc<Answer> = Arc::from(answer);
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let seen = seen.clone();
                    let answer = answer.clone();
                    std::thread::spawn(move || {
                        let _ = serve(stream, api, &seen, &*answer);
                    });
                }
            });
            Self { url, api, requests }
        }

        pub fn settings(&self) -> LlmSettings {
            LlmSettings { api: self.api, url: self.url.clone(), model: "test-model".into(), ..Default::default() }
        }

        /// The bodies of the chat requests received so far.
        pub fn chats(&self) -> Vec<Value> {
            self.requests.lock().unwrap().iter().filter(|(p, _)| p.contains("chat")).map(|(_, b)| b.clone()).collect()
        }
    }

    fn serve(
        mut stream: TcpStream,
        api: LlmApi,
        seen: &Mutex<Vec<(String, Value)>>,
        answer: &Answer,
    ) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut first = String::new();
        reader.read_line(&mut first)?;
        let path = first.split_whitespace().nth(1).unwrap_or("/").to_string();
        let mut length = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line)?;
            let line = line.trim();
            if line.is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body = vec![0u8; length];
        reader.read_exact(&mut body)?;
        let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        seen.lock().unwrap().push((path.clone(), body.clone()));

        let respond = |stream: &mut TcpStream, status: u16, kind: &str, text: &str| -> std::io::Result<()> {
            write!(
                stream,
                "HTTP/1.1 {status} X\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            )
        };
        if path.ends_with("/api/tags") {
            return respond(&mut stream, 200, "application/json", r#"{"models":[{"name":"test-model"},{"name":"nomic-embed-text"}]}"#);
        }
        if path.ends_with("/models") {
            return respond(&mut stream, 200, "application/json", r#"{"data":[{"id":"test-model"}]}"#);
        }
        let (status, text) = answer(&path, &body);
        if status != 200 {
            let error = match api {
                LlmApi::Ollama => json!({ "error": text }),
                LlmApi::OpenAi => json!({ "error": { "message": text } }),
            };
            return respond(&mut stream, status, "application/json", &error.to_string());
        }
        // The answer in a few pieces, as a real server sends it.
        let chars: Vec<char> = text.chars().collect();
        let mut lines = String::new();
        for piece in chars.chunks(7) {
            let piece: String = piece.iter().collect();
            match api {
                LlmApi::Ollama => {
                    lines.push_str(&json!({ "message": { "role": "assistant", "content": piece }, "done": false }).to_string());
                    lines.push('\n');
                }
                LlmApi::OpenAi => {
                    lines.push_str("data: ");
                    lines.push_str(&json!({ "choices": [{ "delta": { "content": piece } }] }).to_string());
                    lines.push_str("\n\n");
                }
            }
        }
        match api {
            LlmApi::Ollama => {
                lines.push_str(&json!({ "message": { "content": "" }, "done": true, "prompt_eval_count": 12, "eval_count": 34 }).to_string());
                lines.push('\n');
            }
            LlmApi::OpenAi => {
                lines.push_str("data: ");
                lines.push_str(&json!({ "choices": [], "usage": { "prompt_tokens": 12, "completion_tokens": 34 } }).to_string());
                lines.push_str("\n\ndata: [DONE]\n\n");
            }
        }
        let kind = if api == LlmApi::Ollama { "application/x-ndjson" } else { "text/event-stream" };
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nConnection: close\r\n\r\n{lines}")?;
        stream.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::mock::MockServer;
    use super::*;

    #[test]
    fn both_interfaces_are_spoken() {
        for api in [LlmApi::Ollama, LlmApi::OpenAi] {
            let server = MockServer::start(api, Box::new(|_, _| (200, "Hello from the model. Ünïcode too.".into())));
            let llm = Llm::new(LlmSettings { model: String::new(), ..server.settings() });
            // The model that turns text into numbers is not offered for conversation.
            assert_eq!(llm.models().unwrap(), ["test-model"]);
            let mut pieces = Vec::new();
            let reply = llm
                .chat(
                    &[Message::system("Be brief."), Message::user("Say hello.")],
                    &Want { max_tokens: Some(50), ..Default::default() },
                    &mut |p| pieces.push(p.to_string()),
                    &AtomicBool::new(false),
                )
                .unwrap();
            assert_eq!(reply.text, "Hello from the model. Ünïcode too.");
            assert_eq!(reply.model, "test-model");
            assert_eq!((reply.prompt_tokens, reply.reply_tokens), (Some(12), Some(34)));
            assert!(pieces.len() > 2 && pieces.concat() == reply.text);

            let chats = server.chats();
            assert_eq!(chats.len(), 1);
            assert_eq!(chats[0]["model"], "test-model");
            assert_eq!(chats[0]["messages"][0]["role"], "system");
            assert_eq!(chats[0]["messages"][1]["content"], "Say hello.");
            assert_eq!(chats[0]["stream"], true);
            match api {
                LlmApi::Ollama => {
                    assert_eq!(chats[0]["think"], false);
                    assert_eq!(chats[0]["options"]["num_predict"], 50);
                    assert_eq!(chats[0]["options"]["num_ctx"], 8192);
                    assert!(chats[0]["options"].get("num_gpu").is_none());
                }
                LlmApi::OpenAi => assert_eq!(chats[0]["max_tokens"], 50),
            }
            let paths: Vec<String> = server.requests.lock().unwrap().iter().map(|r| r.0.clone()).collect();
            let expected = if api == LlmApi::Ollama { "/api/chat" } else { "/v1/chat/completions" };
            assert!(paths.iter().any(|p| p == expected), "{paths:?}");
        }
    }

    #[test]
    fn a_server_that_refuses_an_option_is_asked_more_plainly() {
        // This one knows nothing of "think" nor of answer shapes.
        let server = MockServer::start(
            LlmApi::Ollama,
            Box::new(|_, body| {
                if body.get("think").is_some() {
                    (400, "\"test-model\" does not support thinking".into())
                } else if body.get("format").map(|f| f.is_object()).unwrap_or(false) {
                    (400, "invalid format".into())
                } else {
                    (200, "Sure:\n```json\n{\"ok\": true}\n```".into())
                }
            }),
        );
        let llm = Llm::new(server.settings());
        let want = Want { json: Some(json!({ "type": "object" })), ..Default::default() };
        let (value, _) = llm.chat_json(&[Message::user("?")], &want, &AtomicBool::new(false)).unwrap();
        assert_eq!(value, json!({ "ok": true }));
        let chats = server.chats();
        assert_eq!(chats.len(), 3);
        assert_eq!(chats[2]["format"], "json");

        let server = MockServer::start(LlmApi::OpenAi, Box::new(|_, body| {
            match body.pointer("/response_format/type").and_then(|t| t.as_str()) {
                Some("json_schema") => (400, "response_format.type must be json_object or text".into()),
                _ => (200, "{\"ok\": 1}".into()),
            }
        }));
        let llm = Llm::new(server.settings());
        let (value, _) = llm.chat_json(&[Message::user("?")], &want, &AtomicBool::new(false)).unwrap();
        assert_eq!(value, json!({ "ok": 1 }));
        assert_eq!(server.chats().len(), 2);
    }

    #[test]
    fn failures_say_what_went_wrong() {
        let quiet = AtomicBool::new(false);
        let server = MockServer::start(LlmApi::Ollama, Box::new(|_, _| (404, "model \"nope\" not found, try pulling it first".into())));
        let llm = Llm::new(LlmSettings { model: "nope".into(), ..server.settings() });
        let error = llm.chat(&[Message::user("?")], &Want::default(), &mut |_| {}, &quiet).unwrap_err().to_string();
        assert!(error.contains("\"nope\" was not found"), "{error}");
        assert_eq!(server.chats().len(), 1, "asking again would not help");

        let server = MockServer::start(LlmApi::OpenAi, Box::new(|_, _| (401, "Incorrect API key".into())));
        let error = Llm::new(server.settings())
            .chat(&[Message::user("?")], &Want::default(), &mut |_| {}, &quiet)
            .unwrap_err()
            .to_string();
        assert!(error.contains("did not accept the key"), "{error}");

        // Nothing listening at all.
        let llm = Llm::new(LlmSettings { url: "http://127.0.0.1:9".into(), model: "m".into(), ..Default::default() });
        assert!(llm.models().unwrap_err().to_string().contains("No language-model server answers"));
        assert!(llm.chat(&[Message::user("?")], &Want::default(), &mut |_| {}, &quiet).is_err());

        // An answer that is not what was asked for.
        let server = MockServer::start(LlmApi::Ollama, Box::new(|_, _| (200, "I would rather not.".into())));
        let want = Want { json: Some(json!({ "type": "object" })), ..Default::default() };
        assert!(Llm::new(server.settings()).chat_json(&[Message::user("?")], &want, &quiet).is_err());

        // Stopping on request.
        let server = MockServer::start(LlmApi::Ollama, Box::new(|_, _| (200, "x".repeat(500))));
        let stop = AtomicBool::new(true);
        let error = Llm::new(server.settings()).chat(&[Message::user("?")], &Want::default(), &mut |_| {}, &stop);
        assert!(error.unwrap_err().to_string().contains("Cancelled"));
    }

    #[test]
    fn keys_and_options_are_sent_only_when_set() {
        let server = MockServer::start(LlmApi::Ollama, Box::new(|_, _| (200, "ok".into())));
        let llm = Llm::new(LlmSettings { cpu_only: true, context: 4096, temperature: 0.0, ..server.settings() });
        llm.chat(&[Message::user("?")], &Want::default(), &mut |_| {}, &AtomicBool::new(false)).unwrap();
        let chat = &server.chats()[0];
        assert_eq!(chat["options"]["num_gpu"], 0);
        assert_eq!(chat["options"]["num_ctx"], 4096);
        assert!(chat["options"].get("num_predict").is_none());
        assert!(chat.get("format").is_none());
    }

    #[test]
    fn addresses_are_put_together_correctly() {
        let base = |api, url: &str| Llm::new(LlmSettings { api, url: url.into(), ..Default::default() }).base();
        assert_eq!(base(LlmApi::Ollama, "http://localhost:11434/"), "http://localhost:11434");
        assert_eq!(base(LlmApi::Ollama, "http://localhost:11434/api"), "http://localhost:11434");
        assert_eq!(base(LlmApi::OpenAi, "http://localhost:8080"), "http://localhost:8080/v1");
        assert_eq!(base(LlmApi::OpenAi, "https://api.example.com/v1/"), "https://api.example.com/v1");
    }

    #[test]
    fn thinking_is_removed_and_json_is_found() {
        assert_eq!(without_thinking("<think>hmm\nwell</think>\nThe answer."), "The answer.");
        assert_eq!(without_thinking("A<think>x</think>B<think>y</think>C"), "ABC");
        assert_eq!(without_thinking("reasoning…</think>Answer"), "Answer");
        assert_eq!(without_thinking("Answer <think>never closed"), "Answer");
        assert_eq!(find_json("{\"a\": 1}"), Some(json!({ "a": 1 })));
        assert_eq!(find_json("Here you go:\n```json\n{\"a\": [1, 2]}\n```\nAnything else?"), Some(json!({ "a": [1, 2] })));
        assert_eq!(find_json("<think>{\"no\": 1}</think>{\"yes\": 2}"), Some(json!({ "yes": 2 })));
        assert_eq!(find_json("a { broken"), None);
        assert_eq!(find_json("no json at all"), None);
    }

    #[test]
    fn local_addresses_are_told_from_distant_ones() {
        for local in [
            "http://127.0.0.1:11434",
            "http://localhost:8080/v1",
            "http://[::1]:11434",
            "http://192.168.1.20:11434",
            "http://10.0.0.5",
            "http://my-server:11434",
            "http://studio.local:1234",
        ] {
            assert!(is_local(local), "{local}");
        }
        for distant in ["https://api.openai.com/v1", "https://example.com", "http://8.8.8.8:11434", "http://user@example.org/"] {
            assert!(!is_local(distant), "{distant}");
        }
    }

    #[test]
    fn token_estimates_err_on_the_high_side() {
        assert_eq!(estimate_tokens(""), 0);
        // English runs at about four characters a token; a third is the cautious guess.
        assert_eq!(estimate_tokens("abcdef"), 2);
        assert_eq!(estimate_tokens("你好世界"), 4);
        assert!(estimate_tokens(&"word ".repeat(1000)) >= 1250);
    }
}
