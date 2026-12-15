use std::{
    cell::Cell,
    fmt,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use shakmaty::{CastlingMode, Chess, File, Move, Position, Rank, Square, uci::UciMove};

use crate::game::{AttemptKind, Game, fen, side_name};

const MAX_TOKENS: u32 = 8192;
const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const CLI_SYSTEM_PROMPT: &str = "You are playing a game of chess through a program. Answer exactly as the user \
                                 message asks: a single JSON object, with no tools and no other text.";

/// Where requests go. The model ID picks one: claude-cli/, codex-cli/, local/, otherwise OpenRouter.
#[derive(Clone)]
pub struct Backends {
    pub openrouter_key: String,
    pub local_url: String,
    pub local_key: Option<String>,
    pub claude: Option<PathBuf>,
    pub codex: Option<PathBuf>,
    pub demo: bool,
}

pub struct Request {
    pub model: String,
    pub effort: String,
    pub prompt: String,
    pub legal: Vec<String>,
    pub deadline: Instant,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Response {
    #[serde(default)]
    pub content: String,
    #[serde(skip)]
    pub reasoning: String,
    #[serde(default)]
    pub usage: Value,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug)]
pub enum Failure {
    /// Not a legal move; the model gets another attempt.
    Invalid(String),
    /// Provider or transport trouble, and whether retrying may help.
    Api(String, bool),
    Timeout,
}

impl Failure {
    pub fn kind(&self) -> AttemptKind {
        match self {
            Failure::Invalid(_) => AttemptKind::Invalid,
            Failure::Api(..) => AttemptKind::Api,
            Failure::Timeout => AttemptKind::Timeout,
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Failure::Invalid(message) | Failure::Api(message, _) => f.write_str(message),
            Failure::Timeout => f.write_str("Turn deadline exceeded"),
        }
    }
}

pub enum Answer {
    Move(Move, bool),
    AcceptDraw,
}

#[derive(Clone, Copy)]
pub struct Situation {
    pub opponent_human: bool,
    pub draw_offered: bool,
}

pub enum Event {
    Thinking(String),
    Done(Result<Response, Failure>),
}

pub fn request(game: &Game, feedback: Option<&str>, deadline: Instant) -> Request {
    let side = game.turn();
    let legal = game.position().legal_moves().iter().map(|&m| uci(m)).collect::<Vec<_>>();
    Request {
        model: game.config().name(side).into(),
        effort: game.config().effort(side).into(),
        prompt: prompt(game, &legal, feedback),
        legal,
        deadline,
    }
}

/// Runs the request on its own thread. Dropping the receiver cancels it.
pub fn spawn(backends: Arc<Backends>, request: Request) -> UnboundedReceiver<Event> {
    let (tx, rx) = unbounded();
    thread::spawn(move || {
        let link = Link { tx, sent: Cell::new(Instant::now()) };
        let result = ask(&backends, &request, &link);
        let _ = link.tx.unbounded_send(Event::Done(result));
    });
    rx
}

struct Link {
    tx: UnboundedSender<Event>,
    sent: Cell<Instant>,
}

impl Link {
    fn cancelled(&self) -> bool {
        self.tx.is_closed()
    }

    /// Shows live reasoning, at most ten times a second.
    fn think(&self, text: &str) {
        if !text.is_empty() && self.sent.get().elapsed() >= Duration::from_millis(100) {
            self.sent.set(Instant::now());
            let _ = self.tx.unbounded_send(Event::Thinking(text.to_owned()));
        }
    }
}

fn ask(backends: &Backends, req: &Request, link: &Link) -> Result<Response, Failure> {
    if backends.demo {
        return Ok(demo(req));
    }
    let missing = |name: &str| Failure::Api(format!("{name} is not installed or not on PATH."), false);
    if let Some(model) = req.model.strip_prefix("claude-cli/") {
        return claude(backends.claude.as_deref().ok_or_else(|| missing("Claude Code (claude)"))?, model, req, link);
    }
    if let Some(model) = req.model.strip_prefix("codex-cli/") {
        return codex(backends.codex.as_deref().ok_or_else(|| missing("Codex CLI (codex)"))?, model, req, link);
    }
    if let Some(model) = req.model.strip_prefix("local/") {
        let url = format!("{}/chat/completions", backends.local_url.trim_end_matches('/'));
        let effort =
            (!matches!(req.effort.as_str(), "default" | "none")).then(|| ("reasoning_effort", json!(req.effort)));
        return chat(&url, backends.local_key.as_deref(), model, effort, req, link);
    }
    if backends.openrouter_key.is_empty() {
        return Err(Failure::Api("LLM players need an OpenRouter API key.".into(), false));
    }
    let effort = (req.effort != "default").then(|| ("reasoning", json!({ "effort": req.effort })));
    chat(OPENROUTER_URL, Some(&backends.openrouter_key), &req.model, effort, req, link)
}

fn demo(req: &Request) -> Response {
    let choice = &req.legal[fastrand::usize(..req.legal.len())];
    thread::sleep(Duration::from_millis(600));
    Response {
        content: json!({ "move": choice }).to_string(),
        reasoning: format!("{} legal moves. I am a demo mover, so I play {choice} at random.", req.legal.len()),
        ..Response::default()
    }
}

/// One move over an OpenAI-style streaming /chat/completions endpoint (OpenRouter or a local server).
fn chat(
    url: &str,
    key: Option<&str>,
    model: &str,
    effort: Option<(&str, Value)>,
    req: &Request,
    link: &Link,
) -> Result<Response, Failure> {
    let mut body = json!({
        "model": model,
        "messages": [{ "role": "user", "content": req.prompt }],
        "max_tokens": MAX_TOKENS,
        "stream": true,
    });
    if let Some((name, value)) = effort {
        body[name] = value;
    }
    let timeout = req.deadline.saturating_duration_since(Instant::now());
    let agent: ureq::Agent =
        ureq::Agent::config_builder().timeout_global(Some(timeout)).http_status_as_error(false).build().into();
    let mut call = agent.post(url).header("X-Title", "Local LLM Chess");
    if let Some(key) = key {
        call = call.header("Authorization", format!("Bearer {key}"));
    }
    let response = call.send_json(&body).map_err(|e| match e {
        ureq::Error::Timeout(_) => Failure::Timeout,
        e => Failure::Api(format!("Could not reach {url}: {e}"), true),
    })?;
    let status = response.status().as_u16();
    let mut body = response.into_body();
    if status != 200 {
        let text = body.read_to_string().unwrap_or_default();
        let detail =
            serde_json::from_str::<Value>(&text).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_owned));
        let retryable = status == 408 || status == 429 || status >= 500;
        return Err(Failure::Api(format!("HTTP {status} from {url}: {}", detail.unwrap_or(text)), retryable));
    }
    let mut reply = read_stream(BufReader::new(body.as_reader()), req, link)?;
    if reply.reasoning.is_empty() {
        let (thought, answer) = split_think(&reply.content);
        (reply.reasoning, reply.content) = (thought.to_owned(), answer.to_owned());
    }
    Ok(reply)
}

fn read_stream(reader: impl BufRead, req: &Request, link: &Link) -> Result<Response, Failure> {
    let mut reply = Response::default();
    for line in reader.lines() {
        if link.cancelled() {
            return Err(cancelled());
        }
        let line = line.map_err(|e| match Instant::now() >= req.deadline {
            true => Failure::Timeout,
            false => Failure::Api(format!("The response stream broke off: {e}"), true),
        })?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk: Value =
            serde_json::from_str(data).map_err(|_| Failure::Api("The provider sent unreadable data.".into(), true))?;
        provider_error(&chunk)?;
        if !chunk["usage"].is_null() {
            reply.usage = chunk["usage"].clone();
        }
        for choice in chunk["choices"].as_array().into_iter().flatten() {
            provider_error(choice)?;
            reply.content += choice["delta"]["content"].as_str().unwrap_or_default();
            reply.reasoning += &reasoning_text(&choice["delta"]);
            if let Some(reason) = choice["finish_reason"].as_str() {
                reply.finish_reason = Some(reason.into());
            }
        }
        match reply.reasoning.is_empty() {
            true => link.think(split_think(&reply.content).0),
            false => link.think(&reply.reasoning),
        }
    }
    Ok(reply)
}

/// A provider can fail mid-generation and still answer HTTP 200.
fn provider_error(value: &Value) -> Result<(), Failure> {
    match &value["error"] {
        Value::Null => Ok(()),
        error => {
            let detail = error["message"].as_str().unwrap_or("unknown error");
            Err(Failure::Api(format!("The model failed mid-generation: {detail}"), true))
        }
    }
}

fn reasoning_text(delta: &Value) -> String {
    if let Some(text) = delta["reasoning"].as_str().filter(|text| !text.is_empty()) {
        return text.into();
    }
    let details = delta["reasoning_details"].as_array().into_iter().flatten();
    details
        .filter_map(|item| match item["type"].as_str() {
            Some("reasoning.text") => item["text"].as_str(),
            Some("reasoning.summary") => item["summary"].as_str(),
            _ => None,
        })
        .collect()
}

/// Splits a leading <think>…</think> block (local reasoning models) from the answer.
fn split_think(content: &str) -> (&str, &str) {
    let Some(rest) = content.trim_start().strip_prefix("<think>") else {
        return ("", content);
    };
    match rest.split_once("</think>") {
        Some((thought, answer)) => (thought.trim(), answer.trim()),
        None => (rest.trim(), ""),
    }
}

/// One move through `claude -p`, logged in with a Claude subscription.
fn claude(path: &Path, model: &str, req: &Request, link: &Link) -> Result<Response, Failure> {
    let mut args = vec!["-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages"];
    args.extend([
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--system-prompt",
        CLI_SYSTEM_PROMPT,
    ]);
    if model != "default" {
        args.extend(["--model", model]);
    }
    match req.effort.as_str() {
        "default" => {}
        "none" | "minimal" => args.extend(["--effort", "low"]),
        effort => args.extend(["--effort", effort]),
    }
    let (mut live, mut thinking, mut text, mut result) = (String::new(), String::new(), String::new(), Value::Null);
    let stderr = run_cli(path, &args, &req.prompt, req, link, |event| match event["type"].as_str() {
        Some("stream_event") if event["event"]["delta"]["type"] == "thinking_delta" => {
            live += event["event"]["delta"]["thinking"].as_str().unwrap_or_default();
            link.think(&live);
        }
        Some("assistant") => {
            for block in event["message"]["content"].as_array().into_iter().flatten() {
                match block["type"].as_str() {
                    Some("thinking") => thinking += block["thinking"].as_str().unwrap_or_default(),
                    Some("text") => text += block["text"].as_str().unwrap_or_default(),
                    _ => {}
                }
            }
        }
        Some("result") => result = event.clone(),
        _ => {}
    })?;
    if result.is_null() || result["is_error"] == true {
        return Err(cli_failure("Claude Code", result["result"].as_str().unwrap_or(&stderr)));
    }
    let usage = &result["usage"];
    let tokens = |key: &str| usage[key].as_u64().unwrap_or(0);
    let prompt_tokens =
        tokens("input_tokens") + tokens("cache_read_input_tokens") + tokens("cache_creation_input_tokens");
    Ok(Response {
        content: result["result"].as_str().map_or(text, str::to_owned),
        reasoning: if thinking.is_empty() { live } else { thinking },
        usage: json!({ "prompt_tokens": prompt_tokens, "completion_tokens": tokens("output_tokens") }),
        finish_reason: None,
    })
}

/// One move through `codex exec`, logged in with a ChatGPT subscription.
fn codex(path: &Path, model: &str, req: &Request, link: &Link) -> Result<Response, Failure> {
    let effort = format!("model_reasoning_effort=\"{}\"", if req.effort == "none" { "minimal" } else { &req.effort });
    let mut args = vec!["exec", "--json", "--ephemeral", "--skip-git-repo-check", "-s", "read-only"];
    args.extend(["-c", "approval_policy=\"never\"", "--color", "never"]);
    if model != "default" {
        args.extend(["-m", model]);
    }
    if req.effort != "default" {
        args.extend(["-c", &effort]);
    }
    args.push("-");
    let prompt = format!("{}\nDo not run any commands or use tools; answer from the position above.", req.prompt);
    let (mut reasoning, mut message, mut usage, mut failure) = (Vec::new(), String::new(), Value::Null, None);
    let stderr = run_cli(path, &args, &prompt, req, link, |event| {
        let item = &event["item"];
        match (event["type"].as_str(), item["type"].as_str()) {
            (Some("item.completed"), Some("reasoning")) => {
                reasoning.push(item["text"].as_str().or(item["summary"].as_str()).unwrap_or_default().to_owned());
                link.think(&reasoning.join("\n\n"));
            }
            (Some("item.completed"), Some("agent_message")) => {
                message = item["text"].as_str().unwrap_or_default().into()
            }
            (Some("turn.completed"), _) => usage = event["usage"].clone(),
            (Some("turn.failed" | "error"), _) => {
                let detail = event["error"]["message"].as_str().or(event["message"].as_str());
                failure = Some(detail.unwrap_or("unknown error").to_owned());
            }
            _ => {}
        }
    })?;
    if failure.is_some() || message.is_empty() {
        return Err(cli_failure("Codex", failure.as_deref().unwrap_or(&stderr)));
    }
    let tokens = |key: &str| usage[key].as_u64().unwrap_or(0);
    Ok(Response {
        content: message,
        reasoning: reasoning.join("\n\n"),
        usage: json!({
            "prompt_tokens": tokens("input_tokens"),
            "completion_tokens": tokens("output_tokens"),
            "completion_tokens_details": { "reasoning_tokens": tokens("reasoning_output_tokens") },
        }),
        finish_reason: None,
    })
}

fn cli_failure(name: &str, detail: &str) -> Failure {
    let lower = detail.to_lowercase();
    let retryable = ["overloaded", "timeout", "disconnected", "529", "500"].iter().any(|word| lower.contains(word));
    Failure::Api(format!("{name} failed: {}", if detail.is_empty() { "no error text" } else { detail }), retryable)
}

fn cancelled() -> Failure {
    Failure::Api("Cancelled".into(), false)
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs a CLI in an empty temporary folder, without the OpenRouter key, feeding each JSON line it
/// prints to `on_event`. It is killed at the deadline or on cancel. Returns the end of its stderr.
fn run_cli(
    path: &Path,
    args: &[&str],
    prompt: &str,
    req: &Request,
    link: &Link,
    mut on_event: impl FnMut(&Value),
) -> Result<String, Failure> {
    let dir = TempDir(std::env::temp_dir().join(format!("llm-chess-{:016x}", fastrand::u64(..))));
    let start = |e: std::io::Error| Failure::Api(format!("Could not start {}: {e}", path.display()), false);
    std::fs::create_dir(&dir.0).map_err(start)?;
    let mut child = Command::new(path)
        .args(args)
        .current_dir(&dir.0)
        .env_remove("OPENROUTER_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(start)?;
    let _ = child.stdin.take().unwrap().write_all(prompt.as_bytes());
    let mut stderr = child.stderr.take().unwrap();
    let errors = thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    let (tx, lines) = mpsc::channel();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    thread::spawn(move || stdout.lines().map_while(Result::ok).try_for_each(|line| tx.send(line)));
    loop {
        if link.cancelled() || Instant::now() >= req.deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(if link.cancelled() { cancelled() } else { Failure::Timeout });
        }
        match lines.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                if let Ok(event) = serde_json::from_str(&line) {
                    on_event(&event);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let _ = child.wait();
    Ok(tail(errors.join().unwrap_or_default().trim(), 400).to_owned())
}

fn prompt(game: &Game, legal: &[String], feedback: Option<&str>) -> String {
    let pos = game.position();
    let situation = game.situation();
    let opponent = if situation.opponent_human { "a human player" } else { "another AI model" };
    let history = game.movetext();
    let mut lines = vec![
        format!("You are playing chess as {} against {opponent}. It is your move.", side_name(pos.turn())),
        String::new(),
        "Board (uppercase = White, lowercase = Black):".into(),
        diagram(pos),
        String::new(),
        format!("FEN: {}", fen(pos)),
        format!("Game so far (PGN): {}", if history.is_empty() { "none yet" } else { &history }),
    ];
    if let Some(last) = game.record.moves.last() {
        lines.push(format!("Last move: {} played {}.", side_name(last.side), last.san));
    }
    if pos.is_check() {
        lines.push("You are in check.".into());
    }
    lines.push(format!("Legal moves (UCI): {}", legal.join(", ")));
    lines.push(String::new());
    lines.push(
        "Choose the strongest legal move. Reply only with a JSON object such as {\"move\":\"e2e4\"}, using a UCI \
         move from the list (with a promotion letter such as e7e8q when promoting)."
            .into(),
    );
    if situation.opponent_human {
        lines.push(
            "Your opponent is a human. You may offer a draw by adding \"offer_draw\": true, for example \
             {\"move\":\"e2e4\",\"offer_draw\":true}."
                .into(),
        );
    }
    if situation.draw_offered {
        lines.push(
            "Your opponent has offered a draw. To accept, reply only {\"draw\":\"accept\"}. To decline, reply with \
             your move as usual."
                .into(),
        );
    }
    if let Some(feedback) = feedback {
        lines.push(format!("Previous attempt failed: {feedback}"));
    }
    lines.join("\n")
}

/// Plain-text board, White at the bottom.
fn diagram(pos: &Chess) -> String {
    let mut rows: Vec<String> = Rank::ALL
        .iter()
        .rev()
        .map(|&rank| {
            let cells =
                File::ALL.map(|file| pos.board().piece_at(Square::from_coords(file, rank)).map_or('.', |p| p.char()));
            format!("{} | {}", rank.char(), cells.map(String::from).join(" "))
        })
        .collect();
    rows.extend([format!("    {}", "-".repeat(15)), "    a b c d e f g h".into()]);
    rows.join("\n")
}

/// Reads an LLM reply as a move (and whether it offers a draw) or as accepting a draw offer.
pub fn interpret(response: &Response, pos: &Chess, situation: Situation) -> Result<Answer, Failure> {
    let objects = json_objects(&response.content);
    let accepts = objects.iter().any(|o| o.get("draw").and_then(Value::as_str).is_some_and(|d| d.trim() == "accept"));
    if situation.draw_offered && accepts {
        return Ok(Answer::AcceptDraw);
    }
    match parse_move(&response.content, &objects, pos) {
        Ok(m) => {
            let offers = objects.iter().any(|o| o.get("offer_draw").is_some_and(|v| v == true || v == "true"));
            Ok(Answer::Move(m, situation.opponent_human && offers))
        }
        Err(_) if matches!(response.finish_reason.as_deref(), Some("length" | "max_tokens")) => Err(Failure::Api(
            "Token limit reached before a complete move was returned. Lower the reasoning effort.".into(),
            false,
        )),
        Err(_) if response.content.trim().is_empty() => {
            Err(Failure::Api("The model returned no move text.".into(), false))
        }
        Err(_) if accepts => Err(Failure::Invalid("There is no draw offer to accept. Reply with your move.".into())),
        Err(error) => Err(error),
    }
}

/// Accepts a bare UCI move or one JSON move, even inside prose or code fences, but never guesses
/// a move from prose or picks between conflicting moves.
fn parse_move(content: &str, objects: &[Map<String, Value>], pos: &Chess) -> Result<Move, Failure> {
    let moves: Vec<&Value> = objects.iter().filter_map(|o| o.get("move")).collect();
    let candidate = match moves.first() {
        None => strip_fences(content).trim_matches('"'),
        Some(first) if moves.iter().all(|m| m == first) => first.as_str().unwrap_or_default(),
        Some(_) => {
            return Err(Failure::Invalid("Response contains conflicting moves. Return exactly one JSON move.".into()));
        }
    }
    .trim();
    if !is_uci(candidate) {
        return Err(Failure::Invalid("Return only {\"move\":\"e2e4\"} with a legal UCI move.".into()));
    }
    let illegal =
        || Failure::Invalid(format!("{candidate} is illegal in this position; choose from the supplied legal moves."));
    candidate.parse::<UciMove>().ok().and_then(|m| m.to_move(pos).ok()).ok_or_else(illegal)
}

fn is_uci(text: &str) -> bool {
    let b = text.as_bytes();
    let square = |file: u8, rank: u8| (b'a'..=b'h').contains(&file) && (b'1'..=b'8').contains(&rank);
    matches!(b.len(), 4 | 5) && square(b[0], b[1]) && square(b[2], b[3]) && b.get(4).is_none_or(|p| b"qrbn".contains(p))
}

/// The whole reply as a JSON object, or the objects embedded in it.
fn json_objects(content: &str) -> Vec<Map<String, Value>> {
    let text = strip_fences(content);
    if let Ok(Value::Object(object)) = serde_json::from_str(text) {
        return vec![object];
    }
    let embedded =
        text.match_indices('{').map(|(i, _)| serde_json::Deserializer::from_str(&text[i..]).into_iter().next());
    embedded
        .filter_map(|value| match value {
            Some(Ok(Value::Object(object))) => Some(object),
            _ => None,
        })
        .collect()
}

fn strip_fences(content: &str) -> &str {
    let text = content.trim();
    match text.strip_prefix("```") {
        Some(inner) => inner.trim_start_matches("json").trim_end_matches("```").trim(),
        None => text,
    }
}

pub fn uci(m: Move) -> String {
    UciMove::from_move(m, CastlingMode::Standard).to_string()
}

/// The last `chars` characters of `text`.
pub fn tail(text: &str, chars: usize) -> &str {
    text.char_indices().rev().nth(chars - 1).map_or(text, |(i, _)| &text[i..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(content: &str) -> Response {
        Response { content: content.into(), ..Response::default() }
    }

    fn answer(content: &str, situation: Situation) -> Result<Answer, Failure> {
        interpret(&reply(content), &Chess::default(), situation)
    }

    const PLAIN: Situation = Situation { opponent_human: false, draw_offered: false };

    #[test]
    fn reads_moves_in_json_prose_and_fences() {
        for content in
            ["{\"move\":\"e2e4\"}", "e2e4", "I like {\"move\": \"e2e4\"} here.", "```json\n{\"move\":\"e2e4\"}\n```"]
        {
            assert!(matches!(answer(content, PLAIN), Ok(Answer::Move(m, false)) if uci(m) == "e2e4"), "{content}");
        }
    }

    #[test]
    fn rejects_illegal_conflicting_and_prose_moves() {
        for content in
            ["{\"move\":\"e2e5\"}", "{\"move\":\"e2e4\"} or {\"move\":\"d2d4\"}", "I play e4", "{\"draw\":\"accept\"}"]
        {
            assert!(matches!(answer(content, PLAIN), Err(Failure::Invalid(_))), "{content}");
        }
        assert!(matches!(answer("", PLAIN), Err(Failure::Api(_, false))));
    }

    #[test]
    fn draw_offers_and_acceptance() {
        let human = Situation { opponent_human: true, draw_offered: false };
        let offer = "{\"move\":\"e2e4\",\"offer_draw\":true}";
        assert!(matches!(answer(offer, human), Ok(Answer::Move(_, true))));
        assert!(matches!(answer(offer, PLAIN), Ok(Answer::Move(_, false))));
        let offered = Situation { opponent_human: true, draw_offered: true };
        assert!(matches!(answer("{\"draw\":\"accept\"}", offered), Ok(Answer::AcceptDraw)));
    }

    #[test]
    fn splits_think_blocks() {
        assert_eq!(split_think("<think>hmm</think> {\"move\":\"e2e4\"}"), ("hmm", "{\"move\":\"e2e4\"}"));
        assert_eq!(split_think("<think>still going"), ("still going", ""));
        assert_eq!(split_think("e2e4"), ("", "e2e4"));
    }
}
