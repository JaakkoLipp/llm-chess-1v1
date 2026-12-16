use std::{fs, io, path::Path, time::Instant};

use chrono::{NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use shakmaty::{
    CastlingMode, Chess, Color, EnPassantMode, FromSetup, Move, Position, fen::Fen, san::SanPlus, uci::UciMove,
    zobrist::Zobrist64,
};

use crate::llm::{self, Answer, Failure, Response, Situation};

#[derive(Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlayerKind {
    #[default]
    Llm,
    Human,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    #[default]
    Running,
    Finished,
    Interrupted,
    Stopped,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EndKind {
    Board,
    Resign,
    Agreement,
    Time,
    Invalid,
    Cap,
    Error,
    Stopped,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttemptKind {
    #[default]
    Ok,
    Invalid,
    Api,
    Timeout,
    Discarded,
}

/// Field names match the records of the Python app, so both read each other's games.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub white: String,
    pub black: String,
    pub white_player: PlayerKind,
    pub black_player: PlayerKind,
    pub white_reasoning: String,
    pub black_reasoning: String,
    pub prompt_style: String,
    pub start_fen: Option<String>,
}

impl Config {
    pub fn kind(&self, side: Color) -> PlayerKind {
        side.fold_wb(self.white_player, self.black_player)
    }

    pub fn name(&self, side: Color) -> &str {
        side.fold_wb(&self.white, &self.black)
    }

    pub fn effort(&self, side: Color) -> &str {
        side.fold_wb(&self.white_reasoning, &self.black_reasoning)
    }

    /// Leaderboard identity: the same model at another reasoning effort is another player.
    pub fn player(&self, side: Color) -> String {
        match (self.kind(side), self.effort(side)) {
            (PlayerKind::Human, _) => "Human".into(),
            (PlayerKind::Llm, "" | "default") => self.name(side).into(),
            (PlayerKind::Llm, effort) => format!("{} ({effort})", self.name(side)),
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Record {
    pub id: String,
    pub demo: bool,
    pub config: Config,
    pub status: Status,
    pub result: String,
    pub reason: String,
    pub end_kind: Option<EndKind>,
    pub moves: Vec<MoveEntry>,
    pub attempts: Vec<Attempt>,
}

impl Record {
    pub fn started(&self) -> Option<NaiveDateTime> {
        NaiveDateTime::parse_from_str(self.id.get(..15)?, "%Y%m%dT%H%M%S").ok()
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct MoveEntry {
    pub ply: usize,
    #[serde(with = "side")]
    pub side: Color,
    #[serde(default)]
    pub player: PlayerKind,
    pub model: String,
    pub san: String,
    pub uci: String,
    pub seconds: f64,
    pub fen: String,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub usage: Value,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub offer_draw: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reasoning: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Attempt {
    pub ply: usize,
    #[serde(with = "side")]
    pub side: Color,
    pub model: String,
    pub attempt: u8,
    pub seconds: f64,
    pub response: Option<Response>,
    pub error: Option<String>,
    #[serde(default)]
    pub kind: AttemptKind,
}

pub fn fen(pos: &Chess) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

pub fn side_name(side: Color) -> &'static str {
    side.fold_wb("White", "Black")
}

fn decisive(winner: Color) -> &'static str {
    winner.fold_wb("1-0", "0-1")
}

pub struct Game {
    pub record: Record,
    /// The start position, then the position after each move.
    pub positions: Vec<Chess>,
    /// The side whose draw offer stands until the opponent's next move.
    pub draw_offer: Option<Color>,
    turn_started: Instant,
}

impl Game {
    pub fn new(config: Config, demo: bool) -> Game {
        let id = format!("{}-{:06x}", Utc::now().format("%Y%m%dT%H%M%SZ"), fastrand::u32(..1 << 24));
        let record =
            Record { id, demo, config, result: "*".into(), reason: "Game started".into(), ..Record::default() };
        Game { record, positions: vec![Chess::default()], draw_offer: None, turn_started: Instant::now() }
    }

    /// Rebuilds a saved game by replaying its moves.
    pub fn load(record: Record) -> Result<Game, String> {
        let corrupt = || "Saved game is corrupt: its moves do not replay legally.".to_owned();
        let start = match &record.config.start_fen {
            Some(fen) => fen
                .parse::<Fen>()
                .ok()
                .and_then(|fen| Chess::from_setup(fen.into_setup(), CastlingMode::Standard).ok())
                .ok_or_else(corrupt)?,
            None => Chess::default(),
        };
        let mut positions = vec![start];
        for entry in &record.moves {
            let mut pos = positions.last().unwrap().clone();
            let m = entry.uci.parse::<UciMove>().ok().and_then(|uci| uci.to_move(&pos).ok()).ok_or_else(corrupt)?;
            pos.play_unchecked(m);
            positions.push(pos);
        }
        Ok(Game { record, positions, draw_offer: None, turn_started: Instant::now() })
    }

    pub fn config(&self) -> &Config {
        &self.record.config
    }

    pub fn position(&self) -> &Chess {
        self.positions.last().unwrap()
    }

    pub fn ply(&self) -> usize {
        self.record.moves.len()
    }

    pub fn turn(&self) -> Color {
        self.position().turn()
    }

    pub fn is_running(&self) -> bool {
        self.record.status == Status::Running
    }

    pub fn human_to_move(&self) -> bool {
        self.is_running() && self.config().kind(self.turn()) == PlayerKind::Human
    }

    pub fn situation(&self) -> Situation {
        let side = self.turn();
        Situation {
            opponent_human: self.config().kind(!side) == PlayerKind::Human,
            draw_offered: self.draw_offer == Some(!side),
        }
    }

    fn humans(&self) -> Vec<Color> {
        Color::ALL.into_iter().filter(|&side| self.config().kind(side) == PlayerKind::Human).collect()
    }

    pub fn play(&mut self, m: Move, offer_draw: bool, response: Option<Response>) {
        let side = self.turn();
        let mut pos = self.position().clone();
        let san = SanPlus::from_move_and_play_unchecked(&mut pos, m).to_string();
        let (usage, reasoning) = response.map(|r| (r.usage, r.reasoning)).unwrap_or_default();
        self.record.moves.push(MoveEntry {
            ply: self.ply() + 1,
            side,
            player: self.config().kind(side),
            model: self.config().name(side).into(),
            san: san.clone(),
            uci: UciMove::from_move(m, CastlingMode::Standard).to_string(),
            seconds: round3(self.turn_started.elapsed().as_secs_f64()),
            fen: fen(&pos),
            usage,
            offer_draw,
            reasoning,
        });
        self.positions.push(pos);
        self.draw_offer = offer_draw.then_some(side);
        self.turn_started = Instant::now();
        let offer = if offer_draw { " and offers a draw" } else { "" };
        self.record.reason = format!("{} played {san}{offer}", side_name(side));
        self.end_if_over();
    }

    /// Records one LLM reply. Returns feedback for another attempt, or None when the turn is over.
    pub fn on_attempt(&mut self, attempt: u8, result: Result<Response, Failure>, seconds: f64) -> Option<String> {
        let side = self.turn();
        let (response, answer) = match result {
            Ok(response) => {
                let answer = llm::interpret(&response, self.position(), self.situation());
                (Some(response), answer)
            }
            Err(failure) => (None, Err(failure)),
        };
        self.record.attempts.push(Attempt {
            ply: self.ply() + 1,
            side,
            model: self.config().name(side).into(),
            attempt,
            seconds: round3(seconds),
            response: response.clone(),
            error: answer.as_ref().err().map(ToString::to_string),
            kind: answer.as_ref().map_or_else(Failure::kind, |_| AttemptKind::Ok),
        });
        let name = side_name(side);
        match answer {
            Ok(Answer::Move(m, offer_draw)) => self.play(m, offer_draw, response),
            Ok(Answer::AcceptDraw) => self.draw_by_agreement(),
            Err(Failure::Timeout) => self.forfeit(format!("{name} lost on time"), EndKind::Time),
            Err(Failure::Api(message, retryable)) if !retryable || attempt == 3 => {
                self.finish(Status::Interrupted, "*", message, EndKind::Error)
            }
            Err(Failure::Invalid(_)) if attempt == 3 => {
                self.forfeit(format!("{name} returned three invalid moves"), EndKind::Invalid)
            }
            Err(failure) => {
                self.record.reason = format!("{name}: retry {}/3", attempt + 1);
                return Some(failure.to_string());
            }
        }
        None
    }

    pub fn finish(&mut self, status: Status, result: &str, reason: impl Into<String>, kind: EndKind) {
        self.record.status = status;
        self.record.result = result.into();
        self.record.reason = reason.into();
        self.record.end_kind = Some(kind);
    }

    fn forfeit(&mut self, reason: String, kind: EndKind) {
        let winner = !self.turn();
        if self.position().has_insufficient_material(winner) {
            let reason = format!("{reason}; opponent has insufficient mating material");
            self.finish(Status::Finished, "1/2-1/2", reason, kind);
        } else {
            self.finish(Status::Finished, decisive(winner), reason, kind);
        }
    }

    fn end_if_over(&mut self) {
        let pos = self.position();
        let reason = if pos.is_checkmate() {
            "Checkmate"
        } else if pos.is_stalemate() {
            "Stalemate"
        } else if pos.is_insufficient_material() {
            "Insufficient material"
        } else if pos.halfmoves() >= 100 {
            "Fifty moves"
        } else if self.repetitions() >= 3 {
            "Threefold repetition"
        } else {
            return;
        };
        let result = if pos.is_checkmate() { decisive(!pos.turn()) } else { "1/2-1/2" };
        self.finish(Status::Finished, result, reason, EndKind::Board);
    }

    fn repetitions(&self) -> usize {
        let key = |pos: &Chess| pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal);
        let current = key(self.position());
        self.positions.iter().filter(|pos| key(pos) == current).count()
    }

    pub fn draw_by_agreement(&mut self) {
        let reason = format!("Draw by agreement ({} accepted)", side_name(self.turn()));
        self.finish(Status::Finished, "1/2-1/2", reason, EndKind::Agreement);
    }

    pub fn decline_draw(&mut self) {
        self.draw_offer = None;
        self.record.reason = format!("{} declined the draw offer", side_name(self.turn()));
    }

    /// Who a Resign click resigns for: the only human, or the human to move in hot-seat.
    pub fn resign_side(&self) -> Option<Color> {
        match self.humans()[..] {
            _ if !self.is_running() => None,
            [side] => Some(side),
            [_, _] => Some(self.turn()),
            _ => None,
        }
    }

    pub fn resign(&mut self, side: Color) {
        let reason = format!("{} resigned", side_name(side));
        self.finish(Status::Finished, decisive(!side), reason, EndKind::Resign);
    }

    /// Moves Take back would undo: the human's last move and any reply, or the last move in hot-seat.
    /// A game ended on the board (checkmate, stalemate…) can be taken back and continued.
    pub fn takeback_plies(&self) -> usize {
        if !self.is_running() && self.record.end_kind != Some(EndKind::Board) {
            return 0;
        }
        let moves = &self.record.moves;
        match self.humans()[..] {
            [human] => moves.iter().rposition(|m| m.side == human).map_or(0, |i| moves.len() - i),
            [_, _] => moves.len().min(1),
            _ => 0,
        }
    }

    pub fn takeback(&mut self) {
        let keep = self.ply() - self.takeback_plies();
        let undone: Vec<String> = self.record.moves.drain(keep..).map(|m| m.san).collect();
        self.positions.truncate(keep + 1);
        self.resume();
        self.record.reason = format!("Took back {}", undone.join(" "));
    }

    pub fn resume(&mut self) {
        self.record.status = Status::Running;
        self.record.result = "*".into();
        self.record.end_kind = None;
        self.record.reason = "Resumed".into();
        self.draw_offer = None;
        self.turn_started = Instant::now();
    }

    /// OpenRouter credits spent by one side, failed attempts included.
    pub fn cost(&self, side: Color) -> f64 {
        let attempts = self.record.attempts.iter().filter(|a| a.side == side);
        attempts.filter_map(|a| a.response.as_ref()?.usage["cost"].as_f64()).sum()
    }

    /// Numbered SAN, such as "1. e4 e5 2. Nf3".
    pub fn movetext(&self) -> String {
        let mut text = Vec::new();
        for (pos, m) in self.positions.iter().zip(&self.record.moves) {
            match pos.turn() {
                Color::White => text.push(format!("{}. {}", pos.fullmoves(), m.san)),
                Color::Black if text.is_empty() => text.push(format!("{}... {}", pos.fullmoves(), m.san)),
                Color::Black => text.push(m.san.clone()),
            }
        }
        text.join(" ")
    }

    pub fn pgn(&self) -> String {
        let r = &self.record;
        let date = r.started().map_or("????.??.??".into(), |t| t.format("%Y.%m.%d").to_string());
        let mut headers = vec![
            ("Event", "Local LLM Chess"),
            ("Site", "Local"),
            ("Date", &date),
            ("Round", "-"),
            ("White", &r.config.white),
            ("Black", &r.config.black),
            ("Result", &r.result),
        ];
        if let Some(fen) = &r.config.start_fen {
            headers.extend([("SetUp", "1"), ("FEN", fen)]);
        }
        let headers: String = headers.iter().map(|(key, value)| format!("[{key} \"{value}\"]\n")).collect();
        format!("{headers}\n{} {}\n", self.movetext(), r.result)
    }

    pub fn save(&self, dir: &Path) -> io::Result<()> {
        fs::create_dir_all(dir)?;
        let json = serde_json::to_string_pretty(&self.record)?;
        for (extension, content) in [("json", json), ("pgn", self.pgn())] {
            let path = dir.join(format!("{}.{extension}", self.record.id));
            let temp = path.with_extension(format!("{extension}.tmp"));
            fs::write(&temp, content)?;
            fs::rename(temp, path)?;
        }
        Ok(())
    }
}

fn round3(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// Sides are saved as "White" and "Black".
mod side {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    use shakmaty::Color;

    pub fn serialize<S: Serializer>(side: &Color, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(super::side_name(*side))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Color, D::Error> {
        match String::deserialize(deserializer)?.as_str() {
            "White" => Ok(Color::White),
            "Black" => Ok(Color::Black),
            other => Err(D::Error::custom(format!("unknown side {other}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkmate_takeback_and_reload() {
        let config = Config {
            white: "Human".into(),
            black: "demo".into(),
            white_player: PlayerKind::Human,
            ..Config::default()
        };
        let mut game = Game::new(config, true);
        for uci in ["f2f3", "e7e5", "g2g4", "d8h4"] {
            let m = uci.parse::<UciMove>().unwrap().to_move(game.position()).unwrap();
            game.play(m, false, None);
        }
        assert_eq!((game.record.result.as_str(), game.record.reason.as_str()), ("0-1", "Checkmate"));
        assert_eq!(game.takeback_plies(), 2);
        game.takeback();
        assert!(game.is_running());
        let saved = serde_json::to_string(&game.record).unwrap();
        assert_eq!(Game::load(serde_json::from_str(&saved).unwrap()).unwrap().movetext(), "1. f3 e5");
    }
}
