use std::{
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    sync::mpsc,
    thread,
};

use futures::channel::mpsc::{UnboundedReceiver, unbounded};

pub struct Eval {
    /// White's chance of winning, 0–100 (lichess's curve).
    pub white_win: f32,
    pub label: String,
}

pub struct Engine {
    pub positions: mpsc::Sender<String>,
    pub evals: UnboundedReceiver<(String, Eval)>,
}

enum Score {
    Cp(i32),
    Mate(i32),
}

/// Starts Stockfish on its own thread. Send it FENs; only the latest waiting one is evaluated.
pub fn spawn(path: &Path) -> io::Result<Engine> {
    let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    let (positions, inbox) = mpsc::channel::<String>();
    let (results, evals) = unbounded();
    thread::spawn(move || -> Option<()> {
        writeln!(input, "uci\nsetoption name Threads value 1\nsetoption name Hash value 64").ok()?;
        while let Ok(fen) = inbox.recv() {
            let fen = inbox.try_iter().last().unwrap_or(fen);
            writeln!(input, "position fen {fen}\ngo movetime 300").ok()?;
            let mut score = None;
            loop {
                let line = output.next()?.ok()?;
                if line.starts_with("bestmove") {
                    break;
                }
                score = parse_score(&line).or(score);
            }
            let white_to_move = fen.split(' ').nth(1) == Some("w");
            if let Some(score) = score {
                results.unbounded_send((fen, eval(score, white_to_move))).ok()?;
            }
        }
        Some(())
    });
    Ok(Engine { positions, evals })
}

fn parse_score(line: &str) -> Option<Score> {
    let mut words = line.split_whitespace().skip_while(|&word| word != "score").skip(1);
    let (kind, value) = (words.next()?, words.next()?.parse().ok()?);
    match kind {
        "cp" => Some(Score::Cp(value)),
        "mate" => Some(Score::Mate(value)),
        _ => None,
    }
}

/// Converts Stockfish's score for the side to move into White's point of view.
fn eval(score: Score, white_to_move: bool) -> Eval {
    let sign = if white_to_move { 1 } else { -1 };
    match score {
        Score::Mate(0) => Eval { white_win: if white_to_move { 0.0 } else { 100.0 }, label: "#".into() },
        Score::Mate(moves) => {
            let moves = moves * sign;
            let label = format!("{}M{}", if moves > 0 { "" } else { "-" }, moves.abs());
            Eval { white_win: if moves > 0 { 100.0 } else { 0.0 }, label }
        }
        Score::Cp(cp) => {
            let cp = (cp * sign) as f32;
            let white_win = 50.0 + 50.0 * (2.0 / (1.0 + (-0.00368208 * cp).exp()) - 1.0);
            Eval { white_win, label: format!("{:+.1}", cp / 100.0) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_from_whites_point_of_view() {
        let black_to_move = |line| eval(parse_score(line).unwrap(), false);
        assert_eq!(black_to_move("info depth 20 score cp 150 nodes 1").label, "-1.5");
        assert_eq!(black_to_move("info depth 20 score mate -3 pv e2e4").label, "M3");
        assert_eq!(black_to_move("info depth 0 score mate 0").white_win, 100.0);
    }
}
