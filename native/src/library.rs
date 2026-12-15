use std::{collections::HashMap, fs, path::Path};

use shakmaty::Color;

use crate::game::{AttemptKind, PlayerKind, Record, Status};

/// Saved games, newest first. Files that are not game records are skipped.
pub fn load(dir: &Path) -> Vec<Record> {
    let mut records: Vec<Record> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "json"))
        .filter_map(|path| {
            let record: Record = serde_json::from_str(&fs::read_to_string(&path).ok()?).ok()?;
            (path.file_stem()? == record.id.as_str()).then_some(record)
        })
        .collect();
    records.sort_by(|a, b| b.id.cmp(&a.id));
    records
}

#[derive(Default)]
pub struct Standing {
    pub name: String,
    pub elo: f64,
    pub games: u32,
    pub rated: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub replies: u32,
    pub invalid: u32,
    pub cost: f64,
}

/// Chronological Elo (start 1500, K = 32) with results, invalid replies and cost, from non-demo
/// games that have an LLM in them.
pub fn leaderboard(records: &[Record]) -> Vec<Standing> {
    let mut table: HashMap<String, Standing> = HashMap::new();
    for record in records.iter().rev() {
        let config = &record.config;
        if record.demo || Color::ALL.iter().all(|&side| config.kind(side) == PlayerKind::Human) {
            continue;
        }
        let names = Color::ALL.map(|side| config.player(side));
        for (side, name) in Color::ALL.into_iter().zip(&names) {
            let entry = table.entry(name.clone()).or_insert_with(|| Standing {
                name: name.clone(),
                elo: 1500.0,
                ..Standing::default()
            });
            entry.games += 1;
            for attempt in record.attempts.iter().filter(|a| a.side == side) {
                entry.replies += matches!(attempt.kind, AttemptKind::Ok | AttemptKind::Invalid) as u32;
                entry.invalid += (attempt.kind == AttemptKind::Invalid) as u32;
                entry.cost += attempt.response.as_ref().and_then(|r| r.usage["cost"].as_f64()).unwrap_or(0.0);
            }
        }
        let score = match record.result.as_str() {
            "1-0" => 1.0,
            "0-1" => 0.0,
            "1/2-1/2" => 0.5,
            _ => continue,
        };
        if record.status != Status::Finished || names[0] == names[1] {
            continue;
        }
        let expected = 1.0 / (1.0 + 10f64.powf((table[&names[1]].elo - table[&names[0]].elo) / 400.0));
        let delta = 32.0 * (score - expected);
        for (name, points, change) in [(&names[0], score, delta), (&names[1], 1.0 - score, -delta)] {
            let entry = table.get_mut(name).unwrap();
            entry.elo += change;
            entry.rated += 1;
            if points == 1.0 {
                entry.wins += 1;
            } else if points == 0.0 {
                entry.losses += 1;
            } else {
                entry.draws += 1;
            }
        }
    }
    let mut table: Vec<Standing> = table.into_values().collect();
    table.sort_by(|a, b| (b.rated > 0).cmp(&(a.rated > 0)).then(b.elo.total_cmp(&a.elo)));
    table
}
