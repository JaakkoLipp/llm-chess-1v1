mod app;
mod engine;
mod game;
mod library;
mod llm;

use std::{env, path::PathBuf, rc::Rc};

use gpui::{AppContext, Bounds, TaskExt, TitlebarOptions, WindowBounds, WindowOptions, px, size};
use gpui_component::{Root, Theme, ThemeConfig};

use crate::{app::ChessApp, llm::Backends};

fn main() {
    let home = PathBuf::from(env::var_os("HOME").unwrap_or_default());
    let backends = Backends {
        openrouter_key: env::var("OPENROUTER_API_KEY").unwrap_or_default(),
        local_url: env::var("LOCAL_LLM_URL").unwrap_or_else(|_| "http://localhost:11434/v1".into()),
        local_key: env::var("LOCAL_LLM_API_KEY").ok(),
        claude: find("claude", &[home.join(".local/bin/claude"), home.join(".claude/local/claude")]),
        codex: find("codex", &[home.join(".local/bin/codex")]),
        demo: env::args().any(|arg| arg == "--demo"),
    };
    let stockfish = env::var_os("STOCKFISH_PATH")
        .map(PathBuf::from)
        .or_else(|| find("stockfish", &["/usr/games/stockfish".into()]));
    let engine = stockfish.and_then(|path| engine::spawn(&path).ok());

    gpui_platform::application().run(move |cx| {
        gpui_component::init(cx);
        let theme: ThemeConfig =
            serde_json::from_str(include_str!("../theme.json")).expect("theme.json is a valid theme");
        Theme::global_mut(cx).apply_config(&Rc::new(theme));
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(1400.), px(860.)), cx))),
            titlebar: Some(TitlebarOptions { title: Some("LLM Chess".into()), ..Default::default() }),
            ..Default::default()
        };
        cx.open_window(options, |window, cx| {
            let app = cx.new(|cx| ChessApp::new(backends, engine, window, cx));
            cx.new(|cx| Root::new(app, window, cx))
        })
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}

/// An executable on PATH, else the first fallback that exists.
fn find(name: &str, fallbacks: &[PathBuf]) -> Option<PathBuf> {
    let path = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&path).map(|dir| dir.join(name)).chain(fallbacks.iter().cloned()).find(|path| path.is_file())
}
