use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

use futures::StreamExt;
use gpui::{
    AnyElement, App, Context, Div, Entity, FontWeight, ScrollHandle, SharedString, Task, Window, div, prelude::*, px,
    relative, rgb, rgba,
};
use gpui_component::{
    ActiveTheme, Disableable,
    button::{Button, ButtonVariants},
    h_flex,
    input::{Input, InputState},
    v_flex,
};
use shakmaty::{CastlingMode, Chess, Color, File, Move, Piece, Position, Rank, Role, Square, uci::UciMove};

use crate::{
    engine::{Engine, Eval},
    game::{Config, EndKind, Game, PlayerKind, Record, Status, fen, side_name},
    library,
    llm::{self, Backends, Event, Failure},
};

const TURN_TIME: Duration = Duration::from_secs(120);
const EFFORTS: [&str; 8] = ["default", "none", "minimal", "low", "medium", "high", "xhigh", "max"];
const SQUARE: f32 = 68.0;
const PIECE_FONT: &str = "DejaVu Sans";
const LIGHT: u32 = 0xf0d6ad;
const DARK: u32 = 0xb5835a;
const LAST_LIGHT: u32 = 0xf2c46c;
const LAST_DARK: u32 = 0xd49a45;
const SELECTED: u32 = 0xe8873a;
const CHECK: u32 = 0xd2553f;
const HINT: u32 = 0x3a20105c;
const WHITE_PIECE: u32 = 0xfff8ec;
const BLACK_PIECE: u32 = 0x2a1a10;

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Play,
    Games,
    Leaderboard,
}

struct Seat {
    kind: PlayerKind,
    model: Entity<InputState>,
    effort: usize,
}

pub struct ChessApp {
    backends: Arc<Backends>,
    dir: PathBuf,
    tab: Tab,
    seats: [Seat; 2],
    key: Entity<InputState>,
    game: Option<Game>,
    /// A saved game opened from the library, shown instead of the live game.
    replay: Option<Game>,
    /// The ply shown on the board, or None to follow the game.
    cursor: Option<usize>,
    selected: Option<Square>,
    promotion: Vec<Move>,
    offer_draw: bool,
    thinking: String,
    turn: Option<Task<()>>,
    library: Vec<Record>,
    engine: Option<mpsc::Sender<String>>,
    evals: HashMap<String, Eval>,
    asked: String,
    show_eval: bool,
    notice: Option<SharedString>,
    reasoning_scroll: ScrollHandle,
    moves_scroll: ScrollHandle,
}

impl ChessApp {
    pub fn new(backends: Backends, engine: Option<Engine>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let (engine, evals) = engine.map(|engine| (engine.positions, engine.evals)).unzip();
        if let Some(mut evals) = evals {
            cx.spawn(async move |this, cx| {
                while let Some((fen, eval)) = evals.next().await {
                    let stored = this.update(cx, |app, cx| {
                        app.evals.insert(fen, eval);
                        cx.notify();
                    });
                    if stored.is_err() {
                        break;
                    }
                }
            })
            .detach();
        }
        let model = if backends.demo { "demo/random" } else { "" };
        let mut seat = |kind| Seat {
            kind,
            effort: 0,
            model: cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder("provider/model, claude-cli/sonnet, local/…")
                    .default_value(model)
            }),
        };
        let seats = [seat(PlayerKind::Human), seat(PlayerKind::Llm)];
        let key_hint =
            if backends.openrouter_key.is_empty() { "OpenRouter API key" } else { "Using $OPENROUTER_API_KEY" };
        let key = cx.new(|cx| InputState::new(window, cx).masked(true).placeholder(key_hint));
        ChessApp {
            backends: Arc::new(backends),
            dir: PathBuf::from("chess_games"),
            tab: Tab::Play,
            seats,
            key,
            game: None,
            replay: None,
            cursor: None,
            selected: None,
            promotion: Vec::new(),
            offer_draw: false,
            thinking: String::new(),
            turn: None,
            library: Vec::new(),
            engine,
            evals: HashMap::new(),
            asked: String::new(),
            show_eval: true,
            notice: None,
            reasoning_scroll: ScrollHandle::new(),
            moves_scroll: ScrollHandle::new(),
        }
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        let [white, black] = &self.seats;
        let name = |seat: &Seat| match seat.kind {
            PlayerKind::Human => "Human".to_owned(),
            PlayerKind::Llm => seat.model.read(cx).value().trim().to_owned(),
        };
        let config = Config {
            white: name(white),
            black: name(black),
            white_player: white.kind,
            black_player: black.kind,
            white_reasoning: EFFORTS[white.effort].into(),
            black_reasoning: EFFORTS[black.effort].into(),
            prompt_style: "rich".into(),
            start_fen: None,
        };
        if config.white.is_empty() || config.black.is_empty() {
            self.notice = Some("Enter a model ID for each LLM player.".into());
            return cx.notify();
        }
        self.begin(Game::new(config, self.backends.demo), cx);
    }

    fn resume(&mut self, cx: &mut Context<Self>) {
        if let Some(mut game) = self.replay.take().or_else(|| self.game.take()) {
            game.resume();
            self.begin(game, cx);
        }
    }

    fn resumable(&self, game: &Game) -> bool {
        matches!(game.record.status, Status::Interrupted | Status::Stopped)
            && game.record.demo == self.backends.demo
            && !self.game.as_ref().is_some_and(Game::is_running)
    }

    fn begin(&mut self, game: Game, cx: &mut Context<Self>) {
        let key = self.key.read(cx).value().trim().to_owned();
        if !key.is_empty() {
            self.backends = Arc::new(Backends { openrouter_key: key, ..(*self.backends).clone() });
        }
        // The evaluation bar would be engine help for a human player.
        self.show_eval = Color::ALL.iter().all(|&side| game.config().kind(side) == PlayerKind::Llm);
        self.game = Some(game);
        self.replay = None;
        self.cursor = None;
        self.offer_draw = false;
        self.notice = None;
        self.tab = Tab::Play;
        self.advance(cx);
    }

    /// Saves the game, then starts the LLM's turn if one is due. A turn in flight is cancelled.
    fn advance(&mut self, cx: &mut Context<Self>) {
        self.turn = None;
        self.thinking.clear();
        self.selected = None;
        self.promotion.clear();
        self.moves_scroll.scroll_to_bottom();
        if let Some(game) = &self.game {
            if let Err(error) = game.save(&self.dir) {
                self.notice = Some(format!("Could not save the game: {error}").into());
            }
            if game.is_running() && !game.human_to_move() {
                self.turn = Some(self.llm_turn(cx));
            }
        }
        cx.notify();
    }

    /// Up to three attempts that share one deadline.
    fn llm_turn(&self, cx: &mut Context<Self>) -> Task<()> {
        let backends = self.backends.clone();
        let deadline = Instant::now() + TURN_TIME;
        cx.spawn(async move |this, cx| {
            let mut feedback = None;
            for attempt in 1..=3u8 {
                let request =
                    this.update(cx, |app, _| app.game.as_ref().map(|g| llm::request(g, feedback.as_deref(), deadline)));
                let Ok(Some(request)) = request else { return };
                let started = Instant::now();
                let mut events = llm::spawn(backends.clone(), request);
                let mut result = Err(Failure::Api("The request ended without an answer.".into(), true));
                while let Some(event) = events.next().await {
                    match event {
                        Event::Thinking(text) => {
                            let _ = this.update(cx, |app, cx| {
                                app.thinking = text;
                                app.reasoning_scroll.scroll_to_bottom();
                                cx.notify();
                            });
                        }
                        Event::Done(done) => result = done,
                    }
                }
                let seconds = started.elapsed().as_secs_f64();
                let retry = this.update(cx, |app, cx| {
                    cx.notify();
                    app.game.as_mut()?.on_attempt(attempt, result, seconds)
                });
                match retry {
                    Ok(Some(retry)) => feedback = Some(retry),
                    Ok(None) => break,
                    Err(_) => return,
                }
                cx.background_executor().timer(Duration::from_millis(500 * u64::from(attempt))).await;
            }
            let _ = this.update(cx, |app, cx| app.advance(cx));
        })
    }

    fn update_game(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut Game)) {
        if let Some(game) = &mut self.game {
            change(game);
        }
        self.advance(cx);
    }

    fn click(&mut self, square: Square, cx: &mut Context<Self>) {
        let Some(game) = &self.game else { return };
        let pos = game.position();
        let moves: Vec<Move> = match self.selected {
            Some(from) => pos.legal_moves().into_iter().filter(|&m| endpoints(m) == Some((from, square))).collect(),
            None => Vec::new(),
        };
        match moves.len() {
            0 => self.selected = pos.board().piece_at(square).filter(|p| p.color == pos.turn()).map(|_| square),
            1 => return self.play(moves[0], cx),
            _ => self.promotion = moves,
        }
        cx.notify();
    }

    fn play(&mut self, m: Move, cx: &mut Context<Self>) {
        let offer_draw = std::mem::take(&mut self.offer_draw);
        self.update_game(cx, |game| game.play(m, offer_draw, None));
    }

    fn open_tab(&mut self, tab: Tab, cx: &mut Context<Self>) {
        if tab != Tab::Play {
            self.library = library::load(&self.dir);
        }
        self.tab = tab;
        cx.notify();
    }

    fn open_replay(&mut self, index: usize, cx: &mut Context<Self>) {
        match Game::load(self.library[index].clone()) {
            Ok(game) => {
                self.replay = Some(game);
                self.cursor = Some(0);
                self.tab = Tab::Play;
            }
            Err(error) => self.notice = Some(error.into()),
        }
        cx.notify();
    }

    fn close_replay(&mut self, cx: &mut Context<Self>) {
        self.replay = None;
        self.cursor = None;
        cx.notify();
    }

    fn shown(&self) -> Option<&Game> {
        self.replay.as_ref().or(self.game.as_ref())
    }

    fn shown_ply(&self, game: &Game) -> usize {
        self.cursor.map_or(game.ply(), |ply| ply.min(game.ply()))
    }

    fn show(&mut self, ply: usize, cx: &mut Context<Self>) {
        let latest = self.shown().map_or(0, Game::ply);
        self.cursor = (ply < latest).then_some(ply);
        cx.notify();
    }

    fn request_eval(&mut self) {
        let Some(fen) = self.shown().map(|game| fen(&game.positions[self.shown_ply(game)])) else {
            return;
        };
        let Some(engine) = &self.engine else { return };
        if self.show_eval && self.asked != fen && !self.evals.contains_key(&fen) {
            let _ = engine.send(fen.clone());
            self.asked = fen;
        }
    }

    fn header(&self, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let tabs = [(Tab::Play, "Play"), (Tab::Games, "Games"), (Tab::Leaderboard, "Leaderboard")];
        h_flex()
            .gap_2()
            .px_5()
            .py_2()
            .border_b_1()
            .border_color(theme.border)
            .child(div().mr_4().text_lg().font_weight(FontWeight::BOLD).text_color(theme.primary).child("LLM Chess"))
            .children(tabs.map(|(tab, label)| {
                toggle(Button::new(label).label(label), self.tab == tab)
                    .on_click(cx.listener(move |this, _, _, cx| this.open_tab(tab, cx)))
            }))
            .child(div().flex_1())
            .when_some(self.notice.clone(), |d, notice| d.child(div().text_sm().text_color(theme.danger).child(notice)))
            .when(self.backends.demo, |d| {
                d.child(div().text_sm().text_color(theme.muted_foreground).child("Demo mode"))
            })
            .when(self.engine.is_some(), |d| {
                d.child(toggle(Button::new("eval").label("Eval bar"), self.show_eval).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.show_eval = !this.show_eval;
                        cx.notify();
                    },
                )))
            })
    }

    fn play_tab(&self, cx: &Context<Self>) -> impl IntoElement {
        let game = self.shown();
        let ply = game.map_or(0, |game| self.shown_ply(game));
        h_flex()
            .flex_1()
            .min_h_0()
            .items_start()
            .justify_center()
            .gap_5()
            .p_5()
            .child(v_flex().w(px(290.)).gap_4().child(self.sidebar(cx)))
            .child(self.board_area(game, ply, cx))
            .child(
                v_flex()
                    .w(px(330.))
                    .h(px(SQUARE * 8. + 80.))
                    .gap_4()
                    .child(self.moves_panel(game, ply, cx))
                    .child(self.reasoning_panel(game, ply, cx)),
            )
    }

    fn sidebar(&self, cx: &Context<Self>) -> AnyElement {
        match (&self.replay, &self.game) {
            (Some(replay), _) => self.replay_panel(replay, cx).into_any_element(),
            (None, Some(game)) if game.is_running() => self.controls(game, cx).into_any_element(),
            (None, game) => v_flex()
                .gap_4()
                .when_some(game.as_ref(), |d, game| d.child(self.result_card(game, cx)))
                .child(self.setup(cx))
                .into_any_element(),
        }
    }

    fn setup(&self, cx: &Context<Self>) -> impl IntoElement {
        card("New game", cx)
            .children((0..2).map(|i| self.seat(i, cx)))
            .when(!self.backends.demo, |d| d.child(Input::new(&self.key)))
            .child(
                Button::new("start")
                    .label("Start game")
                    .primary()
                    .on_click(cx.listener(|this, _, _, cx| this.start(cx))),
            )
    }

    fn seat(&self, i: usize, cx: &Context<Self>) -> impl IntoElement {
        let seat = &self.seats[i];
        let kind = |kind: PlayerKind, label: &'static str| {
            toggle(Button::new((label, i)).label(label), seat.kind == kind).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.seats[i].kind = kind;
                    cx.notify();
                },
            ))
        };
        let effort = format!("Reasoning effort: {}", EFFORTS[seat.effort]);
        v_flex()
            .gap_2()
            .child(
                h_flex()
                    .justify_between()
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(side_name(Color::ALL[i])))
                    .child(
                        h_flex().gap_1().child(kind(PlayerKind::Human, "Human")).child(kind(PlayerKind::Llm, "LLM")),
                    ),
            )
            .when(seat.kind == PlayerKind::Llm, |d| {
                d.child(Input::new(&seat.model)).child(Button::new(("effort", i)).label(effort).ghost().on_click(
                    cx.listener(move |this, _, _, cx| {
                        let effort = &mut this.seats[i].effort;
                        *effort = (*effort + 1) % EFFORTS.len();
                        cx.notify();
                    }),
                ))
            })
    }

    fn result_card(&self, game: &Game, cx: &Context<Self>) -> impl IntoElement {
        card(format!("Result {}", game.record.result), cx).child(game.record.reason.clone()).child(
            h_flex()
                .gap_2()
                .when(game.takeback_plies() > 0, |d| {
                    d.child(
                        Button::new("takeback")
                            .label("Take back")
                            .on_click(cx.listener(|this, _, _, cx| this.update_game(cx, Game::takeback))),
                    )
                })
                .when(self.resumable(game), |d| {
                    d.child(
                        Button::new("resume").label("Resume").on_click(cx.listener(|this, _, _, cx| this.resume(cx))),
                    )
                }),
        )
    }

    fn controls(&self, game: &Game, cx: &Context<Self>) -> impl IntoElement {
        let draw_offered = game.human_to_move() && game.situation().draw_offered;
        card("Game in progress", cx)
            .child(game.record.reason.clone())
            .when(draw_offered, |d| {
                d.child(
                    h_flex()
                        .gap_2()
                        .child("Draw offered.")
                        .child(
                            Button::new("accept")
                                .label("Accept")
                                .primary()
                                .on_click(cx.listener(|this, _, _, cx| this.update_game(cx, Game::draw_by_agreement))),
                        )
                        .child(
                            Button::new("decline")
                                .label("Decline")
                                .on_click(cx.listener(|this, _, _, cx| this.update_game(cx, Game::decline_draw))),
                        ),
                )
            })
            .when(game.human_to_move(), |d| {
                d.child(toggle(Button::new("offer").label("Offer a draw with my move"), self.offer_draw).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.offer_draw = !this.offer_draw;
                        cx.notify();
                    }),
                ))
            })
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        Button::new("takeback")
                            .label("Take back")
                            .disabled(game.takeback_plies() == 0)
                            .on_click(cx.listener(|this, _, _, cx| this.update_game(cx, Game::takeback))),
                    )
                    .child(
                        Button::new("resign").label("Resign").danger().disabled(game.resign_side().is_none()).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.update_game(cx, |game| {
                                    game.resign_side().into_iter().for_each(|side| game.resign(side))
                                })
                            }),
                        ),
                    )
                    .child(Button::new("stop").label("Stop").on_click(cx.listener(|this, _, _, cx| {
                        this.update_game(cx, |game| {
                            game.finish(Status::Stopped, "*", "Stopped by user", EndKind::Stopped)
                        })
                    }))),
            )
    }

    fn replay_panel(&self, game: &Game, cx: &Context<Self>) -> impl IntoElement {
        let record = &game.record;
        card("Replay", cx)
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(format!("{} vs {}", record.config.white, record.config.black)),
            )
            .child(format!("{} · {}", record.result, record.reason))
            .child(
                h_flex()
                    .gap_2()
                    .when(self.resumable(game), |d| {
                        d.child(
                            Button::new("resume")
                                .label("Resume game")
                                .primary()
                                .on_click(cx.listener(|this, _, _, cx| this.resume(cx))),
                        )
                    })
                    .child(
                        Button::new("close")
                            .label("Close replay")
                            .on_click(cx.listener(|this, _, _, cx| this.close_replay(cx))),
                    ),
            )
    }

    fn board_area(&self, game: Option<&Game>, ply: usize, cx: &Context<Self>) -> impl IntoElement {
        let start = Chess::default();
        let pos = game.map_or(&start, |game| &game.positions[ply]);
        let last = game.and_then(|game| game.record.moves.get(ply.checked_sub(1)?)?.uci.parse::<UciMove>().ok());
        let config = game.map(Game::config);
        let flip = config
            .is_some_and(|c| c.kind(Color::Black) == PlayerKind::Human && c.kind(Color::White) == PlayerKind::Llm);
        let interactive = self.replay.is_none() && game.is_some_and(|game| game.human_to_move() && ply == game.ply());
        let (top, bottom) = if flip { (Color::White, Color::Black) } else { (Color::Black, Color::White) };
        v_flex()
            .gap_2()
            .child(self.player(game, top, cx))
            .child(
                h_flex()
                    .gap_2()
                    .items_start()
                    .when(self.engine.is_some() && self.show_eval, |d| {
                        d.child(eval_bar(self.evals.get(&fen(pos)), flip))
                    })
                    .child(self.board(pos, last.and_then(uci_endpoints), flip, interactive, cx)),
            )
            .child(self.player(game, bottom, cx))
            .child(self.navigation(game, ply, cx))
    }

    fn player(&self, game: Option<&Game>, side: Color, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let name = game.map_or(side_name(side), |game| game.config().name(side));
        let to_move = self.replay.is_none() && game.is_some_and(|game| game.is_running() && game.turn() == side);
        let status = if to_move && self.turn.is_some() { "thinking…" } else { "to move" };
        let cost = game.map_or(0.0, |game| game.cost(side));
        h_flex()
            .gap_2()
            .h_7()
            .child(
                div()
                    .size_3()
                    .rounded_full()
                    .border_1()
                    .border_color(theme.border)
                    .bg(rgb(side.fold_wb(WHITE_PIECE, BLACK_PIECE))),
            )
            .child(div().font_weight(FontWeight::SEMIBOLD).child(name.to_owned()))
            .when(to_move, |d| d.child(div().text_sm().text_color(theme.primary).child(status)))
            .when(cost > 0.0, |d| {
                d.child(
                    div().ml_auto().text_sm().text_color(theme.muted_foreground).child(format!("{cost:.4} credits")),
                )
            })
    }

    fn board(
        &self,
        pos: &Chess,
        last: Option<(Square, Square)>,
        flip: bool,
        interactive: bool,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let selected = self.selected.filter(|_| interactive);
        let targets: Vec<Square> = pos
            .legal_moves()
            .into_iter()
            .filter_map(endpoints)
            .filter(|&(from, _)| Some(from) == selected)
            .map(|(_, to)| to)
            .collect();
        let check = pos.board().king_of(pos.turn()).filter(|_| pos.is_check());
        let rows = (0..8u32).map(|row| {
            h_flex().children((0..8u32).map(|col| {
                let (file, rank) =
                    if flip { (File::new(7 - col), Rank::new(row)) } else { (File::new(col), Rank::new(7 - row)) };
                let square = Square::from_coords(file, rank);
                let light = (u32::from(file) + u32::from(rank)) % 2 == 1;
                let color = if check == Some(square) {
                    CHECK
                } else if selected == Some(square) {
                    SELECTED
                } else if last.is_some_and(|(from, to)| square == from || square == to) {
                    if light { LAST_LIGHT } else { LAST_DARK }
                } else if light {
                    LIGHT
                } else {
                    DARK
                };
                let piece = pos.board().piece_at(square);
                let label = |text: char| {
                    div()
                        .absolute()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(if light { DARK } else { LIGHT }))
                        .child(text.to_string())
                };
                div()
                    .id(("square", square as usize))
                    .relative()
                    .size(px(SQUARE))
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(rgb(color))
                    .when(col == 0, |d| d.child(label(rank.char()).top_0p5().left_1()))
                    .when(row == 7, |d| d.child(label(file.char()).bottom_0p5().right_1()))
                    .when_some(piece, |d, piece| d.child(glyph(piece)))
                    .when(targets.contains(&square), |d| match piece {
                        Some(_) => d.border_4().border_color(rgba(HINT)),
                        None => d.child(div().size(px(SQUARE / 4.)).rounded_full().bg(rgba(HINT))),
                    })
                    .when(interactive, |d| {
                        d.cursor_pointer().on_click(cx.listener(move |this, _, _, cx| this.click(square, cx)))
                    })
            }))
        });
        v_flex()
            .relative()
            .font_family(PIECE_FONT)
            .children(rows)
            .when(interactive && !self.promotion.is_empty(), |d| d.child(self.promotion_picker(pos.turn(), cx)))
    }

    fn promotion_picker(&self, side: Color, cx: &Context<Self>) -> impl IntoElement {
        let choices = self.promotion.iter().map(|&m| {
            let role = m.promotion().unwrap_or(Role::Queen);
            div()
                .id(("promote", role as usize))
                .relative()
                .size(px(SQUARE))
                .rounded_md()
                .cursor_pointer()
                .hover(|style| style.bg(rgb(LAST_LIGHT)))
                .child(glyph(Piece { color: side, role }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.play(m, cx);
                }))
        });
        div()
            .id("promotion")
            .occlude()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x00000080))
            .child(h_flex().gap_2().p_3().rounded_lg().bg(rgb(LIGHT)).children(choices))
            .on_click(cx.listener(|this, _, _, cx| {
                this.promotion.clear();
                cx.notify();
            }))
    }

    fn navigation(&self, game: Option<&Game>, ply: usize, cx: &Context<Self>) -> impl IntoElement {
        let latest = game.map_or(0, Game::ply);
        let steps =
            [("first", "«", 0), ("back", "‹", ply.saturating_sub(1)), ("next", "›", ply + 1), ("latest", "»", latest)];
        h_flex().gap_1().justify_center().children(steps.map(|(id, label, target)| {
            Button::new(id).label(label).ghost().on_click(cx.listener(move |this, _, _, cx| this.show(target, cx)))
        }))
    }

    fn moves_panel(&self, game: Option<&Game>, ply: usize, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let moves = game.map_or(&[][..], |game| &game.record.moves[..]);
        let rows = moves.chunks(2).enumerate().map(|(row, pair)| {
            h_flex().child(div().w_10().text_color(theme.muted_foreground).child(format!("{}.", row + 1))).children(
                pair.iter().enumerate().map(|(column, entry)| {
                    let index = row * 2 + column + 1;
                    let mark = if entry.offer_draw { " (=)" } else { "" };
                    div()
                        .id(("move", index))
                        .w_24()
                        .px_2()
                        .rounded_sm()
                        .cursor_pointer()
                        .when(index == ply, |d| d.bg(theme.primary).text_color(theme.primary_foreground))
                        .child(format!("{}{mark}", entry.san))
                        .on_click(cx.listener(move |this, _, _, cx| this.show(index, cx)))
                }),
            )
        });
        card("Moves", cx)
            .h(px(240.))
            .child(div().id("moves").flex_1().overflow_y_scroll().track_scroll(&self.moves_scroll).children(rows))
    }

    fn reasoning_panel(&self, game: Option<&Game>, ply: usize, cx: &Context<Self>) -> impl IntoElement {
        let live = self.replay.is_none() && self.cursor.is_none() && !self.thinking.is_empty();
        let entry = game.and_then(|game| game.record.moves.get(ply.checked_sub(1)?));
        let (title, text) = match (game, entry) {
            (Some(game), _) if live => {
                (format!("{} is thinking", game.config().name(game.turn())), self.thinking.as_str())
            }
            (_, Some(m)) if !m.reasoning.is_empty() => (format!("Reasoning for {}", m.san), m.reasoning.as_str()),
            (_, Some(m)) => (format!("Reasoning for {}", m.san), "No reasoning was shared for this move."),
            _ => ("Reasoning".into(), "An LLM's reasoning shows here, live while it thinks."),
        };
        card(title, cx).flex_1().min_h_0().child(
            div()
                .id("reasoning")
                .flex_1()
                .overflow_y_scroll()
                .track_scroll(&self.reasoning_scroll)
                .text_sm()
                .child(llm::tail(text, 12_000).to_owned()),
        )
    }

    fn games_tab(&self, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (muted, hover) = (theme.muted_foreground, theme.secondary);
        let rows = self.library.iter().enumerate().map(|(i, record)| {
            let date = record.started().map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_default();
            h_flex()
                .id(("game", i))
                .gap_4()
                .px_3()
                .py_2()
                .rounded_md()
                .cursor_pointer()
                .hover(move |style| style.bg(hover))
                .child(div().w_32().text_color(muted).child(date))
                .child(div().flex_1().child(format!("{} vs {}", record.config.white, record.config.black)))
                .child(div().w_16().child(record.result.clone()))
                .child(div().w_80().truncate().text_color(muted).child(record.reason.clone()))
                .on_click(cx.listener(move |this, _, _, cx| this.open_replay(i, cx)))
        });
        div()
            .id("games")
            .flex_1()
            .overflow_y_scroll()
            .p_5()
            .when(self.library.is_empty(), |d| d.child(div().text_color(muted).child("No saved games yet.")))
            .children(rows)
    }

    fn leaderboard_tab(&self, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let row = |[name, cells @ ..]: [String; 6]| {
            h_flex()
                .gap_4()
                .px_3()
                .py_2()
                .border_b_1()
                .border_color(theme.border)
                .child(div().flex_1().child(name))
                .children(cells.map(|cell| div().w_24().text_right().child(cell)))
        };
        let dash = || "–".to_owned();
        let standings = library::leaderboard(&self.library);
        let header = ["Player", "Elo", "Games", "W / D / L", "Invalid", "Cost / game"].map(String::from);
        div()
            .id("leaderboard")
            .flex_1()
            .overflow_y_scroll()
            .p_5()
            .child(row(header).text_color(theme.muted_foreground))
            .children(standings.iter().map(|s| {
                row([
                    s.name.clone(),
                    if s.rated > 0 { format!("{:.0}", s.elo) } else { dash() },
                    s.games.to_string(),
                    format!("{} / {} / {}", s.wins, s.draws, s.losses),
                    if s.replies > 0 {
                        format!("{:.1}%", 100.0 * f64::from(s.invalid) / f64::from(s.replies))
                    } else {
                        dash()
                    },
                    if s.cost > 0.0 { format!("{:.4}", s.cost / f64::from(s.games)) } else { dash() },
                ])
            }))
            .when(standings.is_empty(), |d| {
                d.child(
                    div().pt_3().text_color(theme.muted_foreground).child("Finish a game with an LLM to see ratings."),
                )
            })
    }
}

impl Render for ChessApp {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.request_eval();
        let body = match self.tab {
            Tab::Play => self.play_tab(cx).into_any_element(),
            Tab::Games => self.games_tab(cx).into_any_element(),
            Tab::Leaderboard => self.leaderboard_tab(cx).into_any_element(),
        };
        let theme = cx.theme();
        v_flex().size_full().bg(theme.background).text_color(theme.foreground).child(self.header(cx)).child(body)
    }
}

fn card(title: impl Into<SharedString>, cx: &App) -> Div {
    let theme = cx.theme();
    v_flex()
        .gap_3()
        .p_4()
        .rounded_lg()
        .bg(theme.secondary)
        .border_1()
        .border_color(theme.border)
        .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).text_color(theme.muted_foreground).child(title.into()))
}

fn toggle(button: Button, on: bool) -> Button {
    if on { button.primary() } else { button.ghost() }
}

fn glyph(piece: Piece) -> impl IntoElement {
    let (solid, outline) = match piece.role {
        Role::Pawn => ('♟', '♙'),
        Role::Knight => ('♞', '♘'),
        Role::Bishop => ('♝', '♗'),
        Role::Rook => ('♜', '♖'),
        Role::Queen => ('♛', '♕'),
        Role::King => ('♚', '♔'),
    };
    let layer = |glyph: char, color: u32| {
        div()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .text_color(rgb(color))
            .child(glyph.to_string())
    };
    // White pieces are a light fill under the outline glyph.
    div()
        .absolute()
        .inset_0()
        .text_size(px(SQUARE * 0.8))
        .child(layer(solid, piece.color.fold_wb(WHITE_PIECE, BLACK_PIECE)))
        .when(piece.color.is_white(), |d| d.child(layer(outline, BLACK_PIECE)))
}

fn eval_bar(eval: Option<&Eval>, flip: bool) -> impl IntoElement {
    let white = eval.map_or(50.0, |eval| eval.white_win);
    let bar = div()
        .w(px(18.))
        .h(px(SQUARE * 8.))
        .rounded_sm()
        .overflow_hidden()
        .flex()
        .bg(rgb(BLACK_PIECE))
        .map(|d| if flip { d.flex_col() } else { d.flex_col_reverse() })
        .child(div().w_full().h(relative(white / 100.)).bg(rgb(WHITE_PIECE)));
    v_flex()
        .gap_1()
        .items_center()
        .child(bar)
        .child(div().text_xs().child(eval.map(|eval| eval.label.clone()).unwrap_or_default()))
}

/// The squares a person clicks for a move; castling is the king's two-square step.
fn endpoints(m: Move) -> Option<(Square, Square)> {
    uci_endpoints(UciMove::from_move(m, CastlingMode::Standard))
}

fn uci_endpoints(uci: UciMove) -> Option<(Square, Square)> {
    match uci {
        UciMove::Normal { from, to, .. } => Some((from, to)),
        _ => None,
    }
}
