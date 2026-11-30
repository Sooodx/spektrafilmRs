mod cli;
mod edit;
mod engine;
mod photo;
mod ui;

use gpui::{
    App, AppContext, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size,
};
use std::{path::PathBuf, process::ExitCode};
use ui::Darkroom;

const TITLE: &str = "spektrafilm · 暗房";

fn main() -> ExitCode {
    match cli::parse(std::env::args_os().skip(1)) {
        Ok(cli::Invocation::Gui(path)) => {
            launch_gui(path);
            ExitCode::SUCCESS
        }
        Ok(cli::Invocation::Cli(command)) => cli::run(command),
        Err(error) => cli::usage_error(error),
    }
}

fn launch_gui(startup_path: Option<PathBuf>) {
    Application::new().run(move |cx: &mut App| {
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let options = WindowOptions {
            titlebar: Some(TitlebarOptions {
                title: Some(TITLE.into()),
                ..Default::default()
            }),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                None,
                size(px(1160.), px(760.)),
                cx,
            ))),
            window_min_size: Some(size(px(760.), px(520.))),
            app_id: Some("spektrafilm".into()),
            ..Default::default()
        };
        cx.open_window(options, |window, cx| {
            window.set_window_title(TITLE);
            cx.new(|cx| Darkroom::new(startup_path, window, cx))
        })
        .expect("无法创建 GPUI 窗口");
        cx.activate(true);
    });
}
