#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

mod batch;
mod cli;
mod contact_sheet;
mod edit;
mod engine;
mod photo;
mod roll;
mod storage;
mod ui;

use gpui::{
    App, AppContext, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size,
};
use std::{path::PathBuf, process::ExitCode};
use ui::Darkroom;

#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const TITLE: &str = "spektrafilm · 暗房";

fn main() -> ExitCode {
    match cli::parse(std::env::args_os().skip(1)) {
        Ok(cli::Invocation::Gui(path)) => {
            launch_gui(path);
            ExitCode::SUCCESS
        }
        Ok(cli::Invocation::Cli(command)) => {
            attach_parent_console();
            cli::run(command)
        }
        Err(error) => {
            attach_parent_console();
            cli::usage_error(error)
        }
    }
}

#[cfg(not(windows))]
fn attach_parent_console() {}

#[cfg(windows)]
fn attach_parent_console() {
    use std::ffi::c_void;

    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5;
    const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4;
    const FILE_TYPE_UNKNOWN: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(process_id: u32) -> i32;
        fn GetStdHandle(std_handle: u32) -> *mut c_void;
        fn SetStdHandle(std_handle: u32, handle: *mut c_void) -> i32;
        fn GetFileType(file: *mut c_void) -> u32;
    }

    let invalid = std::ptr::without_provenance_mut::<c_void>(usize::MAX);
    let is_valid = |handle: *mut c_void| {
        !handle.is_null()
            && handle != invalid
            && unsafe { GetFileType(handle) } != FILE_TYPE_UNKNOWN
    };

    unsafe {
        let prev_stdout = GetStdHandle(STD_OUTPUT_HANDLE);
        let prev_stderr = GetStdHandle(STD_ERROR_HANDLE);
        let keep_stdout = is_valid(prev_stdout);
        let keep_stderr = is_valid(prev_stderr);
        if keep_stdout && keep_stderr {
            return;
        }
        if AttachConsole(ATTACH_PARENT_PROCESS) != 0 {
            if keep_stdout {
                let _ = SetStdHandle(STD_OUTPUT_HANDLE, prev_stdout);
            }
            if keep_stderr {
                let _ = SetStdHandle(STD_ERROR_HANDLE, prev_stderr);
            }
        }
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
