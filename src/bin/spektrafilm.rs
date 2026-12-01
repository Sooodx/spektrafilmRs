use std::{
    env,
    process::{Command, ExitCode},
};

fn main() -> ExitCode {
    let Ok(current) = env::current_exe() else {
        eprintln!("错误：无法定位当前可执行文件路径");
        return ExitCode::from(2);
    };
    let desktop_name = if cfg!(windows) {
        "spektrafilm-desktop.exe"
    } else {
        "spektrafilm-desktop"
    };
    let desktop = current.with_file_name(desktop_name);
    let mut command = Command::new(&desktop);
    command.args(env::args_os().skip(1));
    match command.status() {
        Ok(status) => status
            .code()
            .and_then(|code| u8::try_from(code).ok())
            .map_or(ExitCode::FAILURE, ExitCode::from),
        Err(error) => {
            eprintln!("错误：无法启动「{}」 · {error}", desktop.display());
            ExitCode::from(2)
        }
    }
}
