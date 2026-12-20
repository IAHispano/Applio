//! One shared counter per job. Only stderr carries progress, even in JSON mode.
use std::{
    env, fmt,
    io::{self, IsTerminal, Write},
    sync::Mutex,
    time::{Duration, Instant},
};

pub(crate) struct Progress {
    label: String,
    total: u64,
    initial: u64,
    bytes: bool,
    live: bool,
    start: Instant,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    done: u64,
    last: Option<Instant>,
    width: usize,
}

fn columns() -> usize {
    // Gradio mirrors stderr through a file and publishes its terminal size.
    let mirrored = env::var_os("APPLIO_TERMINAL_LOG")
        .and_then(|path| {
            std::fs::read_to_string(std::path::Path::new(&path).with_extension("size")).ok()
        })
        .and_then(|s| s.split_whitespace().next()?.parse().ok());
    mirrored
        .or_else(|| terminal_size::terminal_size().map(|(w, _)| w.0 as usize))
        .unwrap_or(100)
        .clamp(2, 200)
        - 1
}

fn clock(seconds: u64) -> String {
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

impl Progress {
    pub fn new(label: impl Into<String>, total: usize) -> Self {
        let live = match env::var("APPLIO_PROGRESS").as_deref() {
            Ok("always") => true,
            Ok("never") => false,
            _ => io::stderr().is_terminal() || env::var_os("APPLIO_TERMINAL_LOG").is_some(),
        };
        Self {
            label: label.into(),
            total: total as u64,
            initial: 0,
            bytes: false,
            live,
            start: Instant::now(),
            state: Mutex::default(),
        }
    }

    pub fn download(total: u64, offset: u64) -> Self {
        let mut bar = Self::new("Downloading", 0).with_offset(offset);
        bar.bytes = true;
        bar.total = total;
        bar
    }

    pub fn with_offset(mut self, offset: u64) -> Self {
        self.initial = offset;
        self.state.get_mut().unwrap().done = offset;
        self
    }

    pub fn inc(&self) {
        self.advance(1, format_args!(""));
    }

    pub fn advance(&self, n: u64, detail: fmt::Arguments<'_>) {
        let mut state = self.state.lock().unwrap();
        state.done += n;
        let done = state.done;
        let end = done == self.total;
        let interval = if self.live {
            Duration::from_millis(150)
        } else {
            Duration::from_secs(10)
        };
        if !end && state.last.is_some_and(|t| t.elapsed() < interval) {
            return;
        }
        state.last = Some(Instant::now());
        let width = if self.live { columns() } else { 120 };
        let line = self.render(done, self.start.elapsed(), width, detail);
        let mut stderr = io::stderr().lock();
        if self.live {
            let pad = state.width.min(width).saturating_sub(line.chars().count());
            let _ = write!(stderr, "\r{line}{:pad$}", "");
            state.width = line.chars().count();
        } else {
            let _ = write!(stderr, "{line}");
        }
        if end || !self.live {
            let _ = writeln!(stderr);
            state.width = 0;
        }
    }

    fn render(
        &self,
        done: u64,
        elapsed: Duration,
        width: usize,
        detail: fmt::Arguments<'_>,
    ) -> String {
        let rate = (done - self.initial) as f64 / elapsed.as_secs_f64().max(0.001);
        let eta = (self.total.saturating_sub(done) as f64 / rate).ceil() as u64;
        let timing = format!("[{}<{}", clock(elapsed.as_secs()), clock(eta));
        let suffix = if self.bytes {
            let mib = 1048576.;
            format!(
                " {:.1}/{:.1} MiB {timing}, {:.1} MiB/s]",
                done as f64 / mib,
                self.total as f64 / mib,
                rate / mib
            )
        } else {
            format!(" {done}/{} {timing}, {rate:.2}it/s]", self.total)
        };
        let percent = 100 * done / self.total.max(1);
        let mut prefix = format!("{} {percent:3}%", self.label);
        let detail = detail.to_string();
        let spare = width.saturating_sub(prefix.len() + suffix.len() + 2);
        let extra = if spare >= detail.len() + 8 {
            &detail
        } else {
            ""
        };
        let size = (spare - extra.len()).min(48);
        if self.live && size >= 4 {
            let filled = (size as u64 * done.min(self.total) / self.total.max(1)) as usize;
            prefix.push_str(&format!(
                "|{}{}|",
                "█".repeat(filled),
                " ".repeat(size - filled)
            ));
        }
        let line = format!("{prefix}{suffix}{extra}");
        line.chars().take(width).collect()
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        // Leave an interrupted bar on its own line before printing an error.
        if self.state.get_mut().is_ok_and(|s| s.width > 0) {
            let _ = writeln!(io::stderr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn width_eta_and_resumed_download() {
        let mut p = Progress::download(20 << 20, 10 << 20);
        p.live = true;
        let line = p.render(15 << 20, Duration::from_secs(5), 80, format_args!(""));
        assert!(line.contains("75%|") && line.contains("00:05<00:05, 1.0 MiB/s"));
        assert_eq!(line.chars().count(), 80);
        let narrow = p.render(20 << 20, Duration::from_secs(6), 25, format_args!(""));
        assert!(narrow.contains("100%"));
        assert!(narrow.len() <= 25);
    }
}
