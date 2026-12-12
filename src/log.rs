use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};

/// Mirrors timestamped stage progress and final statistics to both `stderr` and `<output>/kuickklust.log`.
pub struct RunLogger {
    start: Instant,
    writer: BufWriter<File>,
}

impl RunLogger {
    pub fn new(output_dir: &Path) -> Result<Self> {
        fs::create_dir_all(output_dir).with_context(|| {
            format!("failed to create output directory {}", output_dir.display())
        })?;
        let log_path = output_dir.join("kuickklust.log");
        let file = File::create(&log_path)
            .with_context(|| format!("failed to create log file {}", log_path.display()))?;
        Ok(Self {
            start: Instant::now(),
            writer: BufWriter::new(file),
        })
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    pub fn stage(&mut self, msg: &str) -> Result<()> {
        let line = format!("[{:7.2}s] {msg}", self.elapsed_secs());
        eprintln!("{line}");
        writeln!(self.writer, "{line}")?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn line(&mut self, msg: &str) -> Result<()> {
        eprintln!("{msg}");
        writeln!(self.writer, "{msg}")?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn creates_and_writes_log_file() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("kuickklust_log_test_{}_{}", std::process::id(), id));
        {
            let mut log = RunLogger::new(&dir).unwrap();
            log.stage("starting test").unwrap();
            log.line("metric: 42").unwrap();
            log.flush().unwrap();
        }
        let content = fs::read_to_string(dir.join("kuickklust.log")).unwrap();
        assert!(content.contains("starting test"));
        assert!(content.contains("metric: 42"));
        let _ = fs::remove_dir_all(&dir);
    }
}
