use anyhow::Result;
use std::path::Path;

pub async fn run(
    _target_matches: usize,
    _bin_seconds: i32,
    _min_start_time: &str,
    _end_buffer_s: i32,
    _min_duration_s: i32,
    _out_dir: &Path,
) -> Result<()> {
    println!("extract stub ready");
    Ok(())
}