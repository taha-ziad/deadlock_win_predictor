use anyhow::Result;
use std::path::Path;

pub async fn run(
    _data_dir: &Path,
    _cache_dir: &Path,
    _output_dir: &Path,
    _ticks_per_train_match: usize,
    _death_smooth: f32,
    _rebuild_cache: bool,
) -> Result<()> {
    println!("train stub ready");
    Ok(())
}