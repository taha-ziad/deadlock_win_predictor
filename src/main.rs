mod calibrate;
mod extract;
mod features;
mod metrics;
mod train;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "deadlock_win_predictor")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Download Deadlock API shards, QC 6v6 matches, unnest and bin ticks
    Extract {
        #[arg(long, default_value_t = 1_500_000)]
        target_matches: usize,
        #[arg(long, default_value_t = 60)]
        bin_seconds: i32,
        #[arg(long, default_value = "2026-09-01")]
        min_start_time: String,
        #[arg(long, default_value_t = 90)]
        end_buffer_s: i32,
        #[arg(long, default_value_t = 360)]
        min_duration_s: i32,
        #[arg(long, default_value = "data/clean_player_ticks_v2")]
        out_dir: PathBuf,
    },
    /// Build NW-free 32-feature cache, train GBDT, calibrate, and evaluate
    Train {
        #[arg(long, default_value = "data/clean_player_ticks_v2")]
        data_dir: PathBuf,
        #[arg(long, default_value = "data/nw_free_cache")]
        cache_dir: PathBuf,
        #[arg(long, default_value = "results/nw_free_predictor")]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 2)]
        ticks_per_train_match: usize,
        #[arg(long, default_value_t = 1.0)]
        death_smooth: f32,
        #[arg(long)]
        rebuild_cache: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Extract {
            target_matches,
            bin_seconds,
            min_start_time,
            end_buffer_s,
            min_duration_s,
            out_dir,
        } => {
            extract::run(
                target_matches,
                bin_seconds,
                &min_start_time,
                end_buffer_s,
                min_duration_s,
                &out_dir,
            )
                .await?;
        }
        Commands::Train {
            data_dir,
            cache_dir,
            output_dir,
            ticks_per_train_match,
            death_smooth,
            rebuild_cache,
        } => {
            train::run(
                &data_dir,
                &cache_dir,
                &output_dir,
                ticks_per_train_match,
                death_smooth,
                rebuild_cache,
            )
                .await?;
        }
    }
    Ok(())
}