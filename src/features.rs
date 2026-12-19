use anyhow::{anyhow, Result};
use datafusion::prelude::*;
use std::path::Path;

pub async fn run_sql_to_parquet(ctx: &SessionContext, sql: &str, out_path: &Path) -> Result<()> {
    let df = ctx.sql(sql).await?;
    let mut opts = datafusion::config::TableParquetOptions::default();
    opts.global.compression = Some(
        "zstd(3)"
            .parse()
            .map_err(|e| anyhow!("invalid parquet compression: {e}"))?,
    );
    df.write_parquet(
        out_path.to_str().expect("valid utf-8 path"),
        datafusion::dataframe::DataFrameWriteOptions::new().with_single_file_output(true),
        Some(opts),
    )
        .await?;
    Ok(())
}