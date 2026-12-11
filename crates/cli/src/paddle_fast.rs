use std::{
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use deepseek_ocr_config::{ConfigOverrides, InferenceOverride};
use deepseek_ocr_core::{
    DecodeParametersPatch, ModelKind, render_prompt,
    runtime::{DeviceKind, Precision},
};

use crate::app::load_engine;

#[derive(clap::Args, Debug)]
pub struct Args {
    /// Input image crops, processed independently in the supplied order.
    #[arg(required = true, value_name = "IMAGE")]
    images: Vec<PathBuf>,
    #[arg(long, value_enum, default_value = "ocr")]
    task: Task,
    /// Directory containing the official 1.8 config, tokenizer and weights.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Application config (defaults to the platform config directory).
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long, value_enum)]
    device: Option<DeviceKind>,
    #[arg(long, value_enum)]
    dtype: Option<Precision>,
    /// Limit the visual pixel budget to this side length squared. May lose small text.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    image_size: Option<u32>,
    /// Maximum generated tokens per image.
    #[arg(long)]
    max_new_tokens: Option<std::num::NonZeroUsize>,
    /// Print timings and the loaded model's device and dtype to stderr; stdout remains JSON Lines.
    #[arg(long)]
    stats: bool,
}

#[derive(ValueEnum, Debug, Clone, Copy)]
enum Task {
    Ocr,
    Table,
    Formula,
    Chart,
    Spotting,
    Seal,
}

impl Task {
    fn prompt(self) -> &'static str {
        match self {
            Self::Ocr => "<image>OCR:",
            Self::Table => "<image>Table Recognition:",
            Self::Formula => "<image>Formula Recognition:",
            Self::Chart => "<image>Chart Recognition:",
            Self::Spotting => "<image>Spotting:",
            Self::Seal => "<image>Seal Recognition:",
        }
    }
}

pub fn run(args: Args) -> Result<()> {
    for path in &args.images {
        ensure!(
            path.is_file(),
            "input image is not a file: {}",
            path.display()
        );
    }
    let start = Instant::now();
    if let Some(dir) = &args.model_dir {
        for file in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "preprocessor_config.json",
            "generation_config.json",
        ] {
            let path = dir.join(file);
            ensure!(
                path.is_file(),
                "missing local model file: {}",
                path.display()
            );
        }
    }
    let asset = |name: &str| args.model_dir.as_ref().map(|dir| dir.join(name));
    let engine = load_engine(ConfigOverrides {
        model_id: Some("paddleocr-vl-1.8".into()),
        config_path: args.config,
        model_config: asset("config.json"),
        weights: asset("model.safetensors"),
        tokenizer: asset("tokenizer.json"),
        inference: InferenceOverride {
            device: args.device,
            precision: args.dtype,
            image_size: args.image_size,
            decode: DecodeParametersPatch {
                max_new_tokens: args.max_new_tokens.map(Into::into),
                do_sample: Some(false),
                use_cache: Some(true),
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    })?;
    ensure!(
        engine.model.kind() == ModelKind::PaddleOcrVl,
        "paddleocr-vl-1.8 must use the PaddleOCR backend"
    );
    let settings = &engine.config.inference;
    let prompt = render_prompt(&settings.template, "", args.task.prompt())?;
    let setup = start.elapsed();
    let mut stdout = io::stdout().lock();
    for path in &args.images {
        let image =
            image::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let outcome = engine
            .model
            .decode(
                &engine.tokenizer,
                &prompt,
                &[image],
                settings.to_vision_settings(),
                &settings.decode,
                None,
            )
            .with_context(|| format!("recognition failed for {}", path.display()))?;
        serde_json::to_writer(
            &mut stdout,
            &serde_json::json!({
                "image": path.to_string_lossy(), "text": outcome.text,
                "prompt_tokens": outcome.prompt_tokens, "response_tokens": outcome.response_tokens,
            }),
        )?;
        writeln!(stdout)?;
        stdout.flush()?;
    }
    if args.stats {
        let total = start.elapsed();
        eprintln!(
            "images={} setup={:.3}s recognition={:.3}s total={:.3}s device={:?} dtype={:?}",
            args.images.len(),
            setup.as_secs_f64(),
            (total - setup).as_secs_f64(),
            total.as_secs_f64(),
            engine.model.device().location(),
            engine.model.dtype(),
        );
    }
    Ok(())
}
