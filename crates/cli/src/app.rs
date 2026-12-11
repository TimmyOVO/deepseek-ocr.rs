use std::{
    cell::{Cell, RefCell},
    convert::TryFrom,
    io::{self, Write},
    path::PathBuf,
    rc::Rc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use deepseek_ocr_config::{AppConfig, ConfigOverrides, LocalFileSystem, prepare_model_paths};
use deepseek_ocr_core::{
    ModelKind, ModelLoadArgs, OcrEngine,
    benchmark::Timer,
    inference::{DecodeOutcome, render_prompt},
    runtime::{default_dtype_for_device, prepare_device_and_dtype},
    streaming::DeltaTracker,
};
use deepseek_ocr_infer_deepseek::{
    load_model as load_deepseek_model,
    quant_snapshot::{SNAPSHOT_SPEC_PATH, qtensor_bytes_supported},
};
use deepseek_ocr_infer_dots::load_model as load_dots_model;
use deepseek_ocr_infer_glm::load_model as load_glm_model;
use deepseek_ocr_infer_paddleocr::load_model as load_paddle_model;
use image::DynamicImage;
use tokenizers::Tokenizer;
use tracing::info;

use crate::{
    args::{InferArgs, SnapshotArgs, WeightsArgs, WeightsCommand},
    bench, debug,
    prompt::load_prompt,
};

type TokenCallback = Box<dyn Fn(usize, &[i64])>;

#[derive(Default)]
struct StreamProgress {
    last_count: usize,
    delta: DeltaTracker,
}

pub(crate) struct LoadedModel {
    pub config: AppConfig,
    pub model: Box<dyn OcrEngine>,
    pub tokenizer: Tokenizer,
    weights_path: PathBuf,
    tokenizer_path: PathBuf,
}

pub(crate) fn load_engine(overrides: ConfigOverrides) -> Result<LoadedModel> {
    let fs = LocalFileSystem::new("deepseek-ocr");
    let (app_config, descriptor, resources) = AppConfig::load_with_overrides(&fs, overrides)?;

    info!(
        "Using configuration {} (active model `{}`)",
        descriptor.location.display_with(&fs)?,
        app_config.models.active
    );

    let prepared = prepare_model_paths(
        &fs,
        &resources.id,
        &resources.config,
        &resources.tokenizer,
        &resources.weights,
        resources.snapshot.as_ref(),
    )?;
    let config_path = prepared.config;
    let tokenizer_path = prepared.tokenizer;
    let weights_path = prepared.weights;
    let snapshot_path = prepared.snapshot;

    let (device, maybe_precision) =
        prepare_device_and_dtype(app_config.inference.device, app_config.inference.precision)?;
    let dtype = maybe_precision.unwrap_or_else(|| default_dtype_for_device(&device));

    info!(
        "Loading model `{}` (device={:?}, dtype={:?}) using config {}",
        app_config.models.active,
        device,
        dtype,
        config_path.display()
    );

    let load_start = Instant::now();
    let load_timer = Timer::new("model.load");
    let load_args = ModelLoadArgs {
        kind: resources.kind,
        config_path: Some(&config_path),
        weights_path: Some(&weights_path),
        snapshot_path: snapshot_path.as_deref(),
        device: device.clone(),
        dtype,
    };
    let model = match resources.kind {
        ModelKind::Deepseek => load_deepseek_model(load_args)?,
        ModelKind::PaddleOcrVl => load_paddle_model(load_args)?,
        ModelKind::DotsOcr => load_dots_model(load_args)?,
        ModelKind::GlmOcr => load_glm_model(load_args)?,
    };
    let load_elapsed = load_start.elapsed();
    load_timer.finish(|event| {
        event.add_field("model", resources.id.clone());
        event.add_field("kind", format!("{:?}", resources.kind));
        event.add_field("device", format!("{:?}", device));
        event.add_field("dtype", format!("{:?}", dtype));
        event.add_field("ms", load_elapsed.as_secs_f64() * 1e3);
    });
    info!(
        "Model ready in {:.2?} (kind={:?}, flash-attn: {}, weights={})",
        load_elapsed,
        model.kind(),
        model.flash_attention_enabled(),
        weights_path.display()
    );

    let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|err| {
        anyhow::anyhow!(
            "failed to load tokenizer from {}: {err}",
            tokenizer_path.display()
        )
    })?;

    Ok(LoadedModel {
        config: app_config,
        model,
        tokenizer,
        weights_path,
        tokenizer_path,
    })
}

pub fn run_inference(args: InferArgs) -> Result<()> {
    let quiet = args.quiet;
    let bench_enabled = args.bench || args.bench_output.is_some();
    let bench_session = bench::maybe_start(bench_enabled, args.bench_output.clone())?;
    let prompt_raw = if let Some(override_prompt) = debug::load_prompt_override(&args.debug)? {
        override_prompt
    } else {
        load_prompt(&args)?
    };
    let LoadedModel {
        config: app_config,
        model,
        tokenizer,
        weights_path,
        tokenizer_path,
    } = load_engine(ConfigOverrides::from(&args))?;
    let prompt_user = prompt_raw.clone();
    let prompt_with_template = render_prompt(&app_config.inference.template, "", &prompt_raw)?;
    let image_slots = prompt_with_template.matches("<image>").count();
    anyhow::ensure!(
        image_slots == args.images.len(),
        "prompt includes {image_slots} <image> tokens but {} image paths were provided",
        args.images.len()
    );

    let images: Vec<DynamicImage> = args
        .images
        .iter()
        .map(|path| {
            image::open(path).with_context(|| format!("failed to open image at {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;

    let vision_settings = app_config.inference.to_vision_settings();
    let decode_params = app_config.inference.decode.clone();

    let tokenizer_for_stream = tokenizer.clone();
    // 1.8 can emit special location delimiters as part of the answer.
    let skip_special_tokens = app_config.models.active != "paddleocr-vl-1.8";
    let progress_state = Rc::new(RefCell::new(StreamProgress::default()));
    let stream_state = Rc::clone(&progress_state);
    let start_time_cell = Rc::new(Cell::new(None::<Instant>));
    let prefill_duration_cell = Rc::new(Cell::new(None::<Duration>));
    let start_time_for_cb = Rc::clone(&start_time_cell);
    let prefill_duration_for_cb = Rc::clone(&prefill_duration_cell);
    let stdout = Rc::new(RefCell::new(io::stdout()));
    let stdout_handle = Rc::clone(&stdout);
    let progress_callback = move |count: usize, ids: &[i64]| {
        let mut delta_to_emit = None;

        if count > 0
            && prefill_duration_for_cb.get().is_none()
            && let Some(start) = start_time_for_cb.get()
        {
            prefill_duration_for_cb.set(Some(start.elapsed()));
        }

        {
            let mut state = stream_state.borrow_mut();
            if count <= state.last_count {
                state.last_count = count;
                return;
            }

            let token_slice: Vec<u32> = ids[..count]
                .iter()
                .filter_map(|&id| u32::try_from(id).ok())
                .collect();

            if token_slice.is_empty() {
                state.last_count = count;
                return;
            }

            if let Ok(full_text) = tokenizer_for_stream.decode(&token_slice, skip_special_tokens) {
                let delta = state.delta.advance(&full_text, false);
                if !delta.is_empty() {
                    delta_to_emit = Some(delta);
                }
            }

            state.last_count = count;
        }

        if let Some(delta) = delta_to_emit {
            let mut handle = stdout_handle.borrow_mut();
            let _ = write!(handle, "{}", delta);
            let _ = handle.flush();
        }
    };

    let mut callback_holder: Option<TokenCallback> = None;
    if !quiet {
        callback_holder = Some(Box::new(progress_callback));
    }

    info!(
        "Starting generation with requested budget {} tokens",
        app_config.inference.decode.max_new_tokens
    );
    info!("--- Generation start ---");
    let gen_start = Instant::now();
    start_time_cell.set(Some(gen_start));
    let outcome = model
        .decode(
            &tokenizer,
            &prompt_with_template,
            &images,
            vision_settings,
            &decode_params,
            callback_holder.as_deref(),
        )
        .context("generation failed")?;
    let elapsed = gen_start.elapsed();
    info!("--- Generation done in {:.2?} ---", elapsed);

    let DecodeOutcome {
        text: normalized,
        prompt_tokens,
        response_tokens,
        generated_tokens,
    } = outcome;

    info!(
        "Prompt prepared: {} tokens ({} image slots)",
        prompt_tokens,
        args.images.len()
    );

    let decoded = tokenizer
        .decode(
            &generated_tokens
                .iter()
                .filter_map(|&id| u32::try_from(id).ok())
                .collect::<Vec<_>>(),
            skip_special_tokens,
        )
        .unwrap_or_default();

    if debug::wants_output_json(&args.debug) {
        let device_label = format!("{:?}", model.device());
        let dtype_label = format!("{:?}", model.dtype());
        let image_paths: Vec<String> = args
            .images
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        debug::write_output_json(
            &args.debug,
            debug::DebugOutput {
                model_id: &app_config.models.active,
                weights_path: &weights_path,
                tokenizer_path: &tokenizer_path,
                device: &device_label,
                dtype: &dtype_label,
                template: &app_config.inference.template,
                base_size: app_config.inference.base_size,
                image_size: app_config.inference.image_size,
                crop_mode: app_config.inference.crop_mode,
                max_new_tokens: app_config.inference.decode.max_new_tokens,
                repetition_penalty: app_config.inference.decode.repetition_penalty,
                no_repeat_ngram_size: app_config.inference.decode.no_repeat_ngram_size,
                use_cache: app_config.inference.decode.use_cache,
                prompt_user: &prompt_user,
                rendered_prompt: &prompt_with_template,
                image_paths: &image_paths,
                prompt_tokens,
                generated_len: response_tokens,
                tokens: &generated_tokens,
                decoded: &decoded,
                normalized: &normalized,
            },
        )?;
    }

    // When quiet, we must not emit any decoded text to stdout.
    // The gate script relies on stdout being clean for progress visualization.
    if !quiet {
        let final_delta = {
            let mut state = progress_state.borrow_mut();
            state.last_count = generated_tokens.len();
            state.delta.advance(&decoded, true)
        };
        if !final_delta.is_empty() {
            let mut handle = stdout.borrow_mut();
            let _ = write!(handle, "{}", final_delta);
            let _ = handle.flush();
        }
        info!("Final output:\n{normalized}");
    }
    {
        let total_elapsed = elapsed;
        let prefill_elapsed = prefill_duration_cell
            .get()
            .filter(|duration| *duration <= total_elapsed)
            .unwrap_or(total_elapsed);
        let decode_elapsed = total_elapsed
            .checked_sub(prefill_elapsed)
            .unwrap_or_default();
        let generated_count = response_tokens;
        let prefill_secs = prefill_elapsed.as_secs_f64();
        let decode_secs = decode_elapsed.as_secs_f64();
        let prefill_rate = if prefill_secs > 0.0 {
            prompt_tokens as f64 / prefill_secs
        } else {
            0.0
        };
        let decode_rate = if decode_secs > 0.0 {
            generated_count as f64 / decode_secs
        } else {
            0.0
        };
        info!(
            "Throughput: prefill={prompt_tokens} tok in {prefill_secs:.2}s ({prefill_rate:.2} tok/s); generation={generated_count} tok in {decode_secs:.2}s ({decode_rate:.2} tok/s)"
        );
    }

    if let Some(session) = bench_session {
        let report = session.finalize()?;
        bench::print_summary(&report);
    }

    Ok(())
}

pub fn run_weights(args: WeightsArgs) -> Result<()> {
    match args.command {
        WeightsCommand::Snapshot(cmd) => run_snapshot(cmd),
    }
}
fn run_snapshot(cmd: SnapshotArgs) -> Result<()> {
    let mut instructions = vec![
        "cargo run -p deepseek-ocr-dsq-cli --release -- export".to_string(),
        format!("--weights {}", cmd.input.display()),
        format!("--output {}", cmd.output.display()),
        format!("--dtype {}", cmd.dtype),
        format!("--targets {}", cmd.targets),
    ];
    if let Some(config) = cmd.config.as_ref() {
        instructions.push(format!("--config {}", config.display()));
    }
    let command = instructions.join(" ");
    let prefix = if qtensor_bytes_supported() {
        "Snapshot export inside the runtime is waiting on Candle QTensor byte APIs."
    } else {
        "Runtime snapshot export depends on upcoming Candle QTensor serialization support."
    };
    bail!(
        "{prefix}\nUse `{command}` to build the .dsq container via the Rust exporter. Design reference: {spec}",
        prefix = prefix,
        command = command,
        spec = SNAPSHOT_SPEC_PATH
    );
}
