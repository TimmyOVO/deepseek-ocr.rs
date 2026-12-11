use std::fs;

use deepseek_ocr_assets::{MODEL_ASSETS, baseline_model_id};
use deepseek_ocr_config::{AppConfig, ConfigOverrides, LocalFileSystem, prepare_model_paths};
use deepseek_ocr_core::{ModelKind, render_prompt};

const ID: &str = "paddleocr-vl-1.8";

#[test]
fn versioned_assets_use_official_repository_and_separate_cache() {
    let profile = MODEL_ASSETS.iter().find(|asset| asset.id == ID).unwrap();
    assert_eq!(profile.kind, ModelKind::PaddleOcrVl);
    assert_eq!(profile.repo_id, "PaddlePaddle/PaddleOCR-VL-1.8");
    assert_eq!(profile.config, "config.json");
    assert_eq!(profile.tokenizer, "tokenizer.json");
    assert_eq!(profile.weights, "model.safetensors");
    assert_eq!(profile.preprocessor, Some("preprocessor_config.json"));
    assert_eq!(profile.config_sidecars, &["generation_config.json"]);
    assert_eq!(baseline_model_id(ID), ID);
    assert_eq!(baseline_model_id("paddleocr-vl-q4k"), "paddleocr-vl");
}

#[test]
fn old_config_gains_versioned_entry_and_local_overrides_stay_isolated() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let cache = root.path().join("cache");
    let vfs = LocalFileSystem::with_directories("test", root.path().into(), cache.clone());
    let old = "[models]\nactive='paddleocr-vl'\n[models.entries.paddleocr-vl]\nkind='paddle_ocr_vl'\nweights='legacy.safetensors'\n";
    fs::write(root.path().join("config.toml"), old)?;

    for local in [false, true] {
        let dir = if local {
            root.path().join("override")
        } else {
            cache.join("models").join(ID)
        };
        fs::create_dir_all(&dir)?;
        for file in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "preprocessor_config.json",
            "generation_config.json",
        ] {
            fs::write(dir.join(file), [])?;
        }
        let overrides = ConfigOverrides {
            model_id: Some(ID.into()),
            model_config: local.then(|| dir.join("config.json")),
            tokenizer: local.then(|| dir.join("tokenizer.json")),
            weights: local.then(|| dir.join("model.safetensors")),
            ..Default::default()
        };
        let (cfg, _, res) = AppConfig::load_with_overrides(&vfs, overrides)?;
        assert_eq!(res.kind, ModelKind::PaddleOcrVl);
        assert_eq!(res.id, ID);
        assert!(res.snapshot.is_none());
        assert_eq!(cfg.inference.image_size, 0);
        assert_eq!(
            render_prompt(&cfg.inference.template, "", "<image>OCR:")?,
            "<|begin_of_sentence|>User: <image>OCR:\nAssistant:\n"
        );
        assert_eq!(
            cfg.models.entries["paddleocr-vl"].weights.as_deref(),
            Some(std::path::Path::new("legacy.safetensors"))
        );
        let paths = prepare_model_paths(
            &vfs,
            &res.id,
            &res.config,
            &res.tokenizer,
            &res.weights,
            None,
        )?;
        assert_eq!(paths.config, dir.join("config.json"));
        assert_eq!(paths.tokenizer, dir.join("tokenizer.json"));
        assert_eq!(paths.weights, dir.join("model.safetensors"));
        assert_eq!(
            paths.preprocessor,
            Some(dir.join("preprocessor_config.json"))
        );
    }
    assert_eq!(fs::read_to_string(root.path().join("config.toml"))?, old);
    Ok(())
}
