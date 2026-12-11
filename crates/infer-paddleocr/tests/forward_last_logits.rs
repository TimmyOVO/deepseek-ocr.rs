use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use deepseek_ocr_infer_paddleocr::{
    config::PaddleOcrVlConfig,
    transformer::{
        ErnieAttentionWeights, ErnieDecoder, ErnieDecoderLayerWeights, ErnieMlpWeights,
        ErnieModelWeights, LinearWeights,
    },
};
use serde_json::json;

fn linear(out_dim: usize, in_dim: usize) -> Result<LinearWeights> {
    let values = (0..out_dim * in_dim)
        .map(|i| ((i * 7 % 23) as f32 - 11.) / 32.)
        .collect::<Vec<_>>();
    Ok(LinearWeights {
        weight: Some(Tensor::from_vec(values, (out_dim, in_dim), &Device::Cpu)?),
        bias: None,
        qmatmul: None,
        out_dim,
        in_dim,
        label: "test.linear".into(),
    })
}

fn decoder() -> Result<ErnieDecoder> {
    let cfg: PaddleOcrVlConfig = serde_json::from_value(json!({
        "head_dim": 6, "hidden_size": 6, "intermediate_size": 8, "vocab_size": 16,
        "num_attention_heads": 1, "num_hidden_layers": 1, "max_position_embeddings": 16,
        "rope_scaling": {"mrope_section": [1, 1, 1]}, "hidden_act": "silu",
        "vision_config": {"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_channels": 3, "image_size": 32, "patch_size": 4}
    }))?;
    let h = cfg.hidden_size;
    let norm = Tensor::ones(h, DType::F32, &Device::Cpu)?;
    let layer = ErnieDecoderLayerWeights {
        input_layernorm: norm.clone(),
        post_attention_layernorm: norm.clone(),
        attention: ErnieAttentionWeights {
            q_proj: linear(h, h)?,
            k_proj: linear(h, h)?,
            v_proj: linear(h, h)?,
            o_proj: linear(h, h)?,
        },
        mlp: ErnieMlpWeights {
            gate_proj: linear(cfg.intermediate_size, h)?,
            up_proj: linear(cfg.intermediate_size, h)?,
            down_proj: linear(h, cfg.intermediate_size)?,
        },
    };
    let lm_head = linear(cfg.vocab_size, h)?;
    let weights = ErnieModelWeights {
        embed_tokens: lm_head.weight.as_ref().unwrap().clone(),
        final_norm: norm,
        layers: vec![layer],
    };
    ErnieDecoder::from_parts(Arc::new(cfg), weights, lm_head)
}

fn assert_close(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(error < 1e-5, "maximum absolute error: {error}");
    Ok(())
}

#[test]
fn last_logits_matches_full_forward_and_cached_decode() -> Result<()> {
    let decoder = decoder()?;
    let prompts = Tensor::new(&[[1i64, 3, 5, 7], [2, 4, 6, 8]], &Device::Cpu)?;
    let next = Tensor::new(&[[9i64], [10]], &Device::Cpu)?;
    for len in [1, 4] {
        let ids = prompts.narrow(1, 0, len)?.contiguous()?;
        let mut full_cache = decoder.new_cache();
        let mut last_cache = decoder.new_cache();
        let full = decoder.forward(Some(&ids), None, None, None, Some(&mut full_cache), true)?;
        let last = decoder.forward_last_logits(
            Some(&ids),
            None,
            None,
            None,
            Some(&mut last_cache),
            true,
        )?;
        assert_eq!(
            full.hidden_states.dims(),
            [2, len, decoder.config().hidden_size]
        );
        assert_eq!(full.logits.dims(), [2, len, decoder.config().vocab_size]);
        assert_close(
            &last.hidden_states,
            &full.hidden_states.narrow(1, len - 1, 1)?,
        )?;
        assert_close(&last.logits, &full.logits.narrow(1, len - 1, 1)?)?;
        assert_eq!(last_cache.seq_len(), Some(len));

        let expected =
            decoder.forward(Some(&next), None, None, None, Some(&mut full_cache), true)?;
        let actual = decoder.forward_last_logits(
            Some(&next),
            None,
            None,
            None,
            Some(&mut last_cache),
            true,
        )?;
        assert_close(&actual.logits, &expected.logits)?;
        assert_eq!(last_cache.seq_len(), Some(len + 1));
    }
    Ok(())
}
