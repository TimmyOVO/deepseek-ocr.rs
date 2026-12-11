use anyhow::Context;
use candle_core::{D, Result, Tensor};
use candle_nn::ops::{softmax, softmax_last_dim};

const SCORE_BUDGET_BYTES: usize = 32 * 1024 * 1024;

pub(super) fn vision_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> anyhow::Result<Tensor> {
    let (_, seq, width) = q.dims3()?;
    let scale = (width as f64).sqrt() as f32;
    // At 1024 patches the 16-head FP32 SigLIP score matrix alone is 64 MiB.
    // Add a batch axis for SDPA: q/k/v already fold batch and heads together.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if q.device().is_metal() && width == 72 && seq >= 1024 {
        // Finish the preceding layer before queuing another large set of temporary buffers.
        q.device().synchronize()?;
        return Ok(candle_nn::ops::sdpa(
            &q.unsqueeze(0)?,
            &k.unsqueeze(0)?,
            &v.unsqueeze(0)?,
            None,
            false,
            scale.recip(),
            1.0,
        )?
        .squeeze(0)?);
    }
    let kt = k.transpose(1, 2)?;
    let scaling = Tensor::full(scale, (), q.device())?.to_dtype(q.dtype())?;
    if q.device().is_cpu() && seq != 0 {
        Ok(cpu_attention(q, &kt, v, &scaling, SCORE_BUDGET_BYTES)?)
    } else {
        let scores = q.matmul(&kt)?.broadcast_div(&scaling)?;
        let probs = softmax(&scores, D::Minus1).context("attention softmax failed")?;
        Ok(probs.matmul(v)?)
    }
}

fn query_rows(heads: usize, keys: usize, elem_bytes: usize, budget: usize) -> usize {
    // Scaling and softmax each hold an input and an output tile simultaneously.
    let pair_bytes = heads.saturating_mul(keys).saturating_mul(2 * elem_bytes);
    (budget / pair_bytes.max(1)).max(1)
}

fn cpu_attention(
    q: &Tensor,
    kt: &Tensor,
    v: &Tensor,
    scaling: &Tensor,
    budget: usize,
) -> Result<Tensor> {
    let (heads, queries, _) = q.dims3()?;
    let rows = query_rows(heads, kt.dim(2)?, q.dtype().size_in_bytes(), budget);
    let attend = |q: &Tensor| -> Result<Tensor> {
        let scores = q.matmul(kt)?.broadcast_div(scaling)?;
        softmax_last_dim(&scores)?.matmul(v)
    };
    if queries <= rows {
        return attend(q);
    }
    let mut chunks = Vec::with_capacity(queries.div_ceil(rows));
    for start in (0..queries).step_by(rows) {
        let tile = q
            .narrow(1, start, rows.min(queries - start))?
            .contiguous()?;
        chunks.push(attend(&tile)?);
    }
    Tensor::cat(&chunks, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    #[test]
    fn metal_large_vision_attention_matches_full_softmax() -> anyhow::Result<()> {
        let device = Device::new_metal(0)?;
        let (heads, seq, width) = (2, 1025, 72); // includes an incomplete final GPU tile
        let make = |stride: usize| {
            let data: Vec<_> = (0..heads * seq * width)
                .map(|i| ((i * stride % 127) as f32 - 63.) / 64.)
                .collect();
            Tensor::from_vec(data, (heads, seq, width), &device)
        };
        let (q, k, v) = (make(7)?, make(31)?, make(11)?);
        let actual = vision_attention(&q, &k, &v)?;
        assert!(actual.device().is_metal());
        let scores = q
            .matmul(&k.transpose(1, 2)?)?
            .affine(1. / (width as f64).sqrt(), 0.)?;
        let expected = softmax(&scores, D::Minus1)?.matmul(&v)?;
        let error = actual
            .sub(&expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error < 1e-4, "max error {error}");
        Ok(())
    }

    #[test]
    fn cpu_vision_attention_matches_full_softmax() -> Result<()> {
        let (heads, seq, width) = (3, 7, 4);
        let make = |stride: usize| {
            let data: Vec<_> = (0..heads * seq * width)
                .map(|i| ((i * stride % 23) as f32 - 11.) / 7.)
                .collect();
            Tensor::from_vec(data, (heads, seq, width), &Device::Cpu)
        };
        let (q, kt, v) = (make(5)?, make(7)?.transpose(1, 2)?, make(11)?);
        let scale = Tensor::new(2f32, &Device::Cpu)?;
        let scores = q.matmul(&kt)?.broadcast_div(&scale)?;
        let expected = softmax(&scores, D::Minus1)?.matmul(&v)?;
        let pair_bytes = 2 * heads * seq * size_of::<f32>();
        for rows in [1, 3, seq] {
            let budget = rows * pair_bytes;
            assert_eq!(query_rows(heads, seq, size_of::<f32>(), budget), rows);
            let actual = cpu_attention(&q, &kt, &v, &scale, budget)?;
            let error = actual
                .sub(&expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(error < 1e-5, "{rows} query rows: max error {error}");
        }
        Ok(())
    }
}
