use candle_core::{Result, Tensor};
use candle_nn::ops::softmax_last_dim;

pub(super) const SCORE_BUDGET_BYTES: usize = 32 * 1024 * 1024;

fn query_rows(heads: usize, keys: usize, elem_bytes: usize, budget: usize) -> usize {
    // Scaling and softmax each hold an input and an output tile simultaneously.
    let pair_bytes = heads.saturating_mul(keys).saturating_mul(2 * elem_bytes);
    (budget / pair_bytes.max(1)).max(1)
}

pub(super) fn cpu_attention(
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
    use candle_core::{D, Device};
    use candle_nn::ops::softmax;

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
