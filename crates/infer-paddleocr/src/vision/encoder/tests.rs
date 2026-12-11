use super::{DType, Device, PreciseLayerNorm, Result, Tensor, apply_vision_rotary};

#[test]
fn metal_fp32_rotary_matches_split_half_rotation() -> Result<()> {
    const S: usize = 1025;
    const H: usize = 3;
    const W: usize = 72;
    let dev = Device::new_metal(0)?;
    let input = |seed: usize| -> Result<_> {
        let data: Vec<_> = (0..S * H * W)
            .map(|i| ((i * seed % 251) as f32 - 125.) / 64.)
            .collect();
        let x = Tensor::from_slice(&data, (1, S, H, W), &dev)?.transpose(1, 2)?;
        assert!(!x.is_contiguous());
        Ok((x, data))
    };
    let (q, q_data) = input(17)?;
    let (k, k_data) = input(31)?;
    let (sin, cos): (Vec<_>, Vec<_>) = (0..S * W)
        .map(|i| ((i / W) as f32 * 0.01 + (i % (W / 2)) as f32 * 0.1).sin_cos())
        .unzip();
    let table = |data: &[f32]| Tensor::from_slice(data, (S, W), &dev);
    let (q, k) = apply_vision_rotary(&q, &k, &table(&cos)?, &table(&sin)?)?;
    for (out, data) in [(q, q_data), (k, k_data)] {
        assert_eq!(out.dims(), &[1, H, S, W]);
        let out = out.flatten_all()?.to_vec1::<f32>()?;
        for (i, actual) in out.into_iter().enumerate() {
            let (h, s, d) = (i / (S * W), i / W % S, i % W);
            let row = &data[(s * H + h) * W..];
            let rotated = if d < W / 2 {
                -row[d + W / 2]
            } else {
                row[d - W / 2]
            };
            let expected = row[d] * cos[s * W + d] + rotated * sin[s * W + d];
            assert!(
                (actual - expected).abs() < 2e-5,
                "h={h} s={s} d={d}: {actual} != {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn metal_fp32_layer_norm_matches_row_statistics() -> Result<()> {
    let dev = Device::new_metal(0)?;
    for w in [72, 1025, 1152] {
        let weight: Vec<_> = (0..w).map(|i| (i % 11) as f32 / 4. - 1.).collect();
        let bias: Vec<_> = (0..w).map(|i| (i % 7) as f32 / 8. - 0.25).collect();
        let mut data = vec![2.; w];
        data.extend((0..w).map(|i| (i % 37) as f32 / 16. - 0.5));
        let norm = PreciseLayerNorm {
            weight: Tensor::from_slice(&weight, w, &dev)?,
            bias: Tensor::from_slice(&bias, w, &dev)?,
            eps: 1e-6,
            compute_dtype: DType::F32,
        };
        let out = norm.forward(&Tensor::from_slice(&data, (1, 2, w), &dev)?)?;
        assert_eq!(out.dims(), &[1, 2, w]);
        let out = out.flatten_all()?.to_vec1::<f32>()?;
        for (r, row) in data.chunks_exact(w).enumerate() {
            let mean = row.iter().map(|&x| x as f64).sum::<f64>() / w as f64;
            let var = row.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / w as f64;
            for (i, &x) in row.iter().enumerate() {
                let expected =
                    ((x as f64 - mean) / (var + norm.eps).sqrt()) as f32 * weight[i] + bias[i];
                let actual = out[r * w + i];
                assert!(
                    (actual - expected).abs() < 2e-5,
                    "w={w} row={r} col={i}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}
