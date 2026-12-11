#[path = "../src/cpu_weights.rs"]
mod cpu_weights;

use std::{fs, path::PathBuf};

use candle_core::{DType, Device};
use candle_nn::VarBuilder;

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str, payload: &[u8]) -> Self {
        let path =
            std::env::temp_dir().join(format!("paddle-weights-{name}-{}", std::process::id()));
        fs::write(&path, payload).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn cpu_weights_match_candle_mmap() -> candle_core::Result<()> {
    let header = br#"{"block.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"block.indices":{"dtype":"U16","shape":[2],"data_offsets":[8,12]},"empty":{"dtype":"F32","shape":[0],"data_offsets":[12,12]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for bits in [0x3f80_u16, 0xc010, 0x3e80, 0x0001, 0x0000, 0xfffe] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let file = Fixture::new("parity", &bytes);
    let new = cpu_weights::var_builder(&file.0, DType::F32)?;
    let old = unsafe { VarBuilder::from_mmaped_safetensors(&[&file.0], DType::F32, &Device::Cpu)? };
    for vb in [&new, &old] {
        assert!(vb.contains_tensor("empty"));
        assert_eq!(vb.get(0, "empty")?.dims(), &[0]);
        let block = vb.pp("block");
        assert!(!block.contains_tensor("missing"));
        assert!(block.get_unchecked("missing").is_err());
        assert!(block.get((4, 1), "weight").is_err());
        assert_eq!(
            block
                .get_unchecked_dtype("indices", DType::U32)?
                .to_vec1::<u32>()?,
            [0, 65534]
        );
    }
    assert_eq!(
        new.pp("block").get((2, 2), "weight")?.to_vec2::<f32>()?,
        old.pp("block").get((2, 2), "weight")?.to_vec2::<f32>()?
    );
    Ok(())
}

#[test]
fn cpu_weights_reject_truncated_payload() {
    let header = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    let file = Fixture::new("truncated", &bytes);
    assert!(cpu_weights::var_builder(&file.0, DType::F32).is_err());
}
