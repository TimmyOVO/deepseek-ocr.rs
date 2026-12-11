use std::{fs::File, path::Path};

use candle_core::{DType, Device, Error, Result, Shape, Tensor, safetensors::Load};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use candle_safetensors::tensor::{Metadata, SafeTensors, TensorInfo, TensorView};
use memmap2::MmapOptions;

struct CpuWeights {
    file: File,
    data_start: usize,
    metadata: Metadata,
}

pub(crate) fn var_builder(path: &Path, dtype: DType) -> Result<VarBuilder<'static>> {
    let file = File::open(path)?;
    // read_metadata validates offsets against the file length but only touches header pages.
    // As with Candle's mmap loader, the checkpoint must not be modified during loading.
    let (header_len, metadata) = {
        let map = unsafe { MmapOptions::new().map(&file)? };
        SafeTensors::read_metadata(&map)?
    };
    let weights = CpuWeights {
        file,
        data_start: 8 + header_len,
        metadata,
    };
    Ok(VarBuilder::from_backend(
        Box::new(weights),
        dtype,
        Device::Cpu,
    ))
}

impl CpuWeights {
    fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.metadata
            .info(name)
            .ok_or_else(|| Error::CannotFindTensor { path: name.into() })
    }

    fn load(&self, info: &TensorInfo, device: &Device) -> Result<Tensor> {
        let (start, end) = info.data_offsets;
        // Map precisely one validated range from the same open file. The owned Candle
        // tensor outlives the mapping, so even dtype conversion doesn't keep it resident.
        let map = if start == end {
            None
        } else {
            Some(unsafe {
                MmapOptions::new()
                    .offset((self.data_start + start) as u64)
                    .len(end - start)
                    .map(&self.file)?
            })
        };
        TensorView::new(
            info.dtype,
            info.shape.clone(),
            map.as_deref().unwrap_or(&[]),
        )?
        .load(device)
    }
}

impl SimpleBackend for CpuWeights {
    fn contains_tensor(&self, name: &str) -> bool {
        self.metadata.info(name).is_some()
    }

    fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let info = self.info(name)?;
        if info.shape != s.dims() {
            return Err(Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: s,
                got: Shape::from(info.shape.as_slice()),
            }
            .bt());
        }
        self.load(info, dev)?.to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.load(self.info(name)?, dev)?.to_dtype(dtype)
    }
}
