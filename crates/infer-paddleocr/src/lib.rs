pub mod config;
mod cpu_weights;
pub mod snapshot;
pub mod transformer;
pub mod vision;
pub mod weights;

pub mod model;

pub use model::{PaddleOcrModel, load_model};
