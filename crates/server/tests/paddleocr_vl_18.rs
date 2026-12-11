use std::io::Cursor;

use base64::Engine;
use deepseek_ocr_core::ModelKind;
use deepseek_ocr_server::{generation::convert_model_messages, models::*};
use image::{DynamicImage, ImageFormat};

#[test]
fn request_parts_put_images_before_text_without_reversing_either() {
    fn image(width: u32) -> MessagePart {
        let mut bytes = Cursor::new(Vec::new());
        DynamicImage::new_rgb8(width, 1)
            .write_to(&mut bytes, ImageFormat::Png)
            .unwrap();
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes.into_inner());
        MessagePart::ImageUrl {
            image_url: ImagePayload::Simple(format!("data:image/png;base64,{payload}")),
        }
    }
    let messages = [
        ApiMessage {
            role: "system".into(),
            content: MessageContent::Text("Read".into()),
        },
        ApiMessage {
            role: "user".into(),
            content: MessageContent::Parts(vec![
                MessagePart::Text { text: "OC".into() },
                image(2),
                MessagePart::Text { text: "R:".into() },
                image(3),
            ]),
        },
    ];
    let (prompt, images) = convert_model_messages(
        "paddleocr-vl-1.8",
        ModelKind::PaddleOcrVl,
        "paddleocr-vl-1.8",
        &messages,
    )
    .unwrap();
    assert_eq!(
        prompt,
        "<|begin_of_sentence|>Read\nUser: <image><image>OCR:\nAssistant:\n"
    );
    assert_eq!(
        images.iter().map(DynamicImage::width).collect::<Vec<_>>(),
        [2, 3]
    );
}
