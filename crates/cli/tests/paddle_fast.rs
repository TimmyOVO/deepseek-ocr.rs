use std::process::Command;

#[test]
fn validates_fast_command_before_loading_weights() {
    let cli = || Command::new(env!("CARGO_BIN_EXE_deepseek-ocr-cli"));
    for args in [
        vec![],
        vec!["--task", "invalid", "a.png"],
        vec!["--max-new-tokens", "0", "a.png"],
    ] {
        let result = cli().arg("paddle18-fast").args(args).output().unwrap();
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stdout.is_empty());
    }
    let result = cli()
        .args(["paddle18-fast", "--task", "table", "missing-input.png"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&result.stderr)
            .contains("input image is not a file: missing-input.png")
    );
}
