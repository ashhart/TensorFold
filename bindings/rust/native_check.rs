// Streams from a compiled bindings/c/fake_engine.c through lib.rs; run by bindings/test_bindings_contract.py.
use std::ops::ControlFlow::{Break, Continue};
use std::path::Path;
use tensorfold_abi::{backend, code, Engine, Error, Options, Stats};

fn main() {
    let mut engine = Engine::open(Path::new("/model"), None, 0).unwrap();
    assert_eq!((backend(), engine.device(), engine.arch()), ("fake".into(), "Fake GPU".into(), "script".into()));
    assert!(!engine.has_vision());

    let mut bytes = Vec::new();
    engine.generate(b"Hi", &[], &Options::default(), |token| {
        bytes.extend_from_slice(token.bytes);
        Continue(())
    }).unwrap();
    assert_eq!(bytes, "Hello, \u{1f600}\0 w\u{f6}rld".as_bytes());
    let endless = Options { max_tokens: u32::MAX, ..Options::default() };
    let stopped = engine.generate(b"forever", &[], &endless, |token| {
        if token.id == 12 { Break(()) } else { Continue(()) }
    });
    assert_eq!(stopped.unwrap().completion_tokens, 8);

    // The C side prints what it received, so a field at the wrong offset or of the wrong type shows here.
    let set = Options {
        max_tokens: 11,
        temperature: 0.5,
        top_p: 0.25,
        top_k: 12,
        min_p: 0.125,
        seed: u64::MAX,
        enable_thinking: true,
        repetition_penalty: 1.5,
        frequency_penalty: -0.75,
        presence_penalty: 2.0,
        ..Options::default()
    };
    let (received, stats) = print_options(&mut engine, &set);
    assert_eq!(received, "11 0.5 0.25 12 0.125 18446744073709551615 1 0 1 0 1.5 -0.75 2 0");
    assert_eq!(print_options(&mut engine, &Options::default()).0, "256 0 1 0 0 42 0 0 1 0 1 0 0 0");
    let wanted = Stats {
        prompt_tokens: 7,
        completion_tokens: 1,
        rounds: 3,
        drafts_accepted: 4,
        drafts_proposed: 5,
        cached_tokens: 6,
        prefill_ms: 7.5,
        decode_ms: 8.5,
        total_ms: 9.5,
        tok_per_sec: 250.25,
    };
    assert_eq!(stats, wanted);

    let mut failure = |prompt: &str, images: &[&str], options: Options| {
        let images: Vec<&Path> = images.iter().map(Path::new).collect();
        match engine.generate(prompt.as_bytes(), &images, &options, |_| Continue(())) {
            Err(Error::Generate(code, _)) => code,
            other => panic!("{other:?} is not a failure of the library"),
        }
    };
    assert_eq!(failure("", &[], Options::default()), code::NO_PROMPT);
    assert_eq!(failure("fail", &[], Options::default()), code::ENGINE_FAILED);
    assert_eq!(failure("Hi", &[], Options { top_p: 0.0, ..Options::default() }), code::BAD_OPTION);
    assert_eq!(failure("Hi", &["/image.png", "/image.png"], Options::default()), code::NO_VISION);
    assert_eq!(failure("Hi", &["/image.png", "/other.png"], Options::default()), code::BAD_IMAGE);
    assert_eq!(Engine::open(Path::new("/missing"), None, 0).err(), Some(Error::Open("FileNotFound".into())));
    println!("the Rust check passed");
}

fn print_options(engine: &mut Engine, options: &Options) -> (String, Stats) {
    let mut text = String::new();
    let stats = engine.generate(b"options", &[], options, |token| {
        text.push_str(std::str::from_utf8(token.bytes).unwrap());
        Continue(())
    });
    (text, stats.unwrap())
}
