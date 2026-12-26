//! Streaming tests for lib.rs. This file defines the library's functions, so no engine, model or GPU is needed.
use super::*;
use std::cell::{Cell, RefCell};
use ControlFlow::{Break, Continue};

// A smiley split across two tokens, an empty piece, a NUL, and an accented letter split across the last two.
const SCRIPT: [(u32, &[u8]); 8] = [
    (101, b"Hello"),
    (4294967295, b", "),
    (7, b"\xf0\x9f"),
    (8, b"\x98\x80"),
    (9, b""),
    (10, b"\0"),
    (11, b" w\xc3"),
    (12, b"\xb6rld"),
];
const TEXTS: [&str; 8] = ["Hello", ", ", "", "\u{1f600}", "", "\0", " w", "\u{f6}rld"];

type Request = (Vec<u8>, Vec<Vec<u8>>, Options);

// Each test runs on its own thread, and so does everything the library calls for it.
thread_local! {
    static ABI: Cell<u32> = const { Cell::new(ABI_VERSION) };
    static CLOSED: Cell<u32> = const { Cell::new(0) };
    static ANSWERS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static REQUEST: RefCell<Option<Request>> = const { RefCell::new(None) };
}

#[no_mangle]
extern "C" fn tensorfold_abi_version() -> u32 {
    ABI.get()
}

#[no_mangle]
extern "C" fn tensorfold_version() -> *const c_char {
    c"9.9.9".as_ptr()
}

#[no_mangle]
extern "C" fn tensorfold_backend() -> *const c_char {
    c"fake".as_ptr()
}

#[no_mangle]
extern "C" fn tensorfold_error_text(code: i32) -> *const c_char {
    if code == -4 { c"the engine failed".as_ptr() } else { c"another failure".as_ptr() }
}

#[no_mangle]
unsafe extern "C" fn tensorfold_open(
    model_path: *const c_char,
    draft_path: *const c_char,
    max_context: u32,
    error: *mut *const c_char,
) -> *mut RawEngine {
    unsafe {
        assert!(draft_path.is_null() || CStr::from_ptr(draft_path) == c"/draft");
        if CStr::from_ptr(model_path) == c"/missing" {
            *error = c"FileNotFound".as_ptr();
            return ptr::null_mut();
        }
    }
    assert_eq!(max_context, 4096);
    NonNull::dangling().as_ptr()
}

#[no_mangle]
extern "C" fn tensorfold_close(_engine: *mut RawEngine) {
    CLOSED.set(CLOSED.get() + 1);
}

#[no_mangle]
extern "C" fn tensorfold_device_name(_engine: *mut RawEngine) -> *const c_char {
    c"Fake GPU".as_ptr()
}

#[no_mangle]
extern "C" fn tensorfold_arch_name(_engine: *mut RawEngine) -> *const c_char {
    c"script".as_ptr()
}

#[no_mangle]
extern "C" fn tensorfold_has_vision(_engine: *mut RawEngine) -> u8 {
    1
}

/// Speaks SCRIPT. The prompt "fail" fails after two tokens.
#[no_mangle]
unsafe extern "C" fn tensorfold_generate(
    _engine: *mut RawEngine,
    prompt: *const c_char,
    prompt_len: usize,
    image_paths: *const *const c_char,
    num_images: u32,
    options: *const Options,
    on_token: Option<TokenCallback>,
    user_data: *mut c_void,
    stats: *mut Stats,
) -> i32 {
    let prompt = unsafe { std::slice::from_raw_parts(prompt.cast::<u8>(), prompt_len) }.to_vec();
    let path = |i: u32| unsafe { CStr::from_ptr(*image_paths.add(i as usize)) }.to_bytes().to_vec();
    let fails = prompt == b"fail";
    REQUEST.set(Some((prompt, (0..num_images).map(path).collect(), unsafe { *options })));
    ANSWERS.take();
    for (at, (id, bytes)) in SCRIPT.into_iter().enumerate() {
        if fails && at == 2 {
            return -4;
        }
        let answer = unsafe { on_token.unwrap()(user_data, id, bytes.as_ptr().cast(), bytes.len()) };
        ANSWERS.with_borrow_mut(|answers| answers.push(answer));
        if answer == 0 {
            break;
        }
    }
    let completion_tokens = ANSWERS.with_borrow(|answers| answers.len() as u32);
    unsafe { *stats = Stats { completion_tokens, tok_per_sec: 250.25, ..Stats::default() } };
    0
}

fn engine() -> Engine {
    Engine::open(Path::new("/model"), Some(Path::new("/draft")), 4096).unwrap()
}

#[test]
fn every_token_arrives_in_order_with_its_exact_bytes() {
    let (mut seen, mut texts, mut utf8) = (Vec::new(), Vec::new(), Utf8Stream::default());
    let stats = engine().generate(b"Hi", &[], &Options::default(), |token| {
        seen.push((token.id, token.bytes.to_vec()));
        texts.push(utf8.push(token.bytes));
        Continue(())
    });
    let want: Vec<_> = SCRIPT.iter().map(|(id, bytes)| (*id, bytes.to_vec())).collect();
    assert_eq!((seen, texts), (want, TEXTS.map(String::from).to_vec()));
    let stats = stats.unwrap();
    assert_eq!((stats.completion_tokens, stats.tok_per_sec), (8, 250.25));
}

#[test]
fn break_stops_the_reply_and_nothing_follows_it() {
    let (mut engine, mut calls) = (engine(), 0);
    let stats = engine.generate(b"Hi", &[], &Options::default(), |_| {
        calls += 1;
        if calls == 3 { Break(()) } else { Continue(()) }
    });
    assert_eq!((calls, ANSWERS.take(), stats.unwrap().completion_tokens), (3, vec![1, 1, 0], 3));
    assert_eq!(engine.generate(b"Hi", &[], &Options::default(), |_| Continue(())).unwrap().completion_tokens, 8);
}

#[test]
fn a_panic_stops_the_reply_and_comes_out_of_generate() {
    let mut engine = engine();
    let caught = catch_unwind(AssertUnwindSafe(|| {
        engine.generate(b"Hi", &[], &Options::default(), |token| {
            assert!(token.id != 7, "mine");
            Continue(())
        })
    }));
    assert_eq!(caught.unwrap_err().downcast_ref::<&str>(), Some(&"mine"));
    assert_eq!(ANSWERS.take(), [1, 1, 0]);
    assert!(engine.generate(b"Hi", &[], &Options::default(), |_| Continue(())).is_ok());
}

#[test]
fn requests_reach_the_library_whole() {
    let mut engine = engine();
    assert_eq!((engine.device(), engine.arch(), engine.has_vision()), ("Fake GPU".into(), "script".into(), true));
    assert_eq!((backend(), version()), ("fake".into(), "9.9.9".into()));
    let options = Options { max_tokens: 7, seed: u64::MAX, stop_on_eos: false, ..Options::default() };
    let images = [Path::new("one.png"), Path::new("/two.png")];
    engine.generate(b"a\0b\xff", &images, &options, |_| Continue(())).unwrap();
    let paths = vec![b"one.png".to_vec(), b"/two.png".to_vec()];
    assert_eq!(REQUEST.take(), Some((b"a\0b\xff".to_vec(), paths, options)));
}

#[test]
fn failures_are_errors_and_drop_closes_once() {
    let mut calls = 0;
    let failed = engine().generate(b"fail", &[], &Options::default(), |_| {
        calls += 1;
        Continue(())
    });
    assert_eq!((failed, calls), (Err(Error::Generate(-4, "the engine failed".into())), 2));
    assert_eq!(CLOSED.get(), 1);
    let open = |path: &str| Engine::open(Path::new(path), None, 4096).err();
    assert_eq!(open("/missing"), Some(Error::Open("FileNotFound".into())));
    assert_eq!(open("a\0b"), Some(Error::Path));
    ABI.set(2);
    assert_eq!(open("/model"), Some(Error::Abi(2)));
    assert_eq!(CLOSED.get(), 1);
}

#[test]
fn split_and_broken_utf8() {
    let mut utf8 = Utf8Stream::default();
    let odd: [&[u8]; 5] = [b"\xef\xbb", b"\xbfa", b"\xff", b"\xe2\x82", b"b"];
    assert_eq!(odd.map(|bytes| utf8.push(bytes)), ["", "\u{feff}a", "\u{fffd}", "", "\u{fffd}b"]);
}
