//! Safe Rust over include/tensorfold.h, with no dependencies.
use std::any::Any;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::ops::ControlFlow;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr::{self, NonNull};

pub const ABI_VERSION: u32 = 1;

/// How to generate. Build it as `Options { max_tokens: 64, ..Options::default() }`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: u64,
    pub enable_thinking: bool,
    pub use_chat_template: bool,
    pub stop_on_eos: bool,
    #[doc(hidden)]
    pub _pad: u8,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    #[doc(hidden)]
    pub _reserved: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 42,
            enable_thinking: false,
            use_chat_template: false,
            stop_on_eos: true,
            _pad: 0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            _reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub rounds: u32,
    pub drafts_accepted: u32,
    pub drafts_proposed: u32,
    pub cached_tokens: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub tok_per_sec: f64,
}

const _: () = assert!(std::mem::size_of::<Options>() == 56 && std::mem::size_of::<Stats>() == 56);

#[repr(C)]
struct RawEngine {
    _opaque: [u8; 0],
}

type TokenCallback = unsafe extern "C" fn(*mut c_void, u32, *const c_char, usize) -> u8;

// The unit tests at the end of this file define these functions themselves, so they link no library.
#[cfg_attr(all(not(test), target_os = "macos"), link(name = "mlxtf"))]
#[cfg_attr(all(not(test), not(target_os = "macos")), link(name = "vulkantf"))]
extern "C" {
    fn tensorfold_abi_version() -> u32;
    fn tensorfold_version() -> *const c_char;
    fn tensorfold_backend() -> *const c_char;
    fn tensorfold_error_text(code: i32) -> *const c_char;
    fn tensorfold_open(
        model_path: *const c_char,
        draft_path: *const c_char,
        max_context: u32,
        error: *mut *const c_char,
    ) -> *mut RawEngine;
    fn tensorfold_close(engine: *mut RawEngine);
    fn tensorfold_device_name(engine: *mut RawEngine) -> *const c_char;
    fn tensorfold_arch_name(engine: *mut RawEngine) -> *const c_char;
    fn tensorfold_has_vision(engine: *mut RawEngine) -> u8;
    fn tensorfold_generate(
        engine: *mut RawEngine,
        prompt: *const c_char,
        prompt_len: usize,
        image_paths: *const *const c_char,
        num_images: u32,
        options: *const Options,
        on_token: Option<TokenCallback>,
        user_data: *mut c_void,
        stats: *mut Stats,
    ) -> i32;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The library speaks this version of include/tensorfold.h, not `ABI_VERSION`.
    Abi(u32),
    /// A path holds a NUL byte, or on Windows is not Unicode.
    Path,
    /// The model did not open, and why.
    Open(String),
    /// `Engine::generate` failed with this code from include/tensorfold.h.
    Generate(i32, String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Abi(found) => write!(f, "the library speaks TensorFold ABI {found}, not {ABI_VERSION}"),
            Error::Path => f.write_str("a path holds a NUL byte or is not Unicode"),
            Error::Open(why) => write!(f, "could not open the model: {why}"),
            Error::Generate(code, why) => write!(f, "{why} ({code})"),
        }
    }
}

impl std::error::Error for Error {}

/// One token's id and exact bytes. The bytes may hold part of a character: see `Utf8Stream`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token<'a> {
    pub id: u32,
    pub bytes: &'a [u8],
}

struct Call<'a> {
    on_token: &'a mut dyn FnMut(Token<'_>) -> ControlFlow<()>,
    panic: Option<Box<dyn Any + Send>>,
}

/// Runs the caller's closure. A panic cannot cross the C frames, so it waits in `Call` and stops the reply.
unsafe extern "C" fn receive(user_data: *mut c_void, id: u32, utf8: *const c_char, len: usize) -> u8 {
    let call = unsafe { &mut *user_data.cast::<Call<'_>>() };
    let bytes: &[u8] = if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(utf8.cast(), len) } };
    let on_token = &mut *call.on_token;
    match catch_unwind(AssertUnwindSafe(|| on_token(Token { id, bytes }))) {
        Ok(ControlFlow::Continue(())) => 1,
        Ok(ControlFlow::Break(())) => 0,
        Err(panic) => {
            call.panic = Some(panic);
            0
        }
    }
}

/// One loaded model, freed on drop. `&mut self` keeps every call alone, as the library requires.
pub struct Engine {
    raw: NonNull<RawEngine>,
}

// The library ties an engine to no thread; it only forbids two calls at once.
unsafe impl Send for Engine {}

impl Engine {
    /// `max_context` 0 is the library's default, 8192 tokens.
    pub fn open(model: &Path, draft: Option<&Path>, max_context: u32) -> Result<Engine, Error> {
        let found = unsafe { tensorfold_abi_version() };
        if found != ABI_VERSION {
            return Err(Error::Abi(found));
        }
        let model = c_path(model)?;
        let draft = draft.map(c_path).transpose()?;
        let draft_ptr = draft.as_ref().map_or(ptr::null(), |path| path.as_ptr());
        let mut why: *const c_char = ptr::null();
        let raw = unsafe { tensorfold_open(model.as_ptr(), draft_ptr, max_context, &mut why) };
        match NonNull::new(raw) {
            Some(raw) => Ok(Engine { raw }),
            None => Err(Error::Open(text(why))),
        }
    }

    /// Writes one reply, handing each token to `on_token` on this thread until it returns `Break`.
    pub fn generate(
        &mut self,
        prompt: &[u8],
        images: &[&Path],
        options: &Options,
        mut on_token: impl FnMut(Token<'_>) -> ControlFlow<()>,
    ) -> Result<Stats, Error> {
        let paths = images.iter().map(|path| c_path(path)).collect::<Result<Vec<CString>, Error>>()?;
        let table: Vec<*const c_char> = paths.iter().map(|path| path.as_ptr()).collect();
        let mut call = Call { on_token: &mut on_token, panic: None };
        let mut stats = Stats::default();
        let code = unsafe {
            tensorfold_generate(
                self.raw.as_ptr(),
                prompt.as_ptr().cast(),
                prompt.len(),
                table.as_ptr(),
                u32::try_from(table.len()).unwrap_or(u32::MAX),
                options,
                Some(receive),
                (&mut call as *mut Call<'_>).cast(),
                &mut stats,
            )
        };
        if let Some(panic) = call.panic {
            resume_unwind(panic);
        }
        if code != 0 {
            return Err(Error::Generate(code, text(unsafe { tensorfold_error_text(code) })));
        }
        Ok(stats)
    }

    pub fn device(&self) -> String {
        text(unsafe { tensorfold_device_name(self.raw.as_ptr()) })
    }

    pub fn arch(&self) -> String {
        text(unsafe { tensorfold_arch_name(self.raw.as_ptr()) })
    }

    pub fn has_vision(&self) -> bool {
        unsafe { tensorfold_has_vision(self.raw.as_ptr()) != 0 }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { tensorfold_close(self.raw.as_ptr()) }
    }
}

/// "metal" or "vulkan".
pub fn backend() -> String {
    text(unsafe { tensorfold_backend() })
}

/// The engine library's own version.
pub fn version() -> String {
    text(unsafe { tensorfold_version() })
}

fn text(raw: *const c_char) -> String {
    if raw.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned()
}

fn c_path(path: &Path) -> Result<CString, Error> {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str());
    #[cfg(not(unix))]
    let bytes = path.to_str().ok_or(Error::Path)?.as_bytes();
    CString::new(bytes).map_err(|_| Error::Path)
}

/// Joins token bytes into text, holding a character split across tokens until its last byte arrives.
#[derive(Clone, Debug, Default)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

impl Utf8Stream {
    /// The characters these bytes complete. A byte that can never be UTF-8 becomes U+FFFD.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut done = String::new();
        while let Err(error) = std::str::from_utf8(&self.held) {
            let good = error.valid_up_to();
            done.push_str(&String::from_utf8_lossy(&self.held[..good]));
            let Some(bad) = error.error_len() else {
                self.held.drain(..good);
                return done;
            };
            done.push('\u{fffd}');
            self.held.drain(..good + bad);
        }
        done.push_str(&String::from_utf8_lossy(&self.held));
        self.held.clear();
        done
    }
}

#[cfg(test)]
mod tests;
