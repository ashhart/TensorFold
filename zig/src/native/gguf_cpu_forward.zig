//! Re-export of the core bit-exact host CPU GGUF forward engine for native serving.
const fwd = @import("core").gguf_forward;

pub const Layer = fwd.Layer;
pub const Model = fwd.Model;
pub const KvCache = fwd.KvCache;
pub const Scratch = fwd.Scratch;
pub const stepToken = fwd.stepToken;
