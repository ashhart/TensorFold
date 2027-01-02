//! Core bridge: safetensors, the file-cache bypass and the paced reads.
const core = @import("core");
pub const safetensors = core.safetensors;
pub const file_cache = core.checkpoint_file_cache;
pub const paced_read = @import("engine_api").paced_read;
