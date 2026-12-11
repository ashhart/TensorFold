//! The NeMo log-mel frontend alias: the one implementation lives in core/mel.zig.
const mel = @import("core").mel;

pub const Params = mel.Params;
pub const Features = mel.Features;
pub const filterbank = mel.filterbank;
pub const hann = mel.hann;
pub const frameCount = mel.frameCount;
pub const logMel = mel.logMel;
pub const normalizeRows = mel.normalizeRows;
pub const features = mel.features;
