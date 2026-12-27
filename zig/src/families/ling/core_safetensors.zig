//! Ling's safetensors and FITQ 2.0 imports from core's shared readers.
const core = @import("core");
const st = core.safetensors;
pub const DType = st.DType;
pub const Entry = st.Entry;
pub const headerSize = st.headerSize;
pub const index = st.index;
pub const parseHeader = st.parseHeader;
pub const fitq = core.fitq;
