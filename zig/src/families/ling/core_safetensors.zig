//! Ling's safetensors imports from core's shared reader.
const st = @import("core").safetensors;
pub const DType = st.DType;
pub const Entry = st.Entry;
pub const headerSize = st.headerSize;
pub const index = st.index;
pub const parseHeader = st.parseHeader;
