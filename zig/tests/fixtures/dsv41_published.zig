//! Compact facts from the pinned public packs; provenance and complete input-file digests live beside the JSON.
pub const exl3_config = @embedFile("dsv41-published/exl3-config.json");
pub const fp8_config = @embedFile("dsv41-published/fp8-config.json");
pub const exl3_tensors = @embedFile("dsv41-published/exl3-tensors.json");
pub const fp8_tensors = @embedFile("dsv41-published/fp8-tensors.json");
