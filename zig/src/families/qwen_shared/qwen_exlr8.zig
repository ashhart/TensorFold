//! Shared Qwen27 EXLR8 metadata and owned mappings; backend operators stay in their family adapters.
pub const plan = @import("exlr8_plan.zig");
pub const shapes = @import("exlr8_shapes.zig");
pub const Reader = @import("exlr8_reader.zig").Reader;
pub const verifyHash = @import("exlr8_reader.zig").verifyHash;
pub const host_values = @import("exlr8_host_values.zig");
pub const ReaderFor = @import("exlr8_reader.zig").ReaderFor;
pub const verifyHash = @import("exlr8_reader.zig").verifyHash;
