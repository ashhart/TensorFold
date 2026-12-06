//! Family launchers and descriptor ABI shared by the complete-call contract's backend modules.
pub const jobs = @import("exlr8_jobs.zig");
pub const cuda = @import("cuda_exlr8.zig");
pub const modelopt = @import("modelopt.zig");
pub const metal = @import("metal/exlr8.zig");
pub const experts = @import("metal/experts.zig");
