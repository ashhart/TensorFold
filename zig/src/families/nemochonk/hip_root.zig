//! NemoChonk (Mistral 5 Nano) on HIP: the EXL3 quant's config, admission and placement (host side, no device yet).
pub const config = @import("config.zig");
pub const config_hf = @import("config_hf.zig");
pub const names = @import("hip/names.zig");
pub const admit = @import("hip/admit.zig");
pub const placement = @import("hip/placement.zig");
pub const embed = @import("hip/embed.zig");

test {
    _ = config;
    _ = config_hf;
    _ = names;
    _ = admit;
    _ = placement;
    _ = embed;
}
