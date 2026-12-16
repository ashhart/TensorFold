//! Nanbeige4.3-3B on the Intel GPU (XPU backend): the forward, its engine, the config and inventory it reads.
pub const model = @import("xpu_model.zig");
pub const engine = @import("xpu_engine.zig");
pub const config = @import("core").nanbeige43;
/// Why an admission refused, as `config.admitStorage` fills it.
pub const Why = @import("core").quant.pack_quantized.Why;
pub const inventory = @import("inventory.zig");
test {
    _ = engine;
}
/// The config fixtures, for the XPU open's tests: the BF16 release's and the INT4 release's.
pub const fixtures = struct {
    pub const bf16 = @embedFile("config_fixture.json");
    pub const int4 = @embedFile("config_int4_fixture.json");
};
