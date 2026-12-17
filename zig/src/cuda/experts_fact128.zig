//! Optional 128-pair NVFP4 FACT prompt entries and their module setup.
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const prompt_layout = @import("experts_prompt_layout.zig");
const Module = @import("module.zig").Module;
const Nvfp4Experts = @import("experts.zig").Nvfp4Experts;

pub const symbols = [_][:0]const u8{ "tf_nvfp4_fact128_swiglu", "tf_nvfp4_fact128_down_f32" };
pub const row1_symbols = [_][:0]const u8{ "tf_nvfp4_sm70_row1_up", "tf_nvfp4_sm70_row1_down" };
pub const wn = [2]usize{ 4, 4 }; // WM=2, RT=4: 128 rows and 256 threads for both entries

pub const Row1 = struct {
    fns: [2]Function = .{ .{ .d = undefined, .handle = null }, .{ .d = undefined, .handle = null } },
    resident: [2]usize = .{ 0, 0 },
};

pub fn load(d: *const Driver, mod: *Module, e: *Nvfp4Experts, sms: usize) !void {
    for (symbols, &e.fact128_fns, [2]usize{ 2, 1 }, wn) |name, *f, parts, n| {
        f.* = try mod.function(name);
        try f.allowDynamicShared(prompt_layout.promptSmemWM(parts, 2, n));
    }
    var dev: abi.Device = 0;
    var major: c_int = 8;
    if (d.api.cuCtxGetDevice(&dev) == 0) _ = d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev);
    if (major < 8) {
        for (row1_symbols, &e.row1.fns, &e.row1.resident) |name, *f, *res| {
            f.* = try mod.function(name);
            res.* = @max(1, try f.occupancy(128, 0)) * sms;
        }
    }
}
