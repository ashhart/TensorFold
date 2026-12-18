//! The opt-in FP8 attention (nemotron_decision_fp8.cu): K and V packed to e4m3 by head-wide scales, then attended.
const cuda = @import("cuda");

const smem: u32 = 65536;
/// Packed K and V bytes a row (8 key heads of 128, twice).
pub const kv_bytes_a_row = 2048;

pub const Fp8Attention = struct {
    mod: cuda.Module,
    amax: cuda.Function,
    pack: cuda.Function,
    attn: cuda.Function,

    /// The FP8 kernels, or null where this build holds no sm_120a-class image for them.
    pub fn load(d: *const cuda.Driver) !?Fp8Attention {
        if (!cuda.kernels.available or cuda.kernels.nemotron_decision_fp8.len == 0) return null;
        var mod = cuda.Module.load(d, cuda.kernels.nemotron_decision_fp8) catch return null;
        errdefer mod.unload();
        const attn = try mod.function("tf_nd8_attn");
        try attn.allowDynamicShared(smem);
        return .{ .mod = mod, .amax = try mod.function("tf_nd8_amax"), .pack = try mod.function("tf_nd8_pack"), .attn = attn };
    }

    pub fn unload(f: *Fp8Attention) void {
        f.mod.unload();
    }

    /// As Kernels.attention over the same segments; `scales` (64 bytes) and `kv` (`rows` x 2048 bytes) are scratch.
    pub fn run(f: *const Fp8Attention, s: cuda.Stream, q: u64, k: u64, v: u64, out: u64, seg: u64, tile: u64, tiles: usize, rows: usize, scales: cuda.DeviceBuffer, kv: u64, scale: f32) !void {
        if (tiles == 0) return;
        try scales.fill32(0, s.handle);
        var a: cuda.Args = .{};
        for ([_]u64{ k, v, scales.ptr }) |p| a.add(p);
        a.add(@as(i32, @intCast(rows)));
        try go(f.amax, s, @min(128, (rows + 15) / 16), 16, 0, &a);
        var b: cuda.Args = .{};
        for ([_]u64{ k, v, scales.ptr, kv }) |p| b.add(p);
        b.add(@as(i32, @intCast(rows)));
        try go(f.pack, s, (rows + 31) / 32, 16, 0, &b);
        var c: cuda.Args = .{};
        for ([_]u64{ q, kv, scales.ptr, out, seg, tile }) |p| c.add(p);
        c.add(@as(i32, @intCast(rows)));
        c.add(scale);
        try go(f.attn, s, tiles, 8, smem, &c);
    }
};

fn go(f: cuda.Function, s: cuda.Stream, x: usize, y: usize, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(x), .y = @intCast(y), .z = 1 }, .block = .{ .x = 256 }, .shared = shared }, s, a);
}
