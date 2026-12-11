//! What a saved looped state depends on beyond the base model: depth, core range, adapter, arithmetic.
const std = @import("std");
const looped = @import("looped_config.zig");

/// The descriptor's layout; a change to its fields or their order bumps it, so an older state is not restored.
pub const version: u32 = 1;
/// The arithmetic the states were computed with (BF16 dt_bias, FP32 entry and mixer, BF16 LoRA); bump with any change.
pub const arithmetic: u32 = 1;

pub const Descriptor = struct {
    version: u32 = version,
    arithmetic: u32 = arithmetic,
    /// Loops the core runs (the state slots a request holds follow it).
    depth: u32,
    core_start: u32,
    core_end: u32,
    /// The adapter's ranks, alpha and coda span, folded: one shape with other settings differs here.
    config: u32,
    /// SHA-256 of the adapter file's bytes.
    digest: [32]u8,
};

/// The settings an adapter's tensors are shaped and scaled by, as one word.
pub fn configTag(a: looped.Adapter) u32 {
    var h = std.hash.Wyhash.init(0x6c6f6f70);
    for ([_]u64{ a.mixer_rank, a.entry_rank, a.lora_rank, a.coda_lora_rank, a.coda_lora_layers, a.t_max, @as(u32, @bitCast(a.lora_alpha)) }) |v|
        h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
    return @truncate(h.final());
}

pub fn describe(a: looped.Adapter, depth: usize, digest: [32]u8) Descriptor {
    return .{ .depth = @intCast(depth), .core_start = @intCast(a.core_start), .core_end = @intCast(a.core_end), .config = configTag(a), .digest = digest };
}

/// The descriptor's bytes in a fixed order and endianness: what a state key hashes.
pub fn bytes(d: Descriptor) [56]u8 {
    var out: [56]u8 = undefined;
    inline for (.{ d.version, d.arithmetic, d.depth, d.core_start, d.core_end, d.config }, 0..) |v, i|
        std.mem.writeInt(u32, out[i * 4 ..][0..4], v, .little);
    @memcpy(out[24..56], &d.digest[0..32].*);
    return out;
}

/// Bind `d` into a state key's hasher; a plain Qwen's key never calls this, so it is unchanged.
pub fn bind(h: anytype, d: Descriptor) void {
    h.update("looped-qwen-v1");
    h.update(&bytes(d));
}
