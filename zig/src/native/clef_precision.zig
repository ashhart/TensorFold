//! Opt-in, single-lane Clef-2 BF16 CUDA precision mode.
//! TensorFold owns the checkpoint mappings, packed experts and joint head.
//! The CUDA module owns one record's output until the last joint-head piece drains.
const std = @import("std");
const Handle = *anyopaque;
const Create = *const fn () callconv(.c) ?Handle;
const Drop = *const fn (Handle) callconv(.c) void;
const Bind = *const fn (Handle, [*]const u8, i64, u64, [*]const usize, c_int, c_int, c_int) callconv(.c) c_int;
const Forward = *const fn (Handle, [*]const u32, i64, *u64, ?*anyopaque) callconv(.c) c_int;
const Abi = *const fn () callconv(.c) u32;

pub const Precision = struct {
    lib: std.DynLib,
    ctx: Handle,
    forward: Forward,
    drop: Drop,
    clear: Drop,
    rows: u64 = 0,

    // Bound the same allocations checked by the CUDA module. The PLE table
    // stays mapped. Dense matrices and routed experts borrow resident storage.
    const max_aux_bytes: u64 = 256 << 20;
    pub fn bytes(cap: usize) !u64 {
        if (cap == 0 or cap > 8192) return error.UnsupportedClefCapacity;
        return max_aux_bytes + (96 << 20) + cap * ((192 + 4) << 10);
    }

    pub fn init(path: []const u8, e: anytype) !Precision {
        if (!std.fs.path.isAbsolute(path)) return error.ExpectedAbsoluteClefPrecisionPath;
        const prefix = "model.language_model.";
        if (e.reader.lazy or e.c.layers != 40 or e.c.experts != 256 or e.c.hidden != 2048 or e.c.vocab != 248320) return error.UnexpectedClefModel;
        const experts = e.gpu.safetensors_moe orelse return error.NoBf16Experts;
        var lib = try std.DynLib.open(path);
        errdefer lib.close();
        const abi = lib.lookup(Abi, "clef_precision_abi") orelse return error.IncompatibleClefPrecision;
        if (abi() != 2) return error.IncompatibleClefPrecision;
        const create = lib.lookup(Create, "clef_create") orelse return error.IncompatibleClefPrecision;
        const bind = lib.lookup(Bind, "clef_bind") orelse return error.IncompatibleClefPrecision;
        const forward = lib.lookup(Forward, "clef_forward") orelse return error.IncompatibleClefPrecision;
        const drop = lib.lookup(Drop, "clef_drop") orelse return error.IncompatibleClefPrecision;
        const clear = lib.lookup(Drop, "clef_clear") orelse return error.IncompatibleClefPrecision;
        const ctx = create() orelse return error.OutOfMemory;
        errdefer drop(ctx);

        var copied: u64 = 0;
        for (e.reader.header.keys()) |name| {
            if (!std.mem.startsWith(u8, name, prefix)) continue;
            const key = name[prefix.len..];
            const t = try e.reader.get(name);
            const dtype: c_int = switch (t.dtype) {
                .bf16 => 0,
                .f32 => 1,
                .i64 => 2,
                .i32 => 3,
                else => return error.UnsupportedClefDtype,
            };
            // Small, transformed parameters need the original checkpoint values.
            // Reuse resident BF16 projections and experts without a second model.
            var location: c_int = 3;
            var ptr: u64 = @intFromPtr(t.bytes.ptr);
            if (std.mem.eql(u8, key, "embed_tokens.weight") or std.mem.indexOf(u8, key, "ngram_embedding.shard_") != null) {
                location = 0;
            } else if (std.mem.indexOf(u8, key, ".mlp.experts.")) |end| {
                const li = try std.fmt.parseInt(usize, key["layers.".len..end], 10);
                if (li >= experts.layers.len or t.rank != 3 or t.dtype != .bf16) return error.InvalidExpertWeight;
                const l = experts.layers[li];
                const b = if (std.mem.endsWith(u8, key, "gate_up_proj")) l.up else if (std.mem.endsWith(u8, key, "down_proj")) l.down else return error.InvalidExpertWeight;
                if (t.bytes.len != b.len or l.view.format != .bf16) return error.InvalidExpertWeight;
                location = 2;
                ptr = b.ptr;
            } else if (t.dtype == .bf16 and t.rank == 2 and std.mem.endsWith(u8, name, ".weight")) {
                if (e.model.weights.matrices.get(name[0 .. name.len - 7])) |mat| {
                    if (mat.params.format != .bf16 or mat.weight.len != t.bytes.len) return error.InvalidProjectionWeight;
                    location = 1;
                    ptr = mat.weight.ptr;
                }
            }
            if (t.rank == 0 or t.rank > 4 or t.bytes.len == 0) return error.InvalidPrecisionTensor;
            if (location == 3) {
                if (t.bytes.len > max_aux_bytes - copied) return error.UnexpectedClefWeightLayout;
                copied += t.bytes.len;
            }
            if (bind(ctx, key.ptr, @intCast(key.len), ptr, &t.shape, t.rank, dtype, location) != 0) return error.PrecisionBindFailed;
        }

        return .{ .ctx = ctx, .lib = lib, .forward = forward, .drop = drop, .clear = clear };
    }

    pub fn deinit(self: *Precision) void {
        self.drop(self.ctx);
        self.lib.close();
        self.* = undefined;
    }
    pub fn release(self: *Precision) void {
        self.clear(self.ctx);
        self.rows = 0;
    }
    pub fn run(self: *Precision, ids: []const u32) !void {
        if (self.rows != 0) return error.BusyClefPrecision;
        errdefer self.release();
        if (self.forward(self.ctx, ids.ptr, @intCast(ids.len), &self.rows, null) != 0 or self.rows == 0) return error.PrecisionForwardFailed;
    }
};
