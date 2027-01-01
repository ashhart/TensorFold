//! DFlash-2 drafter projections (BF16 cuBLASLt, fractional_q4 MMA, ModelOpt NVFP4 lane) and the target block embed.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const linear = @import("cuda_linear.zig");
const q4k = @import("cuda_q4_kernels.zig");
const q4_mod = @import("cuda_q4.zig");
const nv = @import("cuda_nvfp4.zig");
const wts_mod = @import("cuda_weights.zig");

const DeviceBuffer = cuda.DeviceBuffer;

pub const MatRef = union(enum) {
    bf16: u64,
    q4: q4_mod.Q4Mat,
    nv: cuda.qlinear.Weight,
};

/// The kernels each drafter matrix format runs on, with their scratch (Q4 split-K sums, NVFP4 lane partials).
pub const Runner = struct {
    q4_ops: *const q4k.Q4Ops,
    lin: *linear.LinearRunner,
    nv_ops: ?*const nv.Ops = null,
    splitk: u64 = 0,
    part: u64 = 0,

    pub fn run(r: *const Runner, s: cuda.Stream, x: u64, m: MatRef, out: u64, rows: u32, n: u32, k: u32, out_f32: bool) !void {
        switch (m) {
            .q4 => |qm| {
                const sp: u32 = if (n <= 8192 and k >= 16384) 8 else if (n <= 8192 and k >= 4096) 4 else 1;
                try r.q4_ops.launchGemmEx(s, x, qm.mma, qm.so, out, r.splitk, rows, n, k, out_f32, sp);
            },
            .bf16 => |ptr| try r.lin.project(s, rows, x, ptr, out, n, k, out_f32),
            .nv => |w| {
                const ops = r.nv_ops orelse return error.BuiltWithoutKernels;
                const in: cuda.qlinear.Rows = .{ .x = x, .part = r.part };
                if (out_f32) return ops.linear().decodeF32(s, w, in, out, rows);
                return ops.linear().decode(s, w, in, out, rows);
            },
        }
    }

    /// BF16 out of two projections sharing `x` and their shape: NVFP4 groups them, the other formats run each alone.
    pub fn runPair(r: *const Runner, s: cuda.Stream, x: u64, ms: [2]MatRef, outs: [2]u64, rows: u32, n: u32, k: u32) !void {
        if (ms[0] == .nv and ms[1] == .nv) {
            const ops = r.nv_ops orelse return error.BuiltWithoutKernels;
            return ops.decodeMany(s, &.{ ms[0].nv, ms[1].nv }, .{ .x = x, .part = r.part }, &outs, rows);
        }
        for (ms, outs) |m, out| try r.run(s, x, m, out, rows, n, k, false);
    }

    /// Lane partials the widest NVFP4 call needs: `rows` rows of any of `mats` (0 when none is NVFP4).
    pub fn partBytes(r: *const Runner, rows: usize, mats: []const MatRef) usize {
        const ops = r.nv_ops orelse return 0;
        var most: usize = 0;
        for (mats) |m| if (m == .nv) {
            most = @max(most, ops.partBytes(rows, m.nv));
        };
        return most;
    }
};

/// Reads drafter matrices in the checkpoint's own format through the stage that format packs with.
pub const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    buffers: *std.ArrayList(DeviceBuffer),
    bytes: *u64,
    q4: ?*q4_mod.RepackStage = null,
    nv: ?*nv.Stage = null,

    pub fn load(l: Loader, prefix: []const u8, n: usize, k: usize) !MatRef {
        if (l.q4) |st| return .{ .q4 = try st.loadMat(l.gpa, l.buffers, l.bytes, l.ck, prefix, n, k) };
        const sink: nv.Sink = .{ .gpa = l.gpa, .d = l.d, .buffers = l.buffers, .bytes = l.bytes };
        if (l.nv) |st| return .{ .nv = try st.load(sink, l.ck, prefix, n, k, .{}) };
        var nb: [256]u8 = undefined;
        const t = try l.ck.expect(try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}), .bf16, &.{ n, k });
        return .{ .bf16 = try sink.upload(t.bytes) };
    }
};

/// The draft block's input rows from the target's embedding table: row 0 the anchor token, the rest the mask token.
pub const BlockEmbed = struct {
    d: ?*const cuda.Driver = null,
    ids: u64 = 0, // u32 [block]: the anchor, copied in on the stream, then the mask token
    rows: ?cuda.embed_rows.EmbedRows = null,

    /// Fill the id row (anchor slot later) for an NVFP4 or BF16 target; a fractional_q4 target reads anchor_dev itself.
    pub fn init(d: *const cuda.Driver, target_w: *const wts_mod.Weights, ids: u64, block: u32, mask_tok: u32) !BlockEmbed {
        if (target_w.q4 != null) return .{};
        if (mask_tok >= target_w.config.vocab) return error.MissingMaskToken;
        if (target_w.nvfp4 == null and target_w.config.dtype != .bf16) return error.UnsupportedDtype;
        var host: [16]u32 = @splat(mask_tok);
        if (block > host.len) return error.UnsupportedDrafterBlock;
        try cuda.copy_source.synchronousCopy(d, ids, std.mem.sliceAsBytes(host[0..block]), std.heap.page_allocator);
        const rows: ?cuda.embed_rows.EmbedRows = if (target_w.nvfp4 == null) try cuda.embed_rows.EmbedRows.load(d) else null;
        return .{ .d = d, .ids = ids, .rows = rows };
    }

    pub fn deinit(b: *BlockEmbed) void {
        if (b.rows) |*r| r.unload();
        b.* = undefined;
    }

    pub fn run(b: *const BlockEmbed, s: cuda.Stream, r: *const Runner, target_w: *const wts_mod.Weights, anchor_dev: u64, out: u64, hidden: u32, block: u32, mask_tok: u32) !void {
        if (target_w.q4) |*qw| {
            return r.q4_ops.launchBlockEmbedRaw(s, qw.embed.packed_ptr, qw.embed.scale_ptr, qw.embed.offset_ptr, anchor_dev, out, hidden, @intCast(target_w.config.vocab), block, mask_tok);
        }
        const d = b.d orelse return error.UnsupportedDtype;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(b.ids, anchor_dev, @sizeOf(u32), s.handle), "cuMemcpyDtoDAsync");
        if (target_w.nvfp4) |*nw| {
            const ops = r.nv_ops orelse return error.BuiltWithoutKernels;
            return ops.embedRows(s, b.ids, nw.embed, out, block, hidden);
        }
        const rows = b.rows orelse return error.UnsupportedDtype;
        return rows.bf16(s, b.ids, target_w.embed_tokens, out, block, hidden);
    }
};
