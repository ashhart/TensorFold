//! Ling's linears and routed experts as stored (EXL3 trellises, or bf16) into qlinear and experts views.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");

const Quant = config.Quant;
const cuts = @import("weights_cut.zig");
const Span = cuts.Span;
const Tensor = core.checkpoint.Tensor;

/// One projection in the format its checkpoint stores: main's qlinear (bf16 lanes, EXL3), or a TFQ6 matrix.
pub const Proj = union(enum) {
    ql: cuda.qlinear.Weight,
    tfq: cuda.tfq6.DenseWeight,

    pub fn outputs(p: Proj) usize {
        return switch (p) {
            .ql => |w| w.outputs(),
            .tfq => |w| w.effN(),
        };
    }

    pub fn inputs(p: Proj) usize {
        return switch (p) {
            .ql => |w| w.inputs(),
            .tfq => |w| w.effK(),
        };
    }
};

/// Gate, up and down: the dense MLP, the shared expert, and one bf16 routed expert.
pub const Mlp = struct { gate: Proj, up: Proj, down: Proj };

/// Routed experts: the grouped kernels' layout (exl3), bf16 lane weights (no grouped bf16 kernel), or TFQ6's.
pub const Routed = union(enum) { grouped: cuda.experts.Layer, lanes: []Mlp, tfq6: cuda.tfq6.MoeLayer };

/// One upload, by the checkpoint name it came from (tests find small tensors by it).
pub const Named = struct { name: []u8, ptr: u64, len: usize };

/// Every device buffer a load made, freed together.
pub const Store = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    lanes: std.ArrayList([]Mlp) = .empty,

    pub fn deinit(s: *Store) void {
        for (s.buffers.items) |*b| b.free();
        for (s.named.items) |n| s.gpa.free(n.name);
        for (s.lanes.items) |l| s.gpa.free(l);
        s.buffers.deinit(s.gpa);
        s.named.deinit(s.gpa);
        s.lanes.deinit(s.gpa);
    }

    /// A device buffer of `len` bytes the store owns, named `name`; on failure the store holds nothing new.
    pub fn alloc(s: *Store, len: usize, name: []const u8) !u64 {
        try s.buffers.ensureUnusedCapacity(s.gpa, 1);
        try s.named.ensureUnusedCapacity(s.gpa, 1);
        const owned = try s.gpa.dupe(u8, name);
        errdefer s.gpa.free(owned);
        const b = try cuda.DeviceBuffer.alloc(s.d, @max(len, 16));
        s.buffers.appendAssumeCapacity(b);
        s.named.appendAssumeCapacity(.{ .name = owned, .ptr = b.ptr, .len = len });
        return b.ptr;
    }

    /// `bytes` uploaded into a buffer the store owns.
    pub fn keep(s: *Store, bytes: []const u8, name: []const u8) !u64 {
        const p = try s.alloc(bytes.len, name);
        try s.buffers.items[s.buffers.items.len - 1].upload(0, bytes);
        return p;
    }

    /// `parts` back to back in one buffer the store owns (an EXL3 layer's expert trellises: one allocation, not 512).
    pub fn keepAll(s: *Store, parts: []const []const u8, name: []const u8) !u64 {
        var total: usize = 0;
        for (parts) |p| total += p.len;
        const base = try s.alloc(total, name);
        const buf = &s.buffers.items[s.buffers.items.len - 1];
        var at: usize = 0;
        for (parts) |p| {
            try buf.upload(at, p);
            at += p.len;
        }
        return base;
    }

    /// deinit, or when the device may still write them (a failed drain) the host lists alone: buffers leaked.
    pub fn drop(s: *Store, settled: bool) void {
        if (!settled) s.buffers.clearRetainingCapacity();
        s.deinit();
    }

    pub fn find(s: *const Store, name: []const u8) ?Named {
        for (s.named.items) |n| if (std.mem.eql(u8, n.name, name)) return n;
        return null;
    }
};

/// Whether `s` drained: false when its synchronize fails (work queued on it may still touch memory).
pub fn drains(s: cuda.Stream) bool {
    s.synchronize() catch return false;
    return true;
}

/// A device copy of `bytes`; a failed copy frees it after a context drain, else leaks it (fromHost exits instead).
pub fn uploaded(d: *const cuda.Driver, bytes: []const u8) !cuda.DeviceBuffer {
    var b = try cuda.DeviceBuffer.alloc(d, bytes.len);
    b.upload(0, bytes) catch |e| {
        if (d.synchronize()) |_| b.free() else |_| {}
        return e;
    };
    return b;
}

/// Host bf16 from fp32: round to nearest even, NaN kept quiet.
pub fn toBf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @intCast((b >> 16) | 0x40);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

/// An e4m3fn code's value: bias 7, subnormals below exponent 1; 0x7f and 0xff are NaN.
pub fn e4m3(code: u8) f32 {
    const e: i32 = (code >> 3) & 15;
    const m: f32 = @floatFromInt(code & 7);
    const normal = (1 + m / 8) * std.math.pow(f32, 2, @floatFromInt(e - 7));
    const v = if (code & 0x7f == 0x7f) std.math.nan(f32) else if (e == 0) m / 8 * 0x1p-6 else normal;
    return if (code & 0x80 != 0) -v else v;
}

test "e4m3 codes: one, the largest normal (448), the smallest subnormal, negatives" {
    try std.testing.expectEqual(@as(f32, 1), e4m3(0x38));
    try std.testing.expectEqual(@as(f32, 448), e4m3(0x7e));
    try std.testing.expectEqual(@as(f32, 0x1p-9), e4m3(0x01));
    try std.testing.expectEqual(@as(f32, -1.5), e4m3(0xbc));
}

/// Element i of a bf16 or fp32 tensor.
pub fn value(t: Tensor, i: usize) !f32 {
    return switch (t.dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
        // EXL3 packs' plain tensors
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)))),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
        else => error.UnexpectedTensor,
    };
}

/// What reading a layer needs: the checkpoint, the config, the GPU packers, the store the uploads land in.
pub const Reader = struct {
    gpa: std.mem.Allocator,
    stream: cuda.Stream, // blocking: the packers wait for the uploads
    pack: *const cuda.modelopt.Packer,
    ck: *core.Checkpoint,
    c: *const config.Config,
    store: *Store,
    tfq: ?*@import("weights_tfq.zig").Pack = null, // a TFQ6 pack's shards: linears found there load from them
    queued: bool = false, // an upload or packer launch not yet drained
    buf: [256]u8 = undefined,

    fn name(r: *Reader, module: []const u8, tail: []const u8) ![]const u8 {
        return std.fmt.bufPrint(&r.buf, "{s}.{s}", .{ module, tail });
    }

    /// The config gives `module` format `f`; the file disagrees (dtype or shape): refused, both named.
    fn wrong(module: []const u8, f: Quant, t: Tensor, n: usize, k: usize) error{UnexpectedTensor} {
        std.log.err("{s}: the config makes it {t} [{d}, {d}], the file holds {t} {any}", .{ module, f, n, k, t.dtype, t.shape[0..t.rank] });
        return error.UnexpectedTensor;
    }

    /// Linear `module` [n, k] in the format its config gives it; a file tensor of another format or shape is refused.
    pub fn linear(r: *Reader, module: []const u8, n: usize, k: usize) !Proj {
        if (k % cuda.qmmf.group != 0) return error.UnexpectedTensor;
        if (r.tfq) |p| return try @import("weights_tfq.zig").linear(r, p, module, n, k, .{}) orelse r.bf16(module, n, k);
        return switch (r.c.format(module)) {
            .bf16 => r.bf16(module, n, k),
            .fp8_block128, .nvfp4 => error.LingFormat, // weights.load refuses these checkpoints first
            // an EXL3 pack keeps what exllamav3 left unquantized (b_proj, kv_b_proj, the head gate) as bf16 weights
            .exl3 => if (r.ck.has(try r.name(module, "trellis"))) .{ .ql = .{ .exl3 = try r.exl3Linear(module, n, k) } } else r.bf16(module, n, k),
        };
    }

    /// One EXL3 group as main's exl3_load admits it: trellis int16 [k/16][n/16][16 bits], fp16 suh [k] and svh [n].
    pub const Group = struct { trellis: Tensor, suh: Tensor, svh: Tensor, halves: u32, codebook: cuda.exl3.Codebook, n: usize };

    /// `want`: the config's declared codebook, which every group's markers must agree with (null: markers alone).
    pub fn exl3Group(ck: *core.Checkpoint, module: []const u8, n: usize, k: usize, want: ?config.Codebook) !Group {
        var b: [256]u8 = undefined;
        const t = try ck.get(try std.fmt.bufPrint(&b, "{s}.trellis", .{module}));
        const halves = if (t.rank == 3) t.shape[2] / 8 else 0;
        // exllamav3 pads a width off the 128 grid up to it (kv_a_proj_with_mqa's 576 is stored as 640)
        const np = if (n % 128 == 0) n else std.mem.alignForward(usize, n, 128);
        if (t.dtype != .i16 or t.rank != 3 or t.shape[0] != k / 16 or t.shape[1] != np / 16 or t.shape[2] % 8 != 0 or halves < 2 or halves > 16 or k % 128 != 0) return wrong(module, .exl3, t, n, k);
        var codebook: cuda.exl3.Codebook = .inst3;
        var marked = false;
        for (core.exl3_load.markers) |m| if (ck.has(try std.fmt.bufPrint(&b, "{s}.{s}", .{ module, m.name }))) {
            const v = try ck.get(try std.fmt.bufPrint(&b, "{s}.{s}", .{ module, m.name }));
            if (marked) { // exl3_load refuses such a group too
                std.log.warn("{s}: both the mcg and the mul1 codebook markers", .{module});
                return error.TwoCodebookMarkers;
            }
            marked = true;
            if (v.bytes.len != 4 or std.mem.readInt(u32, v.bytes[0..4], .little) != m.value) return wrong(module, .exl3, v, n, k);
            codebook = switch (m.codebook) {
                .inst3 => .inst3,
                .mcg => .mcg,
                .mul1 => .mul1,
            };
        };
        if (want) |w| if (!std.mem.eql(u8, @tagName(w), @tagName(codebook))) {
            std.log.warn("{s}: the config declares the {t} codebook, the markers make it {t}", .{ module, w, codebook });
            return error.CodebookDiffers;
        };
        if (halves % 2 == 1 and codebook != .mul1) return wrong(module, .exl3, t, n, k); // half steps are mul1's alone
        const suh = try ck.get(try std.fmt.bufPrint(&b, "{s}.suh", .{module}));
        const svh = try ck.get(try std.fmt.bufPrint(&b, "{s}.svh", .{module}));
        if (!suh.is(.f16, &.{k}) or !svh.is(.f16, &.{np})) return wrong(module, .exl3, suh, n, k);
        return .{ .trellis = t, .suh = suh, .svh = svh, .halves = @intCast(halves), .codebook = codebook, .n = np };
    }

    /// An n-by-k EXL3 projection, its trellis as stored (exl3.Dense reads the stored layout), on qlinear's exl3 arm.
    fn exl3Linear(r: *Reader, module: []const u8, n: usize, k: usize) !cuda.exl3.Weight {
        const g = try Reader.exl3Group(r.ck, module, n, k, r.c.codebook);
        const st = cuda.exl3.strides(k, g.n, g.halves, false);
        return .{
            .trellis = try r.store.keep(g.trellis.bytes, module),
            .suh = try r.store.keep(g.suh.bytes, try r.name(module, "suh")),
            .svh = try r.store.keep(g.svh.bytes, try r.name(module, "svh")),
            .k = @intCast(k),
            .n = @intCast(g.n), // the stored width: a padded one's extra columns are read past
            .halves = g.halves,
            .codebook = g.codebook,
            .stride_k = st.k,
            .stride_nb = st.nb,
        };
    }

    /// A temporary device copy of `bytes` for a packer, freed by the caller once settled().
    fn staged(r: *Reader, bytes: []const u8) !cuda.DeviceBuffer {
        return uploaded(r.store.d, bytes);
    }

    /// Nothing queued can still read or write memory: at once, or after a drain; false when the drain fails.
    pub fn settled(r: *Reader) bool {
        if (r.queued and !drains(r.stream)) return false;
        r.queued = false;
        return true;
    }

    fn drain(r: *Reader) !void {
        try r.stream.synchronize();
        r.queued = false;
    }

    fn bf16(r: *Reader, module: []const u8, n: usize, k: usize) !Proj {
        var wide: std.ArrayList(u8) = .empty;
        defer wide.deinit(r.gpa);
        const t = try r.plainWeight(module, n, k, &wide);
        // an EXL3 pack stores what it left unquantized as fp16: rounded to bf16 here, the lanes' plain format
        if (r.c.quant == .exl3 and t.is(.f16, &.{ n, k })) {
            var host: std.ArrayList(u8) = .empty;
            defer host.deinit(r.gpa);
            try append(r.gpa, &host, t, .bf16);
            var u = t;
            u.dtype = .bf16;
            u.bytes = host.items;
            return r.bf16Of(module, u, n, k);
        }
        if (!t.is(.bf16, &.{ n, k })) return wrong(module, .bf16, t, n, k);
        return r.bf16Of(module, t, n, k);
    }

    /// `module`'s plain weight; an FP8 one, such as the MTP layer's g_proj in TFQ6 packs, is widened to bf16.
    pub fn plainWeight(r: *Reader, module: []const u8, n: usize, k: usize, host: *std.ArrayList(u8)) !Tensor {
        var t = try r.ck.get(try r.name(module, "weight"));
        if (!t.is(.f8_e4m3, &.{ n, k })) return t;
        const s = try r.ck.get(try r.name(module, "weight_scale_inv"));
        const kb = (k + 127) / 128;
        if (s.dtype != .f32 or s.numel() != (n + 127) / 128 * kb) return wrong(module, .fp8_block128, s, n, k);
        try host.ensureTotalCapacity(r.gpa, n * k * 2);
        for (0..n) |i| for (0..k) |j| {
            const v = e4m3(t.bytes[i * k + j]) * try value(s, i / 128 * kb + j / 128);
            host.appendSliceAssumeCapacity(std.mem.asBytes(&toBf16(v)));
        };
        t.dtype = .bf16;
        t.bytes = host.items;
        return t;
    }

    pub fn bf16Of(r: *Reader, module: []const u8, t: Tensor, n: usize, k: usize) !Proj {
        var src = try r.staged(t.bytes);
        defer if (r.settled()) src.free(); // else leaked: a packer may still read it
        const out = try r.store.alloc(cuda.modelopt.padded(n) * k * 2, module);
        r.queued = true;
        try r.pack.bf16Lane(r.stream, src.ptr, out, n, k);
        try r.drain();
        return .{ .ql = .{ .bf16 = cuda.modelopt.bf16Weight(out, n, k) } };
    }

    /// Gate, up [width, dims] and down [dims, width] under `prefix` (`prefix`gate_proj and so on).
    pub fn mlp(r: *Reader, prefix: []const u8, width: usize, dims: usize) !Mlp {
        var m: [3]Proj = undefined;
        inline for (.{ "gate_proj", "up_proj", "down_proj" }, 0..) |p, j| {
            var b: [192]u8 = undefined;
            const module = try std.fmt.bufPrint(&b, "{s}{s}", .{ prefix, p });
            m[j] = if (j < 2) try r.linear(module, width, dims) else try r.linear(module, dims, width);
        }
        return .{ .gate = m[0], .up = m[1], .down = m[2] };
    }

    /// Small tensor `tensor` (bf16 or fp32, `numel` long) as `to`, uploaded under its own name.
    pub fn small(r: *Reader, tensor: []const u8, numel: usize, to: core.checkpoint.DType) !u64 {
        const t = try r.ck.get(tensor);
        if (t.numel() != numel or (t.dtype != .bf16 and t.dtype != .f32 and !(t.dtype == .f16 and r.c.quant == .exl3))) {
            std.log.err("{s}: {t} {any}, expected {d} bf16 or fp32 values (fp16 in an EXL3 pack)", .{ tensor, t.dtype, t.shape[0..t.rank], numel });
            return error.UnexpectedTensor;
        }
        var host: std.ArrayList(u8) = .empty;
        defer host.deinit(r.gpa);
        try append(r.gpa, &host, t, to);
        return r.store.keep(host.items, tensor);
    }

    /// The three short-conv weights [n, 1, taps] as one fp32 [3n][taps]: KDA's q|k|v channels (`s` of each).
    pub fn convs(r: *Reader, prefix: []const u8, n: usize, out_name: []const u8, s: ?cuts.Span) !u64 {
        var host: std.ArrayList(u8) = .empty;
        defer host.deinit(r.gpa);
        inline for (.{ "q", "k", "v" }) |x| {
            var b: [192]u8 = undefined;
            const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}" ++ x ++ "_conv1d.weight", .{prefix}));
            if (!t.is(t.dtype, &.{ n, 1, r.c.conv }) or (t.dtype != .bf16 and t.dtype != .f32)) {
                std.log.err("{s}" ++ x ++ "_conv1d: {t} {any}, expected [{d}, 1, {d}]", .{ prefix, t.dtype, t.shape[0..t.rank], n, r.c.conv });
                return error.UnexpectedTensor;
            }
            var u = t;
            if (s) |sp| {
                const row = t.bytes.len / n;
                u.bytes = t.bytes[sp.lo * row .. sp.hi * row];
                u.shape[0] = sp.len();
            }
            try append(r.gpa, &host, u, .f32);
        }
        return r.store.keep(host.items, out_name);
    }

    /// Layer i's routed experts 0..count [width, dims], one format; `cut`: a TP rank's span of the width (EXL3 only).
    pub fn experts(r: *Reader, i: u32, count: usize, width: usize, dims: usize, limit: f32, cut: ?Span) !Routed {
        const names = @import("names.zig");
        if (r.tfq) |p| return .{ .tfq6 = try @import("weights_tfq.zig").experts(r, p, i, count, width, dims, cut) };
        var b: [192]u8 = undefined;
        const f = r.c.format(try names.moduleName(&b, i, .expert_gate, 0));
        for (0..count) |e| for ([_]names.Role{ .expert_gate, .expert_up, .expert_down }) |role| {
            const g = r.c.format(try names.moduleName(&b, i, role, @intCast(e)));
            if (g != f) {
                std.log.err("{s} is {t}, expert 0's gate {t}: the grouped kernels take one format a layer", .{ try names.moduleName(&b, i, role, @intCast(e)), g, f });
                return error.MixedExperts;
            }
        };
        var prefix: [96]u8 = undefined;
        if (cut != null and f != .exl3) return error.TpFormat;
        switch (f) {
            .bf16 => {
                const lanes = try r.gpa.alloc(Mlp, count);
                errdefer r.gpa.free(lanes);
                for (lanes, 0..) |*m, e| m.* = try r.mlp(try std.fmt.bufPrint(&prefix, "model.layers.{d}.mlp.experts.{d}.", .{ i, e }), width, dims);
                try r.store.lanes.append(r.gpa, lanes);
                return .{ .lanes = lanes };
            },
            .fp8_block128, .nvfp4 => return error.LingFormat,
            .exl3 => return .{ .grouped = try r.exl3Experts(i, count, width, dims, limit, cut) },
        }
    }

    /// experts.Layer's exl3 form (main's exl3_grouped): trellises as stored, pointers and half-bit widths per expert.
    fn exl3Experts(r: *Reader, i: u32, count: usize, ni: usize, d: usize, limit: f32, cut: ?Span) !cuda.experts.Layer {
        const w = if (cut) |s| s.len() else ni; // a rank's width: gate and up by tile columns, down by tile rows
        var arena = std.heap.ArenaAllocator.init(r.gpa);
        defer arena.deinit();
        var tables: [3]struct { ptrs: u64, k2: u64, suh: u64, svh: u64 } = undefined;
        var codebook: ?cuda.exl3.Codebook = null;
        var b: [192]u8 = undefined;
        var lb: [96]u8 = undefined;
        inline for (.{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, m| {
            const n = if (m < 2) ni else d;
            const k = if (m < 2) d else ni;
            const ptrs = try r.gpa.alloc(u64, count);
            defer r.gpa.free(ptrs);
            const k2 = try r.gpa.alloc(i32, count);
            defer r.gpa.free(k2);
            var su: std.ArrayList(u8) = .empty;
            defer su.deinit(r.gpa);
            var sv: std.ArrayList(u8) = .empty;
            defer sv.deinit(r.gpa);
            const parts = try r.gpa.alloc([]const u8, count);
            defer r.gpa.free(parts);
            var at: usize = 0;
            for (0..count) |e| {
                const g = try Reader.exl3Group(r.ck, try expertModule(&b, i, e, proj), n, k, r.c.codebook);
                if (codebook) |c| (if (c != g.codebook) return error.MixedExperts) else codebook = g.codebook;
                parts[e] = if (cut) |s| try cuts.expertTrellis(arena.allocator(), g, k, m < 2, s) else g.trellis.bytes;
                ptrs[e] = at; // offsets until the one upload below
                at += parts[e].len;
                k2[e] = @intCast(g.halves);
                try su.appendSlice(r.gpa, if (cut != null and m == 2) g.suh.bytes[cut.?.lo * 2 .. cut.?.hi * 2] else g.suh.bytes);
                try sv.appendSlice(r.gpa, if (cut != null and m < 2) g.svh.bytes[cut.?.lo * 2 .. cut.?.hi * 2] else g.svh.bytes);
            }
            const base = try r.store.keepAll(parts, try label(&lb, i, proj ++ ".trellis"));
            for (ptrs) |*p| p.* += base;
            tables[m] = .{
                .ptrs = try r.store.keep(std.mem.sliceAsBytes(ptrs), try label(&lb, i, proj ++ ".trellis_ptrs")),
                .k2 = try r.store.keep(std.mem.sliceAsBytes(k2), try label(&lb, i, proj ++ ".k2")),
                .suh = try r.store.keep(su.items, try label(&lb, i, proj ++ ".suh")),
                .svh = try r.store.keep(sv.items, try label(&lb, i, proj ++ ".svh")),
            };
            r.ck.release(); // each projection's pages dropped: the GPU shares this memory
        }
        const lay: cuda.exl3_experts.Layer = .{
            .gate = tables[0].ptrs,
            .up = tables[1].ptrs,
            .down = tables[2].ptrs,
            .gate_k2 = tables[0].k2,
            .up_k2 = tables[1].k2,
            .down_k2 = tables[2].k2,
            .suh_g = tables[0].suh,
            .suh_u = tables[1].suh,
            .svh_g = tables[0].svh,
            .svh_u = tables[1].svh,
            .suh_d = tables[2].suh,
            .svh_d = tables[2].svh,
            .experts = count,
            .dims = d,
            .width = w,
            .codebook = codebook orelse return error.UnexpectedTensor,
            .limit = limit,
            .act_mode = 1, // fp32 silu(g) * u, nearest exllamav3's fp16 intermediate
        };
        // after: Ling's order, min(silu(g), L) * clip(u, -L, L), on the shared finish's twin (plan_finish_after)
        return .{ .format = .exl3, .exl3 = lay, .up = 0, .down = 0, .width = w, .dims = d, .experts = count, .limit = limit, .after = true };
    }

    fn expertModule(b: []u8, i: u32, e: usize, comptime proj: []const u8) ![]const u8 {
        return std.fmt.bufPrint(b, "model.layers.{d}.mlp.experts.{d}." ++ proj, .{ i, e });
    }

    fn label(b: []u8, i: u32, what: []const u8) ![]const u8 {
        return std.fmt.bufPrint(b, "model.layers.{d}.mlp.experts.{s}", .{ i, what });
    }
};

/// `t`'s elements appended to `host` as bf16 or fp32 (bf16 from fp32 rounds to nearest even).
pub fn append(gpa: std.mem.Allocator, host: *std.ArrayList(u8), t: Tensor, to: core.checkpoint.DType) !void {
    if (t.dtype == to) return host.appendSlice(gpa, t.bytes);
    for (0..t.numel()) |i| {
        const v = try value(t, i);
        switch (to) {
            .f32 => try host.appendSlice(gpa, std.mem.asBytes(&v)),
            .bf16 => try host.appendSlice(gpa, std.mem.asBytes(&toBf16(v))),
            else => return error.UnexpectedTensor,
        }
    }
}
