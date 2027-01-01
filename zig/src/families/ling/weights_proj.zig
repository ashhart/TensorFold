//! Ling's linears and routed experts as stored (EXL3 trellises, or bf16) into qlinear and experts views.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");

const Quant = config.Quant;
const cuts = @import("weights_cut.zig");
const cuda_fitq2 = @import("cuda_fitq2.zig");
const Span = cuts.Span;
const Tensor = core.checkpoint.Tensor;

/// One projection in the format its checkpoint stores: a lane matmul view (bf16) or main's EXL3 arm.
pub const Proj = cuda.qlinear.Weight;

/// Gate, up and down: the dense MLP, the shared expert, and one bf16 routed expert (gate_up optional fused).
pub const Mlp = struct { gate: Proj, up: Proj, down: Proj, gate_up: ?Proj = null };

/// Routed experts: grouped kernels (exl3/fp8), bf16 lanes, or FITQ 2.0 expert-partitioned kernels.
pub const Routed = union(enum) { grouped: cuda.experts.Layer, lanes: []Mlp, fitq2: cuda_fitq2.Layer };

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

    /// Pack `parts` contiguously in one store-owned buffer (EXL3 expert trellises: one alloc, not 512).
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
    queued: bool = false, // an upload or packer launch not yet drained
    buf: [256]u8 = undefined,

    fn name(r: *Reader, module: []const u8, tail: []const u8) ![]const u8 {
        return std.fmt.bufPrint(&r.buf, "{s}.{s}", .{ module, tail });
    }

    /// The config gives `module` format `f`; the file disagrees (dtype or shape): refused, both named.
    fn wrong(module: []const u8, f: Quant, t: Tensor, n: usize, k: usize) error{UnexpectedTensor} {
        if (!@import("builtin").is_test) std.log.err("{s}: the config makes it {t} [{d}, {d}], the file holds {t} {any}", .{ module, f, n, k, t.dtype, t.shape[0..t.rank] });
        return error.UnexpectedTensor;
    }

    /// Load linear `module` [n, k] in its configured format; mismatched tensor format or shape is refused.
    pub fn linear(r: *Reader, module: []const u8, n: usize, k: usize) !Proj {
        if (k % cuda.qmmf.group != 0) return error.UnexpectedTensor;
        return switch (r.c.format(module)) {
            .bf16 => r.bf16(module, n, k),
            .fp8_block128, .fitq2 => if (r.ck.has(try r.name(module, "weight_scale_inv"))) r.fp8Linear(module, n, k) else r.bf16(module, n, k),
            .nvfp4 => error.LingFormat,
            // EXL3 packs keep unquantized tensors (b_proj, kv_b_proj, head gate) as bf16 or fp8 weights
            .exl3 => if (r.ck.has(try r.name(module, "trellis")))
                .{ .exl3 = try r.exl3Linear(module, n, k) }
            else if (r.ck.has(try r.name(module, "weight_scale_inv")))
                r.fp8Linear(module, n, k)
            else
                r.bf16(module, n, k),
        };
    }

    /// Block-128 FP8 E4M3 linear [n, k]: codes repacked on GPU via fp8Lane, block scales tiled for qmmf.
    pub fn fp8Linear(r: *Reader, module: []const u8, n: usize, k: usize) !Proj {
        const w = try r.ck.get(try r.name(module, "weight"));
        if (!w.is(.f8_e4m3, &.{ n, k })) return wrong(module, .fp8_block128, w, n, k);
        const nb = (n + cuda.fp8.block - 1) / cuda.fp8.block;
        const kb = (k + cuda.fp8.block - 1) / cuda.fp8.block;
        const s = try r.ck.get(try r.name(module, "weight_scale_inv"));
        if (!s.is(.f32, &.{ nb, kb })) return wrong(module, .fp8_block128, s, nb, kb);
        const inv = try r.gpa.alloc(f32, nb * kb);
        defer r.gpa.free(inv);
        @memcpy(std.mem.sliceAsBytes(inv), s.bytes);
        return r.fp8Of(module, w.bytes, inv, n, k, 0, 0, n, k);
    }

    /// Pack a [n, k] slice (at origin row0, k0 of [rows, cols]) of FP8 E4M3 codes and block-128 scales.
    pub fn fp8Of(r: *Reader, module: []const u8, w_bytes: []const u8, scale_inv: []const f32, rows: usize, cols: usize, row0: usize, k0: usize, n: usize, k: usize) !Proj {
        if (w_bytes.len != n * k or k % cuda.fp8.group != 0 or k0 % cuda.fp8.group != 0) return error.UnexpectedTensor;
        var src = try r.staged(w_bytes);
        defer if (r.settled()) src.free();
        const out_codes = try r.store.alloc(cuda.fp8.padded(n) * k, module);
        r.queued = true;
        try r.pack.fp8Lane(r.stream, src.ptr, out_codes, n, k);
        try r.drain();
        const scales = try r.gpa.alloc(f32, cuda.fp8.padded(n) * (k / cuda.fp8.group));
        defer r.gpa.free(scales);
        cuda.fp8.packScalesAt(scales, scale_inv, rows, cols, row0, k0, n, k);
        const out_scales = try r.store.keep(std.mem.sliceAsBytes(scales), try r.name(module, "weight_scale_inv"));
        return .{ .fp8g = cuda.fp8.weight(out_codes, out_scales, n, k) };
    }

    /// One EXL3 group as exl3_load admits it: trellis int16 [k/16][n/16][16 bits], fp16 suh [k], svh [n].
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
        if (halves % 2 == 1 and codebook != .mul1 and !(codebook == .mcg and halves == 5))
            return wrong(module, .exl3, t, n, k); // CUDA linear kernels carry mul1 half steps plus 2.5-bit mcg
        const suh = try ck.get(try std.fmt.bufPrint(&b, "{s}.suh", .{module}));
        const svh = try ck.get(try std.fmt.bufPrint(&b, "{s}.svh", .{module}));
        if (!suh.is(.f16, &.{k}) or !svh.is(.f16, &.{np})) return wrong(module, .exl3, suh, n, k);
        return .{ .trellis = t, .suh = suh, .svh = svh, .halves = @intCast(halves), .codebook = codebook, .n = np };
    }

    /// n-by-k EXL3 projection with stored trellis (exl3.Dense reads it) on qlinear's exl3 arm.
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
        const t = try r.ck.get(try r.name(module, "weight"));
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

    pub fn bf16Of(r: *Reader, module: []const u8, t: Tensor, n: usize, k: usize) !Proj {
        var src = try r.staged(t.bytes);
        defer if (r.settled()) src.free(); // else leaked: a packer may still read it
        const out = try r.store.alloc(cuda.modelopt.padded(n) * k * 2, module);
        r.queued = true;
        try r.pack.bf16Lane(r.stream, src.ptr, out, n, k);
        try r.drain();
        return .{ .bf16 = cuda.modelopt.bf16Weight(out, n, k) };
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

    /// The three short-conv weights [n, 1, taps] as one fp32 [3n][taps]: #804 KDA's q|k|v channels.
    pub fn convs(r: *Reader, prefix: []const u8, n: usize, out_name: []const u8) !u64 {
        var host: std.ArrayList(u8) = .empty;
        defer host.deinit(r.gpa);
        inline for (.{ "q", "k", "v" }) |x| {
            var b: [192]u8 = undefined;
            const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}" ++ x ++ "_conv1d.weight", .{prefix}));
            if (!t.is(t.dtype, &.{ n, 1, r.c.conv }) or (t.dtype != .bf16 and t.dtype != .f32)) {
                std.log.err("{s}" ++ x ++ "_conv1d: {t} {any}, expected [{d}, 1, {d}]", .{ prefix, t.dtype, t.shape[0..t.rank], n, r.c.conv });
                return error.UnexpectedTensor;
            }
            try append(r.gpa, &host, t, .f32);
        }
        return r.store.keep(host.items, out_name);
    }

    /// LLaDA3 right-side BiKDA conv weights [n, 1, 3] as one fp32 [3n][3]: q|k|v channels.
    pub fn convsRight(r: *Reader, prefix: []const u8, n: usize, out_name: []const u8) !u64 {
        var host: std.ArrayList(u8) = .empty;
        defer host.deinit(r.gpa);
        inline for (.{ "q", "k", "v" }) |x| {
            var b: [192]u8 = undefined;
            const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}" ++ x ++ "_conv1d_right.weight", .{prefix}));
            if (!t.is(t.dtype, &.{ n, 1, 3 }) or (t.dtype != .bf16 and t.dtype != .f32)) {
                std.log.err("{s}" ++ x ++ "_conv1d_right: {t} {any}, expected [{d}, 1, 3]", .{ prefix, t.dtype, t.shape[0..t.rank], n });
                return error.UnexpectedTensor;
            }
            try append(r.gpa, &host, t, .f32);
        }
        return r.store.keep(host.items, out_name);
    }

    /// Layer i routed experts 0..count [width, dims], one format; `cut` is TP rank width span (null for EP).
    pub fn experts(r: *Reader, i: u32, count: usize, width: usize, dims: usize, limit: f32, cut: ?Span, rank: u32, world: u32) !Routed {
        if (r.c.quant == .fitq2 and r.ck.fitq != null) {
            return .{ .fitq2 = try cuda_fitq2.loadLayer(r, i, count, width, dims, limit, rank, world) };
        }
        const ep = cuts.epRouted(r.c.*, world);
        if (ep and (count == 0 or count % world != 0)) return error.TpShape;
        const local_e = if (ep) count / world else count;
        const e_lo = if (ep) @as(usize, rank) * local_e else 0;
        const eff_cut: ?Span = if (ep) null else cut;
        const names = @import("names.zig");
        var b: [192]u8 = undefined;
        var pb: [224]u8 = undefined;
        const detect = struct {
            fn of(rd: *Reader, m: []const u8, p: *[224]u8) !Quant {
                if (rd.ck.has(try std.fmt.bufPrint(p, "{s}.trellis", .{m}))) return .exl3;
                if (rd.ck.has(try std.fmt.bufPrint(p, "{s}.weight_scale_inv", .{m}))) return .fp8_block128;
                return .bf16;
            }
        }.of;
        const f = try detect(r, try names.moduleName(&b, i, .expert_gate, @intCast(e_lo)), &pb);
        for (0..local_e) |el| for ([_]names.Role{ .expert_gate, .expert_up, .expert_down }) |role| {
            const mod = try names.moduleName(&b, i, role, @intCast(e_lo + el));
            const g = try detect(r, mod, &pb);
            if (g != f) {
                std.log.err("{s} is {t}, expert {d}'s gate {t}: the grouped kernels take one format a layer", .{ mod, g, e_lo, f });
                return error.MixedExperts;
            }
        };
        var prefix: [96]u8 = undefined;
        switch (f) {
            .bf16 => {
                const lanes = try r.gpa.alloc(Mlp, local_e);
                errdefer r.gpa.free(lanes);
                for (lanes, 0..) |*m, el| {
                    const pfx = try std.fmt.bufPrint(&prefix, "model.layers.{d}.mlp.experts.{d}.", .{ i, e_lo + el });
                    if (eff_cut) |s| {
                        var nb: [192]u8 = undefined;
                        m.* = .{
                            .gate = try cuts.linear(r, try std.fmt.bufPrint(&nb, "{s}gate_proj", .{pfx}), width, dims, .{ .out = &.{s} }),
                            .up = try cuts.linear(r, try std.fmt.bufPrint(&nb, "{s}up_proj", .{pfx}), width, dims, .{ .out = &.{s} }),
                            .down = try cuts.linear(r, try std.fmt.bufPrint(&nb, "{s}down_proj", .{pfx}), dims, width, .{ .in = s }),
                        };
                    } else m.* = try r.mlp(pfx, width, dims);
                }
                try r.store.lanes.append(r.gpa, lanes);
                return .{ .lanes = lanes };
            },
            .fp8_block128 => return .{ .grouped = try r.fp8Experts(i, e_lo, local_e, width, dims, limit, eff_cut) },
            .nvfp4, .fitq2 => return error.LingFormat,
            .exl3 => return .{ .grouped = try r.exl3Experts(i, e_lo, local_e, width, dims, limit, eff_cut) },
        }
    }

    /// experts.Layer fp8g form (Fp8Experts): block-128 E4M3 gate/up paired and down packed per local expert.
    fn fp8Experts(r: *Reader, i: u32, e_lo: usize, count: usize, ni: usize, d: usize, limit: f32, cut: ?Span) !cuda.experts.Layer {
        // Fp8Experts clamps g before silu; in bf16 this is bit-identical to clamp-after for limit == 0 or >= 8.
        if (limit > 0 and limit < 8.0) return error.OptionNotBuilt;
        const w = if (cut) |s| s.len() else ni;
        if (w == 0 or w % 128 != 0 or d % 128 != 0 or ni % 128 != 0) return error.UnexpectedTensor;
        if (cut) |s| if (s.lo % 128 != 0 or s.hi % 128 != 0 or s.hi > ni) return error.TpCut;
        const nb_ni = ni / 128;
        const nb_w = w / 128;
        const nb_d = d / 128;
        const lo_blk = if (cut) |s| s.lo / 128 else 0;
        const up_expert_bytes = 2 * w * d;
        const dn_expert_bytes = d * w;
        var lb: [96]u8 = undefined;
        const up_ptr = try r.store.alloc(count * up_expert_bytes, try label(&lb, i, "up.fp8"));
        const up_buf = &r.store.buffers.items[r.store.buffers.items.len - 1];
        const up_scales = try r.gpa.alloc(f32, count * 2 * nb_w * nb_d);
        defer r.gpa.free(up_scales);
        const up_pack = try r.gpa.alloc(u32, up_expert_bytes / 4);
        defer r.gpa.free(up_pack);
        const g_tmp = try r.gpa.alloc(u8, w * d);
        defer r.gpa.free(g_tmp);
        const u_tmp = try r.gpa.alloc(u8, w * d);
        defer r.gpa.free(u_tmp);
        var b: [192]u8 = undefined;
        var sb: [224]u8 = undefined;
        for (0..count) |e| {
            const gm = try expertModule(&b, i, e_lo + e, "gate_proj");
            const gw = try r.ck.get(try std.fmt.bufPrint(&sb, "{s}.weight", .{gm}));
            const gs = try r.ck.get(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{gm}));
            if (!gw.is(.f8_e4m3, &.{ ni, d }) or !gs.is(.f32, &.{ nb_ni, nb_d })) return wrong(gm, .fp8_block128, gw, ni, d);
            const um = try expertModule(&b, i, e_lo + e, "up_proj");
            const uw = try r.ck.get(try std.fmt.bufPrint(&sb, "{s}.weight", .{um}));
            const us = try r.ck.get(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{um}));
            if (!uw.is(.f8_e4m3, &.{ ni, d }) or !us.is(.f32, &.{ nb_ni, nb_d })) return wrong(um, .fp8_block128, uw, ni, d);
            const row_off = if (cut) |s| s.lo * d else 0;
            @memcpy(g_tmp, gw.bytes[row_off..][0 .. w * d]);
            @memcpy(u_tmp, uw.bytes[row_off..][0 .. w * d]);
            try cuda.experts.Fp8Experts.packGateUp(r.gpa, up_pack, g_tmp, u_tmp, w, d);
            try up_buf.upload(e * up_expert_bytes, std.mem.sliceAsBytes(up_pack));
            const sc_off = lo_blk * nb_d * 4;
            const sc_bytes = nb_w * nb_d * 4;
            @memcpy(std.mem.sliceAsBytes(up_scales[(e * 2) * nb_w * nb_d ..][0 .. nb_w * nb_d]), gs.bytes[sc_off..][0..sc_bytes]);
            @memcpy(std.mem.sliceAsBytes(up_scales[(e * 2 + 1) * nb_w * nb_d ..][0 .. nb_w * nb_d]), us.bytes[sc_off..][0..sc_bytes]);
            if ((e + 1) % 32 == 0) r.ck.release();
        }
        r.ck.release();
        const up_sc_ptr = try r.store.keep(std.mem.sliceAsBytes(up_scales), try label(&lb, i, "up.scale"));

        const dn_ptr = try r.store.alloc(count * dn_expert_bytes, try label(&lb, i, "down.fp8"));
        const dn_buf = &r.store.buffers.items[r.store.buffers.items.len - 1];
        const dn_scales = try r.gpa.alloc(f32, count * nb_d * nb_w);
        defer r.gpa.free(dn_scales);
        const dn_pack = try r.gpa.alloc(u32, dn_expert_bytes / 4);
        defer r.gpa.free(dn_pack);
        const d_tmp = try r.gpa.alloc(u8, d * w);
        defer r.gpa.free(d_tmp);
        for (0..count) |e| {
            const dm = try expertModule(&b, i, e_lo + e, "down_proj");
            const dw = try r.ck.get(try std.fmt.bufPrint(&sb, "{s}.weight", .{dm}));
            const ds = try r.ck.get(try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{dm}));
            if (!dw.is(.f8_e4m3, &.{ d, ni }) or !ds.is(.f32, &.{ nb_d, nb_ni })) return wrong(dm, .fp8_block128, dw, d, ni);
            if (cut) |s| {
                for (0..d) |row| @memcpy(d_tmp[row * w ..][0..w], dw.bytes[row * ni + s.lo ..][0..w]);
                for (0..nb_d) |rb| {
                    const dst = dn_scales[(e * nb_d + rb) * nb_w ..][0..nb_w];
                    const src = ds.bytes[(rb * nb_ni + lo_blk) * 4 ..][0 .. nb_w * 4];
                    @memcpy(std.mem.sliceAsBytes(dst), src);
                }
            } else {
                @memcpy(d_tmp, dw.bytes);
                @memcpy(std.mem.sliceAsBytes(dn_scales[e * nb_d * nb_w ..][0 .. nb_d * nb_w]), ds.bytes);
            }
            cuda.experts.Fp8Experts.packOne(dn_pack, d_tmp, d, w);
            try dn_buf.upload(e * dn_expert_bytes, std.mem.sliceAsBytes(dn_pack));
            if ((e + 1) % 32 == 0) r.ck.release();
        }
        r.ck.release();
        const dn_sc_ptr = try r.store.keep(std.mem.sliceAsBytes(dn_scales), try label(&lb, i, "down.scale"));
        return .{ .format = .fp8g, .up = up_ptr, .down = dn_ptr, .up_scale = up_sc_ptr, .down_scale = dn_sc_ptr, .width = w, .dims = d, .experts = count, .limit = limit, .after = false };
    }

    /// experts.Layer exl3 form (exl3_grouped): stored trellises, pointers, and half-bit widths per local expert.
    fn exl3Experts(r: *Reader, i: u32, e_lo: usize, count: usize, ni: usize, d: usize, limit: f32, cut: ?Span) !cuda.experts.Layer {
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
                const g = try Reader.exl3Group(r.ck, try expertModule(&b, i, e_lo + e, proj), n, k, r.c.codebook);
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
