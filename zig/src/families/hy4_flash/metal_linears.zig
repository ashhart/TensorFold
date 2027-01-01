//! Hy4-flash's dense projection kernels: the tensor units' lane projections by shape, and the row kernels.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const affine = @import("../../core/row_projection.zig");
const cfg = @import("config.zig");
const mla_gpu = @import("mla_metal.zig");
const shape_ = @import("mla_weights.zig");
const gpu_qkv = @import("metal_tensor_qkv.zig");
const lane = @import("../../core/lane_projection.zig");
const ranks = @import("rank_weights.zig");
const bf16 = @import("metal_bf16.zig");
const trellis = @import("metal_exl3_linears.zig");
const Ref = mla_gpu.Ref;

pub const Buffers = struct {
    a: std.mem.Allocator,
    d: mtl.Device,
    list: std.ArrayList(mtl.Buffer) = .empty,

    pub fn alloc(self: *Buffers, bytes: usize) !mtl.Buffer {
        const b = try self.d.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try self.list.append(self.a, b);
        return b;
    }

    pub fn upload(self: *Buffers, bytes: []const u8) !mtl.Buffer {
        const b = try self.alloc(bytes.len);
        @memcpy(b.slice(u8, bytes.len), bytes);
        return b;
    }

    pub fn clear(self: *Buffers) void {
        for (self.list.items) |b| b.deinit();
        self.list.deinit(self.a);
    }

    pub fn matrix(self: *Buffers, w: core.quant.mlx.Host) !affine.Weights {
        const view: affine.Weights = .{
            .w = try self.upload(w.words.bytes),
            .scales = try self.upload(w.scales.bytes),
            .biases = try self.upload(w.biases.bytes),
            .n = w.words.shape[0],
            .k = w.scales.shape[1] * w.group,
            .bits = w.bits,
            .group = w.group,
        };
        try view.validate();
        return view;
    }

    pub fn bf16Matrix(self: *Buffers, t: core.checkpoint_host.Tensor) !bf16.Matrix {
        if (t.dtype != .bf16 or t.rank != 2) return error.BadHy4Bf16Shape;
        return .{ .w = try self.upload(t.bytes), .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]) };
    }

    /// A dense projection's weights: BF16, EXL3, core row kernels, or packed for the tensor units' lane projection.
    pub fn linear(self: *Buffers, m: ranks.Matrix, tensors: bool) !Linear {
        const w = switch (m) {
            .bf16 => |t| return .{ .bf16 = try self.bf16Matrix(t) },
            .exl3 => |t| return .{ .exl3 = try trellis.Matrix.upload(self, t) },
            .affine => |a| a,
        };
        const n: u32 = @intCast(w.words.shape[0]);
        const k: u32 = @intCast(w.scales.shape[1] * w.group);
        if (tensors and n % 32 == 0 and w.group == 64 and (w.bits == 4 or w.bits == 6 or w.bits == 8)) {
            const packed_ = try gpu_qkv.Packed.upload(self, &.{w}, gpu_qkv.denseLayout(w.bits, n, k));
            return .{ .tensor = .{ .w = packed_.w, .sb = packed_.sb, .n = n, .k = k } };
        }
        return .{ .portable = try self.matrix(w) };
    }

    pub fn rows(self: *Buffers, count: u32, columns: u32) !Ref {
        return .{ .buffer = try self.alloc(@as(usize, count) * columns * @sizeOf(u16)) };
    }
};

/// A dense projection [n, k]: core affine row kernels, tensor-unit lane projection, lossless BF16, or EXL3.
pub const Linear = union(enum) {
    portable: affine.Weights,
    tensor: struct { w: lane.Ref, sb: lane.Ref, n: u32, k: u32 },
    bf16: bf16.Matrix,
    exl3: trellis.Matrix,

    pub fn outputs(self: Linear) u32 {
        return switch (self) {
            .portable => |w| @intCast(w.n),
            .tensor => |t| t.n,
            inline .bf16, .exl3 => |m| m.n,
        };
    }
};

/// The lane projections for every dense shape a model has, made once at load
pub const Linears = struct {
    shapes: [16][2]u32 = undefined,
    projections: [16]lane.Projection = undefined,
    /// The same projections adding their own group sums (4-bit reg layouts), for small passes.
    inlines: [16]?lane.Projection = @splat(null),
    count: usize = 0,
    sums: ?mtl.Buffer = null,
    pub const sum_rows = gpu_qkv.prompt_rows;

    pub fn load(a: std.mem.Allocator, device: mtl.Device, t: cfg.Text, bits: u8) !Linears {
        var out: Linears = .{};
        errdefer out.deinit();
        const v = shape_.value_width;
        const wanted = [_][2]u32{
            .{ t.hidden_size, t.swa_num_attention_heads * v },
            .{ t.hidden_size, t.num_attention_heads * v },
            .{ t.routed_expert_hidden_size, t.hidden_size },
            .{ t.moe_intermediate_size * t.n_shared_experts, t.hidden_size },
            .{ t.hidden_size, t.routed_expert_hidden_size },
            .{ t.hidden_size, t.moe_intermediate_size * t.n_shared_experts },
            .{ t.intermediate_size, t.hidden_size },
            .{ t.hidden_size, t.intermediate_size },
            .{ t.vocab_size, t.hidden_size },
            // Engram's value and stream keys over a lookup row: every column's slice of the n-gram embedding
            .{ t.hidden_size, @import("engram.zig").columns * (t.engram_n_embed_per_ngram / @import("engram.zig").heads) },
        };
        var groups: usize = 0;
        for (wanted) |nk| {
            if (out.find(nk[0], nk[1]) != null or nk[0] % 32 != 0) continue;
            out.projections[out.count] = try lane.Projection.init(a, device, gpu_qkv.denseLayout(bits, nk[0], nk[1]));
            out.inlines[out.count] = if (gpu_qkv.withInlineSums(gpu_qkv.denseLayout(bits, nk[0], nk[1]))) |l| try lane.Projection.init(a, device, l) else null;
            out.shapes[out.count] = nk;
            out.count += 1;
            groups = @max(groups, nk[1] / 64);
        }
        out.sums = try device.buffer(sum_rows * groups * 4, mtl.ResourceOptions.shared);
        return out;
    }

    pub fn deinit(self: *Linears) void {
        for (self.projections[0..self.count]) |p| p.deinit();
        for (self.inlines[0..self.count]) |p| if (p) |x| x.deinit();
        if (self.sums) |b| b.deinit();
        self.count = 0;
    }

    pub fn find(self: *const Linears, n: u32, k: u32) ?*const lane.Projection {
        for (self.shapes[0..self.count], self.projections[0..self.count]) |nk, *p| if (nk[0] == n and nk[1] == k) return p;
        return null;
    }

    pub fn findInline(self: *const Linears, n: u32, k: u32) ?*const lane.Projection {
        for (self.shapes[0..self.count], self.inlines[0..self.count]) |nk, *p| if (nk[0] == n and nk[1] == k) if (p.*) |*x| return x;
        return null;
    }
};

/// The row kernels for 2-8 row passes of portable weights
pub const Rows = struct {
    q4: mtl.Pipeline,
    q8: mtl.Pipeline,
    rps: u32 = 2,
    /// Greedy tokens on the GPU (first index of the largest logit), so draft columns chain without the host.
    argmax: mtl.Pipeline,

    pub fn load(a: std.mem.Allocator, device: mtl.Device) !Rows {
        // rows.metal builds on the wide core's tf_rp_rows on every chip, so every chip computes the same bits
        const text = try std.mem.concat(a, u8, &.{ affine.source(true), @import("kernel_sources").hy4_flash_rows });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var q4 = try mtl.Pipeline.init(device, lib, "tf_hy4_rows_r2_q4", false);
        errdefer q4.deinit();
        var q8 = try mtl.Pipeline.init(device, lib, "tf_hy4_rows_r2_q8", false);
        errdefer q8.deinit();
        return .{ .q4 = q4, .q8 = q8, .argmax = try mtl.Pipeline.init(device, lib, "tf_hy4_argmax", false) };
    }

    pub fn deinit(self: Rows) void {
        self.q4.deinit();
        self.q8.deinit();
        self.argmax.deinit();
    }

    /// out[at + r] = the greedy token of logits row r, for `rows` rows of `vocab`.
    pub fn pick(self: Rows, e: mtl.ComputeEncoder, logits: Ref, out: Ref, at: u32, rows: u32, vocab: u32) void {
        e.setPipeline(self.argmax);
        e.setBuffer(logits.buffer, logits.offset, 0);
        e.setBuffer(out.buffer, out.offset, 1);
        e.setValue([2]u32{ vocab, at }, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn sg(self: Rows) u32 {
        return if (self.rps == 1) 8 else 4;
    }

    pub fn choose(self: Rows, w: affine.Weights, rows: u32) ?mtl.Pipeline {
        if (rows < 2 or w.sum != .f32 or w.n % (self.rps * self.sg()) != 0) return null;
        return switch (w.bits) {
            4 => self.q4,
            8 => self.q8,
            else => null,
        };
    }
};
