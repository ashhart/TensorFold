//! NemoChonk CUDA TP=2 contract fixtures (part 2) and family Set registering all 11 nc_tp.cu kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");
const ops = @import("contract_nemochonk_tp_ops.zig");
const pack = @import("contract_nemochonk_tp_pack.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Function = cuda.Function;
const launch3d = ops.launch3d;
const sameBits = ops.sameBits;
const read = ops.read;

const parts_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 1, .k = 512 },
    .{ .rows = 1, .n = 1, .k = 512 },
    .{ .rows = 16, .n = 1, .k = 512 },
    .{ .rows = 4, .n = 1, .k = 1024 },
};

const pairs_shapes = [_]c.Shape{
    .{ .rows = 5, .n = 1, .k = 2 },
    .{ .rows = 1, .n = 1, .k = 2 },
    .{ .rows = 16, .n = 1, .k = 2 },
    .{ .rows = 32, .n = 1, .k = 2 },
};

const logits_shapes = [_]c.Shape{
    .{ .rows = 5, .n = 131072, .k = 2 },
    .{ .rows = 2, .n = 131072, .k = 2 },
    .{ .rows = 16, .n = 131072, .k = 2 },
};

/// Block reduction of ArgmaxPartOut {val, idx} per row (nc_argmax_parts_to_pairs): lower ID wins ties, skips NaN.
pub const ArgmaxPartsToPairs = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    parts: []u32 = &.{},
    dev: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const ArgmaxPartsToPairs) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_argmax_parts_to_pairs picks higher ID on ties"
        else
            "cuda nemochonk_tp nc_argmax_parts_to_pairs (local argmax part reduction)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "NaN entries ignored; lower token ID wins ties; all-NaN returns (-Inf, 0xFFFFFFFF)" },
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 1, .min = 1 } },
            .served = &parts_shapes,
        };
    }

    pub fn control(self: *const ArgmaxPartsToPairs) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *ArgmaxPartsToPairs, a: std.mem.Allocator) void {
        a.free(self.parts);
        self.parts = &.{};
    }

    pub fn prepare(self: *ArgmaxPartsToPairs, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.k == 0) return false;
        self.free(a);
        self.shape = shape;
        const tp = shape.k;
        self.parts = try a.alloc(u32, shape.rows * tp * 2);
        for (0..shape.rows) |r| {
            for (0..tp) |p| {
                const v: f32 = -16.0 + rng.float(f32) * 32.0;
                self.parts[(r * tp + p) * 2] = @bitCast(v);
                self.parts[(r * tp + p) * 2 + 1] = @intCast(131072 + p * 7 + r);
            }
            if (tp >= 2) {
                // Plant a maximum tie with higher index first and lower index second to test tie-breaking.
                self.parts[(r * tp + 0) * 2] = @bitCast(@as(f32, 32.5));
                self.parts[(r * tp + 0) * 2 + 1] = 200000;
                self.parts[(r * tp + tp - 1) * 2] = @bitCast(@as(f32, 32.5));
                self.parts[(r * tp + tp - 1) * 2 + 1] = 150000;
            }
        }
        if (fill == .nonfinite) {
            if (shape.rows >= 1) self.parts[0] = @bitCast(ref.nan);
            if (shape.rows >= 2 and tp >= 2) {
                self.parts[(1 * tp + 0) * 2] = @bitCast(ref.inf);
                self.parts[(1 * tp + 0) * 2 + 1] = 900;
                self.parts[(1 * tp + tp - 1) * 2] = @bitCast(ref.inf);
                self.parts[(1 * tp + tp - 1) * 2 + 1] = 123;
            }
            if (shape.rows >= 3) {
                for (0..tp) |p| {
                    self.parts[(2 * tp + p) * 2] = @bitCast(-ref.inf);
                    self.parts[(2 * tp + p) * 2 + 1] = @intCast(5000 - p);
                }
            }
            if (shape.rows >= 4) {
                for (0..tp) |p| {
                    self.parts[(3 * tp + p) * 2] = @bitCast(ref.nan);
                    self.parts[(3 * tp + p) * 2 + 1] = @intCast(p);
                }
            }
        }
        self.dev = try ref.input(rig, self.parts);
        self.out = try rig.output(shape.rows * 8);
        return true;
    }

    pub fn run(self: *ArgmaxPartsToPairs, rig: *rig_.Rig) !void {
        try launch3d(self.f, rig.s, @intCast(self.shape.rows), 1, 1, 256, .{
            self.dev, self.out, @as(u32, @intCast(self.shape.k)),
        });
    }

    pub fn count(self: *const ArgmaxPartsToPairs) usize {
        return self.shape.rows * 8;
    }

    pub fn check(self: *const ArgmaxPartsToPairs, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const tp = self.shape.k;
        for (0..self.shape.rows) |r| {
            var bv: f32 = -ref.inf;
            var bi: u32 = 0xffff_ffff;
            for (0..tp) |p| {
                const v: f32 = @bitCast(self.parts[(r * tp + p) * 2]);
                const idx = self.parts[(r * tp + p) * 2 + 1];
                if (v > bv or (v == bv and idx < bi)) {
                    bv = v;
                    bi = idx;
                }
            }
            const hv = read(f32, got, r * 2);
            const hi = read(u32, got, r * 2 + 1);
            if (!sameBits(f32, hv, bv) or hi != bi) {
                return try std.fmt.bufPrint(msg, "row {d}: ({e}, {d}) where ({e}, {d}) is due", .{ r, hv, hi, bv, bi });
            }
        }
        return null;
    }
};

/// Cross-rank argmax pair reduction (`nc_argmax_pairs_reduce`): symmetric NaN handling and lower-ID tie-break.
pub const ArgmaxPairsReduce = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    stride: u32 = 0,
    gathered: []u32 = &.{},
    dev: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const ArgmaxPairsReduce) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_argmax_pairs_reduce lets rank-0 NaN beat rank-1 finite"
        else
            "cuda nemochonk_tp nc_argmax_pairs_reduce (cross-rank global argmax reduction)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "NaN ignored on any rank; lower global token ID wins ties; all-NaN writes 0xFFFFFFFF" },
            .tiles = .{ .{ .size = 32, .step = 1, .min = 1 }, .{}, .{} },
            .served = &pairs_shapes,
        };
    }

    pub fn control(self: *const ArgmaxPairsReduce) ?g.Gate {
        return if (self.ctl) .nonfinite else null;
    }

    pub fn free(self: *ArgmaxPairsReduce, a: std.mem.Allocator) void {
        a.free(self.gathered);
        self.gathered = &.{};
    }

    pub fn prepare(self: *ArgmaxPairsReduce, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.rows > 32 or shape.k == 0) return false;
        self.free(a);
        self.shape = shape;
        const rows: u32 = @intCast(shape.rows);
        self.stride = (rows + 1) & ~@as(u32, 1);
        const w = shape.k;
        self.gathered = try a.alloc(u32, w * self.stride * 2);
        @memset(self.gathered, 0);
        for (0..w) |rk| {
            for (0..rows) |r| {
                const v: f32 = -16.0 + rng.float(f32) * 32.0;
                const off = (rk * self.stride + r) * 2;
                self.gathered[off] = @bitCast(v);
                self.gathered[off + 1] = @intCast(rk * 131072 + r * 37 + 5);
            }
        }
        if (w >= 2 and rows >= 1) {
            // Plant a cross-rank value tie with rank 0 holding the smaller global ID.
            self.gathered[0] = @bitCast(@as(f32, 9.25));
            self.gathered[1] = 42;
            self.gathered[self.stride * 2] = @bitCast(@as(f32, 9.25));
            self.gathered[self.stride * 2 + 1] = 131114;
        }
        if (fill == .nonfinite and w >= 2 and rows >= 5) {
            const setPair = struct {
                fn put(buf: []u32, stride: u32, rk: usize, r: usize, v: f32, idx: u32) void {
                    const off = (rk * stride + r) * 2;
                    buf[off] = @bitCast(v);
                    buf[off + 1] = idx;
                }
            }.put;
            // Row 0: rank-0 NaN vs rank-1 finite (must pick rank 1).
            setPair(self.gathered, self.stride, 0, 0, ref.nan, 7);
            setPair(self.gathered, self.stride, 1, 0, -5.0, 131080);
            // Row 1: rank-0 finite vs rank-1 NaN (must pick rank 0).
            setPair(self.gathered, self.stride, 0, 1, -2.5, 19);
            setPair(self.gathered, self.stride, 1, 1, ref.nan, 131090);
            // Row 2: +Inf tie across ranks (lower ID wins).
            setPair(self.gathered, self.stride, 0, 2, ref.inf, 131000);
            setPair(self.gathered, self.stride, 1, 2, ref.inf, 500);
            // Row 3: -Inf tie across ranks (lower ID wins).
            setPair(self.gathered, self.stride, 0, 3, -ref.inf, 800);
            setPair(self.gathered, self.stride, 1, 3, -ref.inf, 300);
            // Row 4: both ranks NaN -> 0xFFFFFFFF sentinel.
            setPair(self.gathered, self.stride, 0, 4, ref.nan, 1);
            setPair(self.gathered, self.stride, 1, 4, ref.nan, 2);
        }
        self.dev = try ref.input(rig, self.gathered);
        self.out = try rig.output(rows * 4);
        return true;
    }

    pub fn run(self: *ArgmaxPairsReduce, rig: *rig_.Rig) !void {
        try launch3d(self.f, rig.s, 1, 1, 1, 32, .{
            self.dev, self.out, @as(u32, @intCast(self.shape.rows)), self.stride, @as(u32, @intCast(self.shape.k)),
        });
    }

    pub fn count(self: *const ArgmaxPairsReduce) usize {
        return self.shape.rows * 4;
    }

    pub fn check(self: *const ArgmaxPairsReduce, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        for (0..self.shape.rows) |r| {
            var bv: f32 = -ref.inf;
            var bi: u32 = 0xffff_ffff;
            for (0..self.shape.k) |rk| {
                const off = (rk * self.stride + r) * 2;
                const v: f32 = @bitCast(self.gathered[off]);
                const idx = self.gathered[off + 1];
                if (v > bv or (v == bv and idx < bi)) {
                    bv = v;
                    bi = idx;
                }
            }
            const have = read(u32, got, r);
            if (have != bi) return try std.fmt.bufPrint(msg, "row {d}: tok {d} where {d} is due", .{ r, have, bi });
        }
        return null;
    }
};

/// Reorder gathered [world, rows, v_local] FP32 logits -> [rows, world * v_local] (`nc_deinterleave_logits`).
pub const DeinterleaveLogits = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    gathered: []f32 = &.{},
    dev: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const DeinterleaveLogits) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_deinterleave_logits swaps rank halves"
        else
            "cuda nemochonk_tp nc_deinterleave_logits (vocab-sharded FP32 logits deinterleave)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "exact 32-bit FP32 word reorder including NaN and infinity patterns" },
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &logits_shapes,
        };
    }

    pub fn control(self: *const DeinterleaveLogits) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *DeinterleaveLogits, a: std.mem.Allocator) void {
        a.free(self.gathered);
        self.gathered = &.{};
    }

    pub fn prepare(self: *DeinterleaveLogits, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free(a);
        self.shape = shape;
        const total = shape.k * shape.rows * shape.n;
        self.gathered = try ref.f32s(a, rng, total, -32, 32);
        if (fill == .nonfinite and shape.k >= 2) {
            const per_rank = shape.rows * shape.n;
            self.gathered[0] = ref.nan;
            self.gathered[per_rank] = ref.inf;
            if (shape.n > 1) self.gathered[per_rank + 1] = -ref.inf;
        }
        self.dev = try ref.input(rig, self.gathered);
        self.out = try rig.output(total * 4);
        return true;
    }

    pub fn run(self: *DeinterleaveLogits, rig: *rig_.Rig) !void {
        const rows: u32 = @intCast(self.shape.rows);
        const v_loc: u32 = @intCast(self.shape.n);
        const world: u32 = @intCast(self.shape.k);
        try launch3d(self.f, rig.s, (v_loc + 255) / 256, rows, world, 256, .{
            self.dev, self.out, rows, v_loc, world,
        });
    }

    pub fn count(self: *const DeinterleaveLogits) usize {
        return self.shape.k * self.shape.rows * self.shape.n * 4;
    }

    pub fn check(self: *const DeinterleaveLogits, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const rows = self.shape.rows;
        const v_loc = self.shape.n;
        const world = self.shape.k;
        for (0..rows) |r| {
            for (0..world) |w| {
                const src = std.mem.sliceAsBytes(self.gathered[(w * rows + r) * v_loc ..][0..v_loc]);
                const dst = got[(r * world + w) * v_loc * 4 ..][0 .. v_loc * 4];
                if (!std.mem.eql(u8, dst, src)) {
                    const at = std.mem.indexOfDiff(u8, dst, src).?;
                    return try std.fmt.bufPrint(msg, "row {d} rank {d} byte {d} differs", .{ r, w, at });
                }
            }
        }
        return null;
    }
};

/// All 11 nc_tp.cu registrations and their 12 planted controls on the heap for Gates 1-4.
pub const Set = struct {
    gpa: std.mem.Allocator,
    mod: cuda.Module,
    put_words: [2]ref.Checked(ops.PutWords) = undefined,
    embed_shard: [2]ref.Checked(ops.EmbedShard) = undefined,
    replicate_wide: [2]ref.Checked(ops.ReplicateWide) = undefined,
    mtp_prep_emb: [3]ref.Gated(ops.MtpPrepEmb) = undefined,
    reduce_add_bf16: [2]ref.Checked(ops.ReduceAddBf16) = undefined,
    reduce_add_f32: [2]ref.Checked(ops.ReduceAddF32) = undefined,
    pack_bf16_f32: [2]ref.Checked(pack.PackBf16F32) = undefined,
    unpack_reduce: [2]ref.Checked(pack.UnpackReduceBf16F32) = undefined,
    argmax_parts: [2]ref.Checked(ArgmaxPartsToPairs) = undefined,
    argmax_pairs: [2]ref.Checked(ArgmaxPairsReduce) = undefined,
    deinterleave: [2]ref.Checked(DeinterleaveLogits) = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const image = try @import("contract_limits.zig").image("nc_tp");
        var mod = try cuda.Module.load(gpu.d, image);
        errdefer mod.unload();
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .mod = mod };
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        set.put_words = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_put_words") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_put_words"), .ctl = true } },
        };
        set.embed_shard = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_embed_shard") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_embed_shard"), .ctl = true } },
        };
        set.replicate_wide = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_replicate_wide") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_replicate_wide"), .ctl = true } },
        };
        set.mtp_prep_emb = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_mtp_prep_emb"), .mode = .prod } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_mtp_prep_emb_fp16"), .mode = .ctl_fp16 } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_mtp_prep_emb_rtz"), .mode = .ctl_rtz } },
        };
        set.reduce_add_bf16 = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_reduce_add_bf16") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_reduce_add_bf16"), .ctl = true } },
        };
        set.reduce_add_f32 = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_reduce_add_f32") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_reduce_add_f32"), .ctl = true } },
        };
        set.pack_bf16_f32 = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_pack_bf16_f32") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_pack_bf16_f32"), .ctl = true } },
        };
        set.unpack_reduce = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_unpack_reduce_bf16_f32") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_unpack_reduce_bf16_f32"), .ctl = true } },
        };
        set.argmax_parts = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_argmax_parts_to_pairs") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_argmax_parts_to_pairs"), .ctl = true } },
        };
        set.argmax_pairs = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_argmax_pairs_reduce") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_argmax_pairs_reduce"), .ctl = true } },
        };
        set.deinterleave = .{
            .{ .rig = rig, .k = .{ .f = try mod.function("nc_deinterleave_logits") } },
            .{ .rig = rig, .k = .{ .f = try controls.function("nc_ctl_deinterleave_logits"), .ctl = true } },
        };
        inline for (.{
            &set.put_words,       &set.embed_shard,    &set.replicate_wide, &set.mtp_prep_emb,
            &set.reduce_add_bf16, &set.reduce_add_f32, &set.pack_bf16_f32,  &set.unpack_reduce,
            &set.argmax_parts,    &set.argmax_pairs,   &set.deinterleave,
        }) |xs| for (xs) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        inline for (.{
            &set.put_words,       &set.embed_shard,    &set.replicate_wide, &set.mtp_prep_emb,
            &set.reduce_add_bf16, &set.reduce_add_f32, &set.pack_bf16_f32,  &set.unpack_reduce,
            &set.argmax_parts,    &set.argmax_pairs,   &set.deinterleave,
        }) |xs| for (xs) |*x| x.deinit();
        set.mod.unload();
        set.gpa.destroy(set);
    }
};

/// Verify all 11 nc_tp.cu launch records against every compiled SM ELF image in `fatbin_bytes`.
fn checkFatbinLimits(a: std.mem.Allocator, fatbin_bytes: []const u8) !usize {
    const contract = core.contract;
    const limits = contract.limits;
    const registry = contract.registry;
    const imgs = try contract.cubin.images(a, fatbin_bytes);
    defer contract.cubin.freeImages(a, imgs);
    var problems: usize = 0;
    var checked: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_tp")) continue;
        checked += 1;
        for (limits.sms, 0..) |t, i| {
            const img = for (imgs) |im| {
                if (im.sm == t.sm) break im;
            } else {
                std.debug.print("FAIL limits {s}: fatbin holds no sm_{d} image\n", .{ r.launch.name, t.sm });
                problems += 1;
                continue;
            };
            const ks = try contract.cubin.kernels(a, img.elf, t.sm);
            defer a.free(ks);
            const k = for (ks) |kv| {
                if (std.mem.eql(u8, kv.name, r.launch.symbol)) break kv;
            } else return error.SymbolNotInImage;
            const rel = try contract.cubin.release(a, img.elf);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            const lim_bad = try limits.cuda(r.launch, k.usage, t, &out, a);
            const want = registry.usageFor(r, rel)[i];
            const current = std.meta.eql(k.usage, want);
            if (!current) problems += 1;
            problems += lim_bad;
            std.debug.print("{s} limits sm_{d} {s}: {d} regs, {d} static, bound {d} (record {s}){s}", .{
                if (lim_bad == 0 and current) "PASS" else "FAIL",
                t.sm,
                r.launch.name,
                k.usage.regs,
                k.usage.static,
                k.usage.bound,
                if (current) "current" else "stale",
                if (out.items.len > 0) ": " else "\n",
            });
            if (out.items.len > 0) std.debug.print("{s}", .{out.items});
        }
    }
    if (checked != 11) problems += 1;
    return problems;
}

/// Run all 11 nc_tp.cu kernels + 12 planted controls through Gates 1-4, live Gate 5, and multi-SM cubin checks.
pub fn run(gpu: check.Gpu, rest: []const [:0]const u8) !void {
    const a = gpu.gpa;
    const cl = @import("contract_limits.zig");
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var ctrl = try cuda.Module.load(gpu.d, try cl.image("contract_controls"));
    defer ctrl.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, ctrl, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6e637470, &t);
    const only = [_][]const u8{"nemochonk_tp"};
    var cov: @import("contract_shard.zig").Coverage = .{};
    const live_bad = try cl.live(gpu, &only, .{}, &cov);
    const fatbin_owned: ?[]u8 = if (rest.len > 0)
        try std.Io.Dir.cwd().readFileAlloc(gpu.io, rest[0], a, .limited(1 << 28))
    else
        null;
    defer if (fatbin_owned) |b| a.free(b);
    const fatbin_bytes = fatbin_owned orelse try cl.image("nc_tp");
    const cubin_bad = try checkFatbinLimits(a, fatbin_bytes);
    std.debug.print(
        "SUMMARY nemochonk_tp: {d} kernels, {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed; limits live {d} problems, multi-SM cubin {d} problems\n",
        .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed, live_bad, cubin_bad },
    );
    try check.expect(t.problems() == 0 and live_bad == 0 and cubin_bad == 0, "nemochonk-tp-contract: {d} gate failures, {d} controls missed, {d} live / {d} cubin limit problems", .{ t.failed, t.missed, live_bad, cubin_bad });
}
