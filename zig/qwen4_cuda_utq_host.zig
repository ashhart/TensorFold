//! CUDA UTQ placement and arithmetic contracts with no driver or device.
const std = @import("std");
const t = std.testing;
const family = @import("qwen4").family;
const C = @import("cuda");
const utq = @import("core").utq;
const uc = C.utq.Backend(utq);
const Store = C.utq_store.Store(utq);
const a = t.allocator;

test "CUDA UTQ resolves wrapped names, shared signs and all legal codebook slots" {
    std.mem.doNotOptimizeAway(&Store.load);
    var cp: utq.plan.CheckpointPlan = undefined;
    cp.trellis = .empty;
    defer cp.trellis.deinit(a);
    cp.shards = &.{"layer.safetensors"};
    cp.budget = .{};
    for (uc.valid_pairs, 0..) |pair, i| {
        try t.expectEqual(i, uc.pairIndex(pair.cb, pair.bpw_x2).?);
        var buf: [64]u8 = undefined;
        const name = try uc.prefillBf16Name(&buf, pair.cb, pair.bpw_x2);
        try t.expect(std.mem.startsWith(u8, name, "utq_pre_bf16_cb"));
    }
    const prefix = "model.language_model.layers.0.mlp.experts.";
    const gate = prefix ++ "gate_proj";
    const up = prefix ++ "up_proj";
    const signs = gate ++ ".signs";
    for ([_][]const u8{ up, gate }, 0..) |name, i| {
        const entry: utq.plan.TrellisEntry = .{
            .prefix = name,
            .shard_rel = cp.shards[0],
            .data_start = 16384,
            .aligned_16kb = true,
            .kind = .moe,
            .rate = .{ .uniform = .{ .codebook = .gauss128_i8, .bpw_x2 = 6 } },
            .is_moe = true,
            .experts = 2,
            .n_rt = 1,
            .n_cb = 16,
            .orig_n = 32,
            .orig_k = 128,
            .words_off = 16384 + i * 4096,
            .words_bytes = 3072,
            .scales_off = 19456 + i * 4096,
            .scales_bytes = 256,
            .signs_off = 24576,
            .signs_bytes = 16,
            .signs_name = signs,
            .signs_alias = if (i == 0) signs else null,
            .signs_per_expert = false,
            .tied_weights = null,
        };
        try cp.trellis.put(a, utq.plan.canonicalPrefix(name), entry);
        cp.budget.trellis_bytes += try entry.uniquePackedBytes();
    }
    var store = try Store.dryRun(a, &cp);
    defer store.deinit();
    const g = store.getMoe("layers.0.mlp.experts.gate_proj").?;
    const u = store.getMoe(up ++ ".weight").?;
    try t.expectEqual(g.signs, u.signs);
    try t.expect(g.words != u.words and g.signs_shared and store.getDense(gate) == null);
}

test "CUDA UTQ gs64 signed weights use one IEEE half scale per 64 columns" {
    const bytes = try C.utq.gs64Bytes(3, 128);
    try t.expectEqual(384, bytes.weight);
    try t.expectEqual(12, bytes.scales);
    try t.expectError(error.InvalidAuxShape, C.utq.gs64Bytes(3, 96));
    try t.expectError(error.InvalidAuxShape, C.utq.gs64Plan(0, 1, 64));
    try t.expectError(error.InvalidAuxShape, C.utq.gs64Plan(65535 * 64 + 1, 1, 64));
    const Case = struct { m: u32, n: u32, k: u32, path: @FieldType(C.utq.Gs64Plan, "path"), grid: [3]u32, block: u32 = 128, partial: usize = 0 };
    for ([_]Case{
        .{ .m = 1, .n = 8192, .k = 256, .path = .decode, .grid = .{ 512, 1, 1 } },
        .{ .m = 16, .n = 2048, .k = 4096, .path = .decode, .grid = .{ 512, 16, 1 } },
        .{ .m = 1, .n = 4, .k = 8192, .path = .split, .grid = .{ 4, 1, 32 }, .partial = 32 * 4 * 4 },
        .{ .m = 16, .n = 256, .k = 8192, .path = .decode, .grid = .{ 256, 16, 1 }, .block = 32 },
        .{ .m = 1, .n = 256, .k = 2112, .path = .decode, .grid = .{ 256, 1, 1 }, .block = 32 },
        .{ .m = 17, .n = 5, .k = 64, .path = .tile, .grid = .{ 1, 1, 1 }, .block = 256 },
        .{ .m = 2048, .n = 8192, .k = 256, .path = .tile, .grid = .{ 128, 32, 1 }, .block = 256 },
        .{ .m = 300000, .n = 33, .k = 64, .path = .tile, .grid = .{ 1, 4688, 1 }, .block = 256 },
    }) |case| {
        const plan = try C.utq.gs64Plan(case.m, case.n, case.k);
        try t.expectEqual(case.path, plan.path);
        try t.expectEqual(case.grid, [3]u32{ plan.config.grid.x, plan.config.grid.y, plan.config.grid.z });
        try t.expectEqual(case.partial, plan.partial_bytes);
        try t.expectEqual(case.block, plan.config.block.x);
    }
    var codes: [64]u8 = @splat(0);
    codes[0] = 0x80;
    codes[63] = 127;
    var decoded: [64]f32 = undefined;
    try utq.auxiliary.decodeGroup(.int8_gs64, &codes, &.{ 0, 0x38 }, &decoded);
    try t.expectEqual(@as(f32, -64), decoded[0]);
    try t.expectEqual(@as(f32, 63.5), decoded[63]);
    try utq.auxiliary.decodeGroup(.int8_gs64, &codes, &.{ 0, 0x40 }, &decoded);
    try t.expectEqual(@as(f32, -256), decoded[0]);
}

test "CUDA UTQ optional Qwen4 checkpoint opens and every packed header resolves" {
    const dir = std.mem.span(std.c.getenv("TF_QWEN4_UTQ_TEST_DIR") orelse return error.SkipZigTest);
    const io = t.io;
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(raw);
    var p: family.Problem = .{};
    errdefer std.debug.print("Qwen4 admission failed at {s}\n", .{p.name()});
    var c = try family.config.parse(a, raw, &p);
    defer c.deinit();
    var reader = try family.reader.Reader.open(a, io, dir, &c, &p);
    defer reader.close();
    const Placed = family.device_weights.Placed(family.cuda_storage.Backend(C));
    const placed = try Placed.measureFor(a, &reader, &c, .auto, &p);
    var cp = try utq.plan.buildCheckpointPlan(a, io, dir, .{ .strict_utq = false });
    defer cp.deinit();
    var store = try Store.dryRun(a, &cp);
    defer store.deinit();
    var aux: usize = 0;
    for (reader.header.keys(), reader.header.values()) |name, entry| {
        if (std.mem.endsWith(u8, name, ".trellis") or std.mem.endsWith(u8, name, ".trellis_flat")) {
            const stem = name[0..std.mem.lastIndexOfScalar(u8, name, '.').?];
            const tensor = cp.getTrellis(stem) orelse return error.MissingUtqWeights;
            try t.expect(switch (tensor.kind) {
                .moe => store.getMoe(stem) != null,
                .dense => store.getDense(stem) != null,
                .embedding => return error.UnsupportedQwen4,
            });
        } else if (entry.dtype == .i8 and std.mem.endsWith(u8, name, ".weight")) {
            const tensor = cp.getAuxiliary(name) orelse return error.MissingAuxWeight;
            try t.expectEqual(.int8_gs64, tensor.kind);
            try family.utq_serve.validateInt8Header(reader.header, name[0 .. name.len - 7], tensor.rows, tensor.groups_per_row * 64, &p);
            aux += 1;
        }
    }
    const bytes = try std.math.add(usize, std.math.cast(usize, cp.budget.trellis_bytes) orelse return error.Overflow, utq.luts.canonical_blob.len) + try family.utq_serve.scratchBytes(&c, 2048);
    try t.expectEqual(bytes, try family.utq_serve.gpuBytes(a, io, dir, &c, 2048, &p));
    const plan = try family.native_admission.Plan.make(&c, .cuda, placed.device + bytes, .{ .capacity = 4096, .prefill_window = 2048, .budget = std.math.maxInt(u64) }, &p);
    try t.expectEqual(2048, plan.rows);
    try t.expect(aux > 0 and plan.device >= placed.device + bytes);
    try checkLaunches(&store, &c, &cp);
}

const Mock = struct {
    const abi = C.abi;
    var grouped: u32 = 0;
    var prefill: u32 = 0;
    var decode: u32 = 0;
    var gs64: u32 = 0;
    var rotated: u32 = 0;
    var dense_dec1: u32 = 0;
    var dense_dec1_gy: u32 = 0;
    var dense_dec1_gz: u32 = 0;
    var dense_dec1_bx: u32 = 0;
    var fast_rot: u32 = 0;
    var fast_rot_gy: u32 = 0;
    var fast_rot_gz: u32 = 0;
    var fast_swiglu: u32 = 0;
    var fast_swiglu_gy: u32 = 0;
    var fast_bf16_pair: u32 = 0;
    var fast_bf16_pair_gy: u32 = 0;
    var fast_moe: u32 = 0;
    var fast_moe_gy: u32 = 0;
    var mapped: bool = false;
    var reductions: u32 = 0;

    fn resetFast() void {
        rotated = 0;
        fast_rot = 0;
        fast_rot_gy = 0;
        fast_rot_gz = 0;
        fast_swiglu = 0;
        fast_swiglu_gy = 0;
        fast_bf16_pair = 0;
        fast_bf16_pair_gy = 0;
        fast_moe = 0;
        fast_moe_gy = 0;
    }

    fn symbol(out: *abi.Function, _: abi.Module, key: [*:0]const u8) callconv(.c) abi.Result {
        const name = std.mem.span(key);
        if (std.mem.startsWith(u8, name, "utq_moe_gu_") or std.mem.startsWith(u8, name, "utq_moe_down_")) {
            out.* = @ptrFromInt(11);
            return 0;
        }
        if (std.mem.startsWith(u8, name, "utq_dense_rot1_") or std.mem.startsWith(u8, name, "utq_dense_rot2_")) {
            out.* = @ptrFromInt(12);
            return 0;
        }
        if (std.mem.eql(u8, name, "utq_dense_splitk_reduce_swiglu_bf16")) {
            out.* = @ptrFromInt(13);
            return 0;
        }
        if (std.mem.eql(u8, name, "utq_bf16_pair_m1")) {
            out.* = @ptrFromInt(14);
            return 0;
        }
        const tags = [_][]const u8{ "utq_build_expert_tiles", "utq_pre_bf16_", "utq_dec_sk_", "utq_int8_gs64_", "utq_qwen4_mix", "utq_splitk_reduce" };
        for (tags, 1..) |tag, i| {
            if (std.mem.startsWith(u8, name, tag)) {
                out.* = @ptrFromInt(i);
                return 0;
            }
        }
        if (std.mem.startsWith(u8, name, "utq_dense_dec_") and std.mem.endsWith(u8, name, "_b1")) {
            out.* = @ptrFromInt(8);
            return 0;
        }
        out.* = @ptrFromInt(@as(usize, if (std.mem.eql(u8, name, "utq_prep_dense_bf16")) 7 else 15));
        return 0;
    }

    fn launch(f: abi.Function, _: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        switch (@intFromPtr(f)) {
            1 => grouped += 1,
            2 => prefill += 1,
            3 => decode += 1,
            11 => {
                decode += 1;
                fast_moe += 1;
                fast_moe_gy = gy;
            },
            4 => gs64 += 1,
            5 => mapped = @as(*const u64, @ptrCast(@alignCast(args.?[6].?))).* != 0,
            6 => reductions += 1,
            7 => rotated += 1,
            8 => {
                dense_dec1 += 1;
                dense_dec1_gy = gy;
                dense_dec1_gz = gz;
                dense_dec1_bx = bx;
            },
            12 => {
                fast_rot += 1;
                fast_rot_gy = gy;
                fast_rot_gz = gz;
            },
            13 => {
                fast_swiglu += 1;
                fast_swiglu_gy = gy;
            },
            14 => {
                fast_bf16_pair += 1;
                fast_bf16_pair_gy = gy;
            },
            else => {},
        }
        return 0;
    }

    fn buffer(d: *C.Driver, ptr: u64, len: usize) C.DeviceBuffer {
        return .{ .d = d, .ptr = ptr, .len = len, .borrowed = true };
    }

    fn tensor(d: *C.Driver, rows: usize, cols: usize, kind: family.arena.Kind) family.arena.Arena(family.cuda_storage.Backend(C)).Tensor {
        const n = rows * cols * kind.bytes();
        return .{ .buffer = buffer(d, 0x80000000, n), .rows = rows, .width = cols, .kind = kind, .offset = 0, .allocation_bytes = n };
    }
};

fn checkLaunches(store: *const Store, c: *const family.Config, cp: *const utq.plan.CheckpointPlan) !void {
    var d: C.Driver = undefined;
    d.api.cuModuleGetFunction = Mock.symbol;
    d.api.cuLaunchKernel = Mock.launch;
    const mod: C.Module = .{ .d = &d, .handle = null };
    const stream = C.Stream.borrowed(&d, null);
    const layout = try family.utq_serve.servingLayout(2048, c.top_k, c.hidden, c.intermediate, c.vocab);
    const G = family.cuda_gpu.Gpu(C);
    var u: G.UtqWeights = .{
        .ranked = try mod.function("q4_route_ranked"),
        .mix = try mod.function("utq_qwen4_mix"),
        .store = store.*,
        .kernels = try uc.Kernels.fromModule(&d, mod),
        .x_rot = Mock.buffer(&d, 0x10000000, layout.x_rot_bytes),
        .partial = Mock.buffer(&d, 0x20000000, layout.part_bytes),
        .gate_buf = Mock.buffer(&d, 0x30000000, layout.gate_up_bytes),
        .up_buf = Mock.buffer(&d, 0x40000000, layout.gate_up_bytes),
        .inter_buf = Mock.buffer(&d, 0x50000000, layout.inter_bytes),
        .slot_out = Mock.buffer(&d, 0x60000000, layout.slot_out_bytes),
        .max_rows = 2048,
        .hidden = c.hidden,
        .intermediate = c.intermediate,
    };
    for (0..c.layers) |layer| _ = try u.expertWeights(layer);
    for (cp.trellis.values()) |entry| {
        if (entry.kind != .dense) continue;
        const weight = store.getDense(entry.prefix).?;
        for ([_]usize{ 1, 16, 17, 2048 }) |rows| {
            const src = Mock.tensor(&d, rows, weight.eff_k, .bf16);
            const dst = Mock.tensor(&d, rows, weight.eff_n, .bf16);
            try u.projectTrellis(stream, .{ .utq_name = @as(?[]const u8, entry.prefix) }, src, dst);
        }
    }
    // Q, K and V share signs: prompt mode (in_verify=false) rotates once inside a shareInput bracket.
    u.setVerify(false);
    if (store.getDense("layers.3.self_attn.q_proj") != null) {
        const names = [_][]const u8{ "layers.3.self_attn.q_proj", "layers.3.self_attn.k_proj", "layers.3.self_attn.v_proj" };
        for ([_]bool{ false, true, true }) |share| {
            Mock.rotated = 0;
            u.shareInput(share);
            for (names) |name| {
                const matrix = store.getDense(name).?;
                try u.projectTrellis(stream, .{ .utq_name = @as(?[]const u8, name) }, Mock.tensor(&d, 17, matrix.eff_k, .bf16), Mock.tensor(&d, 17, matrix.eff_n, .bf16));
            }
            try t.expectEqual(@as(u32, if (share) 1 else 3), Mock.rotated);
            const o_proj = store.getDense("layers.3.self_attn.o_proj").?;
            try u.projectTrellis(stream, .{ .utq_name = @as(?[]const u8, "layers.3.self_attn.o_proj") }, Mock.tensor(&d, 17, o_proj.eff_k, .bf16), Mock.tensor(&d, 17, o_proj.eff_n, .bf16));
            try t.expectEqual(@as(u32, if (share) 2 else 4), Mock.rotated);
        }
        u.shareInput(false);
    }
    const Matrix = family.device_weights.Placed(G.Storage).Matrix;
    var w: Matrix = .{
        .params = .{ .rows = 1, .n = 4, .k = 8192, .format = .bf16, .group = 64, .scale_kind = .f16 },
        .utq_int8_gs64 = true,
        .weight = Mock.buffer(&d, 0x70000000, 4 * 8192),
        .scales = Mock.buffer(&d, 0x71000000, 4 * 128 * 2),
        .biases = undefined,
    };
    const es = try u.expertWeights(0);
    const head_w = store.getDense("lm_head").?;
    // Prompt mode (in_verify=false): invariant Tensor Core tile/grouped paths across M=1..2048.
    for ([_]usize{ 1, 2, 8, 16, 17, 64, 2048 }) |rows| {
        Mock.reductions = 0;
        Mock.grouped = 0;
        Mock.prefill = 0;
        Mock.decode = 0;
        Mock.gs64 = 0;
        Mock.mapped = false;
        const x = Mock.tensor(&d, rows, c.hidden, .bf16);
        const gate = Mock.tensor(&d, rows, 1, .bf16);
        try u.projectInt8Gs64(stream, w, Mock.tensor(&d, rows, 8192, .bf16), Mock.tensor(&d, rows, 4, .bf16));
        try u.projectTrellis(stream, .{ .utq_name = @as(?[]const u8, "lm_head") }, x, Mock.tensor(&d, rows, c.vocab, .bf16));
        try u.routedExperts(stream, 0, x, Mock.tensor(&d, rows, c.experts, .bf16), gate, x, Mock.tensor(&d, rows, c.top_k, .i32), Mock.tensor(&d, rows, c.top_k, .bf16), x);
        const head_deq = rows >= 64 and @as(usize, head_w.n) * @as(usize, head_w.k) * 2 <= u.slot_out.len;
        try t.expectEqual(@as(u32, 1), Mock.gs64);
        try t.expectEqual(@as(u32, 1), Mock.grouped);
        try t.expectEqual(@as(u32, 3) + @as(u32, if (head_deq) 0 else 1), Mock.prefill);
        try t.expectEqual(@as(u32, 0), Mock.decode);
        try t.expectEqual(@as(u32, 0), Mock.reductions);
        try t.expect(Mock.mapped);
    }
    // Decode/verify mode (in_verify=true): slabbed <=16-row decode kernels across M=1..128.
    u.setVerify(true);
    defer u.setVerify(false);
    const cap_rows: usize = @min(u.max_rows, 16);
    const cap_slots: usize = cap_rows * c.top_k;
    const g_split = uc.pickMoeSplitK(es[0].n, es[0].k, @intCast(c.top_k));
    const gu_sk = @TypeOf(u.kernels.fast).pickMoeGuSplitK(es[0].k);
    const gu_part_bytes = @as(usize, gu_sk) * cap_slots * @as(usize, es[0].n) * @sizeOf(f32);
    const m1_fast = es[0].signs == es[1].signs and es[0].signs_shared == es[1].signs_shared and
        es[0].codebook == es[1].codebook and es[0].bpw_x2 == es[1].bpw_x2 and
        es[0].n == es[1].n and es[0].k == es[1].k and es[0].k <= 2048 and es[0].k / gu_sk <= 1024 and es[2].k <= 512 and
        (gu_sk == 1 or (gu_part_bytes <= u.gate_buf.len and gu_part_bytes <= u.up_buf.len));
    const fused_gu = g_split > 1 and es[0].n == es[1].n and es[0].k == es[1].k and
        @as(usize, g_split) * cap_slots * @as(usize, es[0].n) * @sizeOf(f32) <= u.gate_buf.len;
    var launches: u32 = 0;
    var reductions: u32 = 0;
    if (m1_fast) {
        launches = 2;
        if (gu_sk > 1) reductions += 1;
    } else {
        for (es, 0..) |expert, ei| {
            launches += 1;
            if (ei == 0 and fused_gu) {
                reductions += 1;
            } else if (ei == 1 and fused_gu) {} else if (uc.pickMoeSplitK(expert.n, expert.k, @intCast(c.top_k)) > 1) reductions += 1;
        }
    }
    for ([_]usize{ 1, 2, 8, 16, 17, 32, 128 }) |rows| {
        const slabs: u32 = @intCast((rows + 15) / 16);
        Mock.reductions = 0;
        Mock.grouped = 0;
        Mock.prefill = 0;
        Mock.decode = 0;
        Mock.gs64 = 0;
        Mock.mapped = true;
        const x = Mock.tensor(&d, rows, c.hidden, .bf16);
        const gate = Mock.tensor(&d, rows, 1, .bf16);
        try u.projectInt8Gs64(stream, w, Mock.tensor(&d, rows, 8192, .bf16), Mock.tensor(&d, rows, 4, .bf16));
        try u.projectTrellis(stream, .{ .utq_name = @as(?[]const u8, "lm_head") }, x, Mock.tensor(&d, rows, c.vocab, .bf16));
        try u.routedExperts(stream, 0, x, Mock.tensor(&d, rows, c.experts, .bf16), gate, x, Mock.tensor(&d, rows, c.top_k, .i32), Mock.tensor(&d, rows, c.top_k, .bf16), x);
        try t.expectEqual(2 * slabs, Mock.gs64);
        try t.expectEqual(@as(u32, 0), Mock.grouped);
        try t.expectEqual(@as(u32, 0), Mock.prefill);
        try t.expectEqual(launches * slabs, Mock.decode);
        try t.expectEqual(reductions * slabs, Mock.reductions);
        try t.expect(!Mock.mapped);
    }
    u.partial.len = 16 * 32 * 4 * 4 - 1;
    Mock.gs64 = 0;
    try t.expectError(error.ScratchCapacityExceeded, u.projectInt8Gs64(stream, w, Mock.tensor(&d, 16, 8192, .bf16), Mock.tensor(&d, 16, 4, .bf16)));
    try t.expectEqual(0, Mock.gs64);
    u.partial.len = layout.part_bytes;
    w.scales.len -= 1;
    try t.expectError(error.InvalidAuxShape, u.projectInt8Gs64(stream, w, Mock.tensor(&d, 1, 8192, .bf16), Mock.tensor(&d, 1, 4, .bf16)));
}

test "CUDA UTQ dense dispatch stays row-invariant across M=1..16" {
    const shapes = [_][2]u32{ .{ 2048, 2048 }, .{ 4096, 2048 }, .{ 6144, 2048 }, .{ 248320, 2048 } };
    for (shapes) |s| {
        const ref = uc.denseDispatch(s[0], s[1], 1);
        try t.expectEqual(uc.DenseKernel.dec1, ref.kernel);
        try t.expectEqual(@as(u32, 1), ref.grid_y);
        try t.expectEqual(@as(u32, 256), ref.block_x);
        for ([_]u32{ 2, 4, 8, 9, 16 }) |rows| {
            const got = uc.denseDispatch(s[0], s[1], rows);
            try t.expectEqual(ref.kernel, got.kernel);
            try t.expectEqual(ref.grid_x, got.grid_x);
            try t.expectEqual(rows, got.grid_y);
            try t.expectEqual(ref.block_x, got.block_x);
            try t.expectEqual(ref.split_k, got.split_k);
            try t.expectEqual(ref.reduce_scale, got.reduce_scale);
        }
        try t.expectEqual(uc.DenseKernel.prefill, uc.denseDispatch(s[0], s[1], 17).kernel);
    }
    var d: C.Driver = undefined;
    d.api.cuModuleGetFunction = Mock.symbol;
    d.api.cuLaunchKernel = Mock.launch;
    const kernels = try uc.Kernels.fromModule(&d, .{ .d = &d, .handle = null });
    const stream = C.Stream.borrowed(&d, null);
    const dw: uc.DenseWeight = .{
        .words = 0x1000,
        .scales = 0x2000,
        .signs = 0x3000,
        .lut_i8 = 0x4000,
        .n = 2048,
        .k = 2048,
        .eff_n = 2048,
        .eff_k = 2048,
        .bpw_x2 = 4,
        .codebook = .gauss128_i8,
        .num_experts = 1,
        .signs_shared = true,
    };
    const want_split = uc.pickSplitK(dw.n, dw.k);
    for ([_]u32{ 1, 2, 4, 8, 9, 16 }) |rows| {
        Mock.dense_dec1 = 0;
        Mock.dense_dec1_gy = 0;
        Mock.dense_dec1_gz = 0;
        Mock.dense_dec1_bx = 0;
        try kernels.launchDense(stream, dw, 0x5000, 0x6000, 0x7000, rows);
        try t.expectEqual(@as(u32, 1), Mock.dense_dec1);
        try t.expectEqual(rows, Mock.dense_dec1_gy);
        try t.expectEqual(want_split, Mock.dense_dec1_gz);
        try t.expectEqual(@as(u32, 256), Mock.dense_dec1_bx);
    }
    const want_rot_sk = @TypeOf(kernels.fast).pickDenseM1SplitK(dw.n / 32, dw.k);
    const mw: uc.MoeWeight = .{
        .words = 0x1000,
        .scales = 0x2000,
        .signs = 0x3000,
        .lut_i8 = 0x4000,
        .n = 512,
        .k = 2048,
        .eff_n = 512,
        .eff_k = 2048,
        .bpw_x2 = 4,
        .codebook = .gauss128_i8,
        .num_experts = 256,
        .signs_shared = true,
    };
    const md: uc.MoeWeight = .{
        .words = 0x1800,
        .scales = 0x2800,
        .signs = 0x3800,
        .lut_i8 = 0x4000,
        .n = 2048,
        .k = 512,
        .eff_n = 2048,
        .eff_k = 512,
        .bpw_x2 = 4,
        .codebook = .gauss128_i8,
        .num_experts = 256,
        .signs_shared = true,
    };
    for ([_]u32{ 1, 2, 4, 8, 9, 16 }) |rows| {
        Mock.resetFast();
        try kernels.fast.launchFusedDenseRotM1(kernels.dense_splitk_reduce, stream, &.{dw}, &.{0}, dw.n, 0x5000, 0x6000, 0x7000, rows);
        try t.expectEqual(@as(u32, 1), Mock.fast_rot);
        try t.expectEqual(rows, Mock.fast_rot_gy);
        try t.expectEqual(want_rot_sk, Mock.fast_rot_gz);
        Mock.resetFast();
        try kernels.fast.launchSharedGateUpSwigluM1(stream, dw, dw, 0x5000, 0x6000, 0x7000, rows);
        try t.expectEqual(@as(u32, 1), Mock.fast_rot);
        try t.expectEqual(rows, Mock.fast_rot_gy);
        try t.expectEqual(@as(u32, 1), Mock.fast_swiglu);
        try t.expectEqual(rows, Mock.fast_swiglu_gy);
        Mock.resetFast();
        try kernels.fast.launchBf16PairM1(stream, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000, 256, 1, 2048, rows, 256, 1);
        try t.expectEqual(@as(u32, 1), Mock.fast_bf16_pair);
        try t.expectEqual(rows, Mock.fast_bf16_pair_gy);
        Mock.resetFast();
        try kernels.fast.launchMoeGuSwigluM1(kernels.splitk_reduce_swiglu, stream, mw, mw, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000, rows * 8, 8, 4);
        try kernels.fast.launchMoeDownRotM1(stream, md, 0x9000, 0x6000, 0xa000, rows * 8);
        try t.expectEqual(@as(u32, 2), Mock.fast_moe);
        try t.expectEqual(rows * 8, Mock.fast_moe_gy);
    }
}

test "CUDA UTQ prefill suppresses BF16 HC row kernels and decode uses fixed slab cap" {
    var d: C.Driver = undefined;
    d.api.cuModuleGetFunction = Mock.symbol;
    d.api.cuLaunchKernel = Mock.launch;
    const mod: C.Module = .{ .d = &d, .handle = null };
    const stream = C.Stream.borrowed(&d, null);
    var cp: utq.plan.CheckpointPlan = undefined;
    cp.trellis = .empty;
    defer cp.trellis.deinit(a);
    cp.shards = &.{"head.safetensors"};
    cp.budget = .{};
    const w_bytes = (248320 / 32) * (4096 / 8) * 6 * 16;
    const entry: utq.plan.TrellisEntry = .{ .prefix = "lm_head", .shard_rel = cp.shards[0], .data_start = 16384, .aligned_16kb = true, .kind = .dense, .rate = .{ .uniform = .{ .codebook = .gauss128_i8, .bpw_x2 = 6 } }, .is_moe = false, .experts = 1, .n_rt = 248320 / 32, .n_cb = 4096 / 8, .orig_n = 248320, .orig_k = 4096, .words_off = 16384, .words_bytes = w_bytes, .scales_off = 16384 + w_bytes, .scales_bytes = 248320 * 4, .signs_off = 16384 + w_bytes + 248320 * 4, .signs_bytes = 4096 / 8, .signs_name = "lm_head.signs", .signs_alias = null, .signs_per_expert = false, .tied_weights = null };
    try cp.trellis.put(a, "lm_head", entry);
    cp.budget.trellis_bytes = try entry.uniquePackedBytes();
    var store = try Store.dryRun(a, &cp);
    defer store.deinit();
    const G = family.cuda_gpu.Gpu(C);
    const u: G.UtqWeights = .{ .ranked = try mod.function("q4_route_ranked"), .mix = try mod.function("utq_qwen4_mix"), .store = store, .kernels = try uc.Kernels.fromModule(&d, mod), .x_rot = Mock.buffer(&d, 0x10000000, 128 * 4096 * 2), .partial = Mock.buffer(&d, 0x20000000, 8 * 248320 * 2 * 4), .gate_buf = Mock.buffer(&d, 0x30000000, 1 << 20), .up_buf = Mock.buffer(&d, 0x40000000, 1 << 20), .inter_buf = Mock.buffer(&d, 0x50000000, 1 << 20), .slot_out = Mock.buffer(&d, 0x60000000, 1 << 20), .max_rows = 128, .hidden = 4096, .intermediate = 512 };
    const fn_stub = try mod.function("stub");
    var backend: family.cuda_storage.Backend(C) = undefined;
    backend.stream = stream;
    var cfg_stub: family.Config = undefined;
    var g: G = .{ .backend = &backend, .c = &cfg_stub, .rounding = .native, .utq = u, .hcn_rows = .{ .base = @splat(@splat(@splat(fn_stub))) }, .hcn_downact = fn_stub, .hcn_down_inject = fn_stub, .hcn_k256 = fn_stub };
    const Model = family.model.Model(G.Storage);
    const mk = struct {
        fn bf16(drv: *C.Driver, n: u16, k: u16) Model.Matrix {
            return .{ .params = .{ .rows = 1, .n = n, .k = k, .format = .bf16, .group = 64, .scale_kind = .f16 }, .weight = Mock.buffer(drv, 0x70000000, @as(usize, n) * k * 2), .scales = Mock.buffer(drv, 0x71000000, 16), .biases = Mock.buffer(drv, 0x72000000, 16) };
        }
    }.bf16;
    var hc: Model.Hc = undefined;
    hc.down = mk(&d, 256, 8192);
    hc.up = mk(&d, 8192, 256);
    hc.inject = mk(&d, 4, 8192);
    const scratch: family.arena.Arena(G.Storage) = .{ .backend = &backend, .buffer = Mock.buffer(&d, 0x73000000, 1 << 20), .capacity = 1 << 20, .alignment = 256 };
    for ([_]usize{ 1, 16, 17, 128 }) |rows| {
        const h = Mock.tensor(&d, rows, 8192, .bf16);
        const low = Mock.tensor(&d, rows, 256, .bf16);
        try t.expect(g.hcnPair(&hc, h, &scratch, true) == null);
        try t.expect(!g.canHcnDownAct(hc.down, h, 4));
        try t.expect(!g.canHcnDownInject(hc.down, hc.inject.?, h, 4));
        try t.expect(!g.canHcnUpMix(hc.up, low, h, 4));
    }
    g.setUtqVerify(true);
    try t.expect(g.hcnPair(&hc, Mock.tensor(&d, 1, 8192, .bf16), &scratch, true) != null);
    try t.expect(g.hcnPair(&hc, Mock.tensor(&d, 16, 8192, .bf16), &scratch, true) != null);
    try t.expect(g.canHcnDownAct(hc.down, Mock.tensor(&d, 16, 8192, .bf16), 4));
    // Partial holds 8 rows of split=2 for k=4096 lm_head, not cap_rows=16: every M=1..17 uses dec_b1.
    for ([_]usize{ 1, 8, 9, 16, 17 }) |rows| {
        Mock.resetFast();
        Mock.dense_dec1 = 0;
        try g.utq.?.projectTrellis(stream, .{ .utq_name = @as(?[]const u8, "lm_head") }, Mock.tensor(&d, rows, 4096, .bf16), Mock.tensor(&d, rows, 248320, .bf16));
        try t.expectEqual(@as(u32, 0), Mock.fast_rot);
        try t.expectEqual(@as(u32, @intCast((rows + 15) / 16)), Mock.dense_dec1);
    }
}
