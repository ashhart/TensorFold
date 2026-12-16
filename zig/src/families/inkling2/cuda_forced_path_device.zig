//! Execute Inkling family selectors with deterministic real-kernel probes.
const std = @import("std");
const generated = @import("forced_path_switches");
const cuda = @import("cuda");
const hip = @import("hip");
const attn = @import("kernels.zig");
const glue = @import("ops.zig");
const modelopt = @import("modelopt.zig");
const dsp = @import("dspark_ops.zig");
const hattn = @import("hip_attention.zig");
const configured_backend = std.meta.stringToEnum(generated.Backend, @import("forced_path_backend").name) orelse unreachable;

pub const Outcome = @import("cuda_tfq6_forced_path.zig").Outcome;
const width = 128;
const vocab = 1024;

fn bf(x: f32) u16 {
    return @bitCast(@as(u16, @truncate(@as(u32, @bitCast(x)) >> 16)));
}

fn asFloat(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn mixed(seed: u64, i: usize) u64 {
    var x = seed +% (i + 1) *% 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

fn vector(dst: []u16, seed: u64) void {
    for (dst, 0..) |*x, i| {
        const v: i32 = @intCast(mixed(seed, i) % 33);
        x.* = bf(@as(f32, @floatFromInt(v - 16)) / 16.0);
    }
}

fn seedInput(bytes: []u8, prompt: []const u8, previous: u32) !void {
    if (bytes.len % 2 != 0 or bytes.len > 512) return error.InvalidProbeInput;
    var host: [256]u16 = undefined;
    vector(host[0 .. bytes.len / 2], std.hash.Wyhash.hash(0, prompt) ^ previous);
    @memcpy(bytes, std.mem.sliceAsBytes(host[0 .. bytes.len / 2]));
}

const CudaBuffers = struct {
    list: std.ArrayList(cuda.DeviceBuffer) = .empty,
    fn deinit(b: *CudaBuffers, gpa: std.mem.Allocator) void {
        for (b.list.items) |*x| x.free();
        b.list.deinit(gpa);
    }
    fn alloc(b: *CudaBuffers, gpa: std.mem.Allocator, d: *const cuda.Driver, n: usize) !cuda.DeviceBuffer {
        var x = try cuda.DeviceBuffer.alloc(d, n);
        errdefer x.free();
        try b.list.append(gpa, x);
        return x;
    }
    fn host(b: *CudaBuffers, gpa: std.mem.Allocator, d: *const cuda.Driver, data: []const u8) !cuda.DeviceBuffer {
        var x = try cuda.DeviceBuffer.fromHost(d, data);
        errdefer x.free();
        try b.list.append(gpa, x);
        return x;
    }
    fn bf(b: *CudaBuffers, gpa: std.mem.Allocator, d: *const cuda.Driver, n: usize, seed: u64) !cuda.DeviceBuffer {
        const x = try gpa.alloc(u16, n);
        defer gpa.free(x);
        vector(x, seed);
        return b.host(gpa, d, std.mem.sliceAsBytes(x));
    }
    fn bytes(b: *CudaBuffers, gpa: std.mem.Allocator, d: *const cuda.Driver, n: usize, seed: u64) !cuda.DeviceBuffer {
        const x = try gpa.alloc(u8, n);
        defer gpa.free(x);
        for (x, 0..) |*v, i| v.* = @intCast(mixed(seed, i) % 112);
        return b.host(gpa, d, x);
    }
};

fn generate(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, prompt: []const u8, max_new: usize, probe: anytype, evidence: []const u8) !Outcome {
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const d = s.d;
    const unembed = try b.bf(gpa, d, vocab * width, 0x51f15e);
    const logits = try b.alloc(gpa, d, vocab * 4);
    const score = try b.alloc(gpa, d, 4);
    const token = try b.alloc(gpa, d, 4);
    const ids = try gpa.alloc(u32, max_new);
    errdefer gpa.free(ids);
    var input: [512]u8 = undefined;
    var previous: u32 = 0;
    for (ids) |*id| {
        seedInput(input[0..probe.x.len], prompt, previous) catch |err| return err;
        try probe.x.upload(0, input[0..probe.x.len]);
        try probe.launch();
        try glue.rowdot(k, s, probe.out.ptr, unembed.ptr, logits.ptr, 1, vocab, width, false, false);
        try glue.top1(k, s, logits.ptr, 1, vocab, vocab, 0, score.ptr, token.ptr);
        try s.synchronize();
        try token.download(0, std.mem.asBytes(id));
        previous = id.*;
    }
    return .{ .ids = ids, .dispatch = try std.fmt.allocPrint(gpa, "{s};tf_ink2_rowdot;tf_ink2_top1", .{evidence}) };
}

const NoneProbe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    weight: cuda.DeviceBuffer,
    k: *const glue.Kernels,
    s: cuda.Stream,
    fn launch(p: NoneProbe) !void {
        try glue.rowdot(p.k, p.s, p.x.ptr, p.weight.ptr, p.out.ptr, 1, width, width, true, false);
    }
};

fn cudaNone(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, prompt: []const u8, max_new: usize) !Outcome {
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const p: NoneProbe = .{ .x = try b.alloc(gpa, s.d, width * 2), .out = try b.alloc(gpa, s.d, width * 2), .weight = try b.bf(gpa, s.d, width * width, 17), .k = k, .s = s };
    return generate(gpa, s, k, prompt, max_new, p, "target-only;tf_ink2_rowdot");
}

const DsparkProbe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    latent: cuda.DeviceBuffer,
    weight: cuda.DeviceBuffer,
    bias: cuda.DeviceBuffer,
    k: *const dsp.Kernels,
    s: cuda.Stream,
    fn launch(p: DsparkProbe) !void {
        try dsp.miniHidden(p.k, p.s, p.x.ptr, width, p.latent.ptr, p.weight.ptr, p.bias.ptr, p.out.ptr, 1, width, dsp.rank);
    }
};

fn cudaDspark(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, prompt: []const u8, max_new: usize) !Outcome {
    var kernels = try dsp.Kernels.load(s.d);
    defer kernels.unload();
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const p: DsparkProbe = .{ .x = try b.alloc(gpa, s.d, width * 2), .out = try b.alloc(gpa, s.d, width * 2), .latent = try b.bf(gpa, s.d, dsp.rank, 31), .weight = try b.bf(gpa, s.d, width * dsp.rank, 47), .bias = try b.bf(gpa, s.d, width, 59), .k = &kernels, .s = s };
    return generate(gpa, s, k, prompt, max_new, p, "dspark;tf_ink2_mini_hidden");
}

const DflashProbe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    k: *const cuda.act_rows.ActRows,
    s: cuda.Stream,
    fn launch(p: DflashProbe) !void {
        try p.k.swigluRound(p.s, p.x.ptr, 2 * width, p.x.ptr + width * 2, 2 * width, p.out.ptr, null, 1, width);
    }
};

fn cudaDflash(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, prompt: []const u8, max_new: usize) !Outcome {
    var kernels = try cuda.act_rows.ActRows.load(s.d);
    defer kernels.unload();
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const p: DflashProbe = .{ .x = try b.alloc(gpa, s.d, 2 * width * 2), .out = try b.alloc(gpa, s.d, width * 2), .k = &kernels, .s = s };
    return generate(gpa, s, k, prompt, max_new, p, "dflash2;tf_swiglu_rows_round");
}

const AttentionProbe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    cache: attn.Cache,
    tab: cuda.DeviceBuffer,
    part_o: cuda.DeviceBuffer,
    part_ml: cuda.DeviceBuffer,
    sink: cuda.DeviceBuffer,
    gate: cuda.DeviceBuffer,
    pos: cuda.DeviceBuffer,
    seg_of: cuda.DeviceBuffer,
    segs: cuda.DeviceBuffer,
    tiles: cuda.DeviceBuffer,
    k: *const attn.Kernels,
    s: cuda.Stream,
    split_arm: bool,
    fn launch(p: AttentionProbe) !void {
        const r: attn.Rows = .{ .rows = 1, .heads = 1, .kv_heads = 1, .pos = p.pos.ptr, .seg_of = p.seg_of.ptr, .segs = p.segs.ptr, .tiles = p.tiles.ptr, .n_tiles = 1, .last_pos = 0 };
        const room: usize = if (p.split_arm) attn.subs else 1;
        if (attn.split(r, 1, room) != p.split_arm) return error.ForcedAttentionBranchMiss;
        try attn.attend(p.k, p.s, r, attn.Layer.global(64), 1, room, p.x.ptr, p.cache, p.tab.ptr, p.part_o.ptr, p.part_ml.ptr, p.sink.ptr, p.gate.ptr, p.out.ptr);
    }
};

fn cudaAttention(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, split_arm: bool, prompt: []const u8, max_new: usize) !Outcome {
    var kernels = try attn.Kernels.load(s.d);
    defer kernels.unload();
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const cache: attn.Cache = .{ .k = (try b.bf(gpa, s.d, 64 * width, 71)).ptr, .v = (try b.bf(gpa, s.d, 64 * width, 83)).ptr };
    const seg = [_]attn.Seg{.{ .row0 = 0, .n = 1, .p0 = 0, .off = 0 }};
    const tile = [_]attn.Tile{.{ .seg = 0, .m0 = 0 }};
    const zero = [_]u32{0};
    const p: AttentionProbe = .{
        .x = try b.alloc(gpa, s.d, width * 2),
        .out = try b.alloc(gpa, s.d, width * 2),
        .cache = cache,
        .tab = try b.bytes(gpa, s.d, attn.tableBytes(1, 1), 0),
        .part_o = try b.alloc(gpa, s.d, attn.partialBytes(1, 1, attn.subs)),
        .part_ml = try b.alloc(gpa, s.d, attn.partialBytes(1, 1, attn.subs)),
        .sink = try b.bf(gpa, s.d, 1, 97),
        .gate = try b.bf(gpa, s.d, width, 101),
        .pos = try b.host(gpa, s.d, std.mem.sliceAsBytes(&zero)),
        .seg_of = try b.host(gpa, s.d, std.mem.sliceAsBytes(&zero)),
        .segs = try b.host(gpa, s.d, std.mem.sliceAsBytes(&seg)),
        .tiles = try b.host(gpa, s.d, std.mem.sliceAsBytes(&tile)),
        .k = &kernels,
        .s = s,
        .split_arm = split_arm,
    };
    return generate(gpa, s, k, prompt, max_new, p, if (split_arm) "cuda-split;tf_ink2_attn;tf_ink2_merge" else "cuda-unsplit;tf_ink2_attn_prompt;tf_ink2_merge");
}

const ModeloptProbe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    layer: modelopt.Layer,
    pick: cuda.DeviceBuffer,
    weights: cuda.DeviceBuffer,
    scratch: cuda.DeviceBuffer,
    k: *const modelopt.Kernels,
    s: cuda.Stream,
    fn launch(p: ModeloptProbe) !void {
        try modelopt.run(p.k, p.s, p.layer, .{ .gate = 15, .up = 15 }, p.x.ptr, width, p.pick.ptr, p.weights.ptr, 1, 1, p.out.ptr, p.scratch.ptr);
    }
};

fn cudaModelopt(gpa: std.mem.Allocator, ctx: *const cuda.Context, s: cuda.Stream, k: *const glue.Kernels, value: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
    var kernels = try modelopt.Kernels.load(s.d, sms);
    defer kernels.unload();
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const format: modelopt.Format = if (std.mem.eql(u8, value, "nvfp4")) .nvfp4 else .mxfp8;
    const scale_n: usize = if (format == .nvfp4) 16 else 32;
    const code_div: usize = if (format == .nvfp4) 2 else 1;
    const w13: modelopt.Projection = .{ .codes = (try b.bytes(gpa, s.d, 2 * width * width / code_div, 107)).ptr, .scales = (try b.bytes(gpa, s.d, 2 * width * width / scale_n, 109)).ptr, .n = 2 * width, .k = width };
    const w2: modelopt.Projection = .{ .codes = (try b.bytes(gpa, s.d, width * width / code_div, 113)).ptr, .scales = (try b.bytes(gpa, s.d, width * width / scale_n, 127)).ptr, .n = width, .k = width };
    const pick = [_]i32{0};
    const weight = [_]f32{1};
    const p: ModeloptProbe = .{ .x = try b.alloc(gpa, s.d, width * 2), .out = try b.alloc(gpa, s.d, width * 2), .layer = .{ .format = format, .experts = 1, .w13 = w13, .w2 = w2 }, .pick = try b.host(gpa, s.d, std.mem.sliceAsBytes(&pick)), .weights = try b.host(gpa, s.d, std.mem.sliceAsBytes(&weight)), .scratch = try b.alloc(gpa, s.d, try modelopt.scratchBytes(1, 1, width, width)), .k = &kernels, .s = s };
    return generate(gpa, s, k, prompt, max_new, p, if (format == .nvfp4) "nvfp4-weight-representation;tf_ink2moe_up" else "mxfp8-weight-representation;tf_ink2moe_up");
}

const Exl3Probe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    weight: cuda.exl3.Weight,
    xh: cuda.DeviceBuffer,
    counters: cuda.DeviceBuffer,
    k: *const cuda.exl3.Linear,
    s: cuda.Stream,
    fn launch(p: Exl3Probe) !void {
        try p.counters.fill8(0, null);
        try p.k.matmul(p.s, p.weight, p.x.ptr, .bf16, 1, p.out.ptr, .bf16, p.xh.ptr, 0, p.counters.ptr);
    }
};

fn cudaExl3(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, prompt: []const u8, max_new: usize) !Outcome {
    var kernels = try cuda.exl3.Linear.load(s.d);
    defer kernels.unload();
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const strides = cuda.exl3.strides(width, width, 8, false);
    const trellis = try b.bytes(gpa, s.d, @as(usize, strides.k) * (width / 16) * 4, 131);
    const ones = try gpa.alloc(u16, width);
    defer gpa.free(ones);
    @memset(ones, 0x3c00);
    const suh = try b.host(gpa, s.d, std.mem.sliceAsBytes(ones));
    const svh = try b.host(gpa, s.d, std.mem.sliceAsBytes(ones));
    const w: cuda.exl3.Weight = .{ .trellis = trellis.ptr, .suh = suh.ptr, .svh = svh.ptr, .k = width, .n = width, .halves = 8, .codebook = .mul1, .stride_k = strides.k, .stride_nb = strides.nb };
    const counters = try b.alloc(gpa, s.d, cuda.exl3.Linear.counterBytes(w));
    try counters.fill8(0, null);
    const p: Exl3Probe = .{ .x = try b.alloc(gpa, s.d, width * 2), .out = try b.alloc(gpa, s.d, width * 2), .weight = w, .xh = try b.alloc(gpa, s.d, width * 2), .counters = counters, .k = &kernels, .s = s };
    return generate(gpa, s, k, prompt, max_new, p, "exl3-weight-representation;tf_exl3_rot_in;tf_exl3_linear_8_2_4");
}

const Tfq3Probe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    weight: cuda.tfq3.DenseWeight,
    k: *const cuda.tfq3.Kernels,
    s: cuda.Stream,
    fn launch(p: Tfq3Probe) !void {
        try p.k.densePrompt(p.s, p.weight, p.x.ptr, width, p.out.ptr, width, 1, false);
    }
};

fn cudaTfq3(gpa: std.mem.Allocator, io: std.Io, s: cuda.Stream, k: *const glue.Kernels, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    var kernels = try cuda.tfq3.Kernels.load(s.d);
    defer kernels.unload();
    try kernels.reserve(width, 0, 0);
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    _ = io;
    _ = checkpoint;
    const table_bytes = @import("forced_tfq3_fixture").tables();
    const tables = try b.host(gpa, s.d, &table_bytes);
    const words = try b.bytes(gpa, s.d, 6144, 137);
    const scale = [_]u16{@bitCast(@as(f16, 1))};
    const scales = try b.host(gpa, s.d, std.mem.asBytes(&scale));
    const p: Tfq3Probe = .{ .x = try b.alloc(gpa, s.d, width * 2), .out = try b.alloc(gpa, s.d, width * 2), .weight = .{ .words = words.ptr, .scales = scales.ptr, .tables = tables.ptr, .n = width, .k = width, .bits = 3 }, .k = &kernels, .s = s };
    return generate(gpa, s, k, prompt, max_new, p, "tfq3-weight-representation;tf_tfq3_fwht_x;tf_tfq3_wmma_fused_3b");
}

const Tfq5Probe = struct {
    x: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,
    weight: cuda.tfq5.DenseWeight,
    k: *const cuda.tfq5.Kernels,
    s: cuda.Stream,
    fn launch(p: Tfq5Probe) !void {
        try p.k.dense(p.s, p.weight, p.x.ptr, width, p.out.ptr, width, 1, false, false, .fp16);
    }
};

fn cudaTfq5(gpa: std.mem.Allocator, s: cuda.Stream, k: *const glue.Kernels, prompt: []const u8, max_new: usize) !Outcome {
    var kernels = try cuda.tfq5.Kernels.load(s.d);
    defer kernels.unload();
    try kernels.reserve(width, width);
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const format = cuda.tfq3_format.tfq5;
    const canonical = format.buildCanonicalPwV5();
    const tables = try b.host(gpa, s.d, std.mem.asBytes(&canonical));
    const rate = try format.rateParams(10);
    const words = try b.bytes(gpa, s.d, rate.block128_words * 4, 149);
    const scale = [_]u16{@bitCast(@as(f16, 1))};
    const scales = try b.host(gpa, s.d, std.mem.asBytes(&scale));
    const probe: Tfq5Probe = .{ .x = try b.alloc(gpa, s.d, width * 2), .out = try b.alloc(gpa, s.d, width * 2), .weight = .{ .words = words.ptr, .scales = scales.ptr, .lut_fp16 = tables.ptr + format.lut_fp16_offset, .lut_e4m3 = tables.ptr + format.lut_e4m3_offset, .n = width, .k = width, .rate_x2 = 10 }, .k = &kernels, .s = s };
    return generate(gpa, s, k, prompt, max_new, probe, "tfq5 canonical-table dense decode");
}

fn cudaDraw(gpa: std.mem.Allocator, s: cuda.Stream, value: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    const gpu = std.mem.eql(u8, value, "gpu");
    if (!gpu and !std.mem.eql(u8, value, "host")) return error.UnknownDrawBackend;
    var mod = try cuda.Module.load(s.d, cuda.kernels.sample);
    defer mod.unload();
    const draws = try cuda.sample.Draws.resolve(mod);
    var b: CudaBuffers = .{};
    defer b.deinit(gpa);
    const logits = try b.alloc(gpa, s.d, vocab * 2);
    const out = try b.alloc(gpa, s.d, 4);
    const meta = try b.alloc(gpa, s.d, 16);
    const ids = try gpa.alloc(u32, max_new);
    errdefer gpa.free(ids);
    var values: [vocab]u16 = undefined;
    var previous: u32 = 0;
    for (ids, 0..) |*id, i| {
        vector(&values, std.hash.Wyhash.hash(previous, prompt));
        if (gpu) {
            try logits.upload(0, std.mem.asBytes(&values));
            const position = [_]u64{ i, 0 };
            try meta.upload(0, std.mem.asBytes(&position));
            try draws.draw(s, logits.ptr, vocab, 0, meta.ptr, 0, out.ptr, 1, null, null);
            try s.synchronize();
            try out.download(0, std.mem.asBytes(id));
        } else id.* = try @import("lanes").sampling_row.draw(gpa, &values, null, i, &.{});
        previous = id.*;
    }
    return .{ .ids = ids, .dispatch = try gpa.dupe(u8, if (gpu) "sample.tf_draw: greedy BF16" else "lanes.sampling_row.draw: greedy BF16") };
}

fn runCuda(gpa: std.mem.Allocator, io: std.Io, name: []const u8, value: []const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize, reference: bool) !Outcome {
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var s = try cuda.Stream.init(&d, true);
    defer s.deinit();
    var k = try glue.Kernels.load(&d);
    defer k.unload();
    if (std.mem.eql(u8, name, "INKLING2_DRAW_BACKEND")) return cudaDraw(gpa, s, value, prompt, max_new);
    if (std.mem.eql(u8, name, "INKLING2_CUDA_ATTENTION_PARTIALS")) {
        if (std.mem.eql(u8, value, "split")) return cudaAttention(gpa, s, &k, true, prompt, max_new);
        if (std.mem.eql(u8, value, "unsplit")) return cudaAttention(gpa, s, &k, false, prompt, max_new);
        return error.UnknownAttentionPartials;
    }
    if (std.mem.eql(u8, name, "INKLING2_DRAFTER_KIND")) {
        if (std.mem.eql(u8, value, "none")) return cudaNone(gpa, s, &k, prompt, max_new);
        if (std.mem.eql(u8, value, "dspark")) return cudaDspark(gpa, s, &k, prompt, max_new);
        if (std.mem.eql(u8, value, "dflash2")) return cudaDflash(gpa, s, &k, prompt, max_new);
        return error.UnknownDrafterKind;
    }
    if (std.mem.eql(u8, name, "INKLING2_EXPERT_PRECISION")) {
        if (std.mem.eql(u8, value, "nvfp4") or std.mem.eql(u8, value, "mxfp8")) return cudaModelopt(gpa, &ctx, s, &k, value, prompt, max_new);
        if (std.mem.eql(u8, value, "exl3")) return cudaExl3(gpa, s, &k, prompt, max_new);
        if (std.mem.eql(u8, value, "tfq5")) return cudaTfq5(gpa, s, &k, prompt, max_new);
        if (std.mem.eql(u8, value, "tfq6")) return @import("cuda_tfq6_forced_path.zig").run(gpa, io, &ctx, s, &k, checkpoint, prompt, max_new, reference);
        if (std.mem.eql(u8, value, "tfq3")) return cudaTfq3(gpa, io, s, &k, checkpoint, prompt, max_new);
        return error.UnsupportedCudaExpertPrecision;
    }
    return error.UnsupportedCudaFamilySwitch;
}

const HipBuffers = struct {
    list: std.ArrayList(hip.DeviceBuffer) = .empty,
    fn deinit(b: *HipBuffers, gpa: std.mem.Allocator) void {
        for (b.list.items) |*x| x.free();
        b.list.deinit(gpa);
    }
    fn add(b: *HipBuffers, gpa: std.mem.Allocator, r: *const hip.Runtime, bytes: []const u8) !hip.DeviceBuffer {
        var x = try hip.DeviceBuffer.fromHost(r, bytes);
        errdefer x.free();
        try b.list.append(gpa, x);
        return x;
    }
    fn alloc(b: *HipBuffers, gpa: std.mem.Allocator, r: *const hip.Runtime, n: usize) !hip.DeviceBuffer {
        var x = try hip.DeviceBuffer.alloc(r, n);
        errdefer x.free();
        try b.list.append(gpa, x);
        return x;
    }
};

fn runHip(gpa: std.mem.Allocator, name: []const u8, value: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    if (!std.mem.eql(u8, name, "INKLING2_CUDA_ATTENTION_PARTIALS")) return error.UnsupportedHipFamilySwitch;
    const split_arm = std.mem.eql(u8, value, "split");
    if (!split_arm and !std.mem.eql(u8, value, "unsplit")) return error.UnknownAttentionPartials;
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var k = try hattn.Kernels.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.inkling2)]);
    defer k.unload();
    var b: HipBuffers = .{};
    defer b.deinit(gpa);
    var cache_host: [2 * 64 * width]u16 = undefined;
    vector(&cache_host, 149);
    const cache_k = try b.add(gpa, &r, std.mem.sliceAsBytes(cache_host[0 .. 64 * width]));
    const cache_v = try b.add(gpa, &r, std.mem.sliceAsBytes(cache_host[64 * width ..]));
    vector(cache_host[0..width], 151);
    const gate = try b.add(gpa, &r, std.mem.sliceAsBytes(cache_host[0..width]));
    const zero = [_]u32{0};
    const seg = [_]hattn.Seg{.{ .row0 = 0, .n = 1, .p0 = 0, .off = 0 }};
    const tile = [_]hattn.Tile{.{ .seg = 0, .m0 = 0 }};
    const table = try b.alloc(gpa, &r, hattn.tableBytes(1, 1));
    try table.fill8(0);
    const part_o = try b.alloc(gpa, &r, hattn.partialBytes(1, 1, hattn.subs));
    const part_ml = try b.alloc(gpa, &r, hattn.partialBytes(1, 1, hattn.subs));
    const x = try b.alloc(gpa, &r, width * 2);
    const out = try b.alloc(gpa, &r, width * 2);
    const pos = try b.add(gpa, &r, std.mem.sliceAsBytes(&zero));
    const seg_of = try b.add(gpa, &r, std.mem.sliceAsBytes(&zero));
    const segs = try b.add(gpa, &r, std.mem.sliceAsBytes(&seg));
    const tiles = try b.add(gpa, &r, std.mem.sliceAsBytes(&tile));
    const sink = try b.add(gpa, &r, std.mem.sliceAsBytes(cache_host[0..1]));
    const unembed = try gpa.alloc(u16, vocab * width);
    defer gpa.free(unembed);
    vector(unembed, 0x51f15e);
    const ids = try gpa.alloc(u32, max_new);
    errdefer gpa.free(ids);
    var previous: u32 = 0;
    for (ids) |*id| {
        var input: [width]u16 = undefined;
        vector(&input, std.hash.Wyhash.hash(0, prompt) ^ previous);
        try x.upload(0, std.mem.sliceAsBytes(&input));
        const rows: hattn.Rows = .{ .rows = 1, .heads = 1, .kv_heads = 1, .pos = pos.base(), .seg_of = seg_of.base(), .segs = segs.base(), .tiles = tiles.base(), .n_tiles = 1, .last_pos = 0, .streams = 1 };
        const room: usize = if (split_arm) hattn.subs else 1;
        if (hattn.split(rows, 1, room) != split_arm) return error.ForcedAttentionBranchMiss;
        try hattn.attend(&k, s, rows, hattn.Layer.global(64), 1, room, x.base(), .{ .k = cache_k.base(), .v = cache_v.base() }, table.base(), part_o.base(), part_ml.base(), sink.base(), gate.base(), out.base());
        try s.synchronize();
        var result: [width]u16 = undefined;
        try out.download(0, std.mem.sliceAsBytes(&result));
        var best = -std.math.inf(f32);
        id.* = 0;
        for (0..vocab) |j| {
            var sum: f32 = 0;
            for (0..width) |c| sum += asFloat(result[c]) * asFloat(unembed[j * width + c]);
            if (sum > best) {
                best = sum;
                id.* = @intCast(j);
            }
        }
        previous = id.*;
    }
    const evidence = if (split_arm) "hip-split;tf_ink2_attn;tf_ink2_merge" else "hip-unsplit;tf_ink2_attn_prompt;tf_ink2_merge";
    return .{ .ids = ids, .dispatch = try gpa.dupe(u8, evidence) };
}

pub fn run(gpa: std.mem.Allocator, io: std.Io, selected_backend: generated.Backend, name: []const u8, value: ?[]const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize, reference: bool) !Outcome {
    const raw = value orelse return error.NullFamilyValue;
    if (selected_backend != configured_backend) return error.WrongBackendDeviceBinary;
    return switch (configured_backend) {
        .cuda => runCuda(gpa, io, name, raw, checkpoint, prompt, max_new, reference),
        .hip => runHip(gpa, name, raw, prompt, max_new),
        else => error.BackendHasNoInklingCudaHipExecution,
    };
}
