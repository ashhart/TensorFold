//! Synthetic compressed-tensors index admission, stored BF16/FP8/NVFP4 layouts and plain BF16 configs.
const std = @import("std");
const core = @import("core");
const modelopt = @import("src/families/qwen3_5/cuda_modelopt.zig");
const geometry = @import("src/families/qwen3_5/cuda_geometry.zig");
const t = std.testing;
const g: geometry.Geometry = .{ .hidden = 16, .intermediate = 16, .layers = 1, .vocab = 2, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 128, .linear = @splat(false) };
const config = "{\"quantization_config\":{\"quant_method\":\"compressed-tensors\"}}";
const index = "{\"weight_map\":{\"lm_head.weight_packed\":\"model.safetensors\",\"lm_head.weight_scale\":\"model.safetensors\",\"model.language_model.embed_tokens.weight\":\"model.safetensors\",\"model.language_model.layers.0.self_attn.q_proj.weight\":\"model.safetensors\",\"model.language_model.layers.0.self_attn.q_proj.weight_scale\":\"model.safetensors\"}}";
const header = "{\"lm_head.weight_packed\":{\"dtype\":\"U8\",\"shape\":[2,8],\"data_offsets\":[0,16]},\"lm_head.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,1],\"data_offsets\":[16,18]},\"model.language_model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[2,16],\"data_offsets\":[18,82]},\"model.language_model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,16],\"data_offsets\":[82,114]},\"model.language_model.layers.0.self_attn.q_proj.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[114,118]}}";
fn pathOf(tmp: anytype) ![]u8 {
    return std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}
fn read(gpa: std.mem.Allocator, bytes: []const u8) !void {
    _ = try modelopt.ctKindsBytes(gpa, bytes, g);
}

test "CT admission: malformed index root and weight map tags refuse without a panic" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try pathOf(tmp);
    defer t.allocator.free(path);
    for ([_][]const u8{ "[]", "null", "{}", "{\"weight_map\":[]}", "{\"weight_map\":null}" }) |bad| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = bad });
        try t.expectError(error.UnsupportedQwenQuantization, modelopt.ctKinds(t.allocator, t.io, path, g));
    }
}

test "CT admission: small real index config and safetensors preserve mixed stored formats and OOM ownership" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try pathOf(tmp);
    defer t.allocator.free(path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var bytes: [8 + header.len + 118]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &bytes });
    const initial = try modelopt.kinds(t.allocator, config, g);
    try t.expect(initial.ct);
    const kinds = try modelopt.ctKinds(t.allocator, t.io, path, g);
    try t.expectEqual(geometry.Kind.nvfp4, kinds.head);
    try t.expectEqual(geometry.Kind.fp8c, kinds.of(0, .q));
    try t.expectEqual(geometry.Kind.bf16, kinds.of(0, .k));
    var ck = try core.Checkpoint.openModel(t.allocator, t.io, path);
    defer ck.close();
    _ = try ck.expect("lm_head.weight_packed", .u8, &.{ 2, 8 });
    _ = try ck.expect("lm_head.weight_scale", .f8_e4m3, &.{ 2, 1 });
    _ = try ck.expect("model.language_model.embed_tokens.weight", .bf16, &.{ 2, 16 });
    _ = try ck.expect("model.language_model.layers.0.self_attn.q_proj.weight", .f8_e4m3, &.{ 2, 16 });
    _ = try ck.expect("model.language_model.layers.0.self_attn.q_proj.weight_scale", .bf16, &.{ 2, 1 });
    var reached = false;
    for (0..256) |i| {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
        if (read(failing.allocator(), index)) |_| {
            try t.expect(!failing.has_induced_failure);
        } else |err| if (err != error.OutOfMemory) return err;
        try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) {
            reached = true;
            break;
        }
    }
    try t.expect(reached);
}
const cuda = @import("cuda");
const Engine = @import("src/families/qwen3_5/cuda_engine.zig").Engine;
const Recorded = struct {
    const Call = struct {
        id: usize,
        grid: u32,
        input: u64,
        rows: c_int,
        k: c_int,
        segs: cuda.qmmf_group.Segs,
    };
    var count: usize = 0;
    var id: usize = 0;
    var input: u64 = 0;
    var calls: [8]Call = undefined;
    fn record(f: cuda.abi.Function, grid: c_uint, args: ?[*]?*anyopaque) cuda.abi.Result {
        const call_id = @intFromPtr(f);
        const call_input = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
        calls[count] = .{
            .id = call_id,
            .grid = grid,
            .input = call_input,
            .rows = 0,
            .k = 0,
            .segs = std.mem.zeroes(cuda.qmmf_group.Segs),
        };
        if (call_id == 10 or call_id == 11) {
            calls[count].segs = @as(*const cuda.qmmf_group.Segs, @ptrCast(@alignCast(args.?[1].?))).*;
            calls[count].rows = @as(*const c_int, @ptrCast(@alignCast(args.?[2].?))).*;
            calls[count].k = @as(*const c_int, @ptrCast(@alignCast(args.?[3].?))).*;
        }
        count += 1;
        id = call_id;
        input = call_input;
        return 0;
    }
    fn launch(f: cuda.abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return record(f, gx, args);
    }
    fn launchEx(c: *const cuda.abi.LaunchConfig, f: cuda.abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return record(f, c.grid_x, args);
    }
    fn copy(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
};
fn function(d: *const cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}
fn fullKernels(d: *cuda.Driver) modelopt.Kernels {
    d.api.cuLaunchKernel = Recorded.launch;
    d.api.cuLaunchKernelEx = Recorded.launchEx;
    d.api.cuMemcpyHtoD_v2 = Recorded.copy;
    d.api.cuStreamSynchronize = Recorded.sync;
    var out: modelopt.Kernels = .{ .lane = undefined, .prompt = undefined, .pack = undefined, .embed = undefined };
    out.lane.clusters = false;
    for (&out.lane.fns) |*set| for (set) |*f| {
        f.* = function(d, 2);
    };
    out.lane.half = @splat(@splat(@splat(function(d, 2))));
    out.lane.half_below = 0; // the released launch parameters: the 64-column tile's
    out.prompt.fp4 = function(d, 3);
    out.prompt.fp8 = function(d, 3);
    out.prompt.lean = function(d, 3);
    out.prompt.lean_f32 = function(d, 3);
    out.prompt.sms = 48;
    out.pack.fp8_lane = function(d, 1);
    return out;
}

test "full mode: stored FP8 packing ignores even malformed activation scales" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try pathOf(tmp);
    defer t.allocator.free(path);
    const h = "{\"probe.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,64],\"data_offsets\":[0,128]},\"probe.weight_scale\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[128,132]},\"probe.input_scale\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[132,140]}}";
    var bytes: [8 + h.len + 140]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], h.len, .little);
    @memcpy(bytes[8..][0..h.len], h);
    std.mem.writeInt(u32, bytes[8 + h.len + 128 ..][0..4], @bitCast(@as(f32, 1)), .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &bytes });
    var ck = try core.Checkpoint.openModel(t.allocator, t.io, path);
    defer ck.close();
    var d: cuda.Driver = undefined;
    var e: Engine = undefined;
    e.gpa = t.allocator;
    e.d = &d;
    e.stream = .{ .d = &d, .handle = null };
    e.mo = fullKernels(&d);
    e.arena = .{ .d = &d, .ptr = 0x2000, .len = 16384 };
    e.arena_at = 0;
    var stage: cuda.DeviceBuffer = .{ .d = &d, .ptr = 0x1000, .len = 128 };
    Recorded.count = 0;
    const result = try modelopt.linear(&e, &ck, &stage, "", "probe", 2, 64, .fp8);
    try t.expectEqual(@as(usize, 1), Recorded.count);
    try t.expectEqual(@as(usize, 1), Recorded.id);
    try t.expectEqual(@as(f32, 0), result.ql.fp8.act);
    try t.expect(!ck.used.contains("probe.input_scale"));
    try t.expectEqual(@as(u64, 0x2000), result.ql.fp8.codes);
}

test "full mode: every stored format launches directly on bf16 rows at the prompt seam" {
    var d: cuda.Driver = undefined;
    var e: Engine = undefined;
    e.stream = .{ .d = &d, .handle = null };
    e.mo = fullKernels(&d);
    const Kind = geometry.Kind;
    for ([_]Kind{ .nvfp4, .fp8, .fp8c, .bf16 }) |kind| {
        const mode: cuda.qmmf.Mode = switch (kind) {
            .nvfp4 => .fp4,
            .fp8 => .fp8,
            .fp8c => .fp8g,
            .bf16 => .bf16,
            else => unreachable,
        };
        const q: cuda.qmmf.Weight = .{ .mode = mode, .codes = 0x3000, .scales = 0x4000, .n = 64, .k = 64, .npad = 128, .act = 1 };
        const weight: cuda.qlinear.Weight = switch (kind) {
            .nvfp4 => .{ .nvfp4 = q },
            .fp8 => .{ .fp8 = q },
            .fp8c => .{ .fp8g = q },
            .bf16 => .{ .bf16 = q },
            else => unreachable,
        };
        for (1..18) |rows| for ([_]bool{ false, true }) |prompt| {
            Recorded.count = 0;
            try modelopt.project(&e, weight, 0x5000, 0x6000, rows, prompt);
            try t.expectEqual(@as(usize, 1), Recorded.count);
            try t.expectEqual(@as(u64, 0x5000), Recorded.input);
            const gemm = prompt and rows > 16 and (kind == .fp8 or kind == .nvfp4);
            try t.expectEqual(if (gemm) @as(usize, 3) else 2, Recorded.id);
        };
    }
}

test "full mode: the real Qwen options expose only full precision" {
    const P = @typeInfo(@FieldType(@import("src/families/qwen3_5/cuda_native.zig").Options, "precision")).optional.child;
    const values = std.enums.values(P);
    try t.expectEqual(@as(usize, 1), values.len);
    try t.expectEqualStrings("full", @tagName(values[0]));
}

const PartMemory = struct {
    var allocations: usize = 0;
    fn alloc(ptr: *u64, _: usize) callconv(.c) cuda.abi.Result {
        allocations += 1;
        ptr.* = 0x100000;
        return 0;
    }
    fn free(_: u64) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

fn projection(mode: cuda.qmmf.Mode, n: u32, k: u32) @import("src/families/qwen3_5/cuda_engine.zig").Proj {
    const w: cuda.qmmf.Weight = .{ .mode = mode, .codes = 1, .scales = 2, .n = n, .k = k, .npad = @intCast(cuda.modelopt.padded(n)) };
    return .{ .ql = switch (mode) {
        .fp4 => .{ .nvfp4 = w },
        .fp8 => .{ .fp8 = w },
        .fp8g => .{ .fp8g = w },
        .bf16 => .{ .bf16 = w },
        else => unreachable,
    } };
}

test "full mode: production mixed GDN dispatch makes two grouped launches" {
    var d: cuda.Driver = undefined;
    var e: Engine = undefined;
    e.d = &d;
    e.stream = .{ .d = &d, .handle = null };
    e.kit = null;
    e.int8 = .{};
    e.affine.split = null;
    e.affine.volta = null;
    e.affine.pdl = false;
    e.xs = 0;
    e.tables.ptr = 0;
    e.mo = fullKernels(&d);
    e.mo.?.lane.clusters = true;
    e.mo.?.lane.pdl = false;
    e.mo.?.lane.fuse_split_n = 0;
    e.mo.?.lane.half_below = cuda.qmmf.half_below_default;
    var grouped: cuda.qmmf_group.Group = .{ .fns = undefined };
    for (&grouped.fns) |*set| for (set) |*f| {
        f.* = function(&d, 2);
    };
    grouped.fns[1][1] = function(&d, 10);
    grouped.fns[3][1] = function(&d, 11);
    e.mo.?.group = grouped;
    var ls = [4]@import("src/families/qwen3_5/cuda_engine.zig").Proj{
        projection(.fp8, 10240, 5120),
        projection(.fp8, 6144, 5120),
        projection(.bf16, 48, 5120),
        projection(.bf16, 48, 5120),
    };
    const codes = [_]u64{ 0x1100, 0x1200, 0x1300, 0x1400 };
    ls[0].ql.fp8.codes = codes[0];
    ls[1].ql.fp8.codes = codes[1];
    ls[2].ql.bf16.codes = codes[2];
    ls[3].ql.bf16.codes = codes[3];
    const outs = [_]u64{ 0x2100, 0x2200, 0x2300, 0x2400 };
    for ([_]usize{ 1, 16 }) |rows| {
        Recorded.count = 0;
        try e.projManyPrompt(&ls, 0x5000, &outs, rows, false);
        try t.expectEqual(@as(usize, 2), Recorded.count);
        const ids = [_]usize{ 10, 11 };
        const grids = [_]u32{ 512, 32 };
        const slices = [_]c_int{ 2, 8 };
        const widths = [_][2]c_int{ .{ 10240, 6144 }, .{ 48, 48 } };
        for (0..2) |i| {
            const call = Recorded.calls[i];
            try t.expectEqual(ids[i], call.id);
            try t.expectEqual(grids[i], call.grid);
            try t.expectEqual(@as(u64, 0x5000), call.input);
            try t.expectEqual(@as(c_int, @intCast(rows)), call.rows);
            try t.expectEqual(@as(c_int, 5120), call.k);
            try t.expectEqual(@as(c_int, 2), call.segs.count);
            for (0..2) |j| {
                try t.expectEqual(widths[i][j], call.segs.s[j].n);
                try t.expectEqual(slices[i], call.segs.s[j].sk);
                try t.expectEqual(codes[2 * i + j], call.segs.s[j].w);
                try t.expectEqual(outs[2 * i + j], call.segs.s[j].out);
            }
        }
    }
    e.mo.?.group = null;
    Recorded.count = 0;
    try e.projManyPrompt(&ls, 0x5000, &outs, 1, false);
    try t.expectEqual(@as(usize, 4), Recorded.count);
    for (Recorded.calls[0..Recorded.count]) |call| try t.expectEqual(@as(usize, 2), call.id);
    e.mo.?.group = grouped;
    var bad = ls;
    bad[3].ql.bf16.n = 6400;
    bad[3].ql.bf16.npad = @intCast(cuda.modelopt.padded(6400));
    Recorded.count = 0;
    try e.projManyPrompt(&bad, 0x5000, &outs, 1, false);
    try t.expectEqual(@as(usize, 4), Recorded.count);
    for (Recorded.calls[0..Recorded.count]) |call| try t.expectEqual(@as(usize, 2), call.id);
    var aliased = outs;
    aliased[2] = aliased[0];
    Recorded.count = 0;
    try e.projManyPrompt(&ls, 0x5000, &aliased, 1, false);
    try t.expectEqual(@as(usize, 4), Recorded.count);
    for (Recorded.calls[0..Recorded.count]) |call| try t.expectEqual(@as(usize, 2), call.id);
}

test "ModelOpt partials: real reservations cover every 27B projection below the fused boundary" {
    var d: cuda.Driver = undefined;
    var e: Engine = undefined;
    e.d = &d;
    e.stream = .{ .d = &d, .handle = null };
    const Geometry = @import("src/families/qwen3_5/cuda_geometry.zig").Geometry;
    const Slot = @import("src/families/qwen3_5/cuda_geometry.zig").Slot;
    var geo: Geometry = .{ .hidden = 5120, .intermediate = 17408, .layers = 2, .vocab = 248320, .k_heads = 16, .v_heads = 48, .q_heads = 24, .kv_heads = 4, .eps = 1e-6, .tied = false, .context = 4096, .linear = @splat(false) };
    geo.linear[0] = true;
    var layers: [2]@import("src/families/qwen3_5/cuda_engine.zig").Layer = undefined;
    e.layers = &layers;
    for ([_]cuda.qmmf.Mode{ .fp4, .fp8, .fp8g, .bf16 }) |mode| {
        const kind: @import("src/families/qwen3_5/cuda_geometry.zig").Kind = switch (mode) {
            .fp4 => .nvfp4,
            .fp8 => .fp8,
            .fp8g => .fp8c,
            .bf16 => .bf16,
            .mxfp8 => unreachable,
        };
        geo.kinds = .{ .modelopt = true, .head = kind };
        for (0..geo.layers) |i| for (std.enums.values(Slot)) |slot| {
            geo.kinds.proj[i][@backingInt(slot)] = kind;
        };
        e.g = geo;
        const head = projection(mode, 248320, 5120);
        const gate = projection(mode, 17408, 5120);
        const down = projection(mode, 5120, 17408);
        const qkv = projection(mode, 10240, 5120);
        const z = projection(mode, 6144, 5120);
        const ab = projection(mode, 48, 5120);
        const out = projection(mode, 5120, 6144);
        const q = projection(mode, 12288, 5120);
        const kv = projection(mode, 1024, 5120);
        e.head = head;
        for (&layers) |*l| l.mlp = .{ .dense = .{ .gate = gate, .up = gate, .down = down } };
        layers[0].mixer = .{ .delta = .{ .qkv = qkv, .z = z, .a = ab, .b = ab, .out = out, .conv = 0, .norm = 0, .a_log = 0, .dt_bias = 0 } };
        layers[1].mixer = .{ .attention = .{ .q = q, .k = kv, .v = kv, .o = out, .q_norm = 0, .k_norm = 0 } };
        for ([_]bool{ false, true }) |clusters| {
            e.mo = fullKernels(&d);
            e.mo.?.lane.clusters = clusters;
            e.mo.?.lane.reduce = @splat(function(&d, 2));
            d.api.cuMemAlloc_v2 = PartMemory.alloc;
            d.api.cuMemFree_v2 = PartMemory.free;
            PartMemory.allocations = 0;
            try e.mo.?.reserveParts(&e);
            defer if (e.mo.?.part) |*p| p.free();
            const reserved = if (e.mo.?.part) |p| p.len else 0;
            try t.expectEqual(@as(usize, if (clusters) 0 else 20889600), reserved);
            try t.expectEqual(@as(usize, if (clusters) 0 else 1), PartMemory.allocations);
            for ([_]@import("src/families/qwen3_5/cuda_engine.zig").Proj{ head, gate, down, qkv, z, ab, out, q, kv }) |p| {
                const w: cuda.qmmf.Weight = switch (p.ql) {
                    .nvfp4, .fp8, .fp8g, .bf16 => |w| w,
                    else => unreachable,
                };
                for (1..cuda.qmmf.fused_rows) |rows| try t.expect(e.mo.?.lane.partBytes(rows, w) <= reserved);
            }
            if (!clusters) for ([_]usize{ 1, 16, 64, 255 }) |rows| {
                Recorded.count = 0;
                try modelopt.project(&e, down.ql, 0x200000, 0x300000, rows, false);
                try t.expectEqual(@as(usize, 2), Recorded.count);
            };
        }
    }
}

test "EXLR8 preflight: the published 27B release counts its dense text files; it has no top-level shards" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const release = @import("qwen27_exlr8_release_layout.zig");
    try release.write(tmp.dir, io);
    // a config without quantization keys reads as BF16, as the release's must for the shifted norms it needs
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("src/families/qwen3_5/fixtures/lighton-ocr-4b.json") });
    const dir = try pathOf(tmp);
    defer t.allocator.free(dir);
    const geo = try geometry.Geometry.read(t.allocator, io, dir);
    try t.expect(geo.bf16 and geo.exlr8);
    // the layer files and the vocabulary; the MTP head and the tower count apart
    const text: u64 = release.layers * release.layer_bytes + release.vocab_bytes;
    try t.expectEqual(@as(?u64, text), try @import("src/families/qwen3_5/cuda_bf16_bytes.zig").textWeightBytes(t.allocator, io, dir));
}

test {
    _ = @import("src/families/qwen3_5/cuda_bf16_admission_test.zig");
    _ = @import("src/families/qwen3_5/cuda_bf16_bytes.zig");
    _ = @import("src/families/qwen3_5/cuda_decide.zig");
}

test "MiniCPM-o 5.5 CUDA admission: unquantized flat BF16 fails closed, quantized flat MoE parses cleanly" {
    const minicpmo = @import("checkpoint_config").minicpmo;
    const base_flat =
        \\{"architectures":["MiniCPMO"],"model_type":"minicpmo","text_model_type":"qwen3_5_moe_text","version":"5.5",
        \\"mrope_mode":"canvas","init_vision":true,"init_audio":true,"tie_word_embeddings":false,"hidden_act":"silu","attn_output_gate":true,"attention_bias":false,
        \\"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
        \\"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,
        \\"linear_value_head_dim":128,"vocab_size":248168,"max_position_embeddings":262144,"rms_norm_eps":1e-6,
        \\"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}}
    ;
    try t.expectError(error.UnsupportedQwenQuantization, geometry.parse(t.allocator, base_flat));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try pathOf(tmp);
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = base_flat });
    const why = minicpmo.cudaUnquantizedRefusalForDir(t.io, dir) orelse return error.ExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, why, "unquantized BF16 MoE is not supported on CUDA") != null);

    const mlx_flat = try std.mem.replaceOwned(u8, t.allocator, base_flat, "\"tie_word_embeddings\":false", "\"tie_word_embeddings\":false,\"quantization\":{\"bits\":4,\"group_size\":64}");
    defer t.allocator.free(mlx_flat);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = mlx_flat });
    try t.expect(minicpmo.cudaUnquantizedRefusalForDir(t.io, dir) == null);
    const gm = try geometry.parse(t.allocator, mlx_flat);
    try t.expect(gm.moe() and !gm.bf16);
    try t.expectEqual(@as(usize, 2048), gm.hidden);
    try t.expectEqual(@as(usize, 4), gm.layers);
    try t.expectEqual(@as(usize, 256), gm.experts);
    try t.expectEqual(@as(usize, 8), gm.top_k);
    try t.expectEqual(@as(usize, 248168), gm.vocab);

    const mo_flat = try std.mem.replaceOwned(u8, t.allocator, base_flat, "\"tie_word_embeddings\":false", "\"tie_word_embeddings\":false,\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"config_groups\":{\"group_0\":{\"weights\":{\"num_bits\":4,\"type\":\"float\",\"group_size\":16}}},\"ignore\":[\"model.language_model.embed_tokens\",\"model.language_model.layers.0.mlp.gate\",\"model.language_model.layers.0.mlp.shared_expert_gate\",\"model.language_model.layers.1.mlp.gate\",\"model.language_model.layers.1.mlp.shared_expert_gate\",\"model.language_model.layers.2.mlp.gate\",\"model.language_model.layers.2.mlp.shared_expert_gate\",\"model.language_model.layers.3.mlp.gate\",\"model.language_model.layers.3.mlp.shared_expert_gate\"]}");
    defer t.allocator.free(mo_flat);
    const gmo = try geometry.parse(t.allocator, mo_flat);
    try t.expect(gmo.moe() and !gmo.bf16);
}
