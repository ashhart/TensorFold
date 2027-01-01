//! Nanbeige4.3-3B on GB10: two passes over shared weights and independent paged KV slots.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const loop = @import("core").loop_order;
const c = @import("core").nanbeige43;
const weights = @import("weights.zig");

const R = @This();
const P = *const dense.Pass(R);
const order = loop.Order.init(c.physical_layers, 0, c.physical_layers, c.passes) catch unreachable;
const N = dense.Native(R);
pub const native = struct {
    pub const model_type = N.model_type;
    pub const formats = N.formats;
    pub const default_context = N.default_context;
    pub const max_segments = N.max_segments;
    pub const prompt_rows = N.prompt_rows;
    pub const window_rows = N.window_rows;
    pub const explains_open = N.explains_open;
    pub const takes_drafter = N.takes_drafter;
    pub const OpenedDrafter = N.OpenedDrafter;
    pub const openDrafter = N.openDrafter;
    pub const loops_refusal = "--loops: Nanbeige4.3-3B runs its published two passes only; serve it without --loops";
    pub const reasoning = N.reasoning;
    pub const reasoning_optional = R.reasoning_optional;
    pub const Options = N.Options;
    pub const Loaded = N.Loaded;
    pub const Room = N.Room;
    pub const open = N.open;
    pub const textWeightBytes = N.textWeightBytes;
    pub const attach = N.attach;
    pub const fits = N.fits;
    pub const ledgerPool = N.ledgerPool;
    pub const explain = N.explain;
    /// The tested window: planning refuses a larger --context by name before a switch opens anything.
    pub const trained_context: i64 = c.context_limit;
    pub const admitDevice = R.admitDevice;

    const States = dense.backend.Dense(R).Snapshots;
    pub const snap_bytes = States.bytes;
    pub const snap_save = States.saveOpaque;
    pub const snap_restore = States.restoreOpaque;
    pub const snap_drop = States.dropOpaque;
    pub const kept_view = States.View;
};
/// config.json's admission and storage, for the device checks that read the release as the loader does.
pub const admission = c;
pub const keeps_copied_prefixes = true;
pub const name = "Nanbeige4.3-3B";
pub const model_type = "nanbeige";
pub const formats: []const []const u8 = &.{ "bf16", "compressed-tensors-int4-g32" };
pub const default_context: i64 = c.context_limit;
pub const reasoning = true;
/// The template opens `<think>` in the prompt, so a reply is reasoning until `</think>`.
pub const reasoning_optional = false;
pub const Weights = weights.Weights;
/// --drafter: the publisher's DFlash2 over taps 1, 10, 22, 32 and 40 of the 44 logical steps (dense.dflash2).
pub const Drafter = dense.dflash2.Drafter(R);
pub const load = weights.load;
pub const weightBytes = weights.weightBytes;

pub fn admitDevice(ctx: *const cuda.Context, context: usize) !void {
    if (context > c.context_limit) return error.NanbeigeContext;
    if (try ctx.attribute(.compute_capability_major) != 12 or
        try ctx.attribute(.compute_capability_minor) != 1)
        return error.NanbeigeRequiresGB10;
}

/// Whether the active context's device supports Hopper+ programmatic dependent launches (sm_90+).
pub fn dependentLaunches(d: *const cuda.Driver) bool {
    var dev: cuda.abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;
}

pub const Kernels = struct {
    mod: cuda.Module,
    rope: cuda.Function,
    pdl: bool = false,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(ctx.d, cuda.kernels.dots_mocr);
        errdefer mod.unload();
        return .{ .mod = mod, .rope = try mod.function("tf_dense_qkv_rope_128"), .pdl = dependentLaunches(ctx.d) };
    }

    pub fn deinit(k: *Kernels) void {
        k.mod.unload();
    }

    fn rotate(k: *const Kernels, p: P) !void {
        const x = p.m.s;
        try dense.rope.qkv128Pdl(k.rope, p.s, x.acc, null, p.m.inv, x.pos, x.q, x.kv, p.rows, c.heads, c.kv_heads, k.pdl);
    }
};

// The author's eager CPU rotary frequencies at the pinned revision (core's, shared with the Metal path).
const inv_freq = c.inv_freq;

pub fn geometry(a: std.mem.Allocator, io: std.Io, dir: []const u8) !dense.Geometry {
    var storage = try c.readStorage(a, io, dir);
    storage.deinit();
    return .{
        .hidden = c.hidden,
        .layers = order.len,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .vocab = c.vocab,
        .eps = c.eps,
        .context = c.context_limit,
        .acc = c.q_width + 2 * c.kv_width,
        .wide = 2 * c.intermediate,
        .mid = c.intermediate,
        .theta = c.theta,
        .inv_freq = &inv_freq,
        .prompt_attention = .segmented_pair_reuse,
    };
}

pub fn embed(p: P) !void {
    try p.k.embed.bf16(p.s, p.m.s.ids, p.w.embed, p.m.s.h, p.rows, p.g.hidden);
    try p.tap("embedding", p.m.s.h, p.g.hidden);
}

pub fn layer(p: P, slot: usize) !void {
    const x = p.m.s;
    const visit = order.at(slot);
    const w = p.w.layers[visit.layer];
    // step slot - 1's post-block residual is h after norm adds r: tapped before the pass norm replaces it
    if (visit.repeat_start) {
        try p.norm(x.r, p.w.norm);
        try p.tapLayer(slot - 1, x.h);
        try p.tap("pass0.final_norm", x.x, c.hidden);
        try p.carryNormalized();
    }
    try p.norm(if (visit.layer == 0) null else x.r, w.ln1);
    if (visit.layer != 0) try p.tapLayer(slot - 1, x.h);
    try tapLayer(p, "input_norm", slot, x.x, c.hidden);
    try p.projectF32(w.qkv, x.x, x.acc);
    try p.own.rotate(p);
    try tapLayer(p, "q", slot, x.q, c.q_width);
    try tapLayer(p, "kv", slot, x.kv, 2 * c.kv_width);
    try p.attend(slot, x.q, x.kv, x.y);
    try tapLayer(p, "attention.context", slot, x.y, c.q_width);
    try p.project(w.o, x.y, x.r);
    try tapLayer(p, "attention.output", slot, x.r, c.hidden);
    try p.norm(x.r, w.ln2);
    try tapLayer(p, "post_attention_norm", slot, x.x, c.hidden);
    try p.project(w.gate_up, x.x, x.wide);
    try p.siluMul(x.wide, x.y, c.intermediate);
    try p.project(w.down, x.y, x.r);
    try tapLayer(p, "mlp", slot, x.r, c.hidden);
}

fn tapLayer(p: P, stage: []const u8, slot: usize, ptr: u64, width: usize) !void {
    if (p.taps == null) return;
    const visit = order.at(slot);
    if (visit.layer != 0 and visit.layer != c.physical_layers - 1) return;
    var key: [64]u8 = undefined;
    const label = try std.fmt.bufPrint(&key, "pass{d}.layer{d}.{s}", .{ visit.pass, visit.layer, stage });
    try p.tap(label, ptr, width);
}

pub fn final(p: P) !void {
    try p.norm(p.m.s.r, p.w.norm);
    try p.tapLayer(order.len - 1, p.m.s.h);
    try p.tap("pass1.final_norm", p.m.s.x, c.hidden);
}

pub fn head(w: *const Weights) cuda.qmmf.Weight {
    return w.head;
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NanbeigeRequiresGB10 => "Nanbeige4.3-3B on CUDA requires a GB10 (sm_121)",
        error.NanbeigeContext => "Nanbeige4.3-3B on CUDA supports --context up to 8192",
        error.NanbeigeRequiresBf16 => "Nanbeige4.3-3B on CUDA requires the publisher's BF16 text checkpoint or its INT4 release",
        error.NanbeigeQuantization, error.UnsupportedQuantization => "Nanbeige4.3-3B on CUDA reads its INT4 release's " ++
            "compressed-tensors pack-quantized int4 g32 asymmetric and int8 g128 symmetric weights only; the reason is logged",
        error.BadNanbeigeConfig, error.UnsupportedNanbeigeConfig => "expected the official Nanbeige4.3-3B two-pass config",
        error.NanbeigeSlidingWindow => "this config's sliding window (sliding_window, layer_types) hides key tokens (Nanbeige4.3-3B) " ++
            "on CUDA attends to every key on every layer",
        error.NanbeigeExtraTensors, error.UnexpectedTensor, error.MissingTensor => "expected the tensors of the official " ++
            "Nanbeige4.3-3B BF16 text checkpoint or INT4 release; the tensor is logged",
        else => null,
    };
}

test "Nanbeige opens the 48/8 GQA-6 shape with 44 logical slots and a BF16 and INT4 native manifest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const text = @embedFile("config_fixture.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const g = try geometry(a, io, dir);
    const shape = try dense.recipe.attentionShape(g);
    try std.testing.expectEqual(@as(usize, 44), g.layers);
    try std.testing.expectEqual(@as(usize, 8192), g.acc);
    try std.testing.expectEqual(@as(usize, 64), shape.rows);
    try std.testing.expectEqual(@as(usize, 24), shape.grid_y);
    try std.testing.expectEqual(@as(u32, 65536), shape.shared);
    try std.testing.expectEqual(@as(i64, 8192), native.default_context);
    try std.testing.expectError(error.NoSafetensors, weightBytes(a, io, dir));
    try std.testing.expect(native.reasoning and !native.reasoning_optional);
    try std.testing.expectEqualStrings("bf16", native.formats[0]);
    try std.testing.expectEqualStrings("compressed-tensors-int4-g32", native.formats[1]);
}

test "Nanbeige refuses other formats, geometry and loop fields by name from config.json, before any weight is read" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const text = @embedFile("config_fixture.json");
    const Case = struct { from: []const u8, to: []const u8, err: anyerror, says: []const u8 };
    const config = "expected the official Nanbeige4.3-3B two-pass config";
    const cases = [_]Case{
        .{ .from = "\"bfloat16\"", .to = "\"float16\"", .err = error.NanbeigeRequiresBf16, .says = "requires the publisher's BF16" },
        .{ .from = "\"num_attention_heads\": 48", .to = "\"num_attention_heads\": 32", .err = error.UnsupportedNanbeigeConfig, .says = config },
        .{ .from = "\"num_loops\": 2", .to = "\"num_loops\": 1", .err = error.UnsupportedNanbeigeConfig, .says = config },
        .{ .from = "\"num_loops\": 2", .to = "\"num_loops\": 3", .err = error.UnsupportedNanbeigeConfig, .says = config },
        .{ .from = "\"skip_loop_final_norm\": false", .to = "\"skip_loop_final_norm\": true", .err = error.UnsupportedNanbeigeConfig, .says = config },
        .{ .from = "\"loop_loss_weights\": []", .to = "\"loop_loss_weights\": [0.5, 1.0]", .err = error.UnsupportedNanbeigeConfig, .says = config },
        .{ .from = "\"rope_scaling\": null", .to = "\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4.0}", .err = error.UnsupportedNanbeigeConfig, .says = config },
    };
    for (cases) |k| {
        const json = try std.mem.replaceOwned(u8, a, text, k.from, k.to);
        defer a.free(json);
        try std.testing.expect(!std.mem.eql(u8, json, text));
        // the directory holds config.json alone: a refusal here proves geometry stops before the weights
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
        const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir);
        try std.testing.expectError(k.err, geometry(a, io, dir));
        try std.testing.expect(std.mem.indexOf(u8, explain(k.err).?, k.says) != null);
    }
    try std.testing.expectEqualStrings("Nanbeige4.3-3B on CUDA requires a GB10 (sm_121)", explain(error.NanbeigeRequiresGB10).?);
    try std.testing.expectEqualStrings("Nanbeige4.3-3B on CUDA supports --context up to 8192", explain(error.NanbeigeContext).?);
}

test "Nanbeige admits the INT4 release's config, which declares an int8 g128 module set inside int4 g32 Linear" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("config_int4_fixture.json") });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    _ = try geometry(a, io, dir);
    try std.testing.expectError(error.NoSafetensors, weightBytes(a, io, dir));
    var storage = try c.readStorage(a, io, dir);
    defer storage.deinit();
    const pq = @import("core").quant.pack_quantized;
    try std.testing.expect(storage.schemeOf("model.layers.0.self_attn.q_proj").?.eql(pq.int8_g128_sym));
    try std.testing.expect(storage.schemeOf("model.layers.0.mlp.gate_proj").?.eql(pq.int4_g32_asym));
    try std.testing.expectEqual(@as(?pq.Scheme, null), storage.schemeOf("lm_head"));
}

test "Nanbeige refuses an int8 group that names all 154 projections: the release's split is 121 int4 and 33 int8" {
    const a = std.testing.allocator;
    const int4 = @embedFile("config_int4_fixture.json");
    const open = "\"group_1\": {\n        \"targets\": [";
    const from = std.mem.indexOf(u8, int4, open).? + open.len;
    const to = std.mem.indexOfScalarPos(u8, int4, from, ']').?;
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(a);
    try json.appendSlice(a, int4[0..from]);
    for (0..c.physical_layers) |i| for (c.projections, 0..) |part, k| {
        const sep = if (i == 0 and k == 0) "" else ",";
        try json.print(a, "{s}\"model.layers.{d}.{s}\"", .{ sep, i, part });
    };
    try json.appendSlice(a, int4[to..]);
    var why: @import("core").quant.pack_quantized.Why = .{};
    try std.testing.expectError(error.NanbeigeQuantization, c.admitStorage(a, json.items, &why));
    const says = "0 int4 g32 and 154 int8 g128 projections, the release has 121 and 33";
    try std.testing.expect(std.mem.indexOf(u8, why.text(), says) != null);
    var storage = try c.admitStorage(a, int4, &why);
    storage.deinit();
}

test "Nanbeige refuses other int4 schemes, the FP8 and INT8 releases and a quantized KV cache by name from config.json" {
    const a = std.testing.allocator;
    const int4 = @embedFile("config_int4_fixture.json");
    const plain = @embedFile("config_fixture.json");
    const Case = struct { text: []const u8, from: []const u8, to: []const u8, err: anyerror, says: []const u8 };
    const fp8 = "\"quantization_config\": {\"quant_method\": \"fp8\", \"activation_scheme\": \"dynamic\", \"fmt\": \"e4m3\"," ++
        " \"weight_block_size\": [128, 128], \"ignored_layers\": [\"lm_head\", \"model.embed_tokens\"]}, \"rope_scaling\": null";
    const int8 = "\"quantization_config\": {\"quant_method\": \"w8a8_int8\", \"is_dynamic\": true, \"ignore\": [\"lm_head\"]}," ++
        " \"rope_scaling\": null";
    const q = error.NanbeigeQuantization;
    const u = error.UnsupportedQuantization;
    const cases = [_]Case{
        .{ .text = int4, .from = "\"group_size\": 32", .to = "\"group_size\": 64", .err = q, .says = "int4 g64 asymmetric" },
        .{ .text = int4, .from = "\"group_size\": 128", .to = "\"group_size\": 64", .err = q, .says = "int8 g64 symmetric" },
        .{ .text = int4, .from = "\"symmetric\": false", .to = "\"symmetric\": true", .err = q, .says = "int4 g32 symmetric" },
        .{ .text = int4, .from = "\"symmetric\": true", .to = "\"symmetric\": false", .err = q, .says = "int8 g128 asymmetric" },
        .{ .text = int4, .from = "\"num_bits\": 4", .to = "\"num_bits\": 8", .err = q, .says = "int8 g32 asymmetric" },
        .{ .text = int4, .from = "\"actorder\": \"static\"", .to = "\"actorder\": \"group\"", .err = u, .says = "actorder: group" },
        .{ .text = int4, .from = "\"dynamic\": false", .to = "\"dynamic\": true", .err = u, .says = "dynamic: true" },
        .{ .text = int4, .from = "\"input_activations\": null", .to = "\"input_activations\": {\"num_bits\": 8}", .err = u, .says = "input_activations: set" },
        .{ .text = int4, .from = "\"format\": \"pack-quantized\",", .to = "\"format\": \"int-quantized\",", .err = u, .says = "format: int-quantized" },
        .{ .text = int4, .from = "\"kv_cache_scheme\": null", .to = "\"kv_cache_scheme\": {\"num_bits\": 8, \"type\": \"float\"}", .err = u, .says = "kv_cache_scheme" },
        .{ .text = int4, .from = "\"lm_head\",\n", .to = "", .err = q, .says = "ignore: 1 names" },
        .{ .text = int4, .from = "\"Linear\"", .to = "\"model.layers.0.mlp.up_proj\"", .err = q, .says = "a group of int4 g32 asymmetric" },
        .{ .text = plain, .from = "\"rope_scaling\": null", .to = fp8, .err = q, .says = "quant_method: fp8" },
        .{ .text = plain, .from = "\"rope_scaling\": null", .to = int8, .err = q, .says = "quant_method: w8a8_int8" },
    };
    for (cases) |k| {
        const json = try std.mem.replaceOwned(u8, a, k.text, k.from, k.to);
        defer a.free(json);
        try std.testing.expect(!std.mem.eql(u8, json, k.text));
        var why: @import("core").quant.pack_quantized.Why = .{};
        try std.testing.expectError(k.err, c.admitStorage(a, json, &why));
        if (std.mem.indexOf(u8, why.text(), k.says) == null) {
            std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ why.text(), k.says });
            return error.RefusalUnnamed;
        }
        try std.testing.expect(std.mem.indexOf(u8, explain(k.err).?, "int4 g32 asymmetric") != null);
    }
}

test "Nanbeige4.3-3B: all published BF16 visits match the old physical/pass indexing and the first reuse is checked" {
    const t = std.testing;
    const Ref = struct {
        fn compare(step: loop.Visit, slot: usize) error{VisitMismatch}!void {
            const physical = slot % c.physical_layers;
            if (step.layer != physical or step.pass != slot / c.physical_layers or
                step.repeat_start != (slot == c.physical_layers)) return error.VisitMismatch;
        }
    };
    try t.expectEqual(@as(usize, 44), order.len);
    for (0..order.len) |slot| try Ref.compare(order.at(slot), slot);
    const boundary = c.physical_layers;
    try t.expectError(error.VisitMismatch, Ref.compare(order.at(boundary + 1), boundary));
}

test "Nanbeige times shared DFlash2 rounds only once the target pool is attached" {
    var b: dense.backend.Dense(R) = undefined;
    b.pool = null;
    var x: Drafter = undefined;
    x.b = &b;
    try x.reserve(1);
    try std.testing.expect(x.inner.lone_only);
    try std.testing.expectError(error.NoPages, x.reserve(4));
}

test "Nanbeige CUDA Kernels: Hopper+ PDL gate and rotary launch attribute dispatch" {
    const abi = cuda.abi;
    const Mock = struct {
        var ctx_res: abi.Result = abi.success;
        var major: c_int = 8;
        var plain: usize = 0;
        var pdl_ex: usize = 0;
        fn ctxDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev.* = 0;
            return ctx_res;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) major else 0;
            return abi.success;
        }
        fn plainFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn exFn(cfg_l: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg_l.attrs) |attrs| for (attrs[0..cfg_l.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl_ex += 1;
            };
            return abi.success;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plainFn;
    d.api.cuLaunchKernelEx = Mock.exFn;
    Mock.ctx_res = abi.success;
    Mock.major = 8;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.major = 12;
    try std.testing.expect(dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!dependentLaunches(&d));

    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: Kernels = .{ .mod = .{ .d = &d, .handle = null }, .rope = f };
    try std.testing.expect(!k.pdl);
    Mock.plain = 0;
    Mock.pdl_ex = 0;
    try dense.rope.qkv128Pdl(k.rope, s, 1, null, 2, 3, 4, 5, 4, c.heads, c.kv_heads, k.pdl);
    k.pdl = true;
    try dense.rope.qkv128Pdl(k.rope, s, 1, null, 2, 3, 4, 5, 4, c.heads, c.kv_heads, k.pdl);
    try std.testing.expectEqual(@as(usize, 1), Mock.plain);
    try std.testing.expectEqual(@as(usize, 1), Mock.pdl_ex);
}
