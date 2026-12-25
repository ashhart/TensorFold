//! Family-level host tests for Nemotron XPU opt-in Xe2/B70 split-KV FlashAttention decode wiring.
const std = @import("std");
const environment = @import("sys").environment;
const xpu = @import("xpu");
const cfgm = @import("xpu_config.zig");
const model = @import("xpu_model.zig");
const b70_attn = @import("xpu_b70_attn.zig");

const ze = xpu.ze;
const rt = xpu.rt;
const b70 = xpu.b70_flash_attn;
const ref = xpu.b70_flash_attn_ref;

const max_args = 16;

const RecordedLaunch = struct {
    handle: usize = 0,
    groups: [3]u32 = .{ 0, 0, 0 },
    arg_count: usize = 0,
    sizes: [max_args]usize = @splat(0),
    raw: [max_args][8]u8 = @splat(@splat(0)),

    fn argU64(self: RecordedLaunch, idx: usize) u64 {
        return std.mem.readInt(u64, self.raw[idx][0..8], .little);
    }

    fn argU32(self: RecordedLaunch, idx: usize) u32 {
        return std.mem.readInt(u32, self.raw[idx][0..4], .little);
    }

    fn argF32(self: RecordedLaunch, idx: usize) f32 {
        return @bitCast(self.argU32(idx));
    }
};

const FakeZe = struct {
    var module_creates: usize = 0;
    var kernel_creates: usize = 0;
    var kernel_names: [8][]const u8 = @splat("");
    var group_sizes: [8][3]u32 = @splat(.{ 0, 0, 0 });
    var launches: [16]RecordedLaunch = undefined;
    var launch_count: usize = 0;
    var pending: RecordedLaunch = .{};

    const h_stock_part: usize = 0x1001;
    const h_stock_merge: usize = 0x1002;
    const h_stock_dec: usize = 0x1003;
    const h_stock_dmerge: usize = 0x1004;
    const h_b70_base: usize = 0x2000;

    fn reset() void {
        module_creates = 0;
        kernel_creates = 0;
        kernel_names = @splat("");
        group_sizes = @splat(.{ 0, 0, 0 });
        launch_count = 0;
        pending = .{};
    }

    fn moduleCreate(_: ze.H, _: ze.H, _: *const ze.ModuleDesc, out_m: *ze.H, _: ?*ze.H) callconv(.c) u32 {
        module_creates += 1;
        out_m.* = @ptrFromInt(0x3000 + module_creates);
        return 0;
    }

    fn kernelCreate(_: ze.H, desc: *const ze.KernelDesc, out_k: *ze.H) callconv(.c) u32 {
        if (kernel_creates >= kernel_names.len) return 1;
        const idx = kernel_creates;
        kernel_names[idx] = std.mem.span(desc.pKernelName);
        kernel_creates += 1;
        out_k.* = @ptrFromInt(h_b70_base + idx + 1);
        return 0;
    }

    fn setGroupSize(k: ze.H, gx: u32, gy: u32, gz: u32) callconv(.c) u32 {
        const h = @intFromPtr(k);
        if (h > h_b70_base and h - h_b70_base <= group_sizes.len) {
            group_sizes[h - h_b70_base - 1] = .{ gx, gy, gz };
        }
        return 0;
    }

    fn getProperties(_: ze.H, props: *ze.KernelProperties) callconv(.c) u32 {
        props.spillMemSize = 0;
        return 0;
    }

    fn setArg(k: ze.H, idx: u32, size: usize, val: ?*const anyopaque) callconv(.c) u32 {
        if (idx >= max_args or size > 8) return 2;
        if (pending.arg_count != 0 and pending.handle != @intFromPtr(k)) return 1;
        pending.handle = @intFromPtr(k);
        pending.sizes[idx] = size;
        @memcpy(pending.raw[idx][0..size], @as([*]const u8, @ptrCast(val.?))[0..size]);
        pending.arg_count = @max(pending.arg_count, idx + 1);
        return 0;
    }

    fn appendLaunch(_: ze.H, k: ze.H, g: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        if (pending.handle != @intFromPtr(k) or launch_count >= launches.len) return 3;
        pending.groups = .{ g.x, g.y, g.z };
        launches[launch_count] = pending;
        launch_count += 1;
        pending = .{};
        return 0;
    }

    fn driver() xpu.Driver {
        var d: xpu.Driver = undefined;
        d.api = undefined;
        d.api.zeModuleCreate = moduleCreate;
        d.api.zeKernelCreate = kernelCreate;
        d.api.zeKernelSetGroupSize = setGroupSize;
        d.api.zeKernelGetProperties = getProperties;
        d.api.zeKernelSetArgumentValue = setArg;
        d.api.zeCommandListAppendLaunchKernel = appendLaunch;
        return d;
    }
};

fn testConfig(nq: u32, nkv: u32, hd: u32) cfgm.Config {
    return .{
        .hidden_size = 2688,
        .vocab_size = 131072,
        .num_hidden_layers = 1,
        .layers_block_type = &.{"attention"},
        .mamba_num_heads = 64,
        .mamba_head_dim = 64,
        .ssm_state_size = 128,
        .n_groups = 8,
        .conv_kernel = 4,
        .num_attention_heads = nq,
        .num_key_value_heads = nkv,
        .head_dim = hd,
        .n_routed_experts = 128,
        .num_experts_per_tok = 6,
        .moe_intermediate_size = 1856,
        .moe_shared_expert_intermediate_size = 3712,
        .routed_scaling_factor = 2.5,
        .norm_eps = 1e-5,
        .layer_norm_epsilon = 1e-5,
        .eos_token_id = &.{2},
    };
}

fn bufOf(r: *rt.Runtime, slice: anytype) rt.Buffer {
    const bytes = std.mem.sliceAsBytes(slice);
    return .{ .rt = r, .ptr = @ptrCast(bytes.ptr), .len = bytes.len };
}

fn syntheticBuf(r: *rt.Runtime, addr: usize, len: usize) rt.Buffer {
    return .{ .rt = r, .ptr = if (addr == 0) null else @ptrFromInt(addr), .len = len };
}

fn makeModel(
    r: *rt.Runtime,
    cfg: cfgm.Config,
    cap: u32,
    max_chunks: u32,
    b70_enabled: bool,
    b70_k: ?b70_attn.Kernels,
    with_a_dec: bool,
    q: rt.Buffer,
    att: rt.Buffer,
    po: rt.Buffer,
    pm: rt.Buffer,
    pl: rt.Buffer,
) model.Model {
    var k: model.Kernels = undefined;
    k.a_part = .{ .rt = r, .handle = @ptrFromInt(FakeZe.h_stock_part), .name = "attn_partial" };
    k.a_merge = .{ .rt = r, .handle = @ptrFromInt(FakeZe.h_stock_merge), .name = "attn_merge" };
    k.a_dec = if (with_a_dec) .{ .rt = r, .handle = @ptrFromInt(FakeZe.h_stock_dec), .name = "nem_attn_dec_partial" } else null;
    k.a_dmerge = if (with_a_dec) .{ .rt = r, .handle = @ptrFromInt(FakeZe.h_stock_dmerge), .name = "nem_attn_dec_merge" } else null;
    k.b70 = b70_k;

    var s: model.Scratch = undefined;
    s.q = q;
    s.att = att;
    s.po = po;
    s.pm = pm;
    s.pl = pl;

    return .{
        .r = r,
        .cfg = cfg,
        .layers = &.{},
        .emb = undefined,
        .norm_f = undefined,
        .head = undefined,
        .k = k,
        .s = s,
        .cap = cap,
        .max_chunks = max_chunks,
        .b70_flash_attn = b70_enabled,
    };
}

fn makeAttn(kc: rt.Buffer, vc: rt.Buffer) model.Attn {
    return .{ .q = undefined, .k = undefined, .v = undefined, .o = undefined, .kc = kc, .vc = vc };
}

fn fillRandomBf16(rng: std.Random, dst: []u16) void {
    for (dst) |*slot| {
        const v = (rng.float(f32) * 2.0 - 1.0) * 0.45;
        slot.* = ref.f32ToBf16(v);
    }
}

/// Replays captured B70 partial + merge wire launches directly against their device pointer addresses.
fn replayCapturedB70(gpa: std.mem.Allocator, part: RecordedLaunch, merge: RecordedLaunch, cap_kv: usize, out_f32: ?[]f32) !void {
    try std.testing.expectEqual(b70.partial_arg_count, part.arg_count);
    try std.testing.expectEqual(b70.merge_arg_count, merge.arg_count);
    const pos0 = part.argU32(6);
    const split_kv = part.argU32(7);
    const ring = part.argU32(8);
    const window = part.argU32(9);
    const nkv = part.argU32(10);
    const gqa = part.argU32(11);
    const hd = part.argU32(12);
    const max_splits = part.argU32(13);
    const kv_fmt_u = part.argU32(14);
    const scale = part.argF32(15);
    const rows = part.groups[2];

    try std.testing.expectEqual(pos0, merge.argU32(4));
    try std.testing.expectEqual(split_kv, merge.argU32(5));
    try std.testing.expectEqual(window, merge.argU32(6));
    try std.testing.expectEqual(nkv * gqa, merge.argU32(7));
    try std.testing.expectEqual(hd, merge.argU32(8));
    try std.testing.expectEqual(max_splits, merge.argU32(9));
    try std.testing.expectEqual(kv_fmt_u, merge.argU32(10));
    try std.testing.expectEqual(@backingInt(b70.KvFormat.bf16), kv_fmt_u);
    try std.testing.expectEqual(nkv * gqa, merge.groups[0]);
    try std.testing.expectEqual(rows, merge.groups[1]);

    const q_ptr: [*]const u16 = @ptrFromInt(@as(usize, @intCast(part.argU64(0))));
    const kc_ptr: [*]const u16 = @ptrFromInt(@as(usize, @intCast(part.argU64(1))));
    const vc_ptr: [*]const u16 = @ptrFromInt(@as(usize, @intCast(part.argU64(2))));
    const out_ptr: [*]u16 = @ptrFromInt(@as(usize, @intCast(merge.argU64(3))));
    const q_len: usize = @as(usize, rows) * @as(usize, nkv * gqa) * @as(usize, hd);
    const kv_len_elems: usize = cap_kv * @as(usize, nkv) * @as(usize, hd);

    var plan = try b70.planDecode(.{
        .kv_len = pos0 + 1,
        .rows = rows,
        .nq = nkv * gqa,
        .nkv = nkv,
        .head_dim = hd,
        .ring = ring,
        .window = window,
        .kv_fmt = .bf16,
        .scale = scale,
    });
    plan.split_kv = split_kv;
    plan.num_splits = max_splits;
    try ref.evalSplitKv(gpa, plan, q_ptr[0..q_len], kc_ptr[0..kv_len_elems], vc_ptr[0..kv_len_elems], out_ptr[0..q_len], out_f32, .{});
}

test "nemotron b70 flag: TF_XPU_B70_FLASH_ATTN unset and 0 stay off, 1 opts in, other text refused by name" {
    try std.testing.expect(!(try b70_attn.flagFromRaw(null)));
    try std.testing.expect(!(try b70_attn.flagFromRaw("0")));
    try std.testing.expect(try b70_attn.flagFromRaw("1"));
    for ([_][]const u8{ "", "on", "true", "2", " 1" }) |bad| {
        try std.testing.expectError(error.InvalidEnvironment, b70_attn.flagFromRaw(bad));
    }
    const why = try environment.describe(std.testing.allocator, b70_attn.env_name, "on");
    defer std.testing.allocator.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_XPU_B70_FLASH_ATTN=\"on\"") != null);
}

test "nemotron b70 default-off isolation: unset/0 loads zero B70 kernels and routes solely to stock decode" {
    const gpa = std.testing.allocator;
    FakeZe.reset();
    const drv = FakeZe.driver();
    var runtime: rt.Runtime = .{ .drv = &drv, .device = null, .ctx = null, .list = null };
    const cfg = testConfig(32, 2, 128);

    const enabled = try b70_attn.flagFromRaw("0");
    const loaded = try b70_attn.loadPairWithSpv(&runtime, cfg, "fake-spv", enabled);
    try std.testing.expect(loaded == null);
    try std.testing.expectEqual(@as(usize, 0), FakeZe.module_creates);
    try std.testing.expectEqual(@as(usize, 0), FakeZe.kernel_creates);

    const cap: u32 = 256;
    const max_chunks: u32 = 64;
    const q_buf = try gpa.alignedAlloc(u16, .@"64", cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(q_buf);
    const kc_buf = try gpa.alignedAlloc(u16, .@"64", cap * cfg.num_key_value_heads * cfg.head_dim);
    defer gpa.free(kc_buf);
    const vc_buf = try gpa.alignedAlloc(u16, .@"64", cap * cfg.num_key_value_heads * cfg.head_dim);
    defer gpa.free(vc_buf);
    const att_buf = try gpa.alignedAlloc(u16, .@"64", cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(att_buf);
    const po_buf = try gpa.alignedAlloc(f32, .@"64", max_chunks * cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(po_buf);
    const pm_buf = try gpa.alignedAlloc(f32, .@"64", max_chunks * cfg.num_attention_heads);
    defer gpa.free(pm_buf);
    const pl_buf = try gpa.alignedAlloc(f32, .@"64", max_chunks * cfg.num_attention_heads);
    defer gpa.free(pl_buf);

    // Even if kernels were pre-populated, enabled=false must keep B70 completely bypassed.
    const unused_k: b70_attn.Kernels = .{
        .partial = .{ .rt = &runtime, .handle = @ptrFromInt(FakeZe.h_b70_base + 1), .name = "b70_flash_attn_partial" },
        .merge = .{ .rt = &runtime, .handle = @ptrFromInt(FakeZe.h_b70_base + 2), .name = "b70_flash_attn_merge" },
    };
    var m = makeModel(
        &runtime,
        cfg,
        cap,
        max_chunks,
        enabled,
        unused_k,
        false,
        bufOf(&runtime, q_buf),
        bufOf(&runtime, att_buf),
        bufOf(&runtime, po_buf),
        bufOf(&runtime, pm_buf),
        bufOf(&runtime, pl_buf),
    );
    const attn = makeAttn(bufOf(&runtime, kc_buf), bufOf(&runtime, vc_buf));
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const outcome = try m.decodeAttention(attn, 129, scale);
    try std.testing.expectEqual(b70_attn.Outcome.fallback, outcome);
    try std.testing.expectEqual(@as(usize, 2), FakeZe.launch_count);
    try std.testing.expectEqual(FakeZe.h_stock_part, FakeZe.launches[0].handle);
    try std.testing.expectEqual(FakeZe.h_stock_merge, FakeZe.launches[1].handle);
}

test "nemotron b70 opt-in live decode: Model.decodeAttention invokes B70 Pair with 0-ULP FP64 parity" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5a70_b701);
    const rng = prng.random();

    const shapes = [_]struct { nq: u32, nkv: u32, hd: u32, cap: u32, len: u32 }{
        .{ .nq = 32, .nkv = 2, .hd = 128, .cap = 256, .len = 1 },
        .{ .nq = 32, .nkv = 2, .hd = 128, .cap = 512, .len = 193 },
        .{ .nq = 16, .nkv = 4, .hd = 64, .cap = 512, .len = 257 },
    };
    for (shapes) |sh| {
        FakeZe.reset();
        const drv = FakeZe.driver();
        var runtime: rt.Runtime = .{ .drv = &drv, .device = null, .ctx = null, .list = null };
        const cfg = testConfig(sh.nq, sh.nkv, sh.hd);
        const enabled = try b70_attn.flagFromRaw("1");
        const loaded = (try b70_attn.loadPairWithSpv(&runtime, cfg, "fake-spv", enabled)).?;
        try std.testing.expectEqual(@as(usize, 1), FakeZe.module_creates);
        try std.testing.expectEqual(@as(usize, 2), FakeZe.kernel_creates);
        try std.testing.expectEqualStrings("b70_flash_attn_partial", FakeZe.kernel_names[0]);
        try std.testing.expectEqualStrings("b70_flash_attn_merge", FakeZe.kernel_names[1]);
        try std.testing.expectEqual([3]u32{ 16 * (sh.nq / sh.nkv), 1, 1 }, FakeZe.group_sizes[0]);
        try std.testing.expectEqual([3]u32{ 16, 1, 1 }, FakeZe.group_sizes[1]);

        const max_chunks: u32 = 64;
        const q_buf = try gpa.alignedAlloc(u16, .@"64", sh.nq * sh.hd);
        defer gpa.free(q_buf);
        const kc_buf = try gpa.alignedAlloc(u16, .@"64", sh.cap * sh.nkv * sh.hd);
        defer gpa.free(kc_buf);
        const vc_buf = try gpa.alignedAlloc(u16, .@"64", sh.cap * sh.nkv * sh.hd);
        defer gpa.free(vc_buf);
        const att_buf = try gpa.alignedAlloc(u16, .@"64", sh.nq * sh.hd);
        defer gpa.free(att_buf);
        const want64 = try gpa.alloc(u16, sh.nq * sh.hd);
        defer gpa.free(want64);
        const po_buf = try gpa.alignedAlloc(f32, .@"64", max_chunks * sh.nq * sh.hd);
        defer gpa.free(po_buf);
        const pm_buf = try gpa.alignedAlloc(f32, .@"64", max_chunks * sh.nq);
        defer gpa.free(pm_buf);
        const pl_buf = try gpa.alignedAlloc(f32, .@"64", max_chunks * sh.nq);
        defer gpa.free(pl_buf);

        fillRandomBf16(rng, q_buf);
        fillRandomBf16(rng, kc_buf);
        fillRandomBf16(rng, vc_buf);
        @memset(att_buf, 0xdead);

        var m = makeModel(
            &runtime,
            cfg,
            sh.cap,
            max_chunks,
            enabled,
            loaded,
            true,
            bufOf(&runtime, q_buf),
            bufOf(&runtime, att_buf),
            bufOf(&runtime, po_buf),
            bufOf(&runtime, pm_buf),
            bufOf(&runtime, pl_buf),
        );
        const attn = makeAttn(bufOf(&runtime, kc_buf), bufOf(&runtime, vc_buf));
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(sh.hd)));
        const outcome = try m.decodeAttention(attn, sh.len, scale);
        try std.testing.expectEqual(b70_attn.Outcome.b70, outcome);
        try std.testing.expectEqual(@as(usize, 2), FakeZe.launch_count);
        try std.testing.expectEqual(@intFromPtr(loaded.partial.handle), FakeZe.launches[0].handle);
        try std.testing.expectEqual(@intFromPtr(loaded.merge.handle), FakeZe.launches[1].handle);

        const got_f32 = try gpa.alloc(f32, sh.nq * sh.hd);
        defer gpa.free(got_f32);
        const want_f64 = try gpa.alloc(f64, sh.nq * sh.hd);
        defer gpa.free(want_f64);
        try replayCapturedB70(gpa, FakeZe.launches[0], FakeZe.launches[1], sh.cap, got_f32);
        const ref_plan = try b70.planDecode(.{ .kv_len = sh.len, .rows = 1, .nq = sh.nq, .nkv = sh.nkv, .head_dim = sh.hd, .ring = sh.cap, .window = 0, .kv_fmt = .bf16, .scale = scale });
        try ref.evalSequentialF64(gpa, ref_plan, q_buf, kc_buf, vc_buf, want64, want_f64);
        var max_abs: f64 = 0.0;
        var exact: usize = 0;
        for (want64, att_buf, want_f64, got_f32) |w16, g16, w64, g32| {
            max_abs = @max(max_abs, @abs(@as(f64, g32) - w64));
            try std.testing.expect(ref.ulpDiffU16(w16, g16, .bf16) <= 1);
            if (w16 == g16) exact += 1;
        }
        try std.testing.expect(max_abs <= 1e-5);
        try std.testing.expect(exact * 1000 >= att_buf.len * 995);
        if (sh.len <= 193) try std.testing.expectEqualSlices(u16, want64, att_buf);
    }
}

test "nemotron b70 131072-key decode fits stock scratch with zero extra allocation" {
    FakeZe.reset();
    const drv = FakeZe.driver();
    var runtime: rt.Runtime = .{ .drv = &drv, .device = null, .ctx = null, .list = null };
    const cfg = testConfig(32, 2, 128);
    const cap: u32 = 131_072;
    const max_chunks: u32 = 256;
    const loaded = (try b70_attn.loadPairWithSpv(&runtime, cfg, "fake-spv", true)).?;

    const q_bytes: usize = 32 * 128 * 2;
    const kv_bytes: usize = @as(usize, cap) * 2 * 128 * 2;
    const po_bytes: usize = @as(usize, max_chunks) * 32 * 128 * 4;
    const pm_bytes: usize = @as(usize, max_chunks) * 32 * 4;
    var addr: usize = 0x1000_0000;
    const q_b = syntheticBuf(&runtime, addr, q_bytes);
    addr += 0x10000;
    const att_b = syntheticBuf(&runtime, addr, q_bytes);
    addr += 0x10000;
    const kc_b = syntheticBuf(&runtime, addr, kv_bytes);
    addr += kv_bytes + 0x10000;
    const vc_b = syntheticBuf(&runtime, addr, kv_bytes);
    addr += kv_bytes + 0x10000;
    const po_b = syntheticBuf(&runtime, addr, po_bytes);
    addr += po_bytes + 0x10000;
    const pm_b = syntheticBuf(&runtime, addr, pm_bytes);
    addr += pm_bytes + 0x10000;
    const pl_b = syntheticBuf(&runtime, addr, pm_bytes);

    var m = makeModel(&runtime, cfg, cap, max_chunks, true, loaded, true, q_b, att_b, po_b, pm_b, pl_b);
    const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    const outcome = try m.decodeAttention(makeAttn(kc_b, vc_b), cap, scale);
    try std.testing.expectEqual(b70_attn.Outcome.b70, outcome);
    try std.testing.expectEqual(@as(usize, 2), FakeZe.launch_count);
    try std.testing.expectEqual([3]u32{ 2, 128, 1 }, FakeZe.launches[0].groups);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, FakeZe.launches[1].groups);
    try std.testing.expectEqual(@as(u32, 1024), FakeZe.launches[0].argU32(7));
    try std.testing.expectEqual(@as(u32, 128), FakeZe.launches[0].argU32(13));
}

test "nemotron b70 multi-row dispatchRows matches single-token Model.decodeAttention bit-for-bit" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4b70_9012);
    const rng = prng.random();
    const cfg = testConfig(16, 4, 64);
    const cap: u32 = 256;
    const rows: u32 = 4;
    const pos0: u32 = 60;
    const scale: f32 = 1.0 / @sqrt(@as(f32, 64.0));

    const q_win = try gpa.alignedAlloc(u16, .@"64", rows * cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(q_win);
    const kc = try gpa.alignedAlloc(u16, .@"64", cap * cfg.num_key_value_heads * cfg.head_dim);
    defer gpa.free(kc);
    const vc = try gpa.alignedAlloc(u16, .@"64", cap * cfg.num_key_value_heads * cfg.head_dim);
    defer gpa.free(vc);
    const out_win = try gpa.alignedAlloc(u16, .@"64", rows * cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(out_win);
    const out_one = try gpa.alignedAlloc(u16, .@"64", cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(out_one);
    const po = try gpa.alignedAlloc(f32, .@"64", rows * 64 * cfg.num_attention_heads * cfg.head_dim);
    defer gpa.free(po);
    const pm = try gpa.alignedAlloc(f32, .@"64", rows * 64 * cfg.num_attention_heads);
    defer gpa.free(pm);
    const pl = try gpa.alignedAlloc(f32, .@"64", rows * 64 * cfg.num_attention_heads);
    defer gpa.free(pl);

    fillRandomBf16(rng, q_win);
    fillRandomBf16(rng, kc);
    fillRandomBf16(rng, vc);

    FakeZe.reset();
    const drv = FakeZe.driver();
    var runtime: rt.Runtime = .{ .drv = &drv, .device = null, .ctx = null, .list = null };
    var loaded = (try b70_attn.loadPairWithSpv(&runtime, cfg, "fake-spv", true)).?;
    const win_sc: b70_attn.Scratch = .{ .q = bufOf(&runtime, q_win), .kc = bufOf(&runtime, kc), .vc = bufOf(&runtime, vc), .out = bufOf(&runtime, out_win), .po = bufOf(&runtime, po), .pm = bufOf(&runtime, pm), .pl = bufOf(&runtime, pl) };
    const win_out = try b70_attn.dispatchRows(&runtime, &loaded, cfg, cap, pos0 + 1, rows, scale, true, win_sc);
    try std.testing.expectEqual(b70_attn.Outcome.b70, win_out);
    try replayCapturedB70(gpa, FakeZe.launches[0], FakeZe.launches[1], cap, null);

    const row_elems: usize = cfg.num_attention_heads * cfg.head_dim;
    for (0..rows) |z| {
        FakeZe.reset();
        const q_row = try gpa.alignedAlloc(u16, .@"64", row_elems);
        defer gpa.free(q_row);
        @memcpy(q_row, q_win[z * row_elems ..][0..row_elems]);
        var m = makeModel(
            &runtime,
            cfg,
            cap,
            64,
            true,
            loaded,
            false,
            bufOf(&runtime, q_row),
            bufOf(&runtime, out_one),
            bufOf(&runtime, po),
            bufOf(&runtime, pm),
            bufOf(&runtime, pl),
        );
        try std.testing.expectEqual(
            b70_attn.Outcome.b70,
            try m.decodeAttention(makeAttn(bufOf(&runtime, kc), bufOf(&runtime, vc)), pos0 + 1 + @as(u32, @intCast(z)), scale),
        );
        try replayCapturedB70(gpa, FakeZe.launches[0], FakeZe.launches[1], cap, null);
        try std.testing.expectEqualSlices(u16, out_one, out_win[z * row_elems ..][0..row_elems]);
    }
}

test "nemotron b70 fail-closed: ineligible shapes fall back cleanly, overlapping/null buffers refuse" {
    FakeZe.reset();
    const drv = FakeZe.driver();
    var runtime: rt.Runtime = .{ .drv = &drv, .device = null, .ctx = null, .list = null };
    const bad_cfg = testConfig(32, 2, 96);
    try std.testing.expect((try b70_attn.loadPairWithSpv(&runtime, bad_cfg, "fake-spv", true)) == null);

    const cfg = testConfig(32, 2, 128);
    const loaded = (try b70_attn.loadPairWithSpv(&runtime, cfg, "fake-spv", true)).?;
    const q_b = syntheticBuf(&runtime, 0x1000_0000, 32 * 128 * 2);
    const att_b = syntheticBuf(&runtime, 0x1001_0000, 32 * 128 * 2);
    const kc_b = syntheticBuf(&runtime, 0x1010_0000, 256 * 2 * 128 * 2);
    const vc_b = syntheticBuf(&runtime, 0x1020_0000, 256 * 2 * 128 * 2);
    const po_b = syntheticBuf(&runtime, 0x1030_0000, 64 * 32 * 128 * 4);
    const pm_b = syntheticBuf(&runtime, 0x1050_0000, 64 * 32 * 4);
    const pl_b = syntheticBuf(&runtime, 0x1060_0000, 64 * 32 * 4);
    const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));

    // Undersized scratch falls back cleanly to stock attention.
    FakeZe.reset();
    var m_small = makeModel(&runtime, cfg, 256, 64, true, loaded, false, q_b, att_b, syntheticBuf(&runtime, 0x1030_0000, 64), pm_b, pl_b);
    try std.testing.expectEqual(b70_attn.Outcome.fallback, try m_small.decodeAttention(makeAttn(kc_b, vc_b), 128, scale));
    try std.testing.expectEqual(@as(usize, 2), FakeZe.launch_count);
    try std.testing.expectEqual(FakeZe.h_stock_part, FakeZe.launches[0].handle);

    // Misaligned Q address falls back cleanly to stock attention.
    FakeZe.reset();
    var m_unaligned = makeModel(&runtime, cfg, 256, 64, true, loaded, false, syntheticBuf(&runtime, 0x1000_0002, 32 * 128 * 2), att_b, po_b, pm_b, pl_b);
    try std.testing.expectEqual(b70_attn.Outcome.fallback, try m_unaligned.decodeAttention(makeAttn(kc_b, vc_b), 128, scale));
    try std.testing.expectEqual(FakeZe.h_stock_part, FakeZe.launches[0].handle);

    // Overlapping out == q refuses explicitly with zero launches.
    FakeZe.reset();
    var m_overlap = makeModel(&runtime, cfg, 256, 64, true, loaded, false, q_b, q_b, po_b, pm_b, pl_b);
    try std.testing.expectError(error.AddressOverlap, m_overlap.decodeAttention(makeAttn(kc_b, vc_b), 128, scale));
    try std.testing.expectEqual(@as(usize, 0), FakeZe.launch_count);

    // Null scratch pointer refuses explicitly with zero launches.
    FakeZe.reset();
    var m_null = makeModel(&runtime, cfg, 256, 64, true, loaded, false, q_b, att_b, syntheticBuf(&runtime, 0, po_b.len), pm_b, pl_b);
    try std.testing.expectError(error.ZeroAddress, m_null.decodeAttention(makeAttn(kc_b, vc_b), 128, scale));
    try std.testing.expectEqual(@as(usize, 0), FakeZe.launch_count);
}
