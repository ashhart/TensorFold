//! Inkling 2 Mini loop math (inkling2/loop_math.cu): raw AR, two-bank messages, rank-64 gates and split QKV inputs.
const std = @import("std");
const cuda = @import("cuda");

pub const rank = 64;
pub const max_blocks = 8;
pub const max_queries = 3;
/// loop_ar.cuh's kArRegCols x 512: the widest row tf_ink2_loop_ar_reg holds in registers.
pub const ar_reg_width = 5 * 512;

/// loop_math.cu's ArArgs, field for field. `out[q][row][c]` is FP32 AR output before any controller or RMSNorm.
pub const ArArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0), // BF16 [rows][c], each a completed block state
    partial: u64, // BF16 when partial_bf16 != 0, otherwise FP32; always the final AR source
    query: u64, // FP32 [nq][c]
    out: u64, // FP32 [nq][rows][c]
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

/// Whether the current context's device supports programmatic dependent launches (compute capability 9.0+).
pub fn dependentLaunches(d: *const cuda.Driver) bool {
    var dev: cuda.abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;
}

pub const Kernels = struct {
    mod: cuda.Module,
    ar_fn: cuda.Function,
    ar_reg_fn: cuda.Function, // C <= ar_reg_width: each thread's columns in registers, ar_fn's bits
    messages_fn: cuda.Function,
    gate_down_fn: cuda.Function,
    gate_down_prompt_fn: cuda.Function,
    gate_up_fn: cuda.Function,
    gate_down_roles_fn: cuda.Function,
    gate_down_prompt_roles_fn: cuda.Function,
    gate_up_roles_fn: cuda.Function,
    project_qkv_fn: cuda.Function,
    qkv_prompt_fn: cuda.Function, // prompt QKV past a decode round's 128 rows
    qkv_rows_fns: [3]cuda.Function, // decode QKV for at most 1, 4 and 16 rows
    round_bf16_fn: cuda.Function,
    pdl: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_loop_math);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .ar_fn = try mod.function("tf_ink2_loop_ar"),
            .ar_reg_fn = try mod.function("tf_ink2_loop_ar_reg"),
            .messages_fn = try mod.function("tf_ink2_loop_messages"),
            .gate_down_fn = try mod.function("tf_ink2_loop_gate_down"),
            .gate_down_prompt_fn = try mod.function("tf_ink2_loop_gate_down_prompt"),
            .gate_up_fn = try mod.function("tf_ink2_loop_gate_up"),
            .gate_down_roles_fn = try mod.function("tf_ink2_loop_gate_down_roles"),
            .gate_down_prompt_roles_fn = try mod.function("tf_ink2_loop_gate_down_prompt_roles"),
            .gate_up_roles_fn = try mod.function("tf_ink2_loop_gate_up_roles"),
            .project_qkv_fn = try mod.function("tf_ink2_loop_project_qkv"),
            .qkv_prompt_fn = try mod.function("tf_ink2_loop_project_qkv_prompt"),
            .qkv_rows_fns = .{
                try mod.function("tf_ink2_loop_qkv_rows1"),
                try mod.function("tf_ink2_loop_qkv_rows4"),
                try mod.function("tf_ink2_loop_qkv_rows16"),
            },
            .round_bf16_fn = try mod.function("tf_ink2_loop_round_bf16"),
            .pdl = dependentLaunches(d),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args, pdl: bool) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .pdl = pdl }, s, a);
}

/// Unnormalized block attention residual. No scratch; nq <= 3 and at most 8 completed blocks plus `partial`.
pub fn ar(k: *const Kernels, s: cuda.Stream, a: ArArgs) !void {
    if (a.n_blocks < 0 or a.n_blocks > max_blocks or a.nq <= 0 or a.nq > max_queries or a.rows <= 0 or a.c <= 0)
        return error.Inkling2LoopArShape;
    try launchArPdl(if (a.c <= ar_reg_width) k.ar_reg_fn else k.ar_fn, s, a, k.pdl); // equal bits either way
}

/// One AR launch on `f` (tf_ink2_loop_ar or its register twin): a block a row.
pub fn launchAr(f: cuda.Function, s: cuda.Stream, a: ArArgs) !void {
    try launchArPdl(f, s, a, false);
}

fn launchArPdl(f: cuda.Function, s: cuda.Stream, a: ArArgs, pdl: bool) !void {
    var args: cuda.Args = .{};
    args.add(a);
    try go(f, s, .{ .x = @intCast(a.rows) }, 512, &args, pdl);
}

/// Messages: BF16 banks, even/odd qm/kv FP32 queries/output; row-local q/k/v/mlp, no scratch/position/mask/cache.
pub fn messages(
    k: *const Kernels,
    s: cuda.Stream,
    bank0_bf16: u64,
    bank1_bf16: u64,
    queries_qm_f32: u64,
    queries_kv_f32: u64,
    out_f32: u64,
    rows: usize,
    core_layers: usize,
    c: usize,
    eps: f32,
) !void {
    if (rows == 0 or core_layers == 0 or c == 0) return error.Inkling2LoopMessageShape;
    var a: cuda.Args = .{};
    for ([_]u64{ bank0_bf16, bank1_bf16, queries_qm_f32, queries_kv_f32, out_f32 }) |v| a.add(v);
    for ([_]i32{ int(rows), int(core_layers), int(c) }) |v| a.add(v);
    a.add(eps);
    try go(k.messages_fn, s, .{ .x = @intCast(rows), .y = 4 }, 256, &a, k.pdl);
}

/// Controller: BF16 D/F/G, FP32 F/G dots/tanh/four-step output; zeta [rows][64] BF16 scratch; out may alias state.
pub fn gate(
    k: *const Kernels,
    s: cuda.Stream,
    state_f32: u64,
    message_f32: u64,
    down_bf16: u64,
    forget_bf16: u64,
    gain_bf16: u64,
    zeta_bf16: u64,
    out_f32: u64,
    rows: usize,
    c: usize,
    eps: f32,
) !void {
    try gateDown(k, s, state_f32, message_f32, down_bf16, zeta_bf16, rows, rank / 2, c, eps);
    try gateUp(k, s, state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32, rows, c);
}

/// The down half alone: `pairs` rank pairs from the first (all 32 in `gate`; fewer only for a contract control).
pub fn gateDown(k: *const Kernels, s: cuda.Stream, state_f32: u64, message_f32: u64, down_bf16: u64, zeta_bf16: u64, rows: usize, pairs: usize, c: usize, eps: f32) !void {
    if (rows == 0 or c == 0 or pairs == 0 or pairs > rank / 2) return error.Inkling2LoopGateShape;
    const at = [4]u64{ state_f32, message_f32, down_bf16, zeta_bf16 };
    if (gateDownPrompt(rows, pairs, c, at)) {
        var a: cuda.Args = .{};
        for (at) |v| a.add(v);
        a.add(int(c));
        a.add(eps);
        a.add(int(rows));
        return go(k.gate_down_prompt_fn, s, .{ .x = @intCast((rows + down_rows - 1) / down_rows) }, 256, &a, k.pdl);
    }
    return gateDownPerPair(k, s, at, rows, pairs, c, eps);
}

fn gateDownPrompt(rows: usize, pairs: usize, c: usize, at: [4]u64) bool {
    if (rows <= 128 or pairs != rank / 2 or c == 0 or c > 2304) return false;
    for (at) |p| if (p % 16 != 0) return false;
    return true;
}

pub fn gateDownPerPair(k: *const Kernels, s: cuda.Stream, at: [4]u64, rows: usize, pairs: usize, c: usize, eps: f32) !void {
    return launchDown(k.gate_down_fn, s, at, rows, pairs, c, eps, k.pdl);
}

fn launchDown(f: cuda.Function, s: cuda.Stream, at: [4]u64, rows: usize, y: usize, c: usize, eps: f32, pdl: bool) !void {
    var a: cuda.Args = .{};
    for (at) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(f, s, .{ .x = @intCast(rows), .y = @intCast(y) }, 256, &a, pdl);
}

/// Prompt rows a gate-down block and rows a gate-up block (loop_gate.cuh kDownRows, kUpRows).
const down_rows: usize = 4;
const up_rows: usize = 8;

/// Gate-up blocks: one row a block up to 128 rows (a decode round keeps its launch), else up_rows rows a block.
fn upBlocks(rows: usize) usize {
    return if (rows <= 128) rows else (rows + up_rows - 1) / up_rows;
}

/// The up half: forget/gain from zeta and the four-step output, 64 columns a block.
pub fn gateUp(k: *const Kernels, s: cuda.Stream, state_f32: u64, message_f32: u64, zeta_bf16: u64, forget_bf16: u64, gain_bf16: u64, out_f32: u64, rows: usize, c: usize) !void {
    if (rows == 0 or c == 0) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32 }) |v| a.add(v);
    a.add(int(c));
    a.add(int(rows));
    try go(k.gate_up_fn, s, .{ .x = @intCast(upBlocks(rows)), .y = @intCast((c + 63) / 64) }, 64, &a, k.pdl);
}

/// One gate of a message site: its state, message, controller weights, own zeta scratch and output.
pub const GateRole = struct { state_f32: u64, message_f32: u64, down_bf16: u64, forget_bf16: u64, gain_bf16: u64, zeta_bf16: u64, out_f32: u64 };

/// loop_math.cu's GateRoles, field for field.
const GateRolesArgs = extern struct {
    h: [3]u64,
    m: [3]u64,
    down: [3]u64,
    zeta: [3]u64,
    forget: [3]u64,
    gain: [3]u64,
    out: [3]u64,
    c: i32,
    eps: f32,
    rows: i32,
};

/// Up to three gates of one row count, a down and an up launch, blockIdx.z the role: each role owns its zeta.
pub fn gateRoles(k: *const Kernels, s: cuda.Stream, roles: []const GateRole, rows: usize, pairs: usize, c: usize, eps: f32) !void {
    if (roles.len == 0 or roles.len > 3 or rows == 0 or c == 0 or pairs == 0 or pairs > rank / 2) return error.Inkling2LoopGateShape;
    var g: GateRolesArgs = undefined;
    for (0..3) |i| {
        const r = roles[@min(i, roles.len - 1)];
        g.h[i] = r.state_f32;
        g.m[i] = r.message_f32;
        g.down[i] = r.down_bf16;
        g.zeta[i] = r.zeta_bf16;
        g.forget[i] = r.forget_bf16;
        g.gain[i] = r.gain_bf16;
        g.out[i] = r.out_f32;
    }
    g.c = int(c);
    g.eps = eps;
    g.rows = int(rows);
    var a: cuda.Args = .{};
    a.add(g);
    const z: u32 = @intCast(roles.len);
    var prompt = true;
    for (roles) |r| {
        const at = [4]u64{ r.state_f32, r.message_f32, r.down_bf16, r.zeta_bf16 };
        prompt = prompt and gateDownPrompt(rows, pairs, c, at);
    }
    const down = if (prompt) k.gate_down_prompt_roles_fn else k.gate_down_roles_fn;
    const down_x = if (prompt) (rows + down_rows - 1) / down_rows else rows;
    try go(down, s, .{ .x = @intCast(down_x), .y = if (prompt) 1 else @intCast(pairs), .z = z }, 256, &a, k.pdl);
    try go(k.gate_up_roles_fn, s, .{ .x = @intCast(upBlocks(rows)), .y = @intCast((c + 63) / 64), .z = z }, 64, &a, k.pdl);
}

/// Mini QKV: normalized BF16 uq/uk/uv, query-side u_q; per-visit K/V conv/cache, then wo/post-conv; no history.
pub fn projectQkv(
    k: *const Kernels,
    s: cuda.Stream,
    u_q: u64,
    u_k: u64,
    u_v: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    raw_q: u64,
    raw_k: u64,
    raw_v: u64,
    rows: usize,
    c: usize,
    q_width: usize,
    kv_width: usize,
) !void {
    const at = [9]u64{ u_q, u_k, u_v, wq, wk, wv, raw_q, raw_k, raw_v };
    return qkvLaunch(k, s, at, rows, c, q_width, kv_width, qkvForm(rows, c, at));
}

/// tf_ink2_loop_project_qkv's 16x16 tiles at any row count (projectQkv's order): the decode kernels' baseline.
pub fn projectQkvTiles(k: *const Kernels, s: cuda.Stream, at: [9]u64, rows: usize, c: usize, q_width: usize, kv_width: usize) !void {
    return qkvLaunch(k, s, at, rows, c, q_width, kv_width, .tiles);
}

/// Decode's and the prompt's kernels load 16 bytes: an input or weight base off that takes the 16x16 tiles (same sums).
fn qkvForm(rows: usize, c: usize, at: [9]u64) QkvForm {
    for (at[0..6]) |p| if (p % 16 != 0) return .tiles;
    if (rows <= 16 and c % 64 == 0) return .decode;
    return if (rows > 128 and c % 32 == 0) .prompt else .tiles;
}

/// The QKV kernels: 16x16 tiles, decode's warps (rows <= 16), the prompt's 128x128 tiles (rows > 128); one sum order.
const QkvForm = enum { tiles, decode, prompt };

fn qkvLaunch(k: *const Kernels, s: cuda.Stream, at: [9]u64, rows: usize, c: usize, q_width: usize, kv_width: usize, form: QkvForm) !void {
    if (rows == 0 or c == 0 or q_width == 0 or kv_width == 0) return error.Inkling2LoopQkvShape;
    var a: cuda.Args = .{};
    for (at) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(q_width), int(kv_width) }) |v| a.add(v);
    const widest = @max(q_width, kv_width);
    if (form == .decode) { // a warp 32 outputs, the same sums in the same order
        const f = k.qkv_rows_fns[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
        return go(f, s, .{ .x = @intCast((widest + 31) / 32), .y = 3 }, 32, &a, k.pdl);
    }
    if (form == .prompt) return go(k.qkv_prompt_fn, s, .{ .x = @intCast((rows + 127) / 128), .y = @intCast(qkvPromptBlocks(q_width, kv_width)) }, 256, &a, k.pdl);
    try go(k.project_qkv_fn, s, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((widest + 15) / 16), .z = 3 }, 256, &a, k.pdl);
}

/// The prompt kernel's grid y: q's 128-output blocks, then k's and v's, so no block is idle.
fn qkvPromptBlocks(q_width: usize, kv_width: usize) usize {
    return (q_width + 127) / 128 + 2 * ((kv_width + 127) / 128);
}

/// BF16-round FP32 then widen, preserving section 6.3 unlike rowdot(false); in/out may alias, no scratch, n=0 no-op.
pub fn roundBf16(k: *const Kernels, s: cuda.Stream, in_f32: u64, out_f32: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    for ([_]u64{ in_f32, out_f32 }) |v| a.add(v);
    a.add(@as(i64, @intCast(n)));
    try go(k.round_bf16_fn, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a, k.pdl);
}

test "loop math argument ABI and message role offsets" {
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(ArArgs));
    try std.testing.expectEqual(@as(usize, 7 * 24 + 16), @sizeOf(GateRolesArgs)); // c, eps, rows, 4 padding bytes
    try std.testing.expectEqual(@as(usize, 7 * 24 + 8), @offsetOf(GateRolesArgs, "rows"));
    const c = 2304;
    const j = 7;
    const row = 3;
    const core_layers = 12;
    const base = ((row * core_layers + j) * 4) * c;
    for ([_]usize{ 0, 1, 2, 3 }, 0..) |role, i| {
        const at = base + role * c;
        const queries = @as(usize, 2 * j + @as(usize, @intFromBool(i == 2 or i == 3))) * c;
        try std.testing.expect(at >= base and queries < 24 * c);
    }
}

test "projectQkv: which kernel a call takes" {
    const t = std.testing;
    const at: [9]u64 = @splat(256);
    try t.expectEqual(QkvForm.decode, qkvForm(16, 2304, at));
    try t.expectEqual(QkvForm.tiles, qkvForm(17, 2304, at));
    try t.expectEqual(QkvForm.tiles, qkvForm(128, 2304, at)); // a decode round's rows keep the 16x16 kernel
    try t.expectEqual(QkvForm.prompt, qkvForm(129, 2304, at));
    try t.expectEqual(@as(usize, 24 + 2 * 8), qkvPromptBlocks(3072, 1024)); // Mini: 40 column blocks, none idle
    try t.expectEqual(@as(usize, 1 + 2 * 1), qkvPromptBlocks(96, 32));
    try t.expectEqual(QkvForm.tiles, qkvForm(129, 2304 + 16, at)); // c % 32
    for (0..6) |i| { // an input or weight base 2 bytes off takes the 16x16 tiles, decode or prompt
        var off = at;
        off[i] += 2;
        try t.expectEqual(QkvForm.tiles, qkvForm(16, 2304, off));
        try t.expectEqual(QkvForm.tiles, qkvForm(129, 2304, off));
    }
    var outs = at; // the outputs' bases do not matter (scalar stores)
    outs[6] += 2;
    try t.expectEqual(QkvForm.prompt, qkvForm(129, 2304, outs));
}

test "gate down prompt keeps the decode, partial-rank, oversized and misaligned calls on the legacy launch" {
    const t = std.testing;
    const at: [4]u64 = @splat(256);
    for ([_]usize{ 1, 16, 17, 128 }) |rows| try t.expect(!gateDownPrompt(rows, 32, 2304, at));
    for ([_]usize{ 129, 2048 }) |rows| try t.expect(gateDownPrompt(rows, 32, 2304, at));
    try t.expect(gateDownPrompt(129, 32, 257, at));
    try t.expect(!gateDownPrompt(129, 31, 2304, at));
    try t.expect(!gateDownPrompt(129, 32, 2305, at));
    for (0..at.len) |i| {
        var misaligned = at;
        misaligned[i] += 4;
        try t.expect(!gateDownPrompt(129, 32, 2304, misaligned));
    }
}

test "loop_math_cuda: sm_90+ enables PDL launch attribute while sm_89 stays on plain launch" {
    const t = std.testing;
    const abi = cuda.abi;
    const Fake = struct {
        var cc_major: c_int = 12;
        var fail_ctx: bool = false;
        var plain_calls: usize = 0;
        var pdl_calls: usize = 0;
        fn ctxDevice(out: *abi.Device) callconv(.c) abi.Result {
            if (fail_ctx) return abi.error_not_ready;
            out.* = 0;
            return abi.success;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) cc_major else 0;
            return abi.success;
        }
        fn launchPlain(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain_calls += 1;
            return abi.success;
        }
        fn launchEx(cfg: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg.num_attrs == 1 and cfg.attrs != null and
                cfg.attrs.?[0].id == .programmatic_stream_serialization and
                cfg.attrs.?[0].value.int == 1)
            {
                pdl_calls += 1;
                return abi.success;
            }
            return abi.error_not_ready;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Fake.ctxDevice;
    d.api.cuDeviceGetAttribute = Fake.devAttr;
    d.api.cuLaunchKernel = Fake.launchPlain;
    d.api.cuLaunchKernelEx = Fake.launchEx;
    Fake.fail_ctx = true;
    try t.expect(!dependentLaunches(&d));
    Fake.fail_ctx = false;
    Fake.cc_major = 8;
    try t.expect(!dependentLaunches(&d));
    Fake.cc_major = 12;
    try t.expect(dependentLaunches(&d));
    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: Kernels = .{
        .mod = .{ .d = &d, .handle = null },
        .ar_fn = f,
        .ar_reg_fn = f,
        .messages_fn = f,
        .gate_down_fn = f,
        .gate_down_prompt_fn = f,
        .gate_up_fn = f,
        .gate_down_roles_fn = f,
        .gate_down_prompt_roles_fn = f,
        .gate_up_roles_fn = f,
        .project_qkv_fn = f,
        .qkv_prompt_fn = f,
        .qkv_rows_fns = @splat(f),
        .round_bf16_fn = f,
        .pdl = false,
    };
    Fake.plain_calls = 0;
    Fake.pdl_calls = 0;
    try roundBf16(&k, s, 0x100, 0x200, 64);
    try t.expectEqual(@as(usize, 1), Fake.plain_calls);
    try t.expectEqual(@as(usize, 0), Fake.pdl_calls);
    k.pdl = true;
    try roundBf16(&k, s, 0x100, 0x200, 64);
    try t.expectEqual(@as(usize, 1), Fake.pdl_calls);
}
