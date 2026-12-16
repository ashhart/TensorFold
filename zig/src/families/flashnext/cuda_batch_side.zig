//! A decode or verify pass's shared expert on its own stream beside the routed experts (TF_FLASHNEXT_SHARED_SIDE).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

const dims = wt.dims;

/// On by default: its slot rows of y are apart from the routed experts', so the bits match; =0 runs it after them.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_SHARED_SIDE", true) catch true;
}

/// The shared expert's stream and the two points it forks and joins at.
pub const Side = struct {
    stream: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,

    pub fn init(d: *const cuda.Driver) !Side {
        var st = try cuda.Stream.init(d, true);
        errdefer st.deinit();
        var f = try cuda.Event.init(d, false);
        errdefer f.deinit();
        return .{ .stream = st, .fork = f, .join = try cuda.Event.init(d, false) };
    }

    pub fn deinit(x: *Side) void {
        x.join.deinit();
        x.fork.deinit();
        x.stream.deinit();
    }
};

/// Whether V16.1-L4 unlocks event-serialized `thor_lane` tcgen05 on the shared-expert side stream at `n` rows.
pub fn shouldAllowAuxStream(thor: ?*cuda.thor_lane.Thor, n: usize) bool {
    const tl = thor orelse return false;
    if (!tl.v161_c64_tcgen05_on) return false;
    if (n >= tl.min_rows) return true;
    return @import("cuda_batch_hc.zig").v19B1SharedAsyncOn() and n >= tl.mx8_min_rows;
}

/// Whether V16.1-L4 routes `shared_gate` + `shared_up` onto `thor_lane` tcgen05 instead of legacy `qmmf_rht4.matmulPair`.
/// Returns false when `TF_THOR_V161_C64_TCGEN05` is OFF or `n < min_rows` (preserving C1/C4/C8 fast small-M path).
pub fn shouldUseThorPair(
    thor: ?*cuda.thor_lane.Thor,
    st: cuda.Stream,
    n: usize,
    w0: cuda.qmmf.Weight,
    w1: cuda.qmmf.Weight,
) bool {
    const tl = thor orelse return false;
    if (!tl.v161_c64_tcgen05_on) return false;
    return tl.takesOut(st, n, w0, dims, .bf16) and tl.takesOut(st, n, w1, dims, .bf16);
}

/// Whether V16.1-L4 routes `shared_down` onto `thor_lane` tcgen05 instead of legacy `qmmf_shared.eligible`.
/// Returns false when `TF_THOR_V161_C64_TCGEN05` is OFF or `n < min_rows` (preserving C1/C4/C8 fast small-M path).
pub fn shouldUseThorDown(
    thor: ?*cuda.thor_lane.Thor,
    st: cuda.Stream,
    n: usize,
    w: cuda.qmmf.Weight,
    shared_width: usize,
    out: cuda.qmmf.Out,
) bool {
    const tl = thor orelse return false;
    if (!tl.v161_c64_tcgen05_on) return false;
    return tl.takesOut(st, n, w, shared_width, out);
}

/// The shared expert over the pass's `n` rows on `st`: gate and up from the MoE input, SwiGLU, down, into y's slot.
pub fn run(pass: anytype, st: cuda.Stream, native: anytype, n: usize) !void {
    const s = pass.s;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    const tiles = @import("cuda_tiles.zig");
    const thor = pass.k.native_lane.thor;
    if (native.shared[0].exl3 != null or native.shared[1].exl3 != null) {
        const ex_s = if (st.handle != pass.stream.handle) tiles.Exl3Scratch.fromShared(s) else tiles.Exl3Scratch.from(s);
        if (native.shared[0].exl3 != null) {
            try tiles.matmulExl3(pass.k, st, s.mixed, native.shared[0], s.shared_gate, s.native_part, ex_s, n, false);
        } else {
            try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[0].native.?, s.shared_gate, s.native_part, .bf16);
        }
        if (native.shared[1].exl3 != null) {
            try tiles.matmulExl3(pass.k, st, s.mixed, native.shared[1], s.shared_up, s.native_part, ex_s, n, false);
        } else {
            try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[1].native.?, s.shared_up, s.native_part, .bf16);
        }
    } else {
        const w0 = native.shared[0].native.?;
        const w1 = native.shared[1].native.?;
        if (!shouldUseThorPair(thor, st, n, w0, w1) and cuda.qmmf_rht4.pairEligible(pass.k.native_lane, n, w0, w1)) {
            try cuda.qmmf_rht4.matmulPair(pass.k.native_lane, st, s.mixed, dims, n, w0, s.shared_gate, w1, s.shared_up);
        } else {
            try pass.k.nativeMatmul(st, s.mixed, dims, n, w0, s.shared_gate, s.native_part, .bf16);
            try pass.k.nativeMatmul(st, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
        }
    }
    var fused_swiglu = false;
    if (native.shared[2].exl3 == null) {
        const w2 = native.shared[2].native.?;
        const thor_pass = @import("cuda_thor_pass.zig");
        const out_kind: cuda.qmmf.Out = if (thor_pass.wantsSharedDirect(pass, st, native.world, n) and
            thor_pass.wantsSharedBf16(pass, st, native.world, n)) .bf16 else .f32;
        if (shouldUseThorDown(thor, st, n, w2, native.shared_width, out_kind)) {
            fused_swiglu = try thor.?.runFusedSharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, native.shared_width, w2, out_kind);
        }
    }
    if (!fused_swiglu) {
        try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, native.shared_width);
    }
    try down(pass, st, s.shared_act, native, n);
}

/// Whether `down` writes directly to `s.shared_out` (setting `pass.shared_direct = true`, skipping `fn_shared_scatter`).
/// Prompt passes keep V16.3 priority (incl. BF16 shared_out); decode passes preserve zero-scatter strided `qmmf_shared`
/// for small-M C1 (`!thor_down and strided_eligible`) while eliminating `fn_shared_scatter` on tcgen05 (`thor_down`)
/// or non-strided fallbacks whenever `TF_THOR_V164_SHARED_DIRECT=1`.
pub fn shouldUseDirectSharedDown(is_prompt: bool, wants_direct: bool, thor_down: bool, strided_eligible: bool) bool {
    if (!wants_direct) return false;
    return is_prompt or thor_down or !strided_eligible;
}

/// The whole shared down into y's slot at any eligible rows (faster than the prompt tile and scatter); else scatter.
pub fn down(pass: anytype, st: cuda.Stream, input: u64, native: anytype, n: usize) !void {
    const s = pass.s;
    const thor_pass = @import("cuda_thor_pass.zig");
    thor_pass.setSharedBf16(pass, false);
    if (native.shared[2].exl3 != null) {
        const tiles = @import("cuda_tiles.zig");
        const ex_s = if (st.handle != pass.stream.handle) tiles.Exl3Scratch.fromShared(s) else tiles.Exl3Scratch.from(s);
        const direct = thor_pass.wantsSharedDirect(pass, st, native.world, n);
        const sh_bf16 = direct and thor_pass.wantsSharedBf16(pass, st, native.world, n);
        try tiles.matmulExl3(pass.k, st, input, native.shared[2], s.shared_out, s.native_part, ex_s, n, !sh_bf16);
        if (direct) {
            if (comptime @hasField(@TypeOf(pass.*), "shared_direct")) pass.shared_direct = true;
            thor_pass.setSharedBf16(pass, sh_bf16);
            return;
        }
        const glue = pass.tri.own orelse return error.NativeGlueRequired;
        try glue.sharedScatter(st, s.shared_out, s.y, n, dims, s.slots);
        return;
    }
    const w = native.shared[2].native.?;
    const thor_down = shouldUseThorDown(pass.k.native_lane.thor, st, n, w, native.shared_width, .f32);
    const strided_eligible = w.n == dims and cuda.qmmf_shared.eligible(pass.k.native_lane, n, w, native.shared_width, s.slots * dims);
    const is_prompt = if (@hasField(@TypeOf(pass.*), "hooks")) pass.hooks.prompt else false;
    if (shouldUseDirectSharedDown(is_prompt, thor_pass.wantsSharedDirect(pass, st, native.world, n), thor_down, strided_eligible)) {
        const sh_bf16 = thor_pass.wantsSharedBf16(pass, st, native.world, n);
        try pass.k.nativeMatmul(st, input, native.shared_width, n, w, s.shared_out, s.native_part, if (sh_bf16) .bf16 else .f32);
        if (comptime @hasField(@TypeOf(pass.*), "shared_direct")) pass.shared_direct = true;
        thor_pass.setSharedBf16(pass, sh_bf16);
        return;
    }
    if (!thor_down and strided_eligible)
        return pass.k.native_lane.matmulF32Strided(st, input, native.shared_width, n, w, s.y + (s.slots - 1) * dims * 4, s.slots * dims);
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    try pass.k.nativeMatmul(st, input, native.shared_width, n, w, s.shared_out, s.native_part, .f32);
    try glue.sharedScatter(st, s.shared_out, s.y, n, dims, s.slots);
}

/// After y is cleared: the shared expert forked onto the side stream (one GPU, not a prompt fill), or null.
pub fn fork(pass: anytype, native: anytype, n: usize) !?Side {
    const x = pass.s.side orelse return null;
    if (native.rank != 0 or native.world != 1 or pass.hooks.prompt) return null;
    const has_exl3 = native.shared[0].exl3 != null or native.shared[1].exl3 != null or native.shared[2].exl3 != null;
    // Concurrent EXL3 shared_expert on side stream uses dedicated `s.exl3_sh_*` (sized for n <= 128); fall back sequentially otherwise.
    if (has_exl3 and (pass.s.exl3_sh_xh == 0 or pass.s.exl3_sh_z == 0 or pass.s.exl3_sh_cnt == 0 or n > 128)) return null;
    try x.fork.record(pass.stream);
    try x.stream.wait(x.fork);
    const aux_thor = if (!has_exl3 and shouldAllowAuxStream(pass.k.native_lane.thor, n)) pass.k.native_lane.thor else null;
    if (aux_thor) |tl| tl.setAuxStream(x.stream);
    defer if (aux_thor) |tl| tl.setAuxStream(null);
    try run(pass, x.stream, native, n);
    try x.join.record(x.stream);
    return x;
}

/// After the routed experts: the forked shared expert joined, or run here on rank 0 as before.
pub fn join(pass: anytype, side: ?Side, native: anytype, n: usize) !void {
    if (side) |x| return pass.stream.wait(x.join);
    if (native.rank == 0) try run(pass, pass.stream, native, n);
}

test "V16.1-L4 shared_gate/up & shared_down route M=128..512 to tcgen05 on side stream while M=1..64 and OFF keep qmmf_rht4" {
    const t = std.testing;
    var tl: cuda.thor_lane.Thor = undefined;
    tl.gpa = t.allocator;
    tl.mx8_gemm = true;
    tl.mx8_min_n = cuda.thor_lane.default_mx8_min_n;
    tl.mx8_min_k = cuda.thor_lane.v161_default_mx8_min_k;
    tl.nvfp4_min_n = cuda.thor_lane.default_nvfp4_min_n;
    tl.nvfp4_min_k = cuda.thor_lane.default_nvfp4_min_k;
    tl.fp4_nvfp4 = true;
    tl.rht4_nvfp4 = true;
    tl.mx8_nvfp4 = false;
    tl.c64_tcgen05_on = true;
    tl.v161_c64_tcgen05_on = true;
    tl.min_rows = 128;
    tl.max_cache_bytes = cuda.thor_lane.default_cache_mb << 20;
    tl.repack_rht4 = null;
    tl.stream = null;
    tl.aux_stream = null;
    tl.warned = true;
    tl.act_cache = .{};
    tl.prequant = .{};
    tl.marked = .empty;
    defer tl.marked.deinit(t.allocator);
    tl.cached_nvfp4 = .empty;
    defer tl.cached_nvfp4.deinit(t.allocator);
    tl.cached_mx8 = .empty;
    defer tl.cached_mx8.deinit(t.allocator);

    const sh_w: u32 = 512;
    const w_gate: cuda.qmmf.Weight = .{ .mode = .rht4, .codes = 0x5100, .scales = 2, .row_scales = 3, .scale = 1.0, .n = sh_w, .k = dims, .npad = sh_w };
    const w_up: cuda.qmmf.Weight = .{ .mode = .rht4, .codes = 0x5200, .scales = 2, .row_scales = 3, .scale = 1.0, .n = sh_w, .k = dims, .npad = sh_w };
    const w_down: cuda.qmmf.Weight = .{ .mode = .rht4, .codes = 0x5300, .scales = 2, .row_scales = 3, .scale = 1.0, .n = dims, .k = sh_w, .npad = dims };
    for ([_]cuda.qmmf.Weight{ w_gate, w_up, w_down }) |w| {
        try tl.marked.put(t.allocator, w.codes, {});
        try tl.cached_nvfp4.put(t.allocator, w.codes, .{ .buf = .{ .d = undefined, .ptr = w.codes, .len = 1 }, .sf_off = 0, .w_inv_gs = 1.0, .n_eff = w.n });
    }

    const s_main: cuda.Stream = .{ .d = undefined, .handle = @ptrFromInt(0x1000) };
    const s_side: cuda.Stream = .{ .d = undefined, .handle = @ptrFromInt(0x2000) };
    // Bind primary stream first (as in live inference).
    try t.expect(shouldUseThorPair(&tl, s_main, 256, w_gate, w_up));

    // C1/C4/C8 (M=1..64) never enable aux_stream or bypass qmmf_rht4 pair/shared (zero C1 regression).
    for ([_]usize{ 1, 4, 8, 16, 32, 64, 127 }) |m| {
        try t.expect(!shouldAllowAuxStream(&tl, m));
        try t.expect(!shouldUseThorPair(&tl, s_main, m, w_gate, w_up));
        try t.expect(!shouldUseThorDown(&tl, s_main, m, w_down, sh_w, .f32));
    }
    // Without scoped setAuxStream, side stream is cleanly declined; with setAuxStream, M=128..512 routes to tcgen05!
    try t.expect(!shouldUseThorPair(&tl, s_side, 256, w_gate, w_up));
    try t.expect(!shouldUseThorDown(&tl, s_side, 256, w_down, sh_w, .f32));
    tl.setAuxStream(s_side);
    for ([_]usize{ 128, 192, 256, 384, 512 }) |m| {
        try t.expect(shouldAllowAuxStream(&tl, m));
        try t.expect(shouldUseThorPair(&tl, s_side, m, w_gate, w_up));
        try t.expect(shouldUseThorDown(&tl, s_side, m, w_down, sh_w, .f32));
    }
    tl.setAuxStream(null);
    try t.expect(!shouldUseThorPair(&tl, s_side, 256, w_gate, w_up));

    // Strict OFF invariance when v161_c64_tcgen05_on == false.
    tl.v161_c64_tcgen05_on = false;
    try t.expect(!shouldAllowAuxStream(&tl, 256));
    try t.expect(!shouldUseThorPair(&tl, s_main, 256, w_gate, w_up));
    try t.expect(!shouldUseThorDown(&tl, s_main, 256, w_down, sh_w, .f32));
    try t.expect(!shouldAllowAuxStream(null, 256));
}

test "V16.4-L3b shouldUseDirectSharedDown eliminates scatter on decode tcgen05/fallback while preserving zero-scatter C1 strided qmmf" {
    const t = std.testing;
    // OFF: never direct.
    try t.expect(!shouldUseDirectSharedDown(false, false, true, false));
    try t.expect(!shouldUseDirectSharedDown(false, false, false, true));
    try t.expect(!shouldUseDirectSharedDown(true, false, false, true));
    // Prompt + wants_direct: always direct (exact V16.3).
    try t.expect(shouldUseDirectSharedDown(true, true, false, true));
    try t.expect(shouldUseDirectSharedDown(true, true, true, false));
    // Decode + wants_direct: C1 small-M (!thor_down && strided_eligible) stays on zero-scatter matmulF32Strided.
    try t.expect(!shouldUseDirectSharedDown(false, true, false, true));
    // Decode + wants_direct: C32/C64 tcgen05 (thor_down=true) or non-strided fallback skips fn_shared_scatter!
    try t.expect(shouldUseDirectSharedDown(false, true, true, true));
    try t.expect(shouldUseDirectSharedDown(false, true, true, false));
    try t.expect(shouldUseDirectSharedDown(false, true, false, false));
}
