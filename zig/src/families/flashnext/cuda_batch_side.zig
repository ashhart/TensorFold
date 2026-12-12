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

/// The shared expert over the pass's `n` rows on `st`: gate and up from the MoE input, SwiGLU, down, into y's slot.
pub fn run(pass: anytype, st: cuda.Stream, native: anytype, n: usize) !void {
    const s = pass.s;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    const tiles = @import("cuda_tiles.zig");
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
        if (cuda.qmmf_rht4.pairEligible(pass.k.native_lane, n, w0, w1)) {
            try cuda.qmmf_rht4.matmulPair(pass.k.native_lane, st, s.mixed, dims, n, w0, s.shared_gate, w1, s.shared_up);
        } else {
            try pass.k.nativeMatmul(st, s.mixed, dims, n, w0, s.shared_gate, s.native_part, .bf16);
            try pass.k.nativeMatmul(st, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
        }
    }
    try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, native.shared_width);
    try down(pass, st, s.shared_act, native, n);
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
    if (thor_pass.wantsSharedDirect(pass, st, native.world, n)) {
        const sh_bf16 = thor_pass.wantsSharedBf16(pass, st, native.world, n);
        try pass.k.nativeMatmul(st, input, native.shared_width, n, w, s.shared_out, s.native_part, if (sh_bf16) .bf16 else .f32);
        if (comptime @hasField(@TypeOf(pass.*), "shared_direct")) pass.shared_direct = true;
        thor_pass.setSharedBf16(pass, sh_bf16);
        return;
    }
    if (w.n == dims and cuda.qmmf_shared.eligible(pass.k.native_lane, n, w, native.shared_width, s.slots * dims))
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
    try run(pass, x.stream, native, n);
    try x.join.record(x.stream);
    return x;
}

/// After the routed experts: the forked shared expert joined, or run here on rank 0 as before.
pub fn join(pass: anytype, side: ?Side, native: anytype, n: usize) !void {
    if (side) |x| return pass.stream.wait(x.join);
    if (native.rank == 0) try run(pass, pass.stream, native, n);
}
