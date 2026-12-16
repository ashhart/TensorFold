const cuda = @import("cuda");
const engine = @import("cuda_engine.zig");
const modelopt = @import("cuda_modelopt.zig");
const Engine = engine.Engine;
const Proj = engine.Proj;
const thor = cuda.nvfp4.thor;

pub fn reserveThor(k: *const modelopt.Kernels, e: *const Engine) !?*thor.Plan {
    if (!try thor.requested(k.prompt.capability, k.prompt.sms, e.g.intermediate, e.g.hidden, e.scratch_rows)) return null;
    if (e.g.moe() or e.g.first != 0 or e.g.layers != 64 or e.lp != null or !modelopt.hasNvfp4(e.g)) return null;
    return try thor.Plan.init(e.gpa, &k.prompt.mod, e.stream);
}

/// NVFP4 prompt gate and up into `act`. False lets the caller use its separate projection path.
pub fn swiglu(e: *Engine, gate: Proj, up: Proj, x: u64, act: u64, rows: usize, prompt: bool, rows_at: u64) !bool {
    if (!prompt or rows <= 16 or gate != .ql or up != .ql or gate.ql != .nvfp4 or up.ql != .nvfp4) return false;
    const k = if (e.mo) |*m| m else return false;
    const w = gate.ql.nvfp4;
    const u = up.ql.nvfp4;
    if (!cuda.nvfp4.Prompt.pairs(w, u)) return false;
    if (k.thor) |p| {
        if (try p.projectPair(e.stream, rows, .{ w, u }, x, .{ e.gate, e.up })) {
            const n = rows * w.n;
            try e.run(e.fns.mlp_act, .{ (n + 1023) / 1024, 1, 1 }, .{ 256, 1, 1 }, .{ e.gate, e.up, act, @as(c_longlong, @intCast(n)), rows_at, @as(c_int, @intCast(w.n)), @as(u64, 0) });
            return true;
        }
    }
    if (try cuda.nvfp4_prefill.swiglu(k.prefill_v2, e.stream, x, w.k, rows, w, u, act, rows_at)) return true;
    try k.prompt.swiglu(e.stream, x, w.k, rows, w, u, act, rows_at);
    return true;
}
