//! Default-off Qwen dense sm_121 prompt tiles, borrowing the existing prompt module and packed weights.
const std = @import("std");
const sys = @import("sys");
const Prompt = @import("nvfp4.zig").Prompt;
const q = @import("qmmf.zig");
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const flag = "TF_QWEN35_CUDA_NVFP4_PREFILL_V2";
const suffix = "EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi";
pub const symbols = [_][:0]const u8{
    "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi128ELi1ELi4ELi2ELi0" ++ suffix,
    "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi128ELi1ELi4ELi2ELi1" ++ suffix,
    "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi256ELi1ELi8ELi2ELi2" ++ suffix,
};
pub const Set = struct { functions: [symbols.len]Function, sms: usize };

pub fn requested() !bool {
    return sys.environment.read(bool, flag, false);
}

/// Called only by the Qwen ModelOpt owner; no extra module, allocation or lookup on the default path.
pub fn apply(prompt: *const Prompt, moe: bool) !?Set {
    return loadOn(prompt, try requested(), moe);
}

pub fn loadOn(prompt: *const Prompt, enabled: bool, moe: bool) !?Set {
    if (!enabled or moe or prompt.capability != 121) return null;
    var set: Set = .{ .functions = undefined, .sms = prompt.sms };
    for (&set.functions, symbols, 0..) |*f, symbol, i| {
        f.* = try prompt.mod.function(symbol);
        try f.allowDynamicShared(shared(i == 2));
    }
    return set;
}

pub fn shared(pair: bool) u32 {
    const bn: u32 = if (pair) 256 else 128;
    return 2 * (64 * 64 * 2 + bn * 64 / 2 + bn * 4) + 32;
}

/// K64 packing, padded N128 and aligned input rows are the existing prompt tile's input contract.
pub fn eligible(rows: usize, w: q.Weight, ldx: usize) bool {
    return rows >= 128 and rows <= std.math.maxInt(i32) and w.mode == .fp4 and w.n > 0 and
        w.k > 0 and w.k % 64 == 0 and w.npad >= w.n and w.npad % 128 == 0 and
        ldx >= w.k and ldx % 8 == 0;
}

pub fn shape(set: Set, pair: bool) Prompt.Shape {
    return .{ .bm = 64, .bn = 128, .threads = if (pair) 256 else 128, .shared = shared(pair), .blocks = @max(set.sms, 1) * @as(usize, if (pair) 2 else 3), .lean = true };
}

/// Force a built instance for contracts, including small tile-edge shapes below serving's row threshold.
pub fn launch(set: Set, s: Stream, x: u64, ldx: usize, rows: usize, w: q.Weight, y: u64, out: q.Out, pair: ?Prompt.Pair) !void {
    const i: usize = if (pair != null) 2 else if (out == .f32) 1 else 0;
    return Prompt.run(s, x, ldx, rows, w, y, set.functions[i], shape(set, pair != null), pair);
}

pub fn matmul(set: ?Set, s: Stream, x: u64, ldx: usize, rows: usize, w: q.Weight, y: u64, out: q.Out) !bool {
    const selected = set orelse return false;
    if (!eligible(rows, w, ldx)) return false;
    try launch(selected, s, x, ldx, rows, w, y, out, null);
    return true;
}

pub fn swiglu(set: ?Set, s: Stream, x: u64, ldx: usize, rows: usize, gate: q.Weight, up: q.Weight, y: u64, rows_at: u64) !bool {
    const selected = set orelse return false;
    if (!eligible(rows, gate, ldx) or !Prompt.pairs(gate, up)) return false;
    try launch(selected, s, x, ldx, rows, gate, y, .bf16, .{ .w = up, .rows = rows_at });
    return true;
}
