//! One NemoChonk model on one HIP device: runtime, kernels, weights over VRAM and host memory, one sequence's state.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const forward = @import("forward.zig");

const nc = hip.launches.nemochonk;
const GiB = 1 << 30;

/// What `load` sizes: the token window, the prompt rows one forward takes, and the KV kind.
pub const Options = struct { window: usize, prompt_rows: usize = 256, kv: c_int = nc.kv_fp8 };

/// An expert's w1 and w2 at 3.12 bpw; the trunk keeps 3.02 GiB of tensors, 0.26 GiB of expert suh/svh, 1.2 GiB slack.
const expert_bytes = 2378760;
const trunk_bytes = 9 * GiB / 2;
/// The scratch one forward of `prompt_rows` rows takes, the indexer's scores at the window's end included.
fn arenaBytes(o: Options) usize {
    return GiB + o.prompt_rows * o.window * 4;
}

pub const Engine = struct {
    gpa: std.mem.Allocator,
    r: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    l: hip.Launcher,
    arena: hip.Arena,
    c: config.Config,
    ck: core.checkpoint.Checkpoint,
    w: weights.Weights,
    st: state.State,
    /// The streams [prompt_rows, 3, d] and embedding rows [prompt_rows, d] fp32 of one forward.
    s: hip.DeviceBuffer,
    x: hip.DeviceBuffer,
    o: Options,
    resident: usize,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, device: c_int, o: Options) !*Engine {
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.o = o;
        e.c = try config_hf.loadFromDir(gpa, io, dir);
        // the fused residual read and norm keeps one row in LDS
        if (e.c.hidden > nc.read_norm_width) return error.NemochonkHiddenTooWide;
        e.r = try hip.Runtime.open();
        errdefer e.r.close();
        e.ctx = try hip.Context.init(&e.r, device);
        errdefer e.ctx.deinit();
        e.stream = try hip.Stream.init(&e.r);
        errdefer e.stream.deinit();
        e.l = try hip.Launcher.load(&e.r, .{}, hip.kernels.images);
        errdefer e.l.unload();
        e.arena = try hip.Arena.init(&e.r, arenaBytes(o));
        errdefer e.arena.deinit();
        e.st = try state.init(gpa, &e.r, &e.c, o.window, o.kv);
        errdefer e.st.deinit();
        e.s = try hip.DeviceBuffer.alloc(&e.r, forward.streamBytes(o.prompt_rows, e.c.hidden));
        errdefer e.s.free();
        e.x = try hip.DeviceBuffer.alloc(&e.r, o.prompt_rows * e.c.hidden * 4);
        errdefer e.x.free();
        var free: usize = 0;
        var total: usize = 0;
        try hip.runtime.check(e.r.api.hipMemGetInfo(&free, &total));
        // resident experts on every MoE layer plus one layer's staged host experts fit after the trunk
        const room = (free -| trunk_bytes) -| @as(usize, e.c.experts) * expert_bytes;
        e.resident = @min(e.c.experts, room / (expert_bytes * (@max(@as(usize, e.c.num_moe), 2) - 1)));
        e.ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        errdefer e.ck.close();
        e.w = try weights.load(gpa, &e.r, &e.ck, &e.c, .{ .resident = e.resident, .stage = if (room > 0) o.prompt_rows else 0 });
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        e.stream.synchronize() catch {};
        e.w.deinit();
        e.ck.close();
        e.x.free();
        e.s.free();
        e.st.deinit();
        e.arena.deinit();
        e.l.unload();
        e.stream.deinit();
        e.ctx.deinit();
        e.r.close();
        e.gpa.destroy(e);
    }

    pub fn ops(e: *Engine) hip.ops.Ops {
        return .{ .l = &e.l, .bf16 = hip.Caps.of(hip.kernels.arch).?.act == .bf16, .stream = e.stream.handle, .arena = &e.arena };
    }

    /// `tokens` through the model at the state's position: the last `want` rows' logits, bf16, until the next step.
    pub fn step(e: *Engine, tokens: []const u32, want: usize) !hip.ops.Tensor {
        if (tokens.len == 0 or tokens.len > e.o.prompt_rows) return error.NemochonkRows;
        const d = e.c.hidden;
        const host = try e.gpa.alloc(f32, tokens.len * d);
        defer e.gpa.free(host);
        try forward.embedRows(&e.w, tokens, d, host);
        try e.x.upload(0, std.mem.sliceAsBytes(host));
        e.arena.reset();
        const o = e.ops();
        const s: u64 = @intFromPtr(e.s.ptr);
        try forward.begin(o, s, @intFromPtr(e.x.ptr), tokens.len, d);
        const lg = try forward.run(o, &e.w, &e.c, s, &e.st, tokens.len, want);
        const out: hip.ops.Tensor = .{ .ptr = try e.arena.take(want * e.c.vocab * 2), .kind = .bf16 };
        try o.cast(lg, out, want * e.c.vocab);
        return out;
    }
};
