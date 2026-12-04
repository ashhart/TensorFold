//! Inkling 2's loop on the Intel GPU (loop.cl): the launch plan of the rank-64 gates and the cross-pass message.
const std = @import("std");
const config = @import("config.zig");
const glue = @import("xpu_glue.zig");

pub const Ptr = ?*anyopaque;

/// `p` moved `bytes` on.
pub fn at(p: Ptr, bytes: usize) Ptr {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

/// The gates' rank: four DPAS k16 products a gate output, sixteen inputs each (loop.cl RANK).
pub const rank = 64;
/// Most states a message attends: the parser's blocks plus the last pass (loop.cl MAXN).
pub const max_states = config.max_blocks + 1;
/// The widest row loop.cl holds: 256 work-items, `max_hidden / 256` columns each (loop.cl HIDDEN).
pub const max_hidden = glue.Geometry.compiled.hidden;
/// The gates and the messages of a core layer: key, value, attention and mlp, a gate each.
pub const per_layer = 4;
/// Rows a work-group of ink2_gate_down holds, of ink2_gate_out, and of ink2_gate_out_p.
pub const down_rows = 16;
pub const up_rows = 8;
pub const prompt_rows = 16;
/// Rows from which the gates' output takes the prompt kernel (ink2_gate_out_p) unless the caller says otherwise.
pub const prompt_from = 33;

/// The row width the kernels are launched for.
pub const Geometry = struct {
    hidden: u32,

    /// The geometry of a config's loop; refuses no loop, another rank or a row the tiles do not cover.
    pub fn fromText(t: config.Text) error{Inkling2Geometry}!Geometry {
        const l = t.loop orelse return error.Inkling2Geometry;
        if (l.gate_rank != rank) return error.Inkling2Geometry;
        const g: Geometry = .{ .hidden = t.hidden };
        try g.check();
        return g;
    }

    /// Refuses a width the tiles do not cover: whole 64-column groups (the gates), and at most what a row is held at.
    pub fn check(g: Geometry) error{Inkling2Geometry}!void {
        if (g.hidden == 0 or g.hidden % 64 != 0 or g.hidden > max_hidden) return error.Inkling2Geometry;
    }

    /// Gate-down input steps of 32: the message half then the layer half, 2 * hidden inputs.
    pub fn downSteps(g: Geometry) u32 {
        return 2 * g.hidden / 32;
    }

    /// Bytes of one layer's down weights [4][rank][2 hidden], and of its forget or gain weights [4][hidden][rank].
    pub fn downBytes(g: Geometry) usize {
        return @as(usize, per_layer) * rank * 2 * g.hidden * 2;
    }

    pub fn upBytes(g: Geometry) usize {
        return @as(usize, per_layer) * g.hidden * rank * 2;
    }
};

/// Which kernel a gate's output takes: by the rows, the decode one up to `prompt_from`, or the one asked for.
pub const Path = enum { auto, decode, prompt };

/// The gates' down projection of `gates` gates from gate `g0` (4 * layer + kind) on the mixed rows of `rows` rows.
pub const GateDown = struct {
    rows: u32,
    gates: u32,
    g0: u32,
    h: Ptr, // the layers' raw mix, fp32 [gates or 1][rows][hidden]
    h_stride: i64, // elements between two gates' rows of h: rows * hidden, or 0 with one set for all
    rh: Ptr, // 1 / rms of h, fp32 [gates or 1][rows]
    rh_stride: i64, // rows, or 0
    m: Ptr, // the messages, fp32 [g0 + gates][rows][hidden]
    rm: Ptr, // 1 / rms of m, fp32 [g0 + gates][rows]
    d: Ptr, // the down weights, bf16 [4 gates a layer][rank][2 hidden]
    gout: Ptr, // bf16 [gates][rows][rank]
};

/// The gates' output on the same rows: (1 - tanh(F g)) h + tanh(G g) m, fp32 [gates][rows][hidden].
pub const GateUp = struct {
    rows: u32,
    gates: u32,
    g0: u32,
    gin: Ptr,
    forget: Ptr,
    gain: Ptr,
    h: Ptr,
    h_stride: i64,
    m: Ptr,
    out: Ptr,
    path: Path = .auto,
};

/// The messages of layers l0 .. l0 + layers - 1, a pair of queries each, over `blocks` stored states and the last pass.
pub const Message = struct {
    rows: u32,
    layers: u32,
    l0: u32,
    blocks: u32,
    states: Ptr, // the stored blocks, bf16 [blocks][rows][hidden]
    last: Ptr, // the previous pass's output, bf16 [rows][hidden]
    qa: Ptr, // query and mlp rows of the checkpoint, fp32 [2 layers][hidden]
    qb: Ptr, // key and value rows, fp32 [2 layers][hidden]
    out: Ptr, // fp32 [layers][4][rows][hidden]
    rinv: Ptr, // fp32 [layers][4][rows]
};

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, dispatch(kernel, ...).
pub fn Loop(comptime Dev: type) type {
    return struct {
        pub const Kernels = struct {
            geometry: Geometry,
            mod: Dev.Module,
            gate_down: Dev.Kernel,
            gate_out: Dev.Kernel,
            gate_out_p: Dev.Kernel,
            message: Dev.Kernel,

            const names = .{
                .{ "gate_down", "ink2_gate_down", 192 },
                .{ "gate_out", "ink2_gate_out", 64 },
                .{ "gate_out_p", "ink2_gate_out_p", 64 },
                .{ "message", "ink2_message", 256 },
            };

            pub fn load(ctx: *const Dev.Context, image: []const u8, geometry: Geometry) !Kernels {
                try geometry.check();
                if (image.len == 0) return error.BuiltWithoutKernels;
                var k: Kernels = undefined;
                k.geometry = geometry;
                k.mod = try Dev.load(ctx, image);
                errdefer Dev.unload(&k.mod);
                var made: usize = 0;
                errdefer {
                    inline for (names, 0..) |n, i| {
                        if (i < made) Dev.deinit(&@field(k, n[0]));
                    }
                }
                inline for (names) |n| {
                    @field(k, n[0]) = try Dev.kernel(k.mod, n[1], .{ n[2], 1, 1 });
                    made += 1;
                }
                return k;
            }

            pub fn unload(k: *Kernels) void {
                inline for (names) |n| Dev.deinit(&@field(k, n[0]));
                Dev.unload(&k.mod);
                k.* = undefined;
            }
        };

        fn cdiv(a: u32, b: u32) u32 {
            return (a + b - 1) / b;
        }

        /// The down projection: a work-group of 12 sub-groups a tile of 8 gate rows and 16 mixed rows.
        pub fn gateDown(k: *const Kernels, s: Dev.Stream, d: GateDown) !void {
            const g = k.geometry;
            if (d.rows == 0 or d.gates == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.gate_down, s, .{ rank / 8, cdiv(d.rows, down_rows), d.gates }, .{
                d.h, d.h_stride, d.rh,                     d.rh_stride,                d.m,                          @as(i64, d.rows) * g.hidden, d.rm,
                d.d, d.gout,     @as(i32, @intCast(d.g0)), @as(i32, @intCast(d.rows)), @as(i32, @intCast(g.hidden)),
            });
        }

        /// Whether `u` runs on the prompt kernel: the one asked for, else by its rows.
        pub fn prompt(u: GateUp) bool {
            return switch (u.path) {
                .auto => u.rows >= prompt_from,
                .decode => false,
                .prompt => true,
            };
        }

        /// The output of the gates: eight rows a work-group, or sixteen whole rows on the prompt path.
        pub fn gateUp(k: *const Kernels, s: Dev.Stream, u: GateUp) !void {
            const g = k.geometry;
            if (u.rows == 0 or u.gates == 0) return error.Inkling2Rows;
            const p = prompt(u);
            const grid: [3]u32 = .{ g.hidden / 64, cdiv(u.rows, if (p) prompt_rows else up_rows), u.gates };
            try Dev.dispatch(if (p) k.gate_out_p else k.gate_out, s, grid, .{
                u.gin,                       u.forget, u.gain,                   u.h,                        u.h_stride,                   u.m,
                @as(i64, u.rows) * g.hidden, u.out,    @as(i32, @intCast(u.g0)), @as(i32, @intCast(u.rows)), @as(i32, @intCast(g.hidden)),
            });
        }

        /// The messages: a work-group a (layer, query kind, row).
        pub fn message(k: *const Kernels, s: Dev.Stream, m: Message) !void {
            const g = k.geometry;
            if (m.rows == 0 or m.layers == 0) return error.Inkling2Rows;
            if (m.blocks + 1 > max_states) return error.Inkling2Blocks;
            if (m.blocks > 0 and m.states == null) return error.Inkling2Blocks;
            try Dev.dispatch(k.message, s, .{ m.layers * per_layer, m.rows, 1 }, .{
                m.states,                     @as(i64, m.rows) * g.hidden, m.last,                   m.qa,                         m.qb,
                m.out,                        m.rinv,                      @as(i32, @intCast(m.l0)), @as(i32, @intCast(m.blocks)), @as(i32, @intCast(m.rows)),
                @as(i32, @intCast(g.hidden)),
            });
        }
    };
}

test {
    _ = @import("xpu_loop_test.zig");
}
