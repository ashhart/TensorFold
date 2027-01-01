//! QKV projects straight into the pool's log and ZBA into the frame's mixed buffer, side by side from the same input.
const metal = @import("metal");
const Pool = @import("gdn_pool_gpu.zig").Pool;
const pool_gpu = @import("gdn_pool_gpu.zig");
const Plan = @import("gdn_plan.zig").Plan;
const Frame = @import("gpu_frame.zig").Frame;
const Weights = @import("gpu_weights.zig");
const Quant = @import("quant_gpu.zig").Kernels;
const Glue = @import("glue_gpu.zig").Kernels;

pub const Hook = struct {
    pool: *Pool,
    quant: *Quant,
    glue: Glue,
    plan: *const Plan,
    linear_index: []const u32,
    accepted_chain: bool = false,
    skip_upload: bool = false,
    entry: ?@import("path_b.zig").Entry = null,
    out_sums: ?@import("quant_gpu.zig").Sums = null,
    lora: ?*const @import("lora_gpu.zig").Runtime = null,

    pub fn forward(ptr: *anyopaque, e: metal.ComputeEncoder, block: usize, weight: Weights.Gdn, frame: *Frame, rows: u32) !void {
        const hook: *Hook = @ptrCast(@alignCast(ptr));
        if (block >= hook.linear_index.len or hook.linear_index[block] >= hook.pool.budget.layers or rows != hook.plan.parents.len) return error.BadGdnHook;
        const layer = hook.linear_index[block];
        const sums = @import("forward.zig").sums(frame, .sums, rows);
        if (comptime @hasDecl(@import("core"), "sensenova_loop")) {
            if (weight.zba.n == 0) {
                const c = frame.config;
                const qkv_dim: u32 = @intCast(c.gdnQkvDim());
                const zba_dim: u32 = @intCast(c.zbaDim());
                const mixed = frame.get(.mixed);
                const projected = try hook.pool.projected(layer);
                try @import("loop.zig").quantSplit(hook.quant, e, weight.qkv, frame.get(.input), projected, rows, qkv_dim, .{
                    .split1 = qkv_dim,
                    .y1 = .{ .buf = mixed.buffer, .off = mixed.offset },
                    .ldy1 = zba_dim,
                });
                e.barrier();
                if (hook.lora) |lora| {
                    try lora.applyGroup(e, block, &.{
                        .{ .slot = .qkv, .x = frame.get(.input), .y = projected, .stride = qkv_dim, .col0 = 0, .rows = rows },
                        .{ .slot = .z, .x = frame.get(.input), .y = mixed, .stride = zba_dim, .col0 = 0, .rows = rows },
                        .{ .slot = .b, .x = frame.get(.input), .y = mixed, .stride = zba_dim, .col0 = @intCast(c.zbaB()), .rows = rows },
                        .{ .slot = .a, .x = frame.get(.input), .y = mixed, .stride = zba_dim, .col0 = @intCast(c.zbaA()), .rows = rows },
                    });
                }
                if (hook.accepted_chain) try hook.pool.forwardChain(layer, devicePlan(hook.plan.*, frame, hook.skip_upload), try refs(weight, frame), e, hook.quant.prompt) else try hook.pool.forward(layer, devicePlan(hook.plan.*, frame, false), try refs(weight, frame), e);
                return;
            }
        }
        const projected = try hook.pool.projected(layer);
        if (hook.entry == null or !hook.entry.?.hit) {
            var qkv_fused = false;
            var zba_fused = false;
            if (frame.nrm_ctx) |nc| {
                frame.nrm_ctx = null;
                qkv_fused = try hook.quant.nrmQuant(e, weight.qkv, nc.h, nc.r, nc.wt, nc.eps, nc.ho, projected, nc.width, rows, nc.shift);
                zba_fused = try hook.quant.nrmQuant(e, weight.zba, nc.h, nc.r, nc.wt, nc.eps, nc.ho, frame.get(.mixed), nc.width, rows, nc.shift);
                if (!qkv_fused or !zba_fused) {
                    try hook.quant.normShift(e, nc.h, nc.r, nc.wt, nc.eps, frame.get(.dims), nc.ho, frame.get(.input), frame.get(.sums), nc.width, nc.rows, nc.shift);
                    e.barrier();
                }
            }
            if (!qkv_fused) try hook.quant.quant(e, weight.qkv, frame.get(.input), sums, frame.get(.dims), projected, rows);
            if (!zba_fused) try hook.quant.quant(e, weight.zba, frame.get(.input), sums, frame.get(.dims), frame.get(.mixed), rows);
            e.barrier();
            if (hook.lora) |lora| {
                const c = frame.config;
                const qkv_dim: u32 = @intCast(c.gdnQkvDim());
                const zba_dim: u32 = @intCast(c.zbaDim());
                const mixed = frame.get(.mixed);
                try lora.applyGroup(e, block, &.{
                    .{ .slot = .qkv, .x = frame.get(.input), .y = projected, .stride = qkv_dim, .col0 = 0, .rows = rows },
                    .{ .slot = .z, .x = frame.get(.input), .y = mixed, .stride = zba_dim, .col0 = 0, .rows = rows },
                    .{ .slot = .b, .x = frame.get(.input), .y = mixed, .stride = zba_dim, .col0 = @intCast(c.zbaB()), .rows = rows },
                    .{ .slot = .a, .x = frame.get(.input), .y = mixed, .stride = zba_dim, .col0 = @intCast(c.zbaA()), .rows = rows },
                });
            }
        } else if (frame.nrm_ctx) |nc| {
            frame.nrm_ctx = null;
            try hook.quant.normShift(e, nc.h, nc.r, nc.wt, nc.eps, frame.get(.dims), nc.ho, frame.get(.input), frame.get(.sums), nc.width, nc.rows, nc.shift);
            e.barrier();
        }
        if (hook.entry) |entry| try entry.transfer(hook.glue, e, projected, frame.get(.mixed));
        var operands = try refs(weight, frame);
        operands.out_sums = hook.out_sums;
        if (hook.accepted_chain) try hook.pool.forwardChain(layer, devicePlan(hook.plan.*, frame, hook.skip_upload), operands, e, hook.quant.prompt) else try hook.pool.forward(layer, devicePlan(hook.plan.*, frame, false), operands, e);
    }

    pub fn commit(hook: *Hook, e: metal.ComputeEncoder, block: usize, frame: *Frame) !void {
        if (block >= hook.linear_index.len or hook.linear_index[block] >= hook.pool.budget.layers) return error.BadGdnHook;
        try hook.pool.commit(hook.linear_index[block], devicePlan(hook.plan.*, frame, false), e);
    }
};

/// z, b and a read in place from fused rows: a rank's b starts rank*24 after z, a 48 later (zbaDim = width + 96).
fn refs(weight: Weights.Gdn, frame: *Frame) !pool_gpu.Refs {
    const c = frame.config;
    const mixed = frame.get(.mixed);
    return .{ .z = mixed, .b = .{ .buffer = mixed.buffer, .offset = mixed.offset + c.zbaB() * 2 }, .a = .{ .buffer = mixed.buffer, .offset = mixed.offset + c.zbaA() * 2 }, .output = frame.get(.mixer_out), .scalars = try pool_gpu.Scalars.from(weight), .zba_stride = @intCast(c.zbaDim()) };
}

fn devicePlan(plan: Plan, frame: *Frame, skip_upload: bool) pool_gpu.DevicePlan {
    return .{ .host = plan, .metadata = .{ .parents = frame.get(.parents), .windows = frame.get(.windows), .row_slots = frame.get(.row_slots), .segments = frame.get(.segments), .keeps = frame.get(.keeps), .kept_rows = frame.get(.kept_rows), .slot_steps = frame.get(.slot_steps), .flows = frame.get(.flows) }, .skip_upload = skip_upload };
}
