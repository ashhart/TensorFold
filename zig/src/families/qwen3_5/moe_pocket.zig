//! Qwen3.6-35B-A3B (qwen3_5_moe) Living Weights gated shared-expert pocket & exact group-64 MoE backward (#1802).
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const math = @import("moe_pocket_math.zig");

const Allocator = std.mem.Allocator;

pub const family = math.family;
pub const max_pocket = math.max_pocket;
pub const group_size = math.group_size;
pub const layout = math.layout;
pub const layoutOf = math.layoutOf;
pub const linked = math.linked;
pub const forwardPocketRef = math.forwardPocketRef;
pub const PackedQ4 = math.PackedQ4;
pub const MoeLayer = math.MoeLayer;
pub const BackwardFlags = math.BackwardFlags;
pub const moeForwardExact = math.moeForwardExact;
pub const moeBackwardExact = math.moeBackwardExact;

pub const LayerDevice = struct {
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
    cap: usize,
    used: usize = 0,

    pub fn deinit(self: LayerDevice) void {
        self.gate.deinit();
        self.up.deinit();
        self.down.deinit();
    }
};

/// Metal GPU runtime for Qwen3.6-35B-A3B gated shared-expert pockets (0 dispatches when untaught).
pub const Pockets = struct {
    a: Allocator,
    device: mtl.Device,
    hidden: usize,
    layers: []?LayerDevice,
    in_pipe: ?mtl.Pipeline = null,
    out_pipe: ?mtl.Pipeline = null,
    z_scratch: ?mtl.Buffer = null,
    max_rows: usize = 0,

    pub fn init(a: Allocator, device: mtl.Device, hidden: usize, num_layers: usize) !Pockets {
        const layers = try a.alloc(?LayerDevice, num_layers);
        @memset(layers, null);
        return .{ .a = a, .device = device, .hidden = hidden, .layers = layers };
    }

    pub fn deinit(self: *Pockets) void {
        for (self.layers) |*slot| if (slot.*) |d| {
            d.deinit();
            slot.* = null;
        };
        if (self.z_scratch) |b| b.deinit();
        if (self.in_pipe) |p| p.deinit();
        if (self.out_pipe) |p| p.deinit();
        self.a.free(self.layers);
        self.* = undefined;
    }

    fn ensurePipelines(self: *Pockets, rows: usize) !void {
        if (self.in_pipe == null) {
            const lib = try mtl.Library.fromSource(self.device, ks.qwen3_5_moe_pocket, mtl.CompileOptions.mlx());
            defer lib.deinit();
            self.in_pipe = try mtl.Pipeline.init(self.device, lib, "tf_q35_moe_pocket_in", false);
            errdefer {
                self.in_pipe.?.deinit();
                self.in_pipe = null;
            }
            self.out_pipe = try mtl.Pipeline.init(self.device, lib, "tf_q35_moe_pocket_out", false);
        }
        if (rows > self.max_rows) {
            const next = try self.device.buffer(@max(rows * max_pocket * 4, 256), mtl.ResourceOptions.shared);
            if (self.z_scratch) |old| old.deinit();
            self.z_scratch = next;
            self.max_rows = rows;
        }
    }

    pub fn set(self: *Pockets, layer: usize, gate: []const f32, up: []const f32, down: []const f32, used: usize) !void {
        if (layer >= self.layers.len or self.hidden == 0 or gate.len % self.hidden != 0) return error.BadPocket;
        const cap = gate.len / self.hidden;
        if (cap == 0 or cap > max_pocket or up.len != gate.len or down.len != gate.len or used > cap) return error.BadPocket;
        const nbytes = gate.len * 4;
        const gb = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer gb.deinit();
        const ub = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer ub.deinit();
        const db = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer db.deinit();
        @memcpy(gb.contents()[0..nbytes], std.mem.sliceAsBytes(gate));
        @memcpy(ub.contents()[0..nbytes], std.mem.sliceAsBytes(up));
        @memcpy(db.contents()[0..nbytes], std.mem.sliceAsBytes(down));
        if (self.layers[layer]) |old| old.deinit();
        self.layers[layer] = .{ .gate = gb, .up = ub, .down = db, .cap = cap, .used = used };
    }

    /// Encodes gated shared-expert pocket add; returns false and encodes nothing when untaught (`used == 0`).
    pub fn encodeAdd(
        self: *Pockets,
        enc: mtl.ComputeEncoder,
        layer: usize,
        x_bf16: mtl.Buffer,
        y_bf16: mtl.Buffer,
        shared_gate_logit: mtl.Buffer,
        row_scales: mtl.Buffer,
        rows: u32,
    ) !bool {
        if (layer >= self.layers.len or rows == 0) return false;
        const p = self.layers[layer] orelse return false;
        if (p.used == 0) return false;
        try self.ensurePipelines(rows);
        const dims = [4]u32{ rows, @intCast(self.hidden), @intCast(p.used), 0 };
        const z = self.z_scratch.?;

        enc.setPipeline(self.in_pipe.?);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(p.gate, 0, 1);
        enc.setBuffer(p.up, 0, 2);
        enc.setBuffer(shared_gate_logit, 0, 3);
        enc.setBuffer(row_scales, 0, 4);
        enc.setBuffer(z, 0, 5);
        enc.setValue(dims, 6);
        enc.dispatchThreads(mtl.Size.of(p.used * 32, rows, 1), mtl.Size.of(32, 1, 1));
        enc.barrier();

        enc.setPipeline(self.out_pipe.?);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(p.down, 0, 1);
        enc.setBuffer(y_bf16, 0, 2);
        enc.setValue(dims, 3);
        enc.dispatchThreads(mtl.Size.of(self.hidden, rows, 1), mtl.Size.of(@min(self.hidden, 256), 1, 1));
        return true;
    }
};
