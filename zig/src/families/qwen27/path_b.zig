//! TF_Q27_PATH_B bit 0: block 0's one-row GDN projections kept by token id and copied back exactly; the audit's hooks.
const std = @import("std");
const mtl = @import("metal");
const Ref = @import("projection.zig").Ref;
const Audit = @import("path_b_audit.zig").Audit;
const slots = 512;
const invalid = std.math.maxInt(u32);

/// One round's table slot: a hit copies the kept projections in, a miss keeps the computed ones.
pub const Entry = struct {
    buffer: mtl.Buffer,
    offset: usize,
    hit: bool,
    qkv: u32,
    zba: u32,

    pub fn transfer(self: Entry, glue: anytype, e: mtl.ComputeEncoder, q: Ref, z: Ref) !void {
        for ([_]Ref{ q, z }, [_]u32{ self.qkv, self.zba }, [_]usize{ 0, self.qkv * 2 }) |live, width, shift| {
            const kept = Ref{ .buffer = self.buffer, .offset = self.offset + shift };
            try glue.unstack(e, if (self.hit) kept else live, if (self.hit) live else kept, .{
                .rows = 1,
                .width = width,
                .stride = width,
                .offset = 0,
            });
        }
        e.barrier();
    }
};

/// The runner's Path B state: the projection table, its full-token tags and the audit buffers.
pub const State = struct {
    table: ?mtl.Buffer = null,
    tags: [slots]u32 = @splat(invalid),
    token: u32 = invalid,
    entry: ?Entry = null,
    audit: ?Audit = null,
    hits: usize = 0,
    misses: usize = 0,

    pub fn enable(r: anytype, memo: bool, audit: bool) !void {
        if (!memo and !audit) return;
        const c = r.model.config;
        const s = try r.allocator.create(State);
        errdefer r.allocator.destroy(s);
        s.* = .{};
        if (memo) {
            const size = slots * (c.gdnQkvDim() + c.zbaDim()) * 2;
            s.table = try r.model.device.buffer(size, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        }
        errdefer if (s.table) |b| b.deinit();
        if (audit) s.audit = try Audit.init(r.model.device);
        r.path_b = s;
    }

    pub fn destroy(self: *State, a: std.mem.Allocator) void {
        if (self.table) |b| b.deinit();
        if (self.audit) |*audit| audit.deinit();
        a.destroy(self);
    }

    pub fn start(self: *State, r: anytype, ids: []const u32) void {
        self.entry = null;
        self.token = invalid;
        if (r.model.kernels.prompt or ids.len != 1 or r.span != null or r.reduce != null or
            r.async_staged or r.images != null or r.capture_taps or r.trace != null) return;
        self.token = ids[0];
        const table = self.table orelse return;
        const c = r.model.config;
        const index = self.token % slots;
        const hit = self.tags[index] == self.token;
        if (!hit) self.tags[index] = invalid;
        self.entry = .{
            .buffer = table,
            .hit = hit,
            .offset = index * (c.gdnQkvDim() + c.zbaDim()) * 2,
            .qkv = @intCast(c.gdnQkvDim()),
            .zba = @intCast(c.zbaDim()),
        };
    }

    pub fn finish(self: *State) void {
        if (self.entry) |entry| {
            self.tags[self.token % slots] = self.token;
            if (entry.hit) self.hits += 1 else self.misses += 1;
        }
        if (self.audit) |*audit| if (self.token != invalid) {
            audit.measure(self.token);
        };
    }

    pub fn clear(self: *State) void {
        self.token = invalid;
        self.entry = null;
    }

    pub fn capture(self: *State, glue: anytype, e: mtl.ComputeEncoder, index: usize, input: Ref) !void {
        if (self.token == invalid) return;
        if (self.audit) |*a| try a.capture(glue, e, index, input);
    }
};
