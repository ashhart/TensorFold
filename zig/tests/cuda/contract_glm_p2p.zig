//! tf_glm_p2p_gather under the contract on CUDA: one rank's half of a two-rank gather against a simulated peer.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const max_blocks = 32; // glm_glue_p2p.cuh's kMaxBlocks
const threads = 512; // the kernel's __launch_bounds__ and block
const block_words = 512; // a block a share of this many uint4s (8 KiB), 1 to max_blocks
const cap_words = (512 << 10) / 16; // 32,768 uint4s: 512 KiB a rank, the engine's default cap and the served maximum

fn noSums(_: c.Shape) usize {
    return 0;
}

const copy_rule = "row copies: every byte as stored, NaN and infinities included";

/// rows: uint4 words a rank moves (the gather's n16); n: words a block moves at most; k: 1.
pub fn spec() c.Spec {
    return .{
        .name = "cuda glm tf_glm_p2p_gather: one rank's stores, flag and peer copy",
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = copy_rule },
        .tiles = .{ .{ .size = block_words, .step = block_words, .min = 1 }, .{}, .{} },
        .served = &.{
            .{ .rows = 1, .n = 1, .k = 1 }, // the least call: one uint4, one block
            .{ .rows = 512, .n = 1, .k = 1 }, // 8 KiB a rank: a decode row of 4096 fp32 partials
            .{ .rows = 600, .n = 1, .k = 1 }, // a partial final block: two blocks, the second short
            .{ .rows = 1024, .n = 1, .k = 1 }, // 16 KiB: two rows, two whole blocks
            .{ .rows = 8192, .n = 1, .k = 1 }, // 128 KiB: 32 rows, 16 blocks
            .{ .rows = cap_words, .n = 1, .k = 1 }, // 512 KiB: the cap, all 32 blocks a 1024-word share each
        },
    };
}

/// The kernel's device view for one prepared call; layouts from p2p_gather.zig (a rank's region, then `all`).
pub const Gather = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    bad_parity: bool = false, // the planted control: reads the inbox slot the call did not write
    stale_flags: bool = false, // the planted control: the peer never published, so the wait must time out
    epoch: u64 = 5, // this call's epoch, u64 end to end
    timeout_ns: u64 = 1 << 30, // the flags are preset for the plain calls, so their wait never runs
    shape: c.Shape = undefined,
    rank: u32 = 0,
    words: usize = 0, // n16: this call's uint4 words a rank
    slot_words: usize = cap_words, // a parity slot, in words
    mine: []u8 = &.{},
    theirs: []u8 = &.{},
    in_mine: u64 = 0,
    in_theirs: u64 = 0,
    peer_region: u64 = 0, // scratch: the peer's region, the kernel writes its inbox half and flags
    my_region: u64 = 0, // scratch: this rank's region, preloaded with the peer's share and the epoch's flags
    all: u64 = 0,
    status: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Gather) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Gather) void {
        const a = self.rig.gpu.gpa;
        a.free(self.mine);
        a.free(self.theirs);
        self.mine = &.{};
        self.theirs = &.{};
    }

    pub fn kernel(self: *Gather) g.Kernel {
        var declared = spec();
        if (self.bad_parity) declared.name = "control: GLM p2p gather reads the inbox slot the call did not write";
        if (self.stale_flags) declared.name = "control: GLM p2p gather at an epoch the peer never published";
        return .{ .spec = declared, .ctx = self, .vt = &vt, .control = if (self.bad_parity or self.stale_flags) .shapes else null };
    }

    const vt = g.hooks(Gather);

    pub fn prepare(self: *Gather, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const words: usize = @intCast(shape.rows);
        if (words == 0 or words > cap_words) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.rank = if (words % 2 == 0) 0 else 1; // both ranks take the same path; test rank 0 and 1 alike
        self.words = words;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.mine = try a.alloc(u8, words * 16);
        self.theirs = try a.alloc(u8, words * 16);
        rng.bytes(self.mine);
        rng.bytes(self.theirs);
        if (fill == .nonfinite) { // NaN and both infinities as fp32 bit patterns in this rank's own share
            const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            for (put, 0..) |v, i| {
                const at = (i * 4096 + 7 * i) * 4;
                if (at + 4 <= self.mine.len) std.mem.writeInt(u32, self.mine[at..][0..4], @bitCast(v), .little);
                if (at + 4 <= self.theirs.len) std.mem.writeInt(u32, self.theirs[at..][0..4], @bitCast(v), .little);
            }
        }
        const region_bytes = 2 * cap_words * 16 + 2 * max_blocks * 128;
        self.in_mine = try self.rig.input(self.mine);
        self.in_theirs = try self.rig.input(self.theirs);
        self.peer_region = try self.rig.scratch(region_bytes); // the peer's: the kernel stores my share and its flags here
        self.my_region = try self.rig.scratch(region_bytes); // mine: preloaded with the share the peer wrote
        self.all = try self.rig.output(2 * words * 16);
        self.status = try self.rig.scratch(16);
        // The peer published this epoch: its parity's inbox slot holds `theirs`; my flags hold its two words.
        const epoch = self.epoch;
        const par: usize = epoch & 1; // the kernel's slot parity for this call
        var mine_region = try a.alloc(u8, region_bytes);
        defer a.free(mine_region);
        rng.bytes(mine_region); // the other parity's slot stays garbage, as a real region's would
        const slot_at = par * cap_words * 16;
        @memcpy(mine_region[slot_at..][0 .. words * 16], self.theirs); // the slot this call copies back
        var flags = try a.alloc(u8, 2 * max_blocks * 128);
        defer a.free(flags);
        @memset(flags, 0); // the control's lines stay zeroed: its peer never published, so its wait must time out
        if (!self.stale_flags) {
            for (0..2 * max_blocks) |line| {
                std.mem.writeInt(u32, flags[line * 128 ..][0..4], @truncate(epoch), .little);
                std.mem.writeInt(u32, flags[line * 128 + 4 ..][0..4], @truncate(epoch >> 32), .little);
            }
        }
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.my_region, .len = region_bytes }).upload(0, mine_region);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.my_region + 2 * cap_words * 16, .len = flags.len }).upload(0, flags);
        @memset(flags, 0); // the peer's lines start zeroed too: only the kernel's own publication may write the epoch there
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.peer_region + 2 * cap_words * 16, .len = flags.len }).upload(0, flags);
        return true;
    }

    pub fn run(self: *Gather) !void {
        var a: cuda.Args = .{};
        a.add(self.in_mine);
        a.add(self.all);
        a.add(@as(i64, @intCast(self.words)));
        a.add(@as(c_int, @intCast(self.rank)));
        a.add(@as(c_int, 1)); // copy_mine: the engine's calls move their own share too
        a.add(self.peer_region); // peer_inbox (parity 0 at the region's start)
        a.add(self.peer_region + 2 * cap_words * 16); // peer_flags
        const mine_inbox = if (self.bad_parity) self.my_region + self.slot_words * 16 else self.my_region; // the control reads the stale slot
        a.add(mine_inbox); // my_inbox: the peer's share is in the slot this epoch names
        a.add(self.my_region + 2 * cap_words * 16); // my_flags
        a.add(@as(i64, @intCast(self.slot_words)));
        a.add(self.epoch); // the call's epoch, u64 end to end
        a.add(self.timeout_ns); // the flags are preset for the plain calls; only the control's wait runs, and it is short
        a.add(self.status);
        const grid: u32 = @intCast(std.math.clamp(std.math.divCeil(usize, self.words, block_words) catch 1, 1, max_blocks));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = grid }, .block = .{ .x = threads } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Gather) usize {
        return 2 * self.words * 16;
    }

    /// Every byte as stored: rank `rank`'s own share then the peer's, NaN and infinities included.
    pub fn reference(self: *Gather, want: []f64, mag: []f64) !void {
        const src = if (self.rank == 0) [_][]const u8{ self.mine, self.theirs } else [_][]const u8{ self.theirs, self.mine };
        var i: usize = 0;
        for (src) |half| for (half) |b| {
            want[i] = @floatFromInt(b);
            mag[i] = 0;
            i += 1;
        };
    }

    /// The bytes, read back and compared against the whole expected gather; null when they match.
    pub fn check(self: *Gather, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const published = try self.rig.bytes(self.peer_region + 2 * cap_words * 16, 2 * max_blocks * 128);
        defer a.free(published);
        const par: usize = @intCast(self.epoch & 1); // the parity this call's slots and flag lines belong to
        const grid: usize = @intCast(std.math.clamp(std.math.divCeil(usize, self.words, block_words) catch 1, 1, max_blocks));
        for (0..2 * max_blocks) |line| { // the kernel publishes only its grid's lines of its parity; every other line stays zero
            const at = line * 128;
            const lo = std.mem.readInt(u32, published[at..][0..4], .little);
            const hi = std.mem.readInt(u32, published[at + 4 ..][0..4], .little);
            if (line / max_blocks == par and line % max_blocks < grid) {
                if (lo != @as(u32, @truncate(self.epoch)) or hi != @as(u32, @truncate(self.epoch >> 32)))
                    return try std.fmt.bufPrint(&self.msg, "flag line {d}: the kernel left {d}/{d} where this epoch's {d}/{d} is due", .{ line, lo, hi, @as(u32, @truncate(self.epoch)), @as(u32, @truncate(self.epoch >> 32)) });
            } else if (lo != 0 or hi != 0) {
                return try std.fmt.bufPrint(&self.msg, "flag line {d}: the kernel wrote {d}/{d} where zero is due (block {d} of parity {d} is not this call's)", .{ line, lo, hi, line % max_blocks, line / max_blocks });
            }
        }
        const stored = try self.rig.bytes(self.peer_region + par * cap_words * 16, self.words * 16); // the share this call stored in the peer's inbox
        defer a.free(stored);
        if (!std.mem.eql(u8, stored, self.mine)) {
            const at = std.mem.indexOfDiff(u8, stored, self.mine) orelse 0;
            return try std.fmt.bufPrint(&self.msg, "byte {d}: the store left {d} where this rank's share is due in the peer's inbox", .{ at, stored[at] });
        }
        const got = try self.rig.bytes(self.all, self.count());
        defer a.free(got);
        const want = try a.alloc(u8, self.count());
        defer a.free(want);
        const mine_at: usize = if (self.rank == 0) 0 else self.words * 16;
        const theirs_at: usize = if (self.rank == 0) self.words * 16 else 0;
        @memcpy(want[mine_at..][0 .. self.words * 16], self.mine);
        @memcpy(want[theirs_at..][0 .. self.words * 16], self.theirs);
        if (std.mem.eql(u8, got, want)) return null;
        const at = std.mem.indexOfDiff(u8, got, want) orelse 0;
        return try std.fmt.bufPrint(&self.msg, "byte {d}: {d} where {d} is due", .{ at, got[at], want[at] });
    }
};

/// The clean case and three arms: a stale inbox slot, a u32-wrap epoch, a never-published epoch (its wait times out).
pub fn pair(rig: rig_.Rig, glm_glue: cuda.Module) ![4]Gather {
    const f = try glm_glue.function("tf_glm_p2p_gather");
    return .{
        .{ .rig = rig, .f = f },
        .{ .rig = rig, .f = f, .bad_parity = true },
        .{ .rig = rig, .f = f, .epoch = 0x1_0000_0005 }, // the peer published (lo 5, hi 1): the wait must pass on both words
        .{ .rig = rig, .f = f, .epoch = 0x8000_0001, .stale_flags = true, .timeout_ns = 2 * std.time.ns_per_ms }, // the trap a signed read passes: zeroed flags at this epoch must time out, not run
    };
}
