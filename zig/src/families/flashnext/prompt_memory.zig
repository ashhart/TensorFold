//! The prompt allocation sizes, shared by construction and preflight without a device.
const std = @import("std");
const shape = @import("shape.zig");
const s = shape.active;
pub const trained = s.trained;
pub const D = s.d;
pub const WIDE = s.wide();
pub const PLE_TAIL = s.ple_tail;
pub const PMAX = s.pmax;
pub const CS_ROW = s.csRow();
const R = PMAX;
pub const sizes = .{
    .ids = R * 4,
    .pids = R * 16 * 4,
    .h = .{ R * WIDE * 2, R * WIDE * 2 },
    .ssp = R * s.topk * 4 * 4,
    .normed = R * WIDE * 2,
    .dn = R * s.dnWidth() * 2,
    .hact = R * s.hc_lowrank * 2,
    .inj_a = R * s.hc_count * 2,
    .inj_m = R * s.hc_count * 2,
    .up = R * WIDE * 2,
    .mixed = R * D * 2,
    .p = R * s.pw_gdn * 2,
    .gout = R * s.heads * s.head_dim * 2,
    .branch = R * D * 2,
    .cso = CS_ROW,
    .q = R * s.heads * s.head_dim * 2,
    .kout = R * s.kv_heads * s.head_dim * 2,
    .iq = R * s.index_heads * s.index_dim * 2,
    .po = 64,
    .pm = 64,
    .aout = R * s.heads * s.head_dim * 2,
    .pos = R * 4,
    .pos3 = R * 12,
    .nk = R * 4,
    .zeros = R * 4,
    .kvmeta = 16,
    .lg = R * s.nl() * 4,
    .pick = R * s.topk * 4,
    .wts = R * s.topk * 4,
    .cnt = s.experts * 4,
    .off = s.nl() * 4,
    .cur = s.experts * 4,
    .row_of = R * s.topk * 4,
    .xs = R * s.topk * D * 2,
    .g = R * s.topk * s.expert_width * 2,
    .u = R * s.topk * s.expert_width * 2,
    .a = R * s.topk * s.expert_width * 2,
    .ds = R * s.topk * D * 2,
    .sg = R * s.expert_width * 2,
    .su = R * s.expert_width * 2,
    .sa = R * s.expert_width * 2,
    .ydown = R * s.slots() * D * 2,
    .emb = R * D * 2,
    .kvp = R * s.kvpWidth() * 2,
    .gated = R * WIDE * 2,
    .hout = R * WIDE * 2,
    .cin = (PLE_TAIL + R) * WIDE * 2,
    .rows = 16,
    .part = s.ngram_heads * R * s.dnWidth() * 4,
    .qn = R * s.key_heads * s.key_dim * 4,
    .kn = R * s.key_heads * s.key_dim * 4,
    .v = R * s.value_heads * s.value_dim * 4,
    .gg = R * s.value_heads * 4,
    .beta = R * s.value_heads * 4,
    .ys = R * s.heads * s.head_dim * 4,
    .mids = R * 4,
    .n_add = 16,
};

pub fn bytes() u64 {
    var total: u64 = 0;
    inline for (@typeInfo(@TypeOf(sizes)).@"struct".field_names) |name| {
        const size = @field(sizes, name);
        if (comptime std.mem.eql(u8, name, "h")) {
            inline for (size) |n| total += @max(n, 64);
        } else total += @max(size, 64);
    }
    return total;
}

test "Flash Next prompt memory: the served shape reproduces the recorded plane total" {
    try std.testing.expectEqual(@as(u64, 4400765252), bytes());
}
