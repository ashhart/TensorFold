//! The PLE n-gram hash's row selection: token 7 into sixteen rows, against the checked-in hash sequence.
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);

        test "a fresh window hashes token 7 into sixteen rows" {
            const h = try ple.Hash.init(.{
                .vocab = 248320,
                .ngram = 3,
                .per = 8,
                .base = 20_000_000,
                .divisor = 128,
                .shards = 128,
                .seed = 1234,
                .eos = 248044,
                .ple_dim = 2560,
                .ple_index = 0,
            });
            try std.testing.expectEqual(@as(i64, 23703573157769), h.mult[0]);
            const history = [_]i64{ 248044, 248044 };
            var ids: [16]i64 = undefined;
            try ple.lastIds(h, &history, 7, &ids);
            const want = [_]i64{ 2927653, 34980843, 54748278, 66612378, 97814964, 109013870, 126560393, 151352333, 167888935, 182235580, 215170017, 237467519, 247510681, 278779700, 296141806, 304994522 };
            try std.testing.expectEqualSlices(i64, &want, &ids);
            const loc = try h.locate(ids[0]);
            try std.testing.expectEqual(@as(usize, 1), loc.shard);
            try std.testing.expectEqual(@as(usize, 427641), loc.local);
        }
    };
}
