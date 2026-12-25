const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The shared batched head and last-row write-back, split without changing launch arguments.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const HcKeep = batch.HcKeep;
        const dims = wt.dims;
        const wide = wt.wide;
        const streams = wt.streams;
        const vocab = wt.vocab;
        const pss_n = batch.pss_n;
        pub fn head(self: anytype, logits_host: ?[]u8) !void {
            const s = self.s;
            const n = self.rows;
            const mixer_keep: HcKeep = if (self.hooks.keep) |kp| kp.mixer else .{};
            switch (self.hooks.logits) {
                .none => {
                    if (self.hooks.prompt_rows) |pr| if (pr.count > 0) {
                        try projectPromptRows(self, pr, n, mixer_keep);
                        return;
                    };
                    if (self.hooks.streams == 0 and mixer_keep.h == 0) return;
                    try self.writeback(0, n);
                    try copyStreams(self, s.h, n);
                    if (mixer_keep.h != 0) try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
                    return;
                },
                .all => {
                    if (self.hooks.prompt_rows) |pr| if (pr.count > 0) return error.UnexpectedTensor;
                    try self.writeback(0, n);
                    try copyStreams(self, s.h, n);
                    var row0: usize = 0;
                    for (self.lanes) |l| {
                        try self.copy(l.streams, s.h + row0 * wide * 2, l.rows * wide * 2);
                        row0 += l.rows;
                    }
                    try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
                    if (self.hooks.greedy_best) |best| {
                        if (logits_host != null) return error.UnexpectedTensor;
                        const sc = self.m.screen orelse return error.UnexpectedTensor;
                        if (self.m.head.n != vocab) return error.UnexpectedTensor;
                        try sc.projectGreedyBest(self, self.m.head, best, n);
                        return;
                    }
                    const out = if (self.hooks.logits_out != 0) self.hooks.logits_out else return error.UnexpectedTensor;
                    try self.projectHead(out, n);
                    row0 = 0;
                    for (self.lanes) |l| {
                        try self.copy(l.logits, out + row0 * vocab * 2, l.rows * vocab * 2);
                        row0 += l.rows;
                    }
                    if (logits_host) |lh| {
                        try self.complete();
                        const d = self.stream.d;
                        try cuda.memory.download(d, out + (n - 1) * vocab * 2, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
                    }
                },
                .last => {
                    const pr_opt: ?@import("cuda_logprobs.zig").PromptRows = if (self.hooks.prompt_rows) |pr| (if (pr.count > 0) pr else null) else null;
                    if (pr_opt) |pr| {
                        try projectPromptRows(self, pr, n, mixer_keep);
                        try projectHeadAt(self, n - 1, s.logits, 1);
                    } else {
                        // last row's streams, sums, gates and MoE slots moved to row 0 (16-byte aligned)
                        const r = n - 1;
                        if (self.hooks.streams != 0) {
                            // every row written back and kept, then last row's streams and sums at row 0
                            try self.writeback(0, n);
                            try copyStreams(self, s.h, n);
                            if (r > 0) {
                                try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                                try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                            }
                        } else if (r > 0) {
                            try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                            try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                            try self.copy(s.inj, s.inj + r * streams * 2, streams * 2);
                            try self.copy(s.y, s.y + r * s.slots * dims * 4, s.slots * dims * 4);
                            try self.copy(s.wts, s.wts + r * s.slots * 4, s.slots * 4);
                            if (self.pending_f32) try self.copy(s.moe_f32, s.moe_f32 + r * dims * 4, dims * 4);
                        }
                        if (self.hooks.streams == 0) try self.writeback(0, 1);
                        try self.readout(self.m.mixer, 0, 1);
                        try self.projectHead(s.logits, 1);
                    }
                    if (logits_host) |lh| {
                        try self.complete();
                        const d = self.stream.d;
                        try cuda.memory.download(d, s.logits, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
                    }
                },
            }
        }

        fn projectPromptRows(self: anytype, pr: @import("cuda_logprobs.zig").PromptRows, n: usize, mixer_keep: HcKeep) !void {
            const s = self.s;
            try self.writeback(0, n);
            try copyStreams(self, s.h, n);
            try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            const cap_r = if (self.m.head.n == vocab) pr.max_rows else @min(pr.max_rows, s.head_rows);
            const chunk_r = @max(cap_r, 1);
            var r0: usize = 0;
            while (r0 < pr.count) : (r0 += chunk_r) {
                const step = @min(chunk_r, pr.count - r0);
                try projectHeadAt(self, r0, pr.out, step);
                if (pr.on_batch) |cb| try cb(pr.ctx.?, pr.out, r0, step);
            }
        }

        /// The pass's `n` rows of streams from `src` to hooks.streams, or by row into its blocks on pages.
        fn copyStreams(self: anytype, src: u64, n: usize) !void {
            const sr = self.hooks.stream_rows;
            if (sr.bases.len == 0) return self.copy(self.hooks.streams, src, n * wide * 2);
            var i: u32 = 0;
            while (i < n) {
                const x = sr.next(i, @intCast(n));
                try self.copy(x.addr, src + i * wide * 2, x.rows * wide * 2);
                i += x.rows;
            }
        }

        /// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
        pub fn projectHead(self: anytype, out: u64, n: usize) !void {
            return projectHeadAt(self, 0, out, n);
        }

        pub fn projectHeadAt(self: anytype, row0: usize, out: u64, n: usize) !void {
            const s = self.s;
            const mixed = s.mixed + row0 * dims * 2;
            const xsm = s.xsm + row0 * (dims / 32) * 4;
            if (comptime @hasField(@TypeOf(self.m), "head_int4")) if (self.m.head_int4) |mat| {
                // a GPTQ head: whole vocabulary, rows dims apart in, bf16 logits out (the head's own kernel form)
                const k = if (self.k.int4) |*ik| ik else return error.UnsupportedQuantization;
                return cuda.int4.dense(k, self.stream, mixed, dims, mat, out, false, n);
            };
            if (self.m.head.n == vocab) {
                _ = try self.lane(mixed, xsm, self.m.head, out, s.dummy, n, 1);
                return;
            }
            const c = self.m.collective orelse return error.TensorParallelUnavailable;
            if ((c.world != 2 and c.world != 4) or vocab % c.world != 0) return error.UnexpectedTensor;
            const shard = vocab / c.world;
            if (self.m.head.n != shard or n > s.cap or n > s.head_rows) return error.UnexpectedTensor;
            _ = try self.lane(mixed, xsm, self.m.head, s.head_local, s.dummy, n, 1);
            // Multi-row gathers fit in head_local behind the local slice: one collective, then column copies.
            if (n > 1 and 2 * (c.world + 1) * n <= c.world * s.head_rows) {
                const gathered = s.head_local + n * shard * 2;
                try c.gather(self.stream, s.head_local, gathered, n * shard);
                for (0..c.world) |rank| try self.copyCols(gathered + rank * n * shard * 2, shard, out + rank * shard * 2, vocab, shard, n);
                return;
            }
            for (0..n) |r| try c.gather(self.stream, s.head_local + r * shard * 2, out + r * vocab * 2, shard);
        }
    };
}
