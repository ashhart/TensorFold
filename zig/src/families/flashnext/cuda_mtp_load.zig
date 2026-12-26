const flashnext_geom = @import("cuda_shape.zig");

const name = "TF_FLASHNEXT_DRAFT_HEAD";

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The draft vocabulary borrows exact rows of the checkpoint's dense or affine language head.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const core = @import("core");
        const projection = @import("cuda_projection.zig");
        const environment = @import("sys").environment;

        /// How a bf16 language head's draft rows are held; the order is the setting's accepted words.
        pub const Mode = enum { bf16, affine4 };

        /// What an unset or blank TF_FLASHNEXT_DRAFT_HEAD selects: the rows as 4-bit affine groups of 32.
        pub const default_mode: Mode = .affine4;

        /// The setting's text as its reader takes it: unset/blank is the default.
        fn parse(raw: ?[]const u8) !Mode {
            return @fromBackingInt(@intCast(try environment.value(u1, name, raw, @backingInt(default_mode))));
        }

        pub fn mode() !Mode {
            return @fromBackingInt(@intCast(try environment.read(u1, name, @backingInt(default_mode))));
        }

        /// Effective draft-head mode: defaults to `bf16` when `qmm.cu` (affine4) is absent from this build.
        pub fn modeFor(has_qmm: bool) !Mode {
            const fallback: u1 = @backingInt(if (has_qmm) default_mode else Mode.bf16);
            const m: Mode = @fromBackingInt(@intCast(try environment.read(u1, name, fallback)));
            if (m == .affine4 and !has_qmm) return error.UnsupportedQuantization;
            return m;
        }

        pub fn draft(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, artifact: *const core.proposal_vocab.Artifact, role: Mode) !wt.Q4 {
            const ids = artifact.ids();
            const affine = role == .affine4;
            const tensor = try store.tensor("language_model.lm_head.weight");
            if (tensor.dtype == .bf16) {
                if (!tensor.is(.bf16, &.{ wt.vocab, wt.dims })) return error.UnexpectedTensor;
                var selected = try (core.proposal_rows.Source{ .identity = artifact.identity(), .storage = .bf16, .recipe = .qlinear_decode, .codes = .{ .bytes = tensor.bytes, .stride = wt.dims * 2 } }).extract(a, artifact, 1, std.math.maxInt(usize));
                defer selected.deinit();
                const rows = selected.codes;
                if (affine) return quantized(a, d, rows, ids.len);
                return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ ids.len, wt.dims, 1, 1, 1 }, .bytes = rows });
            }
            if (tensor.dtype == .f8_e4m3 or tensor.dtype == .u8) {
                const rows_u16 = try @import("cuda_projection_load.zig").NS(S).dequantRowsBf16(a, store, "language_model.lm_head", wt.vocab, wt.dims, ids);
                defer a.free(rows_u16);
                const rows = std.mem.sliceAsBytes(rows_u16);
                if (affine) return quantized(a, d, rows, ids.len);
                return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ ids.len, wt.dims, 1, 1, 1 }, .bytes = rows });
            }
            if (tensor.dtype == .u32 and tensor.rank == 2 and tensor.dim(1) == wt.dims / 4) {
                const rows = try @import("cuda_tfq3.zig").NS(S).draftRows8(a, store, ids);
                defer a.free(rows);
                if (affine) return quantized(a, d, rows, ids.len);
                return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ ids.len, wt.dims, 1, 1, 1 }, .bytes = rows });
            }
            var buf: [120]u8 = undefined;
            const head = try wt.join3(a, store, &buf, "language_model.lm_head", "");
            defer a.free(head.w);
            defer a.free(head.s);
            defer a.free(head.b);
            const wrow = wt.dims / 2;
            const grow = wt.dims / 32 * 2;
            if (head.w.len != wt.vocab * wrow or head.s.len != wt.vocab * grow) return error.UnexpectedTensor;
            var selected = try (core.proposal_rows.Source{ .identity = artifact.identity(), .storage = .affine, .recipe = .qlinear_decode, .scale_dtype = .bf16, .bias_dtype = .bf16, .codes = .{ .bytes = head.w, .stride = wrow }, .scales = .{ .bytes = head.s, .stride = grow }, .biases = .{ .bytes = head.b, .stride = grow } }).extract(a, artifact, 1, std.math.maxInt(usize));
            defer selected.deinit();
            return wt.uploadQ4(a, d, selected.codes, selected.scales, selected.biases, ids.len, wt.dims / 8);
        }

        fn quantized(a: std.mem.Allocator, d: *cuda.Driver, rows: []const u8, n: usize) !wt.Q4 {
            const words = try a.alloc(u8, n * wt.dims / 2);
            defer a.free(words);
            const scales = try a.alloc(u8, n * wt.dims / 16);
            defer a.free(scales);
            const biases = try a.alloc(u8, scales.len);
            defer a.free(biases);
            for (0..n) |i| try @import("cuda_draft_affine.zig").row(rows[i * wt.dims * 2 ..][0 .. wt.dims * 2], words[i * wt.dims / 2 ..][0 .. wt.dims / 2], scales[i * wt.dims / 16 ..][0 .. wt.dims / 16], biases[i * wt.dims / 16 ..][0 .. wt.dims / 16]);
            return wt.uploadQ4(a, d, words, scales, biases, n, wt.dims / 8);
        }

        test "unset and blank read affine4, the two words read as themselves, and other text is refused" {
            for ([_]?[]const u8{ null, "", " ", "\t", " \t\r\n" }) |raw| try std.testing.expectEqual(Mode.affine4, try parse(raw));
            try std.testing.expectEqual(Mode.bf16, try parse("bf16"));
            try std.testing.expectEqual(Mode.affine4, try parse("affine4"));
            for ([_][]const u8{ "BF16", "affine", "fp8", "1", "bf16 ", "checkpoint" }) |raw| try std.testing.expectError(error.InvalidEnvironment, parse(raw));
        }

        test "modeFor defaults to bf16 without qmm and refuses explicit affine4" {
            const env = @import("sys").env;
            defer _ = env.unsetenv(name);
            _ = env.unsetenv(name);
            try std.testing.expectEqual(Mode.affine4, try modeFor(true));
            try std.testing.expectEqual(Mode.bf16, try modeFor(false));
            _ = env.setenv(name, "bf16", 1);
            try std.testing.expectEqual(Mode.bf16, try modeFor(false));
            _ = env.setenv(name, "affine4", 1);
            try std.testing.expectEqual(Mode.affine4, try modeFor(true));
            try std.testing.expectError(error.UnsupportedQuantization, modeFor(false));
        }
    };
}
