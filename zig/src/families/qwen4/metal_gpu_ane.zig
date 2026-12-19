//! Session handoff for the optional ANE share of a Metal prompt.

pub fn Handoff(comptime Self: type, comptime Tensor: type, comptime Lane: type) type {
    const M = Self.Metal;
    const has_ane = Self.has_ane;
    return struct {
        /// x's rows go to the ANE's input plane and the pass's buffer commits; the share's programs run on it.
        pub fn shareStart(g: *Self, layer: usize, x: Tensor) !?[2]u64 {
            if (comptime has_ane) {
                const sh = g.share orelse return null;
                const cmds = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
                const pair = sh.next(layer, 1);
                const enc = try g.encoder();
                enc.setPipeline(g.ane_pipes.?.pack);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(sh.inputs[0].buffer, 0, 1);
                enc.setValue(@as(i32, 0), 2);
                enc.setValue(@as(i32, @intCast(x.rows)), 3);
                enc.setValue(@as(u32, @intCast(g.c.hidden)), 4);
                enc.dispatchThreads(M.Size.of(128, g.c.hidden, 1), M.Size.of(128, 1, 1));
                var lane = Lane{ .cb = cmds.commandBuffer().?, .enc = enc, .fence = .{ .id = sh.fence } };
                try sh.signal(&lane, pair[0], .serial);
                cmds.adopt(lane.cb, lane.enc);
                return pair;
            } else return null;
        }
        /// The merge waits on the program's output; act[i] = silu(gate)*up over ANE and GPU columns.
        pub fn shareMerge(g: *Self, pair: [2]u64, gate: Tensor, up: Tensor, y: Tensor) !void {
            if (comptime has_ane) {
                const sh = g.share orelse return error.NoAneShare;
                const cmds = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
                var lane = Lane{ .cb = cmds.commandBuffer().?, .enc = try g.encoder(), .fence = .{ .id = sh.fence } };
                sh.wait(&lane, pair[1], .serial);
                cmds.adopt(lane.cb, lane.enc);
                const enc = try g.encoder();
                enc.setPipeline(g.ane_pipes.?.merge);
                enc.setBuffer(sh.outputs[0].buffer, 0, 0);
                enc.setBuffer(gate.buffer, gate.offset, 1);
                enc.setBuffer(up.buffer, up.offset, 2);
                enc.setBuffer(y.buffer, y.offset, 3);
                enc.setValue(@as(i32, @intCast(sh.columns)), 4);
                enc.setValue(@as(i32, @intCast(y.width)), 5);
                enc.dispatchThreads(M.Size.of(@intCast(y.width), @intCast(y.rows), 1), M.Size.of(256, 1, 1));
            } else return error.NoAneShare;
        }
        /// After a pass: the handoff's committed buffers finished and its programs ran.
        pub fn shareDrain(g: *Self) !void {
            if (comptime has_ane) if (g.share) |sh| try sh.drain();
        }
    };
}
