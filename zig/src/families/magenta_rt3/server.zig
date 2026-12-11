//! Warm Metal HTTP + WebSocket live streaming server and Studio UI for Magenta RealTime 3 (magenta-rt3-server).
const std = @import("std");
const sys = @import("sys");
const posix = sys.posix;
const mrt = @import("magenta_rt3");
const ws = mrt.ws;
const studio = mrt.studio_ui;

const usage =
    "usage: magenta-rt3-server [--checkpoint FILE | --synthetic] [--musiccoca-dir DIR]\n" ++
    "  [--host 0.0.0.0] [--port 8090]";

const PromptItem = struct {
    text: []const u8 = "",
    weight: f32 = 1.0,
};

const MusicReq = struct {
    prompt: ?[]const u8 = null,
    prompts: ?[]const PromptItem = null,
    duration_s: ?f64 = null,
    frames: ?usize = null,
    role: ?[]const u8 = null,
    cfg_style: ?f32 = null,
    cfg_musiccoca: ?f32 = null,
    cfg_audio: ?f32 = null,
    cfg_role: ?f32 = null,
    temperature: ?f32 = null,
    top_k: ?u32 = null,
    dad_alpha: ?f32 = null,
    style_rvq: ?usize = null,
    use_mapper: ?bool = null,
    seed: ?u64 = null,
    mapper_seed: ?u64 = null,
    input_audio_b64: ?[]const u8 = null,
    input_gain_db: ?f32 = null,
};

const WsCtrlMsg = struct {
    type: []const u8 = "",
    playing: ?bool = null,
    prompt: ?[]const u8 = null,
    prompts: ?[]const PromptItem = null,
    role: ?[]const u8 = null,
    cfg_style: ?f32 = null,
    cfg_audio: ?f32 = null,
    cfg_role: ?f32 = null,
    temperature: ?f32 = null,
    top_k: ?u32 = null,
    dad_alpha: ?f32 = null,
    style_rvq: ?usize = null,
    use_mapper: ?bool = null,
    input_gain_db: ?f32 = null,
    seed: ?u64 = null,
};

const ServerState = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *mrt.Engine,
    mc: ?mrt.musiccoca.MusicCoCa,
    synthetic: bool,
    eng_mu: std.Io.Mutex = .init,
    mc_mu: std.Io.Mutex = .init,

    fn resolveStyle(
        self: *ServerState,
        prompt: ?[]const u8,
        prompts: ?[]const PromptItem,
        use_mapper: bool,
        mapper_seed: u64,
    ) !?[12]i32 {
        self.mc_mu.lockUncancelable(self.io);
        defer self.mc_mu.unlock(self.io);
        const mc = &(self.mc orelse return null);
        const eff_mapper = use_mapper and mc.hasMapper();
        if (prompts) |items| {
            var list: std.ArrayList(mrt.musiccoca.WeightedPrompt) = .empty;
            defer list.deinit(self.gpa);
            for (items) |it| {
                const trimmed = std.mem.trim(u8, it.text, " \t");
                if (trimmed.len > 0 and it.weight > 0) try list.append(self.gpa, .{ .text = trimmed, .weight = it.weight });
            }
            if (list.items.len > 0) {
                const emb = try mc.embedWeighted(list.items, eff_mapper, mapper_seed);
                return mc.tokenizeEmbedding(emb);
            }
        }
        if (prompt) |pt| {
            const trimmed = std.mem.trim(u8, pt, " \t");
            if (trimmed.len > 0) return try mc.encodePromptOpts(trimmed, eff_mapper, mapper_seed);
        }
        return null;
    }

    fn handleMusicPost(self: *ServerState, fd: posix.socket_t, body: []const u8) !void {
        var parsed = std.json.parseFromSlice(MusicReq, self.gpa, body, .{ .ignore_unknown_fields = true }) catch {
            try ws.writeHttpResponse(self.gpa, fd, 400, "Bad Request", "application/json", "", "{\"error\":\"invalid JSON body\"}");
            return;
        };
        defer parsed.deinit();
        const r = parsed.value;

        var scales = mrt.config.CfgScales{};
        if (r.cfg_style) |v| scales.musiccoca = v;
        if (r.cfg_musiccoca) |v| scales.musiccoca = v;
        if (r.cfg_audio) |v| scales.audio = v;
        if (r.cfg_role) |v| scales.role = v;

        var sampling = mrt.config.Sampling{};
        if (r.temperature) |v| sampling.temperature = v;
        if (r.top_k) |v| sampling.top_k = v;
        if (r.dad_alpha) |v| sampling.dropout_alpha = v;
        if (r.seed) |v| sampling.seed = v;

        const role = if (r.role) |rs| mrt.config.Role.parse(rs) catch {
            try ws.writeHttpResponse(self.gpa, fd, 400, "Bad Request", "application/json", "", "{\"error\":\"invalid role\"}");
            return;
        } else mrt.config.Role.masked;
        const style_rvq = r.style_rvq orelse 6;
        const style_toks = try self.resolveStyle(r.prompt, r.prompts, r.use_mapper orelse true, r.mapper_seed orelse 0);

        var in_frames: ?[][2]f32 = null;
        defer if (in_frames) |buf| self.gpa.free(buf);
        if (r.input_audio_b64) |b64| {
            const dlen = std.base64.standard.Decoder.calcSizeForSlice(b64) catch {
                try ws.writeHttpResponse(self.gpa, fd, 400, "Bad Request", "application/json", "", "{\"error\":\"invalid base64 input_audio_b64\"}");
                return;
            };
            const wav_raw = try self.gpa.alloc(u8, dlen);
            defer self.gpa.free(wav_raw);
            std.base64.standard.Decoder.decode(wav_raw, b64) catch {
                try ws.writeHttpResponse(self.gpa, fd, 400, "Bad Request", "application/json", "", "{\"error\":\"base64 decode failed\"}");
                return;
            };
            const dec = mrt.stft.decodeStereoWav(self.gpa, wav_raw) catch {
                try ws.writeHttpResponse(self.gpa, fd, 400, "Bad Request", "application/json", "", "{\"error\":\"unsupported input WAV\"}");
                return;
            };
            defer dec.deinit(self.gpa);
            const res = try mrt.stft.resampleStereo(self.gpa, dec.frames, dec.rate, mrt.config.sample_rate);
            if (r.input_gain_db) |gdb| if (gdb != 0) {
                const gain: f32 = std.math.pow(f32, 10.0, gdb / 20.0);
                for (res) |*s| s.* = .{ std.math.clamp(s[0] * gain, -1.0, 1.0), std.math.clamp(s[1] * gain, -1.0, 1.0) };
            };
            in_frames = res;
        }

        var frames: usize = 50;
        if (r.frames) |f| frames = f else if (r.duration_s) |sec| {
            frames = @max(@as(usize, 1), @as(usize, @intFromFloat(@ceil(sec * @as(f64, @floatFromInt(mrt.config.frame_rate))))));
        } else if (in_frames) |a| {
            frames = @max(@as(usize, 1), (a.len + mrt.config.samples_per_frame - 1) / mrt.config.samples_per_frame);
        }
        frames = std.math.clamp(frames, 1, 1500);

        self.eng_mu.lockUncancelable(self.io);
        defer self.eng_mu.unlock(self.io);
        try self.eng.reset();
        const out_pcm = try self.gpa.alloc([2]f32, frames * mrt.config.samples_per_frame);
        defer self.gpa.free(out_pcm);

        const t0 = std.Io.Clock.awake.now(self.io);
        var t1 = t0;
        for (0..frames) |f| {
            var chunk: [mrt.config.samples_per_frame][2]f32 = @splat(.{ 0, 0 });
            var chunk_ptr: ?*const [mrt.config.samples_per_frame][2]f32 = null;
            if (in_frames) |a| {
                const start = f * mrt.config.samples_per_frame;
                if (start < a.len) {
                    const n = @min(mrt.config.samples_per_frame, a.len - start);
                    @memcpy(chunk[0..n], a[start..][0..n]);
                }
                chunk_ptr = &chunk;
            }
            const dst: *[mrt.config.samples_per_frame][2]f32 = @ptrCast(out_pcm[f * mrt.config.samples_per_frame ..][0..mrt.config.samples_per_frame]);
            _ = try self.eng.stepAudio(chunk_ptr, style_toks, role, scales, style_rvq, sampling, null, dst);
            if (f == 0) t1 = std.Io.Clock.awake.now(self.io);
        }
        const t_end = std.Io.Clock.awake.now(self.io);
        const steady_ms: f64 = if (frames > 1)
            (@as(f64, @floatFromInt(t1.durationTo(t_end).nanoseconds)) / 1e6) / @as(f64, @floatFromInt(frames - 1))
        else
            @as(f64, @floatFromInt(t0.durationTo(t_end).nanoseconds)) / 1e6;

        const wav = try mrt.stft.encodeStereoWav16(self.gpa, out_pcm, mrt.config.sample_rate);
        defer self.gpa.free(wav);
        var extra_buf: [128]u8 = undefined;
        const extra = try std.fmt.bufPrint(&extra_buf, "X-MRT3-Frames: {d}\r\nX-MRT3-Steady-Ms: {d:.2}\r\n", .{ frames, steady_ms });
        try ws.writeHttpResponse(self.gpa, fd, 200, "OK", "audio/wav", extra, wav);
    }

    fn handleWsStream(self: *ServerState, fd: posix.socket_t) !void {
        self.eng_mu.lockUncancelable(self.io);
        defer self.eng_mu.unlock(self.io);
        try self.eng.reset();
        var playing = false;
        var role: mrt.config.Role = .masked;
        var scales: mrt.config.CfgScales = .{};
        var sampling: mrt.config.Sampling = .{};
        var style_rvq: usize = 6;
        var use_mapper = true;
        var input_gain_db: f32 = 0.0;
        var style_toks: ?[12]i32 = null;
        var last_prompt_hash: u64 = 0;

        var pending_in: [mrt.config.samples_per_frame][2]f32 = @splat(.{ 0, 0 });
        var has_pending_in = false;
        var pcm_out: [mrt.config.samples_per_frame][2]f32 = undefined;
        var wire_out: [mrt.config.samples_per_frame * 4]u8 = undefined;
        var frame_idx: u64 = 0;
        var next_due_ns: i96 = std.Io.Clock.awake.now(self.io).nanoseconds;

        while (true) {
            const timeout: i32 = if (playing) 0 else 50;
            var drained: usize = 0;
            while (drained < 16 and ws.pollReadable(fd, if (drained == 0) timeout else 0)) : (drained += 1) {
                const frm = ws.readWsFrame(self.gpa, fd, 256 * 1024) catch return;
                defer self.gpa.free(frm.payload);
                switch (frm.opcode) {
                    .close => {
                        ws.writeWsFrame(fd, .close, "") catch {};
                        return;
                    },
                    .ping => ws.writeWsFrame(fd, .pong, frm.payload) catch return,
                    .pong => {},
                    .binary => {
                        if (frm.payload.len >= mrt.config.samples_per_frame * 4) {
                            const gain: f32 = if (input_gain_db != 0) std.math.pow(f32, 10.0, input_gain_db / 20.0) else 1.0;
                            for (0..mrt.config.samples_per_frame) |i| {
                                const l = @as(f32, @floatFromInt(std.mem.readInt(i16, frm.payload[4 * i ..][0..2], .little))) / 32768.0;
                                const r = @as(f32, @floatFromInt(std.mem.readInt(i16, frm.payload[4 * i + 2 ..][0..2], .little))) / 32768.0;
                                pending_in[i] = .{ std.math.clamp(l * gain, -1.0, 1.0), std.math.clamp(r * gain, -1.0, 1.0) };
                            }
                            has_pending_in = true;
                        }
                    },
                    .text => {
                        var parsed = std.json.parseFromSlice(WsCtrlMsg, self.gpa, frm.payload, .{ .ignore_unknown_fields = true }) catch continue;
                        defer parsed.deinit();
                        const m = parsed.value;
                        if (std.mem.eql(u8, m.type, "reset")) {
                            try self.eng.reset();
                            frame_idx = 0;
                            has_pending_in = false;
                            next_due_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
                        } else if (std.mem.eql(u8, m.type, "config")) {
                            if (m.playing) |p| {
                                if (p and !playing) next_due_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
                                playing = p;
                            }
                            if (m.role) |rs| role = mrt.config.Role.parse(rs) catch role;
                            if (m.cfg_style) |v| scales.musiccoca = v;
                            if (m.cfg_audio) |v| scales.audio = v;
                            if (m.cfg_role) |v| scales.role = v;
                            if (m.temperature) |v| sampling.temperature = v;
                            if (m.top_k) |v| sampling.top_k = v;
                            if (m.dad_alpha) |v| sampling.dropout_alpha = v;
                            if (m.style_rvq) |v| style_rvq = v;
                            if (m.use_mapper) |v| use_mapper = v;
                            if (m.input_gain_db) |v| input_gain_db = v;
                            if (m.seed) |v| sampling.seed = v;

                            // Hash prompt/weights/mapper so slider tweaks never stall for MusicCoCa re-encoding.
                            var hasher = std.hash.Wyhash.init(if (use_mapper) 1 else 0);
                            if (m.prompt) |pt| hasher.update(pt);
                            if (m.prompts) |ps| for (ps) |it| {
                                hasher.update(it.text);
                                hasher.update(std.mem.asBytes(&it.weight));
                            };
                            const h = hasher.final();
                            if ((m.prompt != null or m.prompts != null) and h != last_prompt_hash) {
                                style_toks = self.resolveStyle(m.prompt, m.prompts, use_mapper, 0) catch style_toks;
                                last_prompt_hash = h;
                            }
                        }
                    },
                    else => {},
                }
            }
            if (!playing) continue;

            const t0 = std.Io.Clock.awake.now(self.io);
            const in_ptr: ?*const [mrt.config.samples_per_frame][2]f32 = if (has_pending_in) &pending_in else null;
            has_pending_in = false;
            _ = try self.eng.stepAudio(in_ptr, style_toks, role, scales, style_rvq, sampling, null, &pcm_out);
            const t1 = std.Io.Clock.awake.now(self.io);
            const step_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

            for (pcm_out, 0..) |f, i| {
                const l: i16 = @intFromFloat(@round(std.math.clamp(f[0], -1.0, 1.0) * 32767.0));
                const r: i16 = @intFromFloat(@round(std.math.clamp(f[1], -1.0, 1.0) * 32767.0));
                std.mem.writeInt(i16, wire_out[4 * i ..][0..2], l, .little);
                std.mem.writeInt(i16, wire_out[4 * i + 2 ..][0..2], r, .little);
            }
            ws.writeWsFrame(fd, .binary, &wire_out) catch return;
            frame_idx += 1;

            if (frame_idx == 1 or frame_idx % 5 == 0) {
                var sbuf: [256]u8 = undefined;
                const st_json = if (style_toks) |tk|
                    try std.fmt.bufPrint(&sbuf, "{{\"type\":\"stats\",\"frame\":{d},\"ms\":{d:.2},\"rt\":{d:.2},\"tokens\":[{d},{d},{d},{d},{d},{d}]}}", .{
                        frame_idx, step_ms, 40.0 / @max(step_ms, 0.01), tk[0], tk[1], tk[2], tk[3], tk[4], tk[5],
                    })
                else
                    try std.fmt.bufPrint(&sbuf, "{{\"type\":\"stats\",\"frame\":{d},\"ms\":{d:.2},\"rt\":{d:.2}}}", .{
                        frame_idx, step_ms, 40.0 / @max(step_ms, 0.01),
                    });
                ws.writeWsFrame(fd, .text, st_json) catch return;
            }

            // Pace smoothly to 25 Hz (40 ms/frame) when faster than realtime so the browser buffer stays tight.
            next_due_ns += 40 * std.time.ns_per_ms;
            const now_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
            if (next_due_ns > now_ns) {
                const rem_ms: i32 = @intCast(@min(@divFloor(next_due_ns - now_ns, std.time.ns_per_ms), 40));
                if (rem_ms > 0) _ = ws.pollReadable(fd, rem_ms);
            } else if (now_ns - next_due_ns > 200 * std.time.ns_per_ms) {
                next_due_ns = now_ns;
            }
        }
    }

    fn handleClient(self: *ServerState, fd: posix.socket_t) void {
        defer _ = posix.system.close(fd);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        var tmp: [4096]u8 = undefined;
        var parsed_req: ?ws.HttpRequest = null;

        while (buf.items.len < 64 * 1024) {
            if (!ws.pollReadable(fd, 5000)) return;
            const n = posix.system.read(fd, &tmp, tmp.len);
            if (n <= 0) return;
            buf.appendSlice(self.gpa, tmp[0..@intCast(n)]) catch return;
            parsed_req = ws.parseHttpRequest(buf.items) catch return;
            if (parsed_req != null) break;
        }
        const head_req = parsed_req orelse return;
        const max_body: usize = 32 * 1024 * 1024;
        if (head_req.content_length > max_body) {
            ws.writeHttpResponse(self.gpa, fd, 413, "Payload Too Large", "application/json", "", "{\"error\":\"body too large\"}") catch {};
            return;
        }
        const total_need = head_req.header_end + head_req.content_length;
        buf.ensureTotalCapacity(self.gpa, total_need) catch return;
        while (buf.items.len < total_need) {
            if (!ws.pollReadable(fd, 15000)) return;
            const n = posix.system.read(fd, &tmp, tmp.len);
            if (n <= 0) return;
            buf.appendSlice(self.gpa, tmp[0..@intCast(n)]) catch return;
        }
        // Re-parse header slices after body reads so reallocations cannot leave dangling pointers.
        const req = (ws.parseHttpRequest(buf.items) catch return) orelse return;
        const body = buf.items[req.header_end .. req.header_end + req.content_length];

        if (std.mem.eql(u8, req.method, "OPTIONS") or std.mem.eql(u8, req.path, "/favicon.ico")) {
            ws.writeHttpResponse(self.gpa, fd, 204, "No Content", "text/plain", "", "") catch {};
            return;
        }
        if (std.mem.eql(u8, req.path, "/v1/stream") and req.upgrade_ws and req.ws_key != null) {
            ws.writeWsUpgrade(fd, req.ws_key.?) catch return;
            self.handleWsStream(fd) catch |err| std.debug.print("ws stream ended: {s}\n", .{@errorName(err)});
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/")) {
            ws.writeHttpResponse(self.gpa, fd, 200, "OK", "text/html; charset=utf-8", "", studio.html) catch {};
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
            var jbuf: [256]u8 = undefined;
            const has_m = if (self.mc) |*m| m.hasMapper() else false;
            const j = std.fmt.bufPrint(&jbuf, "{{\"status\":\"ok\",\"model\":\"{s}\",\"sample_rate\":48000,\"frame_rate\":25,\"mapper\":{s}}}", .{
                if (self.synthetic) "mrt3_synthetic" else "mrt3_base",
                if (has_m) "true" else "false",
            }) catch return;
            ws.writeHttpResponse(self.gpa, fd, 200, "OK", "application/json", "", j) catch {};
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/v1/models")) {
            var jbuf: [384]u8 = undefined;
            const mid = if (self.synthetic) "mrt3_synthetic" else "mrt3_base";
            const j = std.fmt.bufPrint(&jbuf, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"google\",\"capabilities\":{{\"music\":true,\"streaming_ws\":true,\"audio_to_audio\":true}}}}]}}", .{mid}) catch return;
            ws.writeHttpResponse(self.gpa, fd, 200, "OK", "application/json", "", j) catch {};
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/v1/memory")) {
            var jbuf: [256]u8 = undefined;
            const df_mb = @as(f64, @floatFromInt(self.eng.weights.df.total_bytes)) / 1e6;
            const ss_mb = if (self.eng.weights.ss) |ss| @as(f64, @floatFromInt(ss.total_bytes)) / 1e6 else 0.0;
            const peak_mb = @as(f64, @floatFromInt(self.eng.g.peak)) / 1e6;
            const j = std.fmt.bufPrint(&jbuf, "{{\"depthformer_mb\":{d:.1},\"spectrostream_mb\":{d:.1},\"gpu_peak_mb\":{d:.1}}}", .{ df_mb, ss_mb, peak_mb }) catch return;
            ws.writeHttpResponse(self.gpa, fd, 200, "OK", "application/json", "", j) catch {};
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/v1/info")) {
            var jbuf: [512]u8 = undefined;
            const has_mc = self.mc != null;
            const has_m = if (self.mc) |*m| m.hasMapper() else false;
            const j = std.fmt.bufPrint(&jbuf, "{{\"model\":\"{s}\",\"depthformer_mb\":{d:.1},\"codec\":{s},\"musiccoca\":{s},\"mapper\":{s},\"sample_rate\":48000,\"frame_rate\":25,\"samples_per_frame\":1920}}", .{
                if (self.synthetic) "mrt3_synthetic" else "mrt3_base",
                @as(f64, @floatFromInt(self.eng.weights.df.total_bytes)) / 1e6,
                if (self.eng.codec != null) "true" else "false",
                if (has_mc) "true" else "false",
                if (has_m) "true" else "false",
            }) catch return;
            ws.writeHttpResponse(self.gpa, fd, 200, "OK", "application/json", "", j) catch {};
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/v1/audio/music")) {
            self.handleMusicPost(fd, body) catch |err| {
                var ebuf: [128]u8 = undefined;
                const ej = std.fmt.bufPrint(&ebuf, "{{\"error\":\"{s}\"}}", .{@errorName(err)}) catch "{\"error\":\"internal\"}";
                ws.writeHttpResponse(self.gpa, fd, 500, "Internal Server Error", "application/json", "", ej) catch {};
            };
            return;
        }
        ws.writeHttpResponse(self.gpa, fd, 404, "Not Found", "application/json", "", "{\"error\":\"not found\"}") catch {};
    }
};

fn openListener(host: []const u8, port: u16) !posix.socket_t {
    const addr = try std.Io.net.IpAddress.parseIp4(host, port);
    var storage: std.Io.Threaded.PosixAddress = undefined;
    const len = std.Io.Threaded.addressToPosix(&addr, &storage);
    const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
    const fd: posix.socket_t = @intCast(rc);
    errdefer _ = posix.system.close(fd);
    const one: c_int = 1;
    try posix.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, std.mem.asBytes(&one));
    if (posix.errno(posix.system.bind(fd, &storage.any, len)) != .SUCCESS) return error.BindFailed;
    if (posix.errno(posix.system.listen(fd, 16)) != .SUCCESS) return error.ListenFailed;
    return fd;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var checkpoint: ?[]const u8 = null;
    var musiccoca_dir: ?[]const u8 = null;
    var host: []const u8 = "0.0.0.0";
    var port: u16 = 8090;
    var synthetic = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print("{s}\n", .{usage});
            return;
        } else if (std.mem.eql(u8, a, "--synthetic")) {
            synthetic = true;
        } else if (i + 1 < args.len) {
            i += 1;
            const v = args[i];
            if (std.mem.eql(u8, a, "--checkpoint")) checkpoint = v else if (std.mem.eql(u8, a, "--musiccoca-dir")) musiccoca_dir = v else if (std.mem.eql(u8, a, "--host")) host = v else if (std.mem.eql(u8, a, "--port")) port = try std.fmt.parseInt(u16, v, 10) else {
                std.debug.print("unknown flag: {s}\n{s}\n", .{ a, usage });
                return error.InvalidArgument;
            }
        } else {
            std.debug.print("missing value for {s}\n{s}\n", .{ a, usage });
            return error.InvalidArgument;
        }
    }
    if (!synthetic and checkpoint == null) {
        std.debug.print("specify --checkpoint <mrt3_base.safetensors> or --synthetic\n{s}\n", .{usage});
        return error.InvalidArgument;
    }

    // Ignore SIGPIPE so abrupt browser/WebSocket disconnects never terminate the warm server.
    var sa: posix.Sigaction = .{ .handler = .{ .handler = posix.SIG.IGN }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(posix.SIG.PIPE, &sa, null);

    var mc: ?mrt.musiccoca.MusicCoCa = null;
    defer if (mc) |*m| m.deinit();
    var dir_buf: [512]u8 = undefined;
    const mc_dir: ?[]const u8 = musiccoca_dir orelse if (checkpoint) |ck| blk: {
        const parent = std.fs.path.dirname(ck) orelse ".";
        break :blk try std.fmt.bufPrint(&dir_buf, "{s}/musiccoca", .{parent});
    } else null;
    if (mc_dir) |d| {
        mc = mrt.musiccoca.MusicCoCa.load(gpa, io, d) catch |err| blk: {
            std.debug.print("musiccoca not loaded from {s} ({s}); text prompts disabled\n", .{ d, @errorName(err) });
            break :blk null;
        };
    }

    const eng = if (synthetic)
        try mrt.Engine.openSynthetic(gpa, mrt.config.Config.base, 0x4d525433, true)
    else
        try mrt.Engine.openSafetensors(gpa, io, checkpoint.?, true);
    defer eng.close();

    const listen_fd = try openListener(host, port);
    defer _ = posix.system.close(listen_fd);

    std.debug.print(
        "magenta-rt3-server ready on http://{s}:{d} (depthformer={d:.1} MB, musiccoca={s}, mapper={s})\n",
        .{
            host,
            port,
            @as(f64, @floatFromInt(eng.weights.df.total_bytes)) / 1e6,
            if (mc != null) "on" else "off",
            if (mc != null and mc.?.hasMapper()) "on" else "off",
        },
    );

    var state = ServerState{ .gpa = gpa, .io = io, .eng = eng, .mc = mc, .synthetic = synthetic };
    while (true) {
        var caddr: posix.sockaddr = undefined;
        var clen: posix.socklen_t = @sizeOf(posix.sockaddr);
        const rc = posix.system.accept(listen_fd, &caddr, &clen);
        if (rc < 0) continue;
        const cfd: posix.socket_t = @intCast(rc);
        const th = std.Thread.spawn(.{}, ServerState.handleClient, .{ &state, cfd }) catch {
            state.handleClient(cfd);
            continue;
        };
        th.detach();
    }
}
