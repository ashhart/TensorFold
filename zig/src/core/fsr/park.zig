//! Where the arena's read-ahead thread sleeps between forecasts. Hosts without pthreads keep a thread per forecast.
const std = @import("std");

pub const supported = std.Thread.use_pthreads;

pub const Park = if (supported) struct {
    const c = std.c;
    mu: c.pthread_mutex_t = .{},
    wake: c.pthread_cond_t = .{},
    idle: c.pthread_cond_t = .{},
    busy: bool = false, // from a forecast's hand-over until the thread has left its reads
    quit: bool = false,

    /// Owner: hands the sleeping thread a forecast.
    pub fn start(p: *Park) void {
        _ = c.pthread_mutex_lock(&p.mu);
        p.busy = true;
        _ = c.pthread_mutex_unlock(&p.mu);
        _ = c.pthread_cond_signal(&p.wake);
    }

    /// Owner: returns once the thread is outside the forecast it was handed.
    pub fn settle(p: *Park) void {
        _ = c.pthread_mutex_lock(&p.mu);
        while (p.busy) _ = c.pthread_cond_wait(&p.idle, &p.mu);
        _ = c.pthread_mutex_unlock(&p.mu);
    }

    /// Owner: ends the thread's loop once it is idle; the owner joins it next.
    pub fn end(p: *Park) void {
        _ = c.pthread_mutex_lock(&p.mu);
        p.quit = true;
        _ = c.pthread_mutex_unlock(&p.mu);
        _ = c.pthread_cond_signal(&p.wake);
    }

    /// Thread: sleeps until a forecast is handed over (true) or the owner ends the loop (false).
    pub fn next(p: *Park) bool {
        _ = c.pthread_mutex_lock(&p.mu);
        defer _ = c.pthread_mutex_unlock(&p.mu);
        while (!p.busy and !p.quit) _ = c.pthread_cond_wait(&p.wake, &p.mu);
        return p.busy;
    }

    /// Thread: the forecast's reads are over.
    pub fn done(p: *Park) void {
        _ = c.pthread_mutex_lock(&p.mu);
        p.busy = false;
        _ = c.pthread_mutex_unlock(&p.mu);
        _ = c.pthread_cond_broadcast(&p.idle);
    }
} else struct {};
