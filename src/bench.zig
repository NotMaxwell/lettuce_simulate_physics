//! Headless physics benchmark: `zig build bench -- <balls> <ticks> [gpu]`.
const std = @import("std");
const c = @import("c");
const cfg = @import("config.zig");
const world = @import("world.zig");
const physics = @import("physics.zig");
const gfx = @import("gfx.zig");
const gpu_world = @import("gpu_world.zig");
const L = @import("gpu_layout");

test {
    _ = physics;
    _ = @import("effects.zig");
}

/// Wraps the real allocator to prove steady-state ticks do not allocate.
const CountingAllocator = struct {
    child: std.mem.Allocator,
    allocs: usize = 0,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(p: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(p));
        self.allocs += 1;
        return self.child.rawAlloc(len, a, ra);
    }
    fn resize(p: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(p));
        if (n > m.len) self.allocs += 1;
        return self.child.rawResize(m, a, n, ra);
    }
    fn remap(p: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(p));
        if (n > m.len) self.allocs += 1;
        return self.child.rawRemap(m, a, n, ra);
    }
    fn free(p: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(p));
        self.child.rawFree(m, a, ra);
    }
};

const Scenario = struct {
    name: []const u8,
    input: world.TickInput,
    ignite_all: bool = false,
};

pub fn main(init: std.process.Init.Minimal) !void {
    var it = init.args.iterate();
    _ = it.next();
    const n = if (it.next()) |a| try std.fmt.parseInt(u32, a, 10) else 1000;
    const ticks = if (it.next()) |a| try std.fmt.parseInt(u32, a, 10) else 600;
    if (it.next()) |mode| if (std.mem.eql(u8, mode, "gpu")) {
        const opt = it.next() orelse "";
        return gpuBench(n, ticks, std.mem.indexOf(u8, opt, "detail") != null, std.mem.indexOf(u8, opt, "sorted") != null);
    };

    const base: world.TickInput = .{ .merging = false, .random_explosions = false };
    var on = base;
    on.mutual_gravity = true;
    var off = base;
    off.mutual_gravity = false;
    const scenarios = [_]Scenario{
        .{ .name = "mutual gravity ON ", .input = on },
        .{ .name = "mutual gravity OFF", .input = off },
        .{ .name = "gravity OFF, all burning (fire+ash)", .input = off, .ignite_all = true },
    };
    std.debug.print("bench: {d} balls, {d} ticks, merging off, random explosions off, SIMD width {d}\n", .{ n, ticks, std.simd.suggestVectorLength(f32) orelse 0 });
    for (scenarios) |s| try run(s, n, ticks);
}

fn run(s: Scenario, n: u32, ticks: u32) !void {
    var counter: CountingAllocator = .{ .child = std.heap.smp_allocator };
    const gpa = counter.allocator();
    var w = world.World.init(gpa, 42);
    defer w.deinit();

    for (0..n) |_| try w.spawnBall(0, 0);
    physics.snapBounds(&w);
    const r = w.prng.random();
    const b = w.bounds;
    const sl = w.balls.slice();
    for (sl.items(.x), sl.items(.y), sl.items(.prev_x), sl.items(.prev_y), sl.items(.radius)) |*x, *y, *px, *py, rad| {
        const m = rad + cfg.wall;
        x.* = b.x + m + r.float(f32) * (b.w - 2 * m);
        y.* = b.y + m + r.float(f32) * (b.h - 2 * m);
        px.* = x.*;
        py.* = y.*;
    }
    if (s.ignite_all) for (0..w.balls.len) |i| physics.ignite(&w, i);

    // The first tick sizes the scratch buffers and pools; it is not measured.
    physics.tick(&w, s.input);
    counter.allocs = 0;

    const times = try std.heap.smp_allocator.alloc(f64, ticks);
    defer std.heap.smp_allocator.free(times);
    var grav: f64 = 0;
    var coll: f64 = 0;
    var fx: f64 = 0;
    var total_prof: f64 = 0;
    var max_tests: u32 = 0;
    var max_ashes: usize = 0;
    var threads: u32 = 1;
    const freq: f64 = @floatFromInt(c.SDL_GetPerformanceFrequency());
    for (times) |*t| {
        const t0 = c.SDL_GetPerformanceCounter();
        physics.tick(&w, s.input);
        const t1 = c.SDL_GetPerformanceCounter();
        t.* = @as(f64, @floatFromInt(t1 - t0)) * 1000.0 / freq;
        const p = w.profile;
        grav += ms(p.gravity_ns);
        coll += ms(p.collide_ns);
        fx += ms(p.effects_ns);
        total_prof += ms(p.total_ns);
        max_tests = @max(max_tests, p.pair_tests);
        max_ashes = @max(max_ashes, w.ashes.len);
        threads = @max(threads, p.gravity_threads);
    }
    const allocs = counter.allocs;

    var sum: f64 = 0;
    for (times) |t| sum += t;
    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const nt: f64 = @floatFromInt(ticks);
    const p99 = times[@min(times.len - 1, (times.len * 99) / 100)];
    std.debug.print(
        \\[{s}]
        \\  tick ms: mean {d:.3}  p99 {d:.3}  max {d:.3}
        \\  breakdown (mean ms): gravity {d:.3} ({d} threads)  collisions {d:.3}  effects {d:.3}  rest {d:.3}
        \\  max pair tests/tick {d}  balls at end {d}  peak ashes {d}  particles at end {d}  heap allocs during measured ticks: {d}
        \\
    , .{
        s.name,                               sum / nt,  p99,         times[times.len - 1],
        grav / nt,                            threads,   coll / nt,   fx / nt,
        (total_prof - grav - coll - fx) / nt, max_tests, w.balls.len, max_ashes,
        w.particles.len,                      allocs,
    });
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

/// GPU world: balls uniformly random over the snapped play area, merging and random explosions
/// off. Reports pipelined throughput (ticks submitted back to back, wall time / ticks, which is
/// the GPU cost per tick once the queue is full) and a per-stage breakdown from blocking samples.
/// `detail` also times every solver stage and game stage separately (each sampled stage then
/// pays its own submit+wait).
fn gpuBench(n: u32, ticks: u32, detail: bool, sorted: bool) !void {
    if (n == 0 or n > L.max_balls_limit) {
        std.debug.print("gpu bench: ball count {d} out of range, expected 1..{d}\n", .{ n, L.max_balls_limit });
        std.process.exit(2);
    }
    // SDL_GPU needs the video subsystem; the bench never opens a window.
    _ = c.SDL_SetHint(c.SDL_HINT_VIDEO_DRIVER, "offscreen");
    if (!c.SDL_Init(c.SDL_INIT_VIDEO)) return error.SdlInit;
    defer c.SDL_Quit();
    var gpu = try gfx.Gfx.init(.{ .window = null });
    defer gpu.deinit();
    const gpa = std.heap.smp_allocator;
    var gw = try gpu_world.GpuWorld.initCap(gpa, gpu.dev, n);
    defer gw.deinit();
    std.debug.print("capacity {d} balls: {d} MiB of GPU buffers, {d:.1} B/ball\n", .{ gw.capacity, gw.gpu_bytes >> 20, @as(f64, @floatFromInt(gw.gpu_bytes)) / @as(f64, @floatFromInt(gw.capacity)) });
    var w = world.World.init(gpa, 42);
    defer w.deinit();

    for (0..n) |_| try gw.queueBall(&w, 0, 0);
    gw.snapBounds(&w);
    const r = w.prng.random();
    const b = w.bounds;
    for (gw.pending_pos.items, gw.pending.items) |*p, nb| {
        const m = nb.radius + cfg.wall;
        p.* = .{ .x = b.x + m + r.float(f32) * (b.w - 2 * m), .y = b.y + m + r.float(f32) * (b.h - 2 * m) };
    }
    if (sorted) try sortSpawns(gpa, &gw, b);
    std.debug.print("gpu bench: {d} balls, {d} ticks, merging off, random explosions off{s}\n", .{ n, ticks, if (sorted) ", spawned in grid-cell order" else "" });

    const freq: f64 = @floatFromInt(c.SDL_GetPerformanceFrequency());
    for ([_]bool{ true, false }) |grav| {
        const in: gpu_world.Input = .{ .mutual_gravity = grav, .merging = false, .random_explosions = false };
        gw.profile_every = 0;
        // Upload every ball and warm up pipelines; not measured.
        while (gw.pendingSpawns() > 0) gw.tick(&w, in);
        for (0..10) |_| gw.tick(&w, in);
        gw.drain(&w);

        gw.dbg_fire_ticks = 0;
        const t0 = c.SDL_GetPerformanceCounter();
        for (0..ticks) |_| gw.tick(&w, in);
        gw.drain(&w);
        const wall_ms = @as(f64, @floatFromInt(c.SDL_GetPerformanceCounter() - t0)) * 1000.0 / freq;

        const samples: u32 = @min(ticks, 30);
        gw.profile_every = 1;
        gw.profile_detail = detail;
        std.debug.print("DBG fire ticks pipelined {d}\n", .{gw.dbg_fire_ticks});
        gw.dbg_fire_ticks = 0;
        var dsum: [gpu_world.detail_names.len]f64 = @splat(0);
        var gsum: f64 = 0;
        var csum: f64 = 0;
        var osum: f64 = 0;
        for (0..samples) |_| {
            gw.tick(&w, in);
            gsum += gw.profile.gravity_ms;
            csum += gw.profile.collide_ms;
            osum += gw.profile.game_ms;
            for (&dsum, gw.profile.detail) |*d, x| d.* += x;
        }
        gw.drain(&w);
        std.debug.print("DBG fire ticks sampled {d}\n", .{gw.dbg_fire_ticks});
        const ns: f64 = @floatFromInt(samples);
        std.debug.print(
            \\[GPU mutual gravity {s}]
            \\  pipelined: {d:.3} ms/tick ({d} ticks)
            \\  blocking samples (mean of {d}, include submit+wait latency): gravity {d:.3}  collide {d:.3}  merge/hoop/readback {d:.3} ms
            \\  balls alive {d}
            \\
        , .{ if (grav) "ON " else "OFF", wall_ms / @as(f64, @floatFromInt(ticks)), ticks, samples, gsum / ns, csum / ns, osum / ns, gw.alive });
        if (detail) {
            std.debug.print("  detail ms:", .{});
            for (gpu_world.detail_names, dsum) |name, d| std.debug.print(" {s} {d:.3}", .{ name, d / ns });
            const st = gw.stats;
            std.debug.print("\n  fire counters: burning {d} warm {d} particles {d} ashes {d}\n", .{ st.burning, st.warm, st.particles, st.ashes });
        }
    }
}

/// Experiment: reorder the queued spawns so ball ids follow the solver's row-major cell order.
fn sortSpawns(gpa: std.mem.Allocator, gw: *gpu_world.GpuWorld, b: world.Rect) !void {
    const Key = struct { key: u64, idx: u32 };
    const n = gw.pending_pos.items.len;
    const keys = try gpa.alloc(Key, n);
    defer gpa.free(keys);
    const cell = 2 * gw.max_radius;
    const nx: u64 = @intFromFloat(@ceil(b.w / cell));
    for (gw.pending_pos.items, keys, 0..) |p, *k, i| {
        const cx: u64 = @intFromFloat(@max(0, (p.x - b.x) / cell));
        const cy: u64 = @intFromFloat(@max(0, (p.y - b.y) / cell));
        k.* = .{ .key = cy * nx + cx, .idx = @intCast(i) };
    }
    std.mem.sortUnstable(Key, keys, {}, struct {
        fn lt(_: void, a: Key, c2: Key) bool {
            return a.key < c2.key;
        }
    }.lt);
    const pos = try gpa.dupe(world.Vec2, gw.pending_pos.items);
    defer gpa.free(pos);
    const nbs = try gpa.dupe(world.NewBall, gw.pending.items);
    defer gpa.free(nbs);
    for (keys, 0..) |k, i| {
        gw.pending_pos.items[i] = pos[k.idx];
        gw.pending.items[i] = nbs[k.idx];
    }
}
