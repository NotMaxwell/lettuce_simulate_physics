//! Tests of the 3D tree kick (k3/walk.zig) on trees built by ref3.build, plus measurements that
//! only run when asked, because they take minutes:
//!   WALK3_BENCH=100000,1000000,4000000,16000000  walk times per size and workgroup size (WALK3_EPS)
//!   WALK3_ENERGY=1                               100k Plummer, 200 ticks, tree rebuilt every tick
//!   WALK3_PROFILE=1000000,16000000               work per body and timing variants on Sim3's GPU
//!                                                trees (`zig build test-tree3`; WALK3_PROFILE_ONLY)
const std = @import("std");
const c = @import("c");
const L = @import("gpu_layout");
const ic3 = @import("ic3");
const sim = @import("sim.zig");
const ref3 = @import("ref3.zig");
const walk3 = @import("walk3.zig");

const testing = std.testing;

fn device() !*c.SDL_GPUDevice {
    _ = c.SDL_SetHint(c.SDL_HINT_VIDEO_DRIVER, "offscreen");
    if (!c.SDL_Init(c.SDL_INIT_VIDEO)) return error.SdlInit;
    return sim.createDevice();
}

const Cloud = struct {
    pos: []ref3.Pos3,
    mass: []f32,
    box: f64,
    fn deinit(cl: Cloud, gpa: std.mem.Allocator) void {
        gpa.free(cl.pos);
        gpa.free(cl.mass);
    }
};

/// The ref3 test cloud (equal-mass Plummer, scale radius 1, cut at 10), but in a box of side 40:
/// the kernel takes wrapped u32 differences, so an open domain must stay in the middle half.
fn plummerCloud(gpa: std.mem.Allocator, n: usize, seed: u64) !Cloud {
    const half = 20.0;
    const raw = try ref3.plummer.positions(gpa, n, seed, 10);
    defer gpa.free(raw);
    const pos = try gpa.alloc(ref3.Pos3, n);
    errdefer gpa.free(pos);
    const mass = try gpa.alloc(f32, n);
    for (raw, pos, mass) |r, *q, *m| {
        q.* = .{ .x = ref3.plummer.quantise(r[0], half), .y = ref3.plummer.quantise(r[1], half), .z = ref3.plummer.quantise(r[2], half) };
        m.* = 1.0 / @as(f32, @floatFromInt(n));
    }
    return .{ .pos = pos, .mass = mass, .box = 2 * half };
}

/// A walk pipeline plus one tree's worth of GPU buffers.
const Rig = struct {
    dev: *c.SDL_GPUDevice,
    w: walk3.Walk3,
    t: walk3.GpuTree,
    vel: walk3.Buffer,
    amag: walk3.Buffer,
    pot: walk3.Buffer,
    n: u32,
    box_scale: f32,

    fn init(dev: *c.SDL_GPUDevice, tree: ref3.Tree) !Rig {
        const n: u32 = @intCast(tree.pos.len);
        var r: Rig = .{ .dev = dev, .w = try walk3.Walk3.init(dev), .t = undefined, .vel = undefined, .amag = undefined, .pot = undefined, .n = n, .box_scale = @floatCast(tree.box / 0x1p32) };
        r.t = try walk3.GpuTree.init(dev, n, @intCast(tree.nodes.len));
        r.vel = try walk3.makeBuffer(dev, @as(u64, n) * 12);
        r.amag = try walk3.makeBuffer(dev, @as(u64, n) * 4);
        r.pot = try walk3.makeBuffer(dev, @as(u64, n) * 4);
        try r.t.upload(tree);
        return r;
    }

    fn deinit(r: *Rig) void {
        for ([_]walk3.Buffer{ r.vel, r.amag, r.pot }) |b| c.SDL_ReleaseGPUBuffer(r.dev, b);
        r.t.deinit();
        r.w.deinit();
    }

    fn run(r: *Rig, eps: f32, kick: f32, flags: u32) !void {
        const cmd = c.SDL_AcquireGPUCommandBuffer(r.dev) orelse return error.GpuSubmit;
        const last = try r.w.record(cmd, r.t.bindings(r.vel, r.amag, r.pot), .{ .n = r.n, .g = 1, .eps = eps, .kick = kick, .box_scale = r.box_scale, .flags = flags });
        try walk3.submitWait(r.dev, last);
    }

    const Out = struct {
        acc: []L.Vel3,
        amag: []f32,
        pot: []f32,
        fn deinit(o: Out, gpa: std.mem.Allocator) void {
            gpa.free(o.acc);
            gpa.free(o.amag);
            gpa.free(o.pot);
        }
    };

    /// Accelerations, |a| and potentials of the sorted bodies.
    fn forces(r: *Rig, gpa: std.mem.Allocator, eps: f32) !Out {
        try r.run(eps, 0, L.sim3_flag_store_accel | L.sim3_flag_potential);
        const o: Out = .{ .acc = try gpa.alloc(L.Vel3, r.n), .amag = try gpa.alloc(f32, r.n), .pot = try gpa.alloc(f32, r.n) };
        try walk3.downloadBytes(r.dev, r.vel, std.mem.sliceAsBytes(o.acc));
        try walk3.downloadBytes(r.dev, r.amag, std.mem.sliceAsBytes(o.amag));
        try walk3.downloadBytes(r.dev, r.pot, std.mem.sliceAsBytes(o.pot));
        return o;
    }
};

fn relErr(g: L.Vel3, ref: [3]f64) f64 {
    const d = [3]f64{ g.x - ref[0], g.y - ref[1], g.z - ref[2] };
    return @sqrt((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2]));
}

const ErrSummary = struct { rms: f64, p99: f64, max: f64 };

fn summarise(errs: []f64) ErrSummary {
    var sum2: f64 = 0;
    for (errs) |e| sum2 += e * e;
    std.mem.sort(f64, errs, {}, std.sort.asc(f64));
    return .{ .rms = @sqrt(sum2 / @as(f64, @floatFromInt(errs.len))), .p99 = errs[errs.len * 99 / 100], .max = errs[errs.len - 1] };
}

/// The ref3 walk the GPU walk of `mode` follows.
fn refWalk(gpa: std.mem.Allocator, tree: ref3.Tree, mode: walk3.Mode, eps: f32) ![]ref3.Accel {
    const out = try gpa.alloc(ref3.Accel, tree.pos.len);
    switch (mode) {
        .body => for (out, 0..) |*o, s| {
            o.* = tree.walk(tree.pos[s], @intCast(s), 1, eps, null);
        },
        .group => tree.walkGroups(walk3.group_bodies, 1, eps, out, null),
    }
    return out;
}

/// GPU forces at `eps` against f64 direct summation and against the ref3 walk of the same tree.
fn checkAccuracy(gpa: std.mem.Allocator, rig: *Rig, tree: ref3.Tree, cloud: Cloud, eps: f32) !Rig.Out {
    const n = cloud.pos.len;
    const out = try rig.forces(gpa, eps);
    errdefer out.deinit(gpa);

    // Original order; sorted body s is original body perm[s].
    const direct = try gpa.alloc(ref3.Accel, n);
    defer gpa.free(direct);
    ref3.directSum(cloud.pos, cloud.mass, cloud.box, 1, eps, direct);
    const errs = try gpa.alloc(f64, n);
    defer gpa.free(errs);
    for (errs, out.acc, tree.perm) |*e, a, o| e.* = relErr(a, direct[o].a);
    const vs_direct = summarise(errs);

    // Only f32 arithmetic separates the GPU from the ref3 walk.
    const refs = try refWalk(gpa, tree, rig.w.mode, eps);
    defer gpa.free(refs);
    var pot_err: f64 = 0;
    var amag_err: f64 = 0;
    for (errs, out.acc, out.amag, out.pot, refs) |*e, a, am, p, ref| {
        e.* = relErr(a, ref.a);
        pot_err = @max(pot_err, @abs(p - ref.pot) / @abs(ref.pot));
        const m = @sqrt(ref.a[0] * ref.a[0] + ref.a[1] * ref.a[1] + ref.a[2] * ref.a[2]);
        amag_err = @max(amag_err, @abs(am - m) / m);
    }
    const vs_ref = summarise(errs);
    std.debug.print("walk3 10k theta 0.6 {t} walk, eps {d}: vs direct rms {e:.3} p99 {e:.3} max {e:.3}; vs ref3 walk rms {e:.3} p99 {e:.3} max {e:.3}, pot max {e:.3}, |a| max {e:.3}\n", .{
        rig.w.mode, eps, vs_direct.rms, vs_direct.p99, vs_direct.max, vs_ref.rms, vs_ref.p99, vs_ref.max, pot_err, amag_err,
    });
    try testing.expect(vs_direct.rms <= 1.2e-3);
    try testing.expect(vs_direct.p99 <= 5e-3);
    try testing.expect(vs_ref.rms <= 1e-5);
    try testing.expect(vs_ref.p99 <= 2e-5);
    try testing.expect(pot_err <= 1e-5);
    try testing.expect(amag_err <= 1e-4);
    return out;
}

test "walk3: 10k Plummer at theta 0.6 matches direct sum and the ref3 walk, reruns are bit-identical" {
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = testing.allocator;
    const n = 10_000;
    const eps: f32 = 1e-4;
    const cloud = try plummerCloud(gpa, n, 42);
    defer cloud.deinit(gpa);
    const tree = try ref3.build(gpa, cloud.pos, cloud.mass, .{ .box = cloud.box, .theta = 0.6 });
    defer tree.deinit(gpa);
    var rig = try Rig.init(dev, tree);
    defer rig.deinit();

    rig.w.mode = .body;
    for ([_]f32{ 0.01, 0.05, eps }) |e| (try checkAccuracy(gpa, &rig, tree, cloud, e)).deinit(gpa);
    rig.w.mode = .group;
    for ([_]f32{ 0.01, 0.05 }) |e| (try checkAccuracy(gpa, &rig, tree, cloud, e)).deinit(gpa);
    const out = try checkAccuracy(gpa, &rig, tree, cloud, eps);
    defer out.deinit(gpa);

    // Reruns and other chunkings give the same bits; so do the per-body walk's workgroup sizes.
    for ([_]u32{ walk3.chunk_bodies, 999 }) |chunk| {
        rig.w.chunk = chunk;
        const again = try rig.forces(gpa, eps);
        defer again.deinit(gpa);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out.acc), std.mem.sliceAsBytes(again.acc));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out.amag), std.mem.sliceAsBytes(again.amag));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out.pot), std.mem.sliceAsBytes(again.pot));
    }
    // The group walk without the potential (another entry point) gives the same accelerations.
    {
        try rig.run(eps, 0, L.sim3_flag_store_accel);
        const acc = try gpa.alloc(L.Vel3, n);
        defer gpa.free(acc);
        try walk3.downloadBytes(dev, rig.vel, std.mem.sliceAsBytes(acc));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out.acc), std.mem.sliceAsBytes(acc));
    }
    rig.w.mode = .body;
    rig.w.chunk = walk3.chunk_bodies;
    const body = try rig.forces(gpa, eps);
    defer body.deinit(gpa);
    for (walk3.group_sizes) |gs| for ([_]u32{ walk3.chunk_bodies, 999 }) |chunk| {
        if (!rig.w.available(gs)) continue;
        rig.w.group_size = gs;
        rig.w.chunk = chunk;
        const again = try rig.forces(gpa, eps);
        defer again.deinit(gpa);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(body.acc), std.mem.sliceAsBytes(again.acc));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(body.amag), std.mem.sliceAsBytes(again.amag));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(body.pot), std.mem.sliceAsBytes(again.pot));
    };
    rig.w.mode = .group;
    rig.w.chunk = walk3.chunk_bodies;

    // Kick mode adds kick * a to the stored velocity.
    const v0 = try gpa.alloc(L.Vel3, n);
    defer gpa.free(v0);
    for (v0, 0..) |*v, i| {
        const f: f32 = @floatFromInt(i);
        v.* = .{ .x = f, .y = -f, .z = 0.5 };
    }
    try walk3.uploadBytes(dev, rig.vel, std.mem.sliceAsBytes(v0));
    const kick: f32 = 0.25;
    try rig.run(eps, kick, 0);
    const v1 = try gpa.alloc(L.Vel3, n);
    defer gpa.free(v1);
    try walk3.downloadBytes(dev, rig.vel, std.mem.sliceAsBytes(v1));
    for (v0, v1, out.acc) |a, b, g| {
        try testing.expectApproxEqAbs(a.x + kick * g.x, b.x, 1e-6 * (@abs(a.x) + 1));
        try testing.expectApproxEqAbs(a.y + kick * g.y, b.y, 1e-6 * (@abs(a.y) + 1));
        try testing.expectApproxEqAbs(a.z + kick * g.z, b.z, 1e-6 * (@abs(a.z) + 1));
    }
}

fn envSet(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

/// Best-of-`reps` wall time (ms) of one full kick at the rig's group size, after a warm-up.
fn timeWalk(rig: *Rig, eps: f32, reps: u32) !f64 {
    var best = std.math.inf(f64);
    for (0..reps + 1) |k| {
        const t0 = c.SDL_GetPerformanceCounter();
        try rig.run(eps, 0, 0);
        const ms = sim.msSince(t0);
        if (k > 0) best = @min(best, ms);
    }
    return best;
}

/// plummerCloud plus, for each entry of `runs`, that many bodies at one point: the corners of the
/// open domain, where escapers stick (k3/step.zig). Each run shares one 63-bit key, so it is one
/// leaf whatever its size.
fn bigLeafCloud(gpa: std.mem.Allocator, n: usize, runs: []const u32, seed: u64) !Cloud {
    var extra: usize = 0;
    for (runs) |k| extra += k;
    const base = try plummerCloud(gpa, n, seed);
    defer base.deinit(gpa);
    const pos = try gpa.alloc(ref3.Pos3, n + extra);
    errdefer gpa.free(pos);
    const mass = try gpa.alloc(f32, n + extra);
    @memcpy(pos[0..n], base.pos);
    @memcpy(mass[0..n], base.mass);
    var at = n;
    for (runs, 0..) |k, r| {
        const lo: u32 = 1 << 30;
        const hi: u32 = 3 * (1 << 30) - 1;
        const corner: ref3.Pos3 = .{ .x = if (r & 1 != 0) hi else lo, .y = if (r & 2 != 0) hi else lo, .z = if (r & 4 != 0) hi else lo };
        @memset(pos[at..][0..k], corner);
        @memset(mass[at..][0..k], base.mass[0]);
        at += k;
    }
    return .{ .pos = pos, .mass = mass, .box = base.box };
}

/// Group-walk forces against ref3.walkGroups, at the tolerance of checkAccuracy.
fn checkGroupRef(gpa: std.mem.Allocator, rig: *Rig, tree: ref3.Tree, eps: f32, label: []const u8) !void {
    const out = try rig.forces(gpa, eps);
    defer out.deinit(gpa);
    const refs = try refWalk(gpa, tree, .group, eps);
    defer gpa.free(refs);
    const errs = try gpa.alloc(f64, out.acc.len);
    defer gpa.free(errs);
    var pot_err: f64 = 0;
    for (errs, out.acc, out.pot, refs) |*e, a, p, ref| {
        e.* = relErr(a, ref.a);
        pot_err = @max(pot_err, @abs(p - ref.pot) / @abs(ref.pot));
    }
    const s = summarise(errs);
    std.debug.print("walk3 group walk, {s}: vs ref3 rms {e:.3} p99 {e:.3} max {e:.3}, pot max {e:.3}\n", .{ label, s.rms, s.p99, s.max, pot_err });
    try testing.expect(s.rms <= 1e-5);
    try testing.expect(s.p99 <= 2e-5);
    try testing.expect(pot_err <= 1e-5);
}

test "walk3: group walk with one-key leaves of 65 to 700 bodies matches ref3" {
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = testing.allocator;
    // 65 and 129 straddle block boundaries; 700 needs 11 blocks and 11 tiles per opening.
    const cloud = try bigLeafCloud(gpa, 10_000, &.{ 65, 129, 700, 40 }, 42);
    defer cloud.deinit(gpa);
    const tree = try ref3.build(gpa, cloud.pos, cloud.mass, .{ .box = cloud.box, .theta = 0.6 });
    defer tree.deinit(gpa);
    var big: u32 = 0;
    for (0..tree.leaves) |j| {
        if (ref3.nodeCount(tree.nodes[tree.leafNode(@intCast(j))]) > walk3.group_bodies) big += 1;
    }
    try testing.expectEqual(@as(u32, 3), big);
    var rig = try Rig.init(dev, tree);
    defer rig.deinit();
    try checkGroupRef(gpa, &rig, tree, 1e-4, "one-key leaves of 65, 129, 700");
    // The 700-body corner is 3 eps from nothing else at eps 0.05, but the runs see each other
    // through the leaf loop at any eps.
    try checkGroupRef(gpa, &rig, tree, 0.05, "same, eps 0.05");
}

test "walk3: group walk in one 2D dispatch matches ref3 and the chunked run" {
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = testing.allocator;
    // Rig passes no leaf bound, so a dispatch has 2n + 1 workgroups: n = 17000 is past 32768.
    const n = 17_000;
    const cloud = try plummerCloud(gpa, n, 7);
    defer cloud.deinit(gpa);
    const tree = try ref3.build(gpa, cloud.pos, cloud.mass, .{ .box = cloud.box, .theta = 0.6 });
    defer tree.deinit(gpa);
    var rig = try Rig.init(dev, tree);
    defer rig.deinit();
    // Group mode runs chunk / 8 workgroups per dispatch: 4999 (not a divisor of 34001) gives 7 dispatches of the 1D path.
    rig.w.chunk = 8 * 4999;
    const chunked = try rig.forces(gpa, 1e-4);
    defer chunked.deinit(gpa);
    rig.w.chunk = 8 * (2 * n + 1);
    try checkGroupRef(gpa, &rig, tree, 1e-4, "17k bodies, one dispatch of 34001 workgroups");
    const whole = try rig.forces(gpa, 1e-4);
    defer whole.deinit(gpa);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(chunked.acc), std.mem.sliceAsBytes(whole.acc));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(chunked.pot), std.mem.sliceAsBytes(whole.pot));
}

test "walk3: walk time with a one-key leaf of K bodies (WALK3_BIGLEAF=K,...)" {
    const list = envSet("WALK3_BIGLEAF") orelse return error.SkipZigTest;
    const n: u32 = if (envSet("WALK3_BIGLEAF_N")) |s| try std.fmt.parseInt(u32, s, 10) else 1_000_000;
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = std.heap.smp_allocator;
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |tok| {
        const k = try std.fmt.parseInt(u32, tok, 10);
        const cloud = try bigLeafCloud(gpa, n, if (k == 0) &.{} else &.{k}, 42);
        defer cloud.deinit(gpa);
        const tree = try ref3.build(gpa, cloud.pos, cloud.mass, .{ .box = cloud.box, .theta = 0.6 });
        defer tree.deinit(gpa);
        var rig = try Rig.init(dev, tree);
        defer rig.deinit();
        rig.w.mode = .group;
        const gms = try timeWalk(&rig, 0.01, 3);
        rig.w.mode = .body;
        const bms = try timeWalk(&rig, 0.01, 3);
        std.debug.print("bigleaf: {d} Plummer + one leaf of {d}: group walk {d:.2} ms, per-body walk {d:.2} ms (min of 3)\n", .{ n, k, gms, bms });
    }
}

test "walk3: two tight clumps 0.5 to 40 softening lengths apart match direct sum" {
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = testing.allocator;
    // ref3's clump test geometry: 2 x 400 unit masses in cubes of side 0.2 eps.
    const eps = 1e-4;
    const per = 400;
    for ([_]f64{ 0.5, 1, 3, 4, 10, 40 }) |sep| {
        var pos: [2 * per]ref3.Pos3 = undefined;
        var mass: [2 * per]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(5);
        const r = prng.random();
        for (&pos, &mass, 0..) |*p, *m, i| {
            const cx: f64 = if (i < per) 0.3 else 0.3 + sep * eps;
            const q = struct {
                fn f(cc: f64, j: f64) u32 {
                    return @intFromFloat((cc + (j - 0.5) * 2e-5) * 4294967296.0);
                }
            }.f;
            p.* = .{ .x = q(cx, r.float(f64)), .y = q(0.5, r.float(f64)), .z = q(0.5, r.float(f64)) };
            m.* = 1;
        }
        const tree = try ref3.build(gpa, &pos, &mass, .{ .box = 1, .theta = 0.6 });
        defer tree.deinit(gpa);
        var rig = try Rig.init(dev, tree);
        defer rig.deinit();
        for ([_]walk3.Mode{ .body, .group }) |mode| {
            rig.w.mode = mode;
            const out = try rig.forces(gpa, eps);
            defer out.deinit(gpa);
            var worst: f64 = 0;
            for (out.acc, tree.perm) |a, o| worst = @max(worst, relErr(a, ref3.directAt(&pos, &mass, 1, pos[o], o, 1, eps).a));
            std.debug.print("walk3 clumps {d} eps apart, {t} walk: max rel error vs direct {e:.2}\n", .{ sep, mode, worst });
            try testing.expect(worst < 1e-3);
        }
    }
}

test "walk3: auto group size clamps to the sizes the device accepted" {
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    var w = try walk3.Walk3.init(dev);
    defer w.deinit();
    // A copy with sizes knocked out, as a device with smaller limits would leave it (not released).
    var v = w;
    try testing.expectEqual(@as(u32, 256), v.autoGroupSize(1000));
    v.pipes[4] = null;
    try testing.expectEqual(@as(u32, 512), v.autoGroupSize(1 << 20));
    v.pipes[3] = null;
    v.pipes[2] = null;
    try testing.expectEqual(@as(u32, 128), v.autoGroupSize(1000));
    v.pipes[0] = null;
    v.pipes[1] = null;
    v.pipes[2] = w.pipes[2];
    try testing.expectEqual(@as(u32, 256), v.autoGroupSize(1 << 20));
    v.pipes[2] = null;
    v.pipes[4] = w.pipes[4];
    try testing.expectEqual(@as(u32, 1024), v.autoGroupSize(1000));
}

test "walk3: timing table (WALK3_BENCH=sizes)" {
    const list = envSet("WALK3_BENCH") orelse return error.SkipZigTest;
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = std.heap.smp_allocator;
    // The design table's softening (scale radius 1); WALK3_EPS overrides it to show the 40-eps guard's cost.
    const eps: f32 = if (envSet("WALK3_EPS")) |s| try std.fmt.parseFloat(f32, s) else 1e-4;
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |tok| {
        const n = try std.fmt.parseInt(u32, tok, 10);
        const cloud = try plummerCloud(gpa, n, 42);
        defer cloud.deinit(gpa);
        const tb = c.SDL_GetPerformanceCounter();
        const tree = try ref3.build(gpa, cloud.pos, cloud.mass, .{ .box = cloud.box, .theta = 0.6 });
        defer tree.deinit(gpa);
        const build_ms = sim.msSince(tb);
        var rig = try Rig.init(dev, tree);
        defer rig.deinit();
        rig.w.mode = .body;

        // Per-body work from the f64 walk on a sample (its decisions match the GPU's).
        var st: ref3.Stats = .{};
        const samples = 2000;
        var prng = std.Random.DefaultPrng.init(5);
        var worst: f64 = 0;
        const out = try rig.forces(gpa, eps);
        defer out.deinit(gpa);
        for (0..samples) |_| {
            const s = prng.random().uintLessThan(u32, n);
            const ref = tree.walk(tree.pos[s], s, 1, eps, &st);
            worst = @max(worst, relErr(out.acc[s], ref.a));
        }
        // GPU against f64 direct sum on a smaller sample (each target is O(N)).
        var derrs: [400]f64 = undefined;
        for (&derrs) |*e| {
            const s = prng.random().uintLessThan(u32, n);
            const o = tree.perm[s];
            e.* = relErr(out.acc[s], ref3.directAt(cloud.pos, cloud.mass, cloud.box, cloud.pos[o], o, 1, eps).a);
        }
        const de = summarise(&derrs);
        std.debug.print("  eps {d}: GPU vs direct (400 bodies) rms {e:.2} p99 {e:.2}\n", .{ eps, de.rms, de.p99 });
        const fs: f64 = samples;
        const visits = @as(f64, @floatFromInt(st.visits)) / fs;
        const inter = @as(f64, @floatFromInt(st.cells + st.pairs)) / fs;
        std.debug.print("n={d}: CPU build {d:.0} ms, nodes/N {d:.3}; per body visits {d:.0} cells {d:.0} pairs {d:.0}; max rel diff vs ref3 walk (sample) {e:.2}\n", .{
            n, build_ms, @as(f64, @floatFromInt(tree.nodes.len)) / @as(f64, @floatFromInt(n)), visits, @as(f64, @floatFromInt(st.cells)) / fs, @as(f64, @floatFromInt(st.pairs)) / fs, worst,
        });
        for (walk3.group_sizes) |gs| {
            if (!rig.w.available(gs)) continue;
            rig.w.group_size = gs;
            const ms = try timeWalk(&rig, eps, 5);
            const nf: f64 = @floatFromInt(n);
            std.debug.print("  group {d:>3}: {d:>9.2} ms (min of 5)  {d:.2} G node visits/s  {d:.2} G interactions/s\n", .{
                gs, ms, nf * visits / ms * 1e-6, nf * inter / ms * 1e-6,
            });
        }
        rig.w.mode = .group;
        const gms = try timeWalk(&rig, eps, 5);
        std.debug.print("  group walk ({d} bodies per group): {d:>9.2} ms (min of 5)\n", .{ walk3.group_bodies, gms });
        rig.w.mode = .body;
        // One unchunked dispatch of more than 32768 groups exercises the 2D group index.
        if (n > 32768 * 64 and rig.w.available(64)) {
            rig.w.group_size = 64;
            rig.w.chunk = n;
            const whole = try rig.forces(gpa, eps);
            defer whole.deinit(gpa);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out.acc), std.mem.sliceAsBytes(whole.acc));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out.pot), std.mem.sliceAsBytes(whole.pot));
            std.debug.print("  2D dispatch ({d} groups of 64, one submit): bit-identical to the chunked run\n", .{(n + 63) / 64});
            rig.w.chunk = walk3.chunk_bodies;
        }
    }
}

test "walk3: 100k Plummer energy over 200 ticks with a CPU tree per tick (WALK3_ENERGY=1)" {
    _ = envSet("WALK3_ENERGY") orelse return error.SkipZigTest;
    const n: u32 = if (envSet("WALK3_ENERGY_N")) |s| try std.fmt.parseInt(u32, s, 10) else 100_000;
    const ticks: u32 = if (envSet("WALK3_ENERGY_TICKS")) |s| try std.fmt.parseInt(u32, s, 10) else 200;
    const eps: f32 = if (envSet("WALK3_ENERGY_EPS")) |s| try std.fmt.parseFloat(f32, s) else 0.01;
    try testing.expect(@abs(try energyRun(n, ticks, eps)) <= 1e-5);
}

test "walk3: 10k Plummer energy over 50 ticks with a CPU tree per tick" {
    // Measured: tree 6.8e-6; direct sum on the same bodies (`zig build sim -- --dim 3 --n 10000
    // --ticks 50`) -1.1e-5, i.e. leapfrog truncation dominates. 5e-5 is 4x the integrator error and
    // 7x the tree run.
    const de = try energyRun(10_000, 50, 0.01);
    try testing.expect(@abs(de) <= 5e-5);
}

/// dE/E0 of a Plummer sphere (the sim.s seed 1, margin 4, dt 0.01, theta 0.6) integrated with a
/// kick-drift-kick leapfrog, the tree rebuilt on the CPU by ref3 every tick.
fn energyRun(n: u32, ticks: u32, eps: f32) !f64 {
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = std.heap.smp_allocator;
    const dt: f32 = 0.01;
    const theta = 0.6;
    // Same bodies and box as `zig build sim -- --dim 3 --n N --ticks K`, the direct-sum baseline.
    var prng = std.Random.DefaultPrng.init(1);
    const bodies = try ic3.plummer(gpa, prng.random(), n, .{});
    defer gpa.free(bodies);
    const box_size = ic3.fitBox(bodies, 4).size;
    const pos = try gpa.alloc(ref3.Pos3, n);
    defer gpa.free(pos);
    const vel = try gpa.alloc(L.Vel3, n);
    defer gpa.free(vel);
    const mass = try gpa.alloc(f32, n);
    defer gpa.free(mass);
    const quanta = struct {
        fn f(x: f64, size: f64) u32 {
            const q = std.math.ldexp(x / size + 0.5, 32);
            return @intFromFloat(std.math.clamp(@round(q), 0x1p30, 3 * 0x1p30 - 1));
        }
    }.f;
    for (bodies, pos, vel, mass) |b, *p, *v, *m| {
        p.* = .{ .x = quanta(b.x, box_size), .y = quanta(b.y, box_size), .z = quanta(b.z, box_size) };
        v.* = .{ .x = @floatCast(b.vx), .y = @floatCast(b.vy), .z = @floatCast(b.vz) };
        m.* = @floatCast(b.m);
    }
    const sorted_vel = try gpa.alloc(L.Vel3, n);
    defer gpa.free(sorted_vel);
    const sorted_pot = try gpa.alloc(f32, n);
    defer gpa.free(sorted_pot);

    var w = try walk3.Walk3.init(dev);
    defer w.deinit();
    var gt = try walk3.GpuTree.init(dev, n, n / 4);
    defer gt.deinit();
    const vbuf = try walk3.makeBuffer(dev, @as(u64, n) * 12);
    defer c.SDL_ReleaseGPUBuffer(dev, vbuf);
    const abuf = try walk3.makeBuffer(dev, @as(u64, n) * 4);
    defer c.SDL_ReleaseGPUBuffer(dev, abuf);
    const pbuf = try walk3.makeBuffer(dev, @as(u64, n) * 4);
    defer c.SDL_ReleaseGPUBuffer(dev, pbuf);
    const box_scale: f32 = @floatCast(box_size / 0x1p32);
    const drift_q: f32 = @floatCast(@as(f64, dt) * 0x1p32 / box_size);

    const Energy = struct { k: f64, w: f64 };
    var e0: Energy = undefined;
    var walk_ms: f64 = 0;
    var build_ms: f64 = 0;
    // Kick-drift-kick; tick 0 is the opening half kick, the last tick ends with a half kick.
    var result: f64 = 0;
    for (0..ticks + 1) |t| {
        if (t > 0) for (pos, vel) |*p, v| {
            p.* = .{ .x = drift(p.x, v.x * drift_q), .y = drift(p.y, v.y * drift_q), .z = drift(p.z, v.z * drift_q) };
        };
        const tb = c.SDL_GetPerformanceCounter();
        const tree = try ref3.build(gpa, pos, mass, .{ .box = box_size, .theta = theta });
        defer tree.deinit(gpa);
        build_ms += sim.msSince(tb);
        try gt.upload(tree);
        for (sorted_vel, tree.perm) |*sv, o| sv.* = vel[o];
        try walk3.uploadBytes(dev, vbuf, std.mem.sliceAsBytes(sorted_vel));
        const edge = t == 0 or t == ticks;
        const k0: f64 = if (t == 0) kinetic(vel, mass) else 0;
        const cmd = c.SDL_AcquireGPUCommandBuffer(dev) orelse return error.GpuSubmit;
        const tw = c.SDL_GetPerformanceCounter();
        const last = try w.record(cmd, gt.bindings(vbuf, abuf, pbuf), .{
            .n = n,
            .g = 1,
            .eps = eps,
            .kick = if (edge) 0.5 * dt else dt,
            .box_scale = box_scale,
            .flags = if (edge) L.sim3_flag_potential else 0,
        });
        try walk3.submitWait(dev, last);
        walk_ms += sim.msSince(tw);
        try walk3.downloadBytes(dev, vbuf, std.mem.sliceAsBytes(sorted_vel));
        for (sorted_vel, tree.perm) |sv, o| vel[o] = sv;
        if (edge) {
            try walk3.downloadBytes(dev, pbuf, std.mem.sliceAsBytes(sorted_pot));
            var pe: f64 = 0;
            for (sorted_pot, tree.mass) |p, m| pe += 0.5 * @as(f64, m) * p;
            const k = if (t == 0) k0 else kinetic(vel, mass);
            if (t == 0) e0 = .{ .k = k, .w = pe } else {
                const e = k + pe;
                const ez = e0.k + e0.w;
                std.debug.print("walk3 energy: n={d} eps={d} dt={d} theta {d:.1}, {d} ticks: E0 {d:.6} E {d:.6} dE/E0 {e:.3}; 2K/|W| {d:.4} -> {d:.4}; CPU build {d:.1} ms/tick, GPU walk {d:.2} ms/tick\n", .{
                    n, eps, dt, theta, ticks, ez, e, (e - ez) / @abs(ez), 2 * e0.k / @abs(e0.w), 2 * k / @abs(pe), build_ms / @as(f64, @floatFromInt(ticks + 1)), walk_ms / @as(f64, @floatFromInt(ticks + 1)),
                });
                result = (e - ez) / @abs(ez);
            }
        }
    }
    return result;
}

fn kinetic(vel: []const L.Vel3, mass: []const f32) f64 {
    var k: f64 = 0;
    for (vel, mass) |v, m| k += 0.5 * @as(f64, m) * (@as(f64, v.x) * v.x + @as(f64, v.y) * v.y + @as(f64, v.z) * v.z);
    return k;
}

/// The open-domain drift of k3/step.zig: round to the nearest quantum, stick to the wall.
fn drift(p: u32, d: f32) u32 {
    const lo: u32 = 1 << 30;
    const hi: u32 = 3 * (1 << 30) - 1;
    const a = @min(@abs(d), 536870912.0);
    const m: u32 = @intFromFloat(@floor(a + 0.5));
    if (d < 0) return if (m > p - lo) lo else p - m;
    return if (m > hi - p) hi else p + m;
}

const sim3 = @import("sim3.zig");

/// Plummer bodies as `zig build sim -- --dim 3 --method tree --bench` makes them, sorted and with a
/// GPU tree built by one force evaluation.
fn benchSim(dev: *c.SDL_GPUDevice, gpa: std.mem.Allocator, n: u32) !sim3.Sim3 {
    var prng = std.Random.DefaultPrng.init(1);
    const bodies = try ic3.plummer(gpa, prng.random(), n, .{});
    defer gpa.free(bodies);
    var s = try sim3.Sim3.init(dev, .{ .n = n, .eps = 0.01, .dt = 0.01, .box = ic3.fitBox(bodies, 4), .method = .tree, .theta = 0.6 });
    errdefer s.deinit();
    try s.upload(bodies);
    const acc = try gpa.alloc(L.Vel3, n);
    defer gpa.free(acc);
    try s.accelerations(acc);
    return s;
}

fn simBindings(s: *sim3.Sim3) walk3.Bindings {
    const t = &s.tree.?;
    return .{ .pos = s.pos, .mass = s.mass, .nodes = t.nodes, .quads = t.quads, .status = t.statusBuffer(), .vel = s.vel, .amag = s.amag, .pot = s.pot };
}

fn simKick(s: *sim3.Sim3) walk3.Kick {
    return .{ .n = s.cfg.n, .g = s.cfg.g, .eps = s.cfg.eps, .kick = s.cfg.dt, .box_scale = @floatCast(s.cfg.box.size / 0x1p32), .leaves_max = (s.tree.?.node_cap + 1) / 2 };
}

fn timeSimWalk(s: *sim3.Sim3, w: *walk3.Walk3, flags: u32, reps: u32) !f64 {
    var best = std.math.inf(f64);
    var k = simKick(s);
    k.flags = flags;
    for (0..reps + 1) |r| {
        const cmd = c.SDL_AcquireGPUCommandBuffer(s.dev) orelse return error.GpuSubmit;
        const t0 = c.SDL_GetPerformanceCounter();
        const last = try w.record(cmd, simBindings(s), k);
        try walk3.submitWait(s.dev, last);
        if (r > 0) best = @min(best, sim.msSince(t0));
    }
    return best;
}

test "walk3 (tree3 step): profile on GPU-built trees (WALK3_PROFILE=sizes)" {
    // WALK3_PROFILE_ONLY=a,b limits the timed entry points to those named.
    const list = envSet("WALK3_PROFILE") orelse return error.SkipZigTest;
    const only = envSet("WALK3_PROFILE_ONLY");
    const dev = try device();
    defer c.SDL_DestroyGPUDevice(dev);
    const gpa = std.heap.smp_allocator;
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |tok| {
        const n = try std.fmt.parseInt(u32, tok, 10);
        var s = try benchSim(dev, gpa, n);
        defer s.deinit();
        const st = try s.tree.?.readStatus();
        std.debug.print("n={d}: {d} nodes, depth {d}\n", .{ n, st.nodes, st.max_depth });
        const out = try gpa.alloc(L.Vel3, n);
        defer gpa.free(out);
        const Entry = struct { name: [*:0]const u8, gs: u32, mode: walk3.Mode };
        const stat_entries = [_]Entry{ .{ .name = "walkStats", .gs = 1024, .mode = .body }, .{ .name = "walkGroupStats64", .gs = 64, .mode = .group } };
        for (stat_entries) |e| {
            if (only) |o| if (!listHas(o, std.mem.span(e.name))) continue;
            var w = try walk3.Walk3.initEntry(dev, e.name, e.gs, e.mode);
            defer w.deinit();
            _ = try timeSimWalk(&s, &w, 0, 0);
            try walk3.downloadBytes(dev, s.vel, std.mem.sliceAsBytes(out));
            var sum: [3]f64 = @splat(0);
            // A wave of 32 per-body walks costs about its longest walk.
            var wave_max: f64 = 0;
            var maxp: f32 = 0;
            var g: usize = 0;
            while (g < n) : (g += 32) {
                var m: f32 = 0;
                for (out[g..@min(g + 32, n)]) |v| {
                    sum[0] += v.x;
                    sum[1] += v.y;
                    sum[2] += v.z;
                    m = @max(m, v.x);
                    maxp = @max(maxp, v.z);
                }
                wave_max += m * @as(f64, @floatFromInt(@min(32, n - g)));
            }
            const nf: f64 = @floatFromInt(n);
            std.debug.print("  {s}: per body visits {d:.0} cells {d:.0} pairs {d:.0} (max pairs {d:.0}); longest walk per 32 bodies {d:.0}\n", .{ e.name, sum[0] / nf, sum[1] / nf, sum[2] / nf, maxp, wave_max / nf });
        }
        const entries = [_]Entry{
            .{ .name = "walk1024", .gs = 1024, .mode = .body },           .{ .name = "walkNoLeafMem", .gs = 1024, .mode = .body },            .{ .name = "walkNoLeaf", .gs = 1024, .mode = .body },
            .{ .name = "walkGroup64", .gs = 64, .mode = .group },         .{ .name = "walkGroupNoLeafMem64", .gs = 64, .mode = .group },      .{ .name = "walkGroupNoLeaf64", .gs = 64, .mode = .group },
            .{ .name = "walkGroupNoCell64", .gs = 64, .mode = .group },   .{ .name = "walkGroupPot64", .gs = 64, .mode = .group },            .{ .name = "walkGroupBlocks64", .gs = 64, .mode = .group },
            .{ .name = "walkGroupPrefetch64", .gs = 64, .mode = .group }, .{ .name = "walkGroupBlocksPrefetch64", .gs = 64, .mode = .group },
        };
        for (entries) |e| {
            if (only) |o| if (!listHas(o, std.mem.span(e.name))) continue;
            var w = try walk3.Walk3.initEntry(dev, e.name, e.gs, e.mode);
            defer w.deinit();
            const ms = try timeSimWalk(&s, &w, 0, 3);
            std.debug.print("  {s}: {d:.2} ms (min of 3)\n", .{ e.name, ms });
        }
    }
}

// Shape of the group walk's groups on benchSim's bodies, and the f64 walk's work per group for
// other ways of cutting the sorted bodies into groups (WALK3_GROUPS=sizes).
test "walk3 (tree3 step): group shapes (WALK3_GROUPS=sizes)" {
    const list = envSet("WALK3_GROUPS") orelse return error.SkipZigTest;
    const gpa = std.heap.smp_allocator;
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |tok| {
        const n = try std.fmt.parseInt(u32, tok, 10);
        // Bodies and box of benchSim, tree built on the CPU (the same bytes as the GPU build).
        var prng = std.Random.DefaultPrng.init(1);
        const bodies = try ic3.plummer(gpa, prng.random(), n, .{});
        defer gpa.free(bodies);
        const box_size = ic3.fitBox(bodies, 4).size;
        const ipos = try gpa.alloc(ref3.Pos3, n);
        defer gpa.free(ipos);
        const imass = try gpa.alloc(f32, n);
        defer gpa.free(imass);
        for (bodies, ipos, imass) |bd, *p, *m| {
            const q = struct {
                fn f(x: f64, size: f64) u32 {
                    return @intFromFloat(std.math.clamp(@round(std.math.ldexp(x / size + 0.5, 32)), 0x1p30, 3 * 0x1p30 - 1));
                }
            }.f;
            p.* = .{ .x = q(bd.x, box_size), .y = q(bd.y, box_size), .z = q(bd.z, box_size) };
            m.* = @floatCast(bd.m);
        }
        const leaf_cap: u32 = if (envSet("WALK3_GROUPS_CAP")) |v| try std.fmt.parseInt(u32, v, 10) else 32;
        const tree = try ref3.build(gpa, ipos, imass, .{ .box = box_size, .theta = 0.6, .leaf_cap = leaf_cap });
        std.debug.print("leaf cap {d}: {d} nodes ({d:.3}/body)\n", .{ leaf_cap, tree.nodes.len, @as(f64, @floatFromInt(tree.nodes.len)) / @as(f64, @floatFromInt(n)) });
        defer tree.deinit(gpa);
        const nodes = tree.nodes;
        const pos = tree.pos;
        const eps: f64 = 0.01;

        // ref3.walkGroups' ranges for node caps 64, 32 and 16, each also greedily merged into
        // consecutive runs of at most 64 bodies, and fixed blocks of 64.
        var all: std.ArrayList([2]u32) = .empty;
        defer all.deinit(gpa);
        const Cut = struct { name: []const u8, lo: usize, hi: usize };
        var cuts: [7]Cut = undefined;
        var nc: usize = 0;
        for ([_]u32{ 64, 32, 16 }) |cap| {
            const lo = all.items.len;
            try groupRanges(gpa, nodes, cap, &all);
            const mid = all.items.len;
            if (cap == 64) {
                var hist: [9]u32 = @splat(0);
                for (all.items[lo..mid]) |r| hist[@min((r[1] - r[0] - 1) / 8, 8)] += 1;
                std.debug.print("n={d}: {d} groups, mean {d:.1} bodies; by size 1-8..57-64,>64: {any}\n", .{ n, mid - lo, @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(mid - lo)), hist });
            }
            for (lo..mid) |k| {
                const r = all.items[k];
                const last = &all.items[all.items.len - 1];
                if (all.items.len > mid and r[1] - last[0] <= 64) last[1] = r[1] else try all.append(gpa, r);
            }
            cuts[nc] = .{ .name = switch (cap) {
                64 => "nodes<=64",
                32 => "nodes<=32",
                else => "nodes<=16",
            }, .lo = lo, .hi = mid };
            cuts[nc + 1] = .{ .name = switch (cap) {
                64 => "nodes<=64 merged to 64",
                32 => "nodes<=32 merged to 64",
                else => "nodes<=16 merged to 64",
            }, .lo = mid, .hi = all.items.len };
            nc += 2;
        }
        const blo = all.items.len;
        var b: u32 = 0;
        while (b < n) : (b += 64) try all.append(gpa, .{ b, @min(b + 64, n) });
        cuts[nc] = .{ .name = "blocks of 64", .lo = blo, .hi = all.items.len };

        for (cuts) |cut_| {
            const cut = struct { name: []const u8, r: []const [2]u32 }{ .name = cut_.name, .r = all.items[cut_.lo..cut_.hi] };
            // About 4000 sampled groups, one walkBox per group (decisions are the group's).
            const step = @max(cut.r.len / 4000, 1);
            var sv: f64 = 0;
            var sc: f64 = 0;
            var sp: f64 = 0;
            var halves: f64 = 0;
            var k: usize = 0;
            var cnt: f64 = 0;
            while (k < cut.r.len) : (k += step) {
                const r = cut.r[k];
                var lo = pos[r[0]];
                var hi = lo;
                for (pos[r[0]..r[1]]) |p| {
                    lo = .{ .x = @min(lo.x, p.x), .y = @min(lo.y, p.y), .z = @min(lo.z, p.z) };
                    hi = .{ .x = @max(hi.x, p.x), .y = @max(hi.y, p.y), .z = @max(hi.z, p.z) };
                }
                var stt: ref3.Stats = .{};
                _ = tree.walkBox(pos[r[0]], null, lo, hi, 1, eps, &stt);
                sv += @floatFromInt(stt.visits);
                sc += @floatFromInt(stt.cells);
                sp += @floatFromInt(stt.pairs);
                halves += @floatFromInt((r[1] - r[0] + 31) / 32);
                cnt += 1;
            }
            const g: f64 = @floatFromInt(cut.r.len);
            const nf: f64 = @floatFromInt(n);
            std.debug.print("  {s}: {d} groups; per group visits {d:.0} cells {d:.0} leaf bodies {d:.0}; per body (lane work / n): visits {d:.0} cells {d:.0} pairs {d:.0}; wave32 halves per group {d:.2}\n", .{
                cut.name, cut.r.len, sv / cnt, sc / cnt, sp / cnt, g * sv / cnt * 64 / nf, g * sc / cnt * 64 / nf, g * sp / cnt * 64 / nf, halves / cnt,
            });
        }

        // Blocks of 64 and nodes<=64 groups, the opening test against k sub-boxes of 64/k
        // consecutive bodies (a node is accepted only if every sub-box accepts it).
        for ([_][]const u8{ "nodes<=64", "blocks of 64" }, [_]usize{ 0, 6 }) |name, ci| {
            const rs = all.items[cuts[ci].lo..cuts[ci].hi];
            for ([_]u32{ 2, 4, 8 }) |kb| {
                const step = @max(rs.len / 4000, 1);
                var sv: f64 = 0;
                var sc: f64 = 0;
                var sp: f64 = 0;
                var cnt: f64 = 0;
                var k: usize = 0;
                while (k < rs.len) : (k += step) {
                    const r = rs[k];
                    var los: [8]ref3.Pos3 = undefined;
                    var his: [8]ref3.Pos3 = undefined;
                    var nb: usize = 0;
                    var s0 = r[0];
                    const sub = 64 / kb;
                    while (s0 < r[1]) : (s0 += sub) {
                        const e = @min(s0 + sub, r[1]);
                        var lo = pos[s0];
                        var hi = lo;
                        for (pos[s0..e]) |p| {
                            lo = .{ .x = @min(lo.x, p.x), .y = @min(lo.y, p.y), .z = @min(lo.z, p.z) };
                            hi = .{ .x = @max(hi.x, p.x), .y = @max(hi.y, p.y), .z = @max(hi.z, p.z) };
                        }
                        los[nb] = lo;
                        his[nb] = hi;
                        nb += 1;
                    }
                    var idx: u32 = 0;
                    while (idx != ref3.end) {
                        const nd = nodes[idx];
                        sv += 1;
                        var d2: f64 = std.math.inf(f64);
                        for (los[0..nb], his[0..nb]) |lo, hi| d2 = @min(d2, ref3.boxDist2(lo, hi, nd.com, tree.box));
                        if (d2 > nd.open_r2 and d2 > 9 * eps * eps) {
                            sc += 1;
                            idx = nd.skip;
                        } else if (ref3.isLeaf(nd)) {
                            sp += @floatFromInt(ref3.nodeCount(nd));
                            idx = nd.skip;
                        } else idx = nd.child;
                    }
                    cnt += 1;
                }
                const g: f64 = @floatFromInt(rs.len);
                const nf: f64 = @floatFromInt(n);
                std.debug.print("  {s}, {d} sub-boxes: per group visits {d:.0} cells {d:.0} leaf bodies {d:.0}; per body (lane work / n): visits {d:.0} cells {d:.0} pairs {d:.0}\n", .{
                    name, kb, sv / cnt, sc / cnt, sp / cnt, g * sv / cnt * 64 / nf, g * sc / cnt * 64 / nf, g * sp / cnt * 64 / nf,
                });
            }
        }
    }
}

/// Appends ref3.walkGroups' body ranges for groups of at most `cap` bodies.
fn groupRanges(gpa: std.mem.Allocator, nodes: []const ref3.Node, cap: u32, out: *std.ArrayList([2]u32)) !void {
    var idx: u32 = 0;
    while (idx != ref3.end) {
        const gn = nodes[idx];
        if (!ref3.isLeaf(gn) and ref3.nodeCount(gn) > cap) {
            idx = gn.child;
            continue;
        }
        var ln = gn;
        while (!ref3.isLeaf(ln)) ln = nodes[ln.child];
        const first = ln.child & ~ref3.leaf_flag;
        const stop = first + ref3.nodeCount(gn);
        idx = gn.skip;
        var b = first;
        while (b < stop) {
            const e = if (stop - first > cap) @min((b / cap + 1) * cap, stop) else stop;
            try out.append(gpa, .{ b, e });
            b = e;
        }
    }
}

fn listHas(list: []const u8, name: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |t| if (std.mem.eql(u8, t, name)) return true;
    return false;
}
