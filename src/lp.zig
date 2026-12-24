//! Tiny linear programming solver (dense simplex) for small decision problems.
//! Solves: maximize c^T x  subject to A x <= b, x >= 0.
//! Used for mixed-precision quantization planning under size/latency budgets.

const std = @import("std");

pub const SolveError = error{
    Infeasible,
    Unbounded,
    InvalidProblem,
    OutOfMemory,
};

pub const Result = struct {
    objective: f64,
    x: []f64,
    iterations: usize,
};

/// Solve maximize c^T x s.t. A*x <= b, x >= 0.
/// A is m x n row-major. b has length m. c has length n.
/// Returns x allocated from allocator.
pub fn maximize(allocator: std.mem.Allocator, a: []const f64, m: usize, n: usize, b: []const f64, c: []const f64) SolveError!Result {
    if (a.len != m * n or b.len != m or c.len != n) return error.InvalidProblem;
    // Tableau: (m+1) rows x (n+m+1) cols. Slack vars added.
    const cols = n + m + 1; // vars + slacks + rhs
    const rows = m + 1; // constraints + objective
    const tab = try allocator.alloc(f64, rows * cols);
    defer allocator.free(tab);
    @memset(tab, 0.0);

    for (0..m) |i| {
        if (b[i] < 0) {
            // Basic simplex here assumes b >= 0. For our use b is non-negative.
            return error.Infeasible;
        }
        for (0..n) |j| tab[i * cols + j] = a[i * n + j];
        tab[i * cols + n + i] = 1.0; // slack
        tab[i * cols + cols - 1] = b[i];
    }
    // objective row: maximize c^T x => store -c in bottom row
    for (0..n) |j| tab[m * cols + j] = -c[j];

    var iters: usize = 0;
    const max_iters: usize = 10_000;
    while (iters < max_iters) : (iters += 1) {
        // entering column: most negative in objective row
        var entering: ?usize = null;
        var most_neg: f64 = -1e-12;
        for (0..cols - 1) |j| {
            const v = tab[m * cols + j];
            if (v < most_neg) {
                most_neg = v;
                entering = j;
            }
        }
        if (entering == null) break; // optimal
        const e = entering.?;

        // leaving row: min ratio b_i / a_ie, a_ie > 0
        var leaving: ?usize = null;
        var best_ratio: f64 = std.math.inf(f64);
        for (0..m) |i| {
            const aie = tab[i * cols + e];
            if (aie > 1e-12) {
                const ratio = tab[i * cols + cols - 1] / aie;
                if (ratio < best_ratio) {
                    best_ratio = ratio;
                    leaving = i;
                }
            }
        }
        if (leaving == null) return error.Unbounded;
        const l = leaving.?;

        // pivot
        const piv = tab[l * cols + e];
        for (0..cols) |j| tab[l * cols + j] /= piv;
        for (0..rows) |i| {
            if (i == l) continue;
            const factor = tab[i * cols + e];
            if (@abs(factor) < 1e-15) continue;
            for (0..cols) |j| {
                tab[i * cols + j] -= factor * tab[l * cols + j];
            }
        }
    }

    const x = try allocator.alloc(f64, n);
    @memset(x, 0.0);
    // read basic variables
    for (0..n) |j| {
        var basic_row: ?usize = null;
        var is_basic = true;
        var one_count: usize = 0;
        for (0..rows) |i| {
            const v = tab[i * cols + j];
            if (@abs(v - 1.0) <= 1e-9) {
                one_count += 1;
                basic_row = i;
            } else if (@abs(v) > 1e-9) {
                is_basic = false;
                break;
            }
        }
        if (is_basic and one_count == 1) {
            if (basic_row) |r| x[j] = @max(0.0, tab[r * cols + cols - 1]);
        }
    }

    return .{ .objective = tab[m * cols + cols - 1], .x = x, .iterations = iters };
}

test "simplex basic" {
    // max x + y s.t. x + 2y <= 4, 2x + y <= 4, x,y>=0 => 8/3
    const a = [_]f64{ 1, 2, 2, 1 };
    const b = [_]f64{ 4, 4 };
    const c = [_]f64{ 1, 1 };
    const res = try maximize(std.testing.allocator, &a, 2, 2, &b, &c);
    defer std.testing.allocator.free(res.x);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0 / 3.0), res.objective, 1e-6);
}
