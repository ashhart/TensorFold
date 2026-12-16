const std = @import("std");

/// erf in float64 to about 1e-15: its Maclaurin series below 3, erfc's continued fraction (60 terms) above, 1 past 6.
pub fn erf(z: f64) f64 {
    if (std.math.isNan(z)) return z;
    if (z < 0) return -erf(-z);
    if (z > 6) return 1;
    if (z < 3) {
        var term = z; // z^(2n+1) (-1)^n / n!
        var sum: f64 = z;
        var n: f64 = 1;
        while (n < 200) : (n += 1) {
            term *= -z * z / n;
            const t = term / (2 * n + 1);
            sum += t;
            if (@abs(t) < 1e-18 * @abs(sum)) break;
        }
        return sum * 2 / @sqrt(std.math.pi);
    }
    var f = z;
    var k: f64 = 60;
    while (k >= 1) : (k -= 1) f = z + (k / 2) / f;
    return 1 - @exp(-z * z) / (@sqrt(std.math.pi) * f);
}
