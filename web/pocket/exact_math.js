/** The f64 exp, sin, cos and rope powers of Zig 0.17's compiler_rt, in plain IEEE doubles (from musl, MIT). */

const INV_LN2 = 1.4426950408889634
const LN2_HI = 0.6931471803691238
const LN2_LO = 1.9082149292705877e-10
const EXP_POLY = [
  0.16666666666666602, -0.0027777777777015593, 6.613756321437934e-5, -1.6533902205465252e-6, 4.1381367970572385e-8,
]

const PIO4 = 0.7853981633974483
const INV_PIO2 = 0.6366197723675814
const PIO2_1 = 1.5707963267341256
const PIO2_1T = 6.077100506506192e-11
const PIO2_2 = 6.077100506303966e-11
const PIO2_2T = 2.0222662487959506e-21
const PIO2_3 = 2.0222662487111665e-21
const PIO2_3T = 8.4784276603689e-32
const TO_INT = 6755399441055744

/** ln(base) as compiler_rt's table path rounds it, for each rope base this page accepts. */
const LOG_OF_BASE = new Map([
  [10000, 9.210340371976184],
  [100000, 11.512925464970229],
  [500000, 13.122363377404328],
  [1000000, 13.815510557964274],
])

const scratch = new DataView(new ArrayBuffer(8))

/** The top 32 bits of a double. */
export function highWord(x) {
  scratch.setFloat64(0, x)
  return scratch.getUint32(0)
}

function powerOfTwo(n) {
  scratch.setUint32(0, (n + 1023) << 20)
  scratch.setUint32(4, 0)
  return scratch.getFloat64(0)
}

/** x * 2^n for x near 1, rounded once, as std.math.scalbn does. */
export function scalbn(x, n) {
  if (n > 1023) return x * powerOfTwo(1023) * powerOfTwo(n - 1023)
  if (n >= -1021) return x * powerOfTwo(n)
  return x * powerOfTwo(-600) * powerOfTwo(n + 600)
}

export function exp(x) {
  const high = highWord(x) & 0x7fffffff
  if (Number.isNaN(x)) return x
  if (x > 709.782712893384) return Infinity
  if (x < -745.1332191019411) return 0
  let k = 0
  let hi = x
  let lo = 0
  if (high > 0x3fd62e42) {
    if (high > 0x3ff0a2b2) k = Math.trunc(INV_LN2 * x + (x < 0 ? -0.5 : 0.5))
    else k = x < 0 ? -1 : 1
    hi = x - k * LN2_HI
    lo = k * LN2_LO
  } else if (high <= 0x3e300000) {
    return 1 + x
  }
  const r = hi - lo
  const rr = r * r
  const [p1, p2, p3, p4, p5] = EXP_POLY
  const c = r - rr * (p1 + rr * (p2 + rr * (p3 + rr * (p4 + rr * p5))))
  const y = 1 + ((r * c) / (2 - c) - lo + hi)
  return k === 0 ? y : scalbn(y, k)
}

function kernelCos(x, y) {
  const z = x * x
  const zs = z * z
  const r = z * (0.0416666666666666 + z * (-0.001388888888887411 + z * 2.480158728947673e-5)) +
    zs * zs * (-2.7557314351390663e-7 + z * (2.087572321298175e-9 + z * -1.1359647557788195e-11))
  const hz = 0.5 * z
  const w = 1 - hz
  return w + (1 - w - hz + (z * r - x * y))
}

function kernelSin(x, y, reduced) {
  const z = x * x
  const w = z * z
  const r = 0.00833333333332249 + z * (-0.0001984126982985795 + z * 2.7557313707070068e-6) +
    z * w * (-2.5050760253406863e-8 + z * 1.58969099521155e-10)
  const v = z * x
  if (!reduced) return x + v * (-0.16666666666666632 + z * r)
  return x - (z * (0.5 * y - v * r) - y - v * -0.16666666666666632)
}

function reduceMedium(x, high) {
  let f = x * INV_PIO2 + TO_INT - TO_INT
  let r = x - f * PIO2_1
  let w = f * PIO2_1T
  if (r - w < -PIO4 || r - w > PIO4) {
    f += r - w < 0 ? -1 : 1
    r = x - f * PIO2_1
    w = f * PIO2_1T
  }
  let y = r - w
  const top = high >>> 20
  if (top - ((highWord(y) >>> 20) & 0x7ff) > 16) {
    let t = r
    w = f * PIO2_2
    r = t - w
    w = f * PIO2_2T - (t - r - w)
    y = r - w
    if (top - ((highWord(y) >>> 20) & 0x7ff) > 49) {
      t = r
      w = f * PIO2_3
      r = t - w
      w = f * PIO2_3T - (t - r - w)
      y = r - w
    }
  }
  return [f, y, r - y - w]
}

/** x mod pi/2 as [quadrant, head, tail], for the non-negative angles below 2^20 * pi/2 that RoPE needs. */
function reduce(x, high) {
  let n = 0
  if (high <= 0x400f6a7a) {
    if ((high & 0xfffff) !== 0x921fb) n = high <= 0x4002d97c ? 1 : 2
  } else if (high <= 0x4015fdbc) {
    if (high !== 0x4012d97c) n = 3
  } else if (high <= 0x401c463b && high !== 0x401921fb) {
    n = 4
  }
  if (n === 0) return reduceMedium(x, high)
  const z = x - n * PIO2_1
  const y = z - n * PIO2_1T
  return [n, y, z - y - n * PIO2_1T]
}

/** [cos(x), sin(x)] for one RoPE angle. */
export function cosSin(x) {
  const high = highWord(x)
  if (high >= 0x413921fb) throw new RangeError(`RoPE angle ${x} is outside [0, 2^20 * pi/2)`)
  if (high <= 0x3fe921fb) {
    return [high < 0x3e46a09e ? 1 : kernelCos(x, 0), high < 0x3e500000 ? x : kernelSin(x, 0, false)]
  }
  const [n, y, tail] = reduce(x, high)
  const c = kernelCos(y, tail)
  const s = kernelSin(y, tail, true)
  return [[c, s], [-s, c], [-c, -s], [s, -c]][n & 3]
}

/** base^(-2i/dims) for each rotated pair, in the operation order of Zig's std.math.pow. */
export function ropeFrequencies(base, dims) {
  const log = LOG_OF_BASE.get(base)
  if (log === undefined) throw new RangeError(`rope.freq_base ${base} is not ${[...LOG_OF_BASE.keys()].join(', ')}`)
  const exponent = (highWord(base) >>> 20) - 1022
  const fraction = scalbn(base, -exponent)
  return Array.from({ length: dims / 2 }, (_, i) => {
    const y = (-2 * i) / dims
    if (y === 0) return 1
    if (y === -0.5) return 1 / Math.sqrt(base)
    if (-y <= 0.5) return 1 / exp(-y * log)
    return scalbn(1 / (exp((-y - 1) * log) * fraction), -exponent)
  })
}
