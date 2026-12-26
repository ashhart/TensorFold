;; The f64 kernels of one token step. Every sum adds in the order zig/src/native/gguf_cpu_forward.zig adds it.
(module
  (memory (export "memory") 1)

  (func $sqrt (export "sqrt") (param $x f64) (result f64) (f64.sqrt (local.get $x)))

  ;; exp(x) as Zig 0.17's compiler_rt rounds it (from musl, MIT).
  (func $exp (export "exp") (param $x f64) (result f64)
    (local $high i32) (local $k i32) (local $hi f64) (local $lo f64) (local $rr f64) (local $c f64)
    (local.set $high
      (i32.and (i32.wrap_i64 (i64.shr_u (i64.reinterpret_f64 (local.get $x)) (i64.const 32))) (i32.const 0x7fffffff)))
    (if (f64.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (if (f64.gt (local.get $x) (f64.const 709.782712893384)) (then (return (f64.const inf))))
    (if (f64.lt (local.get $x) (f64.const -745.1332191019411)) (then (return (f64.const 0))))
    (local.set $hi (local.get $x))
    (if (i32.gt_u (local.get $high) (i32.const 0x3fd62e42))
      (then
        (local.set $k
          (if (result i32) (i32.gt_u (local.get $high) (i32.const 0x3ff0a2b2))
            (then
              (i32.trunc_f64_s
                (f64.add
                  (f64.mul (f64.const 1.4426950408889634) (local.get $x))
                  (f64.copysign (f64.const 0.5) (local.get $x)))))
            (else (select (i32.const -1) (i32.const 1) (f64.lt (local.get $x) (f64.const 0))))))
        (local.set $hi
          (f64.sub (local.get $x) (f64.mul (f64.convert_i32_s (local.get $k)) (f64.const 0.6931471803691238))))
        (local.set $lo (f64.mul (f64.convert_i32_s (local.get $k)) (f64.const 1.9082149292705877e-10)))
        (local.set $x (f64.sub (local.get $hi) (local.get $lo))))
      (else
        (if (i32.le_u (local.get $high) (i32.const 0x3e300000))
          (then (return (f64.add (f64.const 1) (local.get $x)))))))
    (local.set $rr (f64.mul (local.get $x) (local.get $x)))
    (local.set $c
      (f64.sub (local.get $x)
        (f64.mul (local.get $rr)
          (f64.add (f64.const 0.16666666666666602)
            (f64.mul (local.get $rr)
              (f64.add (f64.const -0.0027777777777015593)
                (f64.mul (local.get $rr)
                  (f64.add (f64.const 6.613756321437934e-5)
                    (f64.mul (local.get $rr)
                      (f64.add (f64.const -1.6533902205465252e-6)
                        (f64.mul (local.get $rr) (f64.const 4.1381367970572385e-8))))))))))))
    (call $scale
      (f64.add (f64.const 1)
        (f64.add
          (f64.sub
            (f64.div (f64.mul (local.get $x) (local.get $c)) (f64.sub (f64.const 2) (local.get $c)))
            (local.get $lo))
          (local.get $hi)))
      (local.get $k)))

  ;; y * 2^k for y near 1, rounded once when the result is subnormal.
  (func $scale (param $y f64) (param $k i32) (result f64)
    (if (result f64) (i32.ge_s (local.get $k) (i32.const -1021))
      (then
        (f64.reinterpret_i64
          (i64.add
            (i64.reinterpret_f64 (local.get $y))
            (i64.shl (i64.extend_i32_s (local.get $k)) (i64.const 52)))))
      (else
        (f64.mul
          (f64.mul (local.get $y) (f64.reinterpret_i64 (i64.const 0x1a70000000000000)))
          (f64.reinterpret_i64
            (i64.shl (i64.extend_i32_s (i32.add (local.get $k) (i32.const 1623))) (i64.const 52)))))))

  ;; out[r] = f32(sum over c of w[r][c] * x[c])
  (func $project (export "project") (param $w i32) (param $rows i32) (param $cols i32) (param $x i32) (param $out i32)
    (local $at i32) (local $end i32) (local $sum f64)
    (local.set $end (i32.add (local.get $x) (i32.shl (local.get $cols) (i32.const 2))))
    (loop $row
      (local.set $sum (f64.const 0))
      (local.set $at (local.get $x))
      (loop $col
        (local.set $sum
          (f64.add (local.get $sum)
            (f64.mul (f64.promote_f32 (f32.load (local.get $w))) (f64.promote_f32 (f32.load (local.get $at))))))
        (local.set $w (i32.add (local.get $w) (i32.const 4)))
        (local.set $at (i32.add (local.get $at) (i32.const 4)))
        (br_if $col (i32.lt_u (local.get $at) (local.get $end))))
      (f32.store (local.get $out) (f32.demote_f64 (local.get $sum)))
      (local.set $out (i32.add (local.get $out) (i32.const 4)))
      (local.set $rows (i32.sub (local.get $rows) (i32.const 1)))
      (br_if $row (local.get $rows))))

  ;; out[r] = f32(sum over groups of scale * sum(x * code) + bias * sum(x)), with a byte for each code
  (func $affine (export "affine") (param $codes i32) (param $scale i32) (param $bias i32) (param $span i32)
    (param $rows i32) (param $cols i32) (param $x i32) (param $out i32)
    (local $at i32) (local $end i32) (local $stop i32)
    (local $v f64) (local $coded f64) (local $plain f64) (local $total f64)
    (local.set $end (i32.add (local.get $x) (i32.shl (local.get $cols) (i32.const 2))))
    (loop $row
      (local.set $total (f64.const 0))
      (local.set $at (local.get $x))
      (loop $group
        (local.set $coded (f64.const 0))
        (local.set $plain (f64.const 0))
        (local.set $stop (i32.add (local.get $at) (i32.shl (local.get $span) (i32.const 2))))
        (loop $value
          (local.set $v (f64.promote_f32 (f32.load (local.get $at))))
          (local.set $coded
            (f64.add (local.get $coded)
              (f64.mul (local.get $v) (f64.convert_i32_u (i32.load8_u (local.get $codes))))))
          (local.set $plain (f64.add (local.get $plain) (local.get $v)))
          (local.set $codes (i32.add (local.get $codes) (i32.const 1)))
          (local.set $at (i32.add (local.get $at) (i32.const 4)))
          (br_if $value (i32.lt_u (local.get $at) (local.get $stop))))
        (local.set $total
          (f64.add (local.get $total)
            (f64.add
              (f64.mul (f64.promote_f32 (f32.load (local.get $scale))) (local.get $coded))
              (f64.mul (f64.promote_f32 (f32.load (local.get $bias))) (local.get $plain)))))
        (local.set $scale (i32.add (local.get $scale) (i32.const 4)))
        (local.set $bias (i32.add (local.get $bias) (i32.const 4)))
        (br_if $group (i32.lt_u (local.get $at) (local.get $end))))
      (f32.store (local.get $out) (f32.demote_f64 (local.get $total)))
      (local.set $out (i32.add (local.get $out) (i32.const 4)))
      (local.set $rows (i32.sub (local.get $rows) (i32.const 1)))
      (br_if $row (local.get $rows))))

  ;; out[i] = f32(x[i] * inverse * w[i]) and returns inverse = 1 / sqrt(mean(x * x) + eps)
  (func $norm (export "norm") (param $x i32) (param $w i32) (param $n i32) (param $eps f64) (param $out i32)
    (result f64)
    (local $i i32) (local $bytes i32) (local $v f64) (local $sum f64) (local $inverse f64)
    (local.set $bytes (i32.shl (local.get $n) (i32.const 2)))
    (loop $square
      (local.set $v (f64.promote_f32 (f32.load (i32.add (local.get $x) (local.get $i)))))
      (local.set $sum (f64.add (local.get $sum) (f64.mul (local.get $v) (local.get $v))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $square (i32.lt_u (local.get $i) (local.get $bytes))))
    (local.set $inverse
      (f64.div (f64.const 1)
        (f64.sqrt (f64.add (f64.div (local.get $sum) (f64.convert_i32_u (local.get $n))) (local.get $eps)))))
    (local.set $i (i32.const 0))
    (loop $apply
      (f32.store (i32.add (local.get $out) (local.get $i))
        (f32.demote_f64
          (f64.mul
            (f64.mul (f64.promote_f32 (f32.load (i32.add (local.get $x) (local.get $i)))) (local.get $inverse))
            (f64.promote_f32 (f32.load (i32.add (local.get $w) (local.get $i)))))))
      (local.set $i (i32.add (local.get $i) (i32.const 4)))
      (br_if $apply (i32.lt_u (local.get $i) (local.get $bytes))))
    (local.get $inverse))

  ;; to[i] = f32(to[i] + from[i])
  (func $add (export "add") (param $to i32) (param $from i32) (param $n i32)
    (loop $next
      (f32.store (local.get $to)
        (f32.demote_f64
          (f64.add (f64.promote_f32 (f32.load (local.get $to))) (f64.promote_f32 (f32.load (local.get $from))))))
      (local.set $to (i32.add (local.get $to) (i32.const 4)))
      (local.set $from (i32.add (local.get $from) (i32.const 4)))
      (local.set $n (i32.sub (local.get $n) (i32.const 1)))
      (br_if $next (local.get $n))))

  ;; Rotates the first `pairs` pairs of each head by the position's (cos, sin) table.
  (func $rope (export "rope") (param $v i32) (param $heads i32) (param $width i32) (param $pairs i32) (param $trig i32)
    (local $i i32) (local $at i32) (local $t i32) (local $a f64) (local $b f64) (local $c f64) (local $s f64)
    (loop $head
      (local.set $i (local.get $pairs))
      (local.set $at (local.get $v))
      (local.set $t (local.get $trig))
      (loop $pair
        (local.set $a (f64.promote_f32 (f32.load (local.get $at))))
        (local.set $b (f64.promote_f32 (f32.load offset=4 (local.get $at))))
        (local.set $c (f64.load (local.get $t)))
        (local.set $s (f64.load offset=8 (local.get $t)))
        (f32.store (local.get $at)
          (f32.demote_f64
            (f64.sub (f64.mul (local.get $a) (local.get $c)) (f64.mul (local.get $b) (local.get $s)))))
        (f32.store offset=4 (local.get $at)
          (f32.demote_f64
            (f64.add (f64.mul (local.get $a) (local.get $s)) (f64.mul (local.get $b) (local.get $c)))))
        (local.set $at (i32.add (local.get $at) (i32.const 8)))
        (local.set $t (i32.add (local.get $t) (i32.const 16)))
        (local.set $i (i32.sub (local.get $i) (i32.const 1)))
        (br_if $pair (local.get $i)))
      (local.set $v (i32.add (local.get $v) (i32.shl (local.get $width) (i32.const 2))))
      (local.set $heads (i32.sub (local.get $heads) (i32.const 1)))
      (br_if $head (local.get $heads))))

  ;; One head: p = softmax(q . k[t]) over `count` rows `stride` bytes apart, out[d] = f32(sum of p[t] * v[t][d]).
  (func $attend (export "attend") (param $q i32) (param $k i32) (param $v i32) (param $stride i32) (param $count i32)
    (param $width i32) (param $by f64) (param $scores i32) (param $out i32)
    (local $t i32) (local $d i32) (local $at i32) (local $row i32) (local $bytes i32)
    (local $sum f64) (local $max f64) (local $e f64)
    (local.set $bytes (i32.shl (local.get $width) (i32.const 2)))
    (local.set $max (f64.const -inf))
    (local.set $row (local.get $k))
    (local.set $at (local.get $scores))
    (local.set $t (local.get $count))
    (loop $score
      (local.set $sum (f64.const 0))
      (local.set $d (i32.const 0))
      (loop $dot
        (local.set $sum
          (f64.add (local.get $sum)
            (f64.mul
              (f64.promote_f32 (f32.load (i32.add (local.get $q) (local.get $d))))
              (f64.promote_f32 (f32.load (i32.add (local.get $row) (local.get $d)))))))
        (local.set $d (i32.add (local.get $d) (i32.const 4)))
        (br_if $dot (i32.lt_u (local.get $d) (local.get $bytes))))
      (local.set $e (f64.mul (local.get $sum) (local.get $by)))
      (f64.store (local.get $at) (local.get $e))
      (if (f64.gt (local.get $e) (local.get $max)) (then (local.set $max (local.get $e))))
      (local.set $row (i32.add (local.get $row) (local.get $stride)))
      (local.set $at (i32.add (local.get $at) (i32.const 8)))
      (local.set $t (i32.sub (local.get $t) (i32.const 1)))
      (br_if $score (local.get $t)))
    (local.set $sum (f64.const 0))
    (local.set $at (local.get $scores))
    (local.set $t (local.get $count))
    (loop $weight
      (local.set $e (call $exp (f64.sub (f64.load (local.get $at)) (local.get $max))))
      (f64.store (local.get $at) (local.get $e))
      (local.set $sum (f64.add (local.get $sum) (local.get $e)))
      (local.set $at (i32.add (local.get $at) (i32.const 8)))
      (local.set $t (i32.sub (local.get $t) (i32.const 1)))
      (br_if $weight (local.get $t)))
    (local.set $at (local.get $scores))
    (local.set $t (local.get $count))
    (loop $share
      (f64.store (local.get $at) (f64.div (f64.load (local.get $at)) (local.get $sum)))
      (local.set $at (i32.add (local.get $at) (i32.const 8)))
      (local.set $t (i32.sub (local.get $t) (i32.const 1)))
      (br_if $share (local.get $t)))
    (local.set $d (i32.const 0))
    (loop $mix
      (local.set $sum (f64.const 0))
      (local.set $row (i32.add (local.get $v) (local.get $d)))
      (local.set $at (local.get $scores))
      (local.set $t (local.get $count))
      (loop $value
        (local.set $sum
          (f64.add (local.get $sum)
            (f64.mul (f64.load (local.get $at)) (f64.promote_f32 (f32.load (local.get $row))))))
        (local.set $row (i32.add (local.get $row) (local.get $stride)))
        (local.set $at (i32.add (local.get $at) (i32.const 8)))
        (local.set $t (i32.sub (local.get $t) (i32.const 1)))
        (br_if $value (local.get $t)))
      (f32.store (i32.add (local.get $out) (local.get $d)) (f32.demote_f64 (local.get $sum)))
      (local.set $d (i32.add (local.get $d) (i32.const 4)))
      (br_if $mix (i32.lt_u (local.get $d) (local.get $bytes)))))

  ;; gate[i] = f32(gate / (1 + exp(-gate)) * up[i])
  (func $gate (export "gate") (param $gate i32) (param $up i32) (param $n i32)
    (local $g f64)
    (loop $next
      (local.set $g (f64.promote_f32 (f32.load (local.get $gate))))
      (f32.store (local.get $gate)
        (f32.demote_f64
          (f64.mul
            (f64.div (local.get $g) (f64.add (f64.const 1) (call $exp (f64.neg (local.get $g)))))
            (f64.promote_f32 (f32.load (local.get $up))))))
      (local.set $gate (i32.add (local.get $gate) (i32.const 4)))
      (local.set $up (i32.add (local.get $up) (i32.const 4)))
      (local.set $n (i32.sub (local.get $n) (i32.const 1)))
      (br_if $next (local.get $n))))

  ;; The first index of the largest value, or -1 when a value is not finite.
  (func $argmax (export "argmax") (param $x i32) (param $n i32) (result i32)
    (local $i i32) (local $best i32) (local $at i32)
    (local.set $best (local.get $x))
    (loop $next
      (local.set $at (i32.add (local.get $x) (i32.shl (local.get $i) (i32.const 2))))
      (if (i32.eqz (f32.lt (f32.abs (f32.load (local.get $at))) (f32.demote_f64 (f64.const inf))))
        (then (return (i32.const -1))))
      (if (f32.gt (f32.load (local.get $at)) (f32.load (local.get $best))) (then (local.set $best (local.get $at))))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br_if $next (i32.lt_u (local.get $i) (local.get $n))))
    (i32.shr_u (i32.sub (local.get $best) (local.get $x)) (i32.const 2))))
