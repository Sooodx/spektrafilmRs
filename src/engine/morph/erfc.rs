//! Complementary error function using the fdlibm rational approximations.

// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.

const ERF_OFFSET_AT_ONE: f64 = 0.8450629115104675;
const PP: [f64; 5] = [
    0.12837916709551256,
    -0.3250421072470015,
    -0.02848174957559851,
    -0.005770270296489442,
    -2.3763016656650163e-05,
];
const QQ: [f64; 6] = [
    1.0,
    0.39791722395915535,
    0.0650222499887673,
    0.005081306281875766,
    0.00013249473800432164,
    -3.960228278775368e-06,
];
const PA: [f64; 7] = [
    -0.0023621185607526594,
    0.41485611868374833,
    -0.3722078760357013,
    0.31834661990116175,
    -0.11089469428239668,
    0.035478304325618236,
    -0.002166375594868791,
];
const QA: [f64; 7] = [
    1.0,
    0.10642088040084423,
    0.540397917702171,
    0.07182865441419627,
    0.12617121980876164,
    0.01363708391202905,
    0.011984499846799107,
];
const RA: [f64; 8] = [
    -0.009864944034847148,
    -0.6938585727071818,
    -10.558626225323291,
    -62.375332450326006,
    -162.39666946257347,
    -184.60509290671104,
    -81.2874355063066,
    -9.814329344169145,
];
const SA: [f64; 9] = [
    1.0,
    19.651271667439257,
    137.65775414351904,
    434.56587747522923,
    645.3872717332679,
    429.00814002756783,
    108.63500554177944,
    6.570249770319282,
    -0.0604244152148581,
];
const RB: [f64; 7] = [
    -0.0098649429247001,
    -0.799283237680523,
    -17.757954917754752,
    -160.63638485582192,
    -637.5664433683896,
    -1025.0951316110772,
    -483.5191916086514,
];
const SB: [f64; 8] = [
    1.0,
    30.33806074348246,
    325.7925129965739,
    1536.729586084437,
    3199.8582195085955,
    2553.0504064331644,
    474.52854120695537,
    -22.44095244658582,
];

fn polynomial(x: f64, coefficients: &[f64]) -> f64 {
    let (&highest, remaining) = coefficients.split_last().unwrap();
    remaining.iter().rfold(highest, |sum, &term| term + x * sum)
}

pub(super) fn erfc(x: f64) -> f64 {
    let magnitude = x.abs();
    if magnitude < 0.84375 {
        let square = x * x;
        let correction = x * (polynomial(square, &PP) / polynomial(square, &QQ));
        return if x < 0.25 {
            1.0 - (x + correction)
        } else {
            0.5 - (x - 0.5 + correction)
        };
    }

    let tail = if magnitude < 1.25 {
        let shifted = magnitude - 1.0;
        (1.0 - ERF_OFFSET_AT_ONE) - polynomial(shifted, &PA) / polynomial(shifted, &QA)
    } else if magnitude < 28.0 {
        let inverse_square = 1.0 / (magnitude * magnitude);
        let correction = if magnitude < 1.0 / 0.35 {
            polynomial(inverse_square, &RA) / polynomial(inverse_square, &SA)
        } else {
            polynomial(inverse_square, &RB) / polynomial(inverse_square, &SB)
        };
        // Keep the low bits of the squared argument in the second exponential.
        let truncated = f64::from_bits(magnitude.to_bits() & 0xffff_ffff_0000_0000);
        let square_error = (truncated - magnitude) * (truncated + magnitude);
        (-truncated * truncated - 0.5625).exp() * (square_error + correction).exp() / magnitude
    } else if x.is_nan() {
        return x;
    } else {
        0.0
    };

    if x.is_sign_negative() {
        2.0 - tail
    } else {
        tail
    }
}
