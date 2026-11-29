//! Coupled-gamma morph for the calibrated negative paper curves.

use super::{Channels, PaperCalibration, PaperCurveModel, PrintCurveMorphSettings};
use std::{array, f64::consts::FRAC_1_SQRT_2};

mod erfc;

const SIGMA_FLOOR: f64 = 0.05;
const GUMBEL_LOCATION: f64 = 0.366_512_920_581_664_35; // -ln(ln(2))
const GUMBEL_WIDTH: f64 = 0.868_731_160_636_159_1; // 0.5 * ln(2) * sqrt(2 * pi)

struct ChannelCurve {
    centers: Channels,
    amplitudes: Channels,
    sigmas: Channels,
}

impl ChannelCurve {
    fn new(model: &PaperCurveModel, channel: usize, gamma: f64, fast: f64, slow: f64) -> Self {
        let mut centers = model.centers[channel];
        let mut sigmas = model.sigmas[channel];
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| centers[a].total_cmp(&centers[b]));
        let slow = gamma * slow;
        for (layer, effective_gamma) in order.into_iter().zip([gamma * fast, slow, slow]) {
            centers[layer] /= effective_gamma;
            sigmas[layer] = (sigmas[layer] / effective_gamma).max(SIGMA_FLOOR);
        }
        Self {
            centers,
            amplitudes: model.amplitudes[channel],
            sigmas,
        }
    }

    fn density(&self, exposure: f64, offset: f64, exhaustion: f64) -> f64 {
        (0..3)
            .map(|layer| {
                let z = (exposure - (self.centers[layer] + offset)) / self.sigmas[layer];
                let mut cdf = 0.5 * erfc::erfc(-z * FRAC_1_SQRT_2);
                if exhaustion > 0.0 {
                    let x = z / GUMBEL_WIDTH + GUMBEL_LOCATION;
                    let gumbel = (-(-x).exp()).exp();
                    cdf = (1.0 - exhaustion) * cdf + exhaustion * gumbel;
                }
                self.amplitudes[layer] * cdf
            })
            .sum()
    }

    fn exhaustion_center_offset(&self, exhaustion: f64) -> f64 {
        // Match the reference's allclose-to-zero check on the layer mix.
        if exhaustion <= 1e-8 {
            return 0.0;
        }
        let target = self.density(0.0, 0.0, 0.0);
        let residual = |offset| self.density(0.0, offset, exhaustion) - target;
        if residual(0.0).abs() <= 1e-12 {
            return 0.0;
        }

        let mut bound = 0.25;
        for _ in 0..12 {
            let lo = residual(-bound);
            let hi = residual(bound);
            if lo == 0.0 {
                return -bound;
            }
            if hi == 0.0 {
                return bound;
            }
            if lo * hi < 0.0 {
                let (mut left, mut right) = (-bound, bound);
                while right - left > 1e-12 {
                    let mid = (left + right) * 0.5;
                    let at_mid = residual(mid);
                    if at_mid == 0.0 {
                        return mid;
                    }
                    if at_mid.is_sign_positive() == lo.is_sign_positive() {
                        left = mid;
                    } else {
                        right = mid;
                    }
                }
                return (left + right) * 0.5;
            }
            bound *= 2.0;
        }
        0.0
    }
}

pub(super) fn paper_curve(
    paper: &PaperCalibration,
    settings: PrintCurveMorphSettings,
) -> Vec<[f64; 4]> {
    let gamma = [
        settings.gamma_factor_red,
        settings.gamma_factor_green,
        settings.gamma_factor_blue,
    ];
    let channels: [_; 3] = array::from_fn(|c| {
        let curve = ChannelCurve::new(
            &paper.curve_model,
            c,
            settings.gamma_factor * gamma[c],
            settings.gamma_factor_fast,
            settings.gamma_factor_slow,
        );
        let offset = curve.exhaustion_center_offset(settings.developer_exhaustion);
        (curve, offset)
    });
    paper
        .curve
        .iter()
        .map(|row| {
            let exposure = row[0];
            let [c, m, y] = channels.each_ref().map(|(curve, offset)| {
                curve.density(exposure, *offset, settings.developer_exhaustion)
            });
            [exposure, c, m, y]
        })
        .collect()
}
