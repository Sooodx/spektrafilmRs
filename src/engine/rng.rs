//! Independent Philox4x32-10 streams addressed by source sample coordinates.

pub(super) const GLARE_STREAM: u8 = 2;

pub(super) struct Rng {
    key: [u32; 2],
    counter: [u32; 4],
    spare: Option<u64>,
}

impl Rng {
    pub(super) fn new(seed: u64, x: u32, y: u32, channel: u8, sublayer: u8, stream: u8) -> Self {
        let tag = u32::from_le_bytes([channel, sublayer, stream, 0]);
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            counter: [x, y, tag, 0],
            spare: None,
        }
    }

    pub(super) fn next_f64_open01(&mut self) -> f64 {
        let bits = if let Some(spare) = self.spare.take() {
            spare
        } else {
            let [a, b, c, d] = philox(self.counter, self.key);
            self.counter[3] = self.counter[3].wrapping_add(1);
            self.spare = Some((u64::from(c) << 32) | u64::from(d));
            (u64::from(a) << 32) | u64::from(b)
        };
        // The midpoint of each 52-bit bin is exactly representable and excludes both endpoints.
        ((bits >> 12) as f64 + 0.5) * (1.0 / (1_u64 << 52) as f64)
    }

    pub(super) fn next_standard_normal(&mut self) -> f64 {
        let radius = (-2.0 * self.next_f64_open01().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.next_f64_open01();
        radius * angle.cos()
    }

    pub(super) fn sample_poisson(&mut self, lambda: f64) -> u64 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda >= 30.0 {
            return (lambda + lambda.sqrt() * self.next_standard_normal())
                .round()
                .max(0.0) as u64;
        }

        let limit = (-lambda).exp();
        let mut product = self.next_f64_open01();
        let mut count = 0;
        while product > limit {
            product *= self.next_f64_open01();
            count += 1;
        }
        count
    }

    pub(super) fn sample_binomial(&mut self, n: u64, p: f64) -> u64 {
        if p <= 0.0 {
            return 0;
        }
        if p >= 1.0 {
            return n;
        }
        if n < 25 {
            return (0..n).filter(|_| self.next_f64_open01() < p).count() as u64;
        }

        let mean = n as f64 * p;
        let variance = mean * (1.0 - p);
        if variance > 10.0 {
            let sample = (mean + variance.sqrt() * self.next_standard_normal()).round();
            return (sample.max(0.0) as u64).min(n);
        }

        // Invert the number of failures when p is large. With p <= 1/2 and
        // variance <= 10, the probability at zero remains well above underflow.
        if p > 0.5 {
            n - self.invert_binomial(n, 1.0 - p)
        } else {
            self.invert_binomial(n, p)
        }
    }

    fn invert_binomial(&mut self, n: u64, p: f64) -> u64 {
        let mut probability = (n as f64 * (-p).ln_1p()).exp();
        let odds = p / (1.0 - p);
        let mut remaining = self.next_f64_open01();
        let mut k = 0;
        while remaining > probability && k < n {
            remaining -= probability;
            probability *= (n - k) as f64 * odds / (k + 1) as f64;
            if probability <= f64::EPSILON * remaining {
                // The remaining tail is below the rounding error of the CDF.
                break;
            }
            k += 1;
        }
        k
    }

    pub(super) fn sample_lognormal_from_mean_std(&mut self, mean: f64, std: f64) -> f64 {
        if mean <= 0.0 {
            return 1.0;
        }
        let sigma2 = (std / mean).powi(2).ln_1p();
        let mu = mean.ln() - 0.5 * sigma2;
        let sigma = sigma2.sqrt();
        if sigma < 1e-6 {
            mu.exp()
        } else {
            (mu + sigma * self.next_standard_normal()).exp()
        }
    }
}

fn philox(mut words: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = u64::from(words[0]) * 0xd251_1f53;
        let b = u64::from(words[2]) * 0xcd9e_8d57;
        words = [
            (b >> 32) as u32 ^ words[1] ^ key[0],
            b as u32,
            (a >> 32) as u32 ^ words[3] ^ key[1],
            a as u32,
        ];
        key[0] = key[0].wrapping_add(0x9e37_79b9);
        key[1] = key[1].wrapping_add(0xbb67_ae85);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_known_answer_and_independent_stream_addresses() {
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        let mut original = Rng::new(13, 71, 57, 0, 1, 0);
        let first = original.next_f64_open01();
        assert_eq!(first, Rng::new(13, 71, 57, 0, 1, 0).next_f64_open01());
        for mut changed in [
            Rng::new(13 ^ (1 << 63), 71, 57, 0, 1, 0),
            Rng::new(13, 72, 57, 0, 1, 0),
            Rng::new(13, 71, 58, 0, 1, 0),
            Rng::new(13, 71, 57, 1, 1, 0),
            Rng::new(13, 71, 57, 0, 0, 0),
            Rng::new(13, 71, 57, 0, 1, 1),
        ] {
            assert_ne!(first, changed.next_f64_open01());
        }
        for _ in 0..1024 {
            let u = original.next_f64_open01();
            assert!(u > 0.0 && u < 1.0);
        }
    }

    #[test]
    fn distribution_boundaries_and_binomial_inversion_tail() {
        let mut rng = Rng::new(45, 0, 0, 0, 0, 0);
        assert_eq!(rng.sample_poisson(-1.0), 0);
        assert_eq!(rng.sample_poisson(0.0), 0);
        assert_eq!(rng.sample_poisson(1e-20), 0);
        assert_eq!(rng.sample_binomial(32, 0.0), 0);
        assert_eq!(rng.sample_binomial(32, 1.0), 32);
        assert_eq!(rng.sample_binomial(0, 0.5), 0);
        assert_eq!(rng.sample_lognormal_from_mean_std(1.0, 0.0), 1.0);
        let n = u64::MAX;
        for _ in 0..1024 {
            assert_eq!(rng.sample_binomial(n, 1e-30), 0);
            let np = 1 << 54;
            let p = 1.0 - f64::EPSILON;
            assert!((np - 32..=np).contains(&rng.sample_binomial(np, p)));
        }
    }
}
