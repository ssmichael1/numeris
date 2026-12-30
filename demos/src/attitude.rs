// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! Interpolate the satellite orientation from the identity to a commanded pose.
//!
//! # References
//!
//! SLERP follows [Shoemake (1985)](https://doi.org/10.1145/325334.325242).

#![deny(unsafe_code)]

use numeris::Quaternion;

fn pose(roll: f64, pitch: f64, yaw: f64, fraction: f64) -> Quaternion<f64> {
    let target = Quaternion::from_euler(roll.to_radians(), pitch.to_radians(), yaw.to_radians());
    Quaternion::identity().slerp(&target, fraction)
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::*;
    use numeris::Matrix3;
    use std::cell::Cell;

    thread_local! {
        static ROTATION: Cell<Matrix3<f64>> = Cell::new(Matrix3::eye());
        static CURRENT: Cell<Quaternion<f64>> = Cell::new(Quaternion::identity());
    }

    // SAFETY: This unique export accepts and returns only scalar values.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn attitude_pose(roll: f64, pitch: f64, yaw: f64, fraction: f64) -> f64 {
        let q = pose(roll, pitch, yaw, fraction);
        CURRENT.set(q);
        ROTATION.set(q.to_rotation_matrix());
        q.to_axis_angle().1.to_degrees()
    }

    // SAFETY: Unique export with a scalar index and a scalar result.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn attitude_component(index: usize) -> f64 {
        let q = CURRENT.get();
        [q.w, q.x, q.y, q.z][index]
    }

    // SAFETY: This unique export returns one scalar, never a pointer into Wasm memory.
    #[allow(unsafe_code)]
    #[unsafe(no_mangle)]
    pub extern "C" fn attitude_rotation(row: usize, col: usize) -> f64 {
        ROTATION.get()[(row, col)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numeris::Vector;

    #[test]
    fn yaw_preset_uses_half_angle() {
        let q = pose(0.0, 0.0, 90.0, 1.0);
        let c = std::f64::consts::FRAC_1_SQRT_2;
        assert!((q.w - c).abs() < 1e-14 && (q.z - c).abs() < 1e-14);
        assert_eq!([q.x, q.y], [0.0, 0.0]);
    }

    #[test]
    fn halfway_to_a_quarter_turn() {
        let x = Vector::from_array([1.0, 0.0, 0.0]);
        let v = pose(0.0, 0.0, 90.0, 0.5).to_rotation_matrix() * x;
        let c = std::f64::consts::FRAC_1_SQRT_2;
        assert!((v - Vector::from_array([c, c, 0.0])).norm() < 1e-14);
    }

    #[test]
    fn rotation_follows_short_arc_and_preserves_length() {
        let target = pose(140.0, -75.0, 165.0, 1.0);
        let angle = target.to_axis_angle().1;
        assert!(angle <= std::f64::consts::PI);
        for i in 0..=20 {
            let t = i as f64 / 20.0;
            let q = pose(140.0, -75.0, 165.0, t);
            assert!((q.norm() - 1.0).abs() < 1e-14);
            assert!((q.to_axis_angle().1 - angle * t).abs() < 1e-14);
        }
    }
}
