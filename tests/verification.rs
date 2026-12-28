//! Regression check on chance coincidences, not a calibration of the
//! false-accept rate. The same synthetic catalog and fields run on every host.
mod common;

use common::{
    pixel_scale, profiler_db_config, project_field, rotation_from_ra_dec_roll, uniform_sky, Rng,
};
use numeris::Quaternion;
use tetra3::{SolveConfig, SolveStatus, SolverDatabase};

#[test]
fn reject_scrambled_fields_in_search_and_tracking() {
    let mut stars = uniform_sky(12000, 839);
    let mut rng = Rng::new(712);
    for star in &mut stars {
        star.mag = 6.0 * rng.unit();
    }
    let db = SolverDatabase::generate_from_star_list(stars, &profiler_db_config(), 2025.0).unwrap();
    let mags: Vec<_> = db.star_catalog.stars().iter().map(|s| s.mag).collect();
    let fov = 10f32.to_radians();
    let search = SolveConfig {
        solve_timeout_ms: None,
        pattern_checking_stars: 12,
        ..SolveConfig::new(fov, 1024, 1024)
    };
    let rotation = rotation_from_ra_dec_roll(1.0, 0.3, 0.0);
    let tracking = SolveConfig {
        attitude_hint: Some(Quaternion::from_rotation_matrix(&rotation)),
        strict_hint: true,
        solve_timeout_ms: None,
        ..SolveConfig::new(fov, 1024, 1024)
    };
    let mut field = project_field(
        &db.star_vectors,
        &mags,
        &rotation,
        (fov / 2.0).tan(),
        pixel_scale(fov, 1024),
        0.1,
        &mut rng,
    );
    for config in [&search, &tracking] {
        // A dead search or an empty catalog must not pass the null test.
        let solution = db.solve_from_centroids(&field, config).unwrap();
        assert!(solution.prob > 0.0 && solution.prob < config.match_threshold);
    }
    // Keep the same magnitudes and star counts but destroy the geometry.
    // Strict tracking uses the original hint, so a dense set of predicted
    // stars remains available for accidental matches in every trial.
    for trial in 0..128 {
        for star in &mut field {
            star.x = (rng.unit() - 0.5) * 1024.0;
            star.y = (rng.unit() - 0.5) * 1024.0;
        }
        for config in [&search, &tracking] {
            let failure = db
                .solve_from_centroids(&field, config)
                .expect_err("scrambled field accepted");
            assert_eq!(failure.status, SolveStatus::NoMatch, "trial {trial}");
        }
    }
}
