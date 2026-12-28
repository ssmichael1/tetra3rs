//! Run from the repository root after downloading the Quick Start files.
use fitskit::{FitsFile, HduData, PixelData};
use tetra3::{
    extract_centroids_from_raw, CentroidExtractionConfig, GenerateDatabaseConfig, SolveConfig,
    SolverDatabase,
};

fn main() {
    let fits = FitsFile::from_file("data/tess_same_ccd/sector01_cam1_ccd1.fits").unwrap();
    let hdu = fits.iter().nth(1).unwrap();
    let HduData::Image(image) = &hdu.data else {
        panic!("Expected an image in extension 1");
    };
    let PixelData::F32(data) = &image.pixels else {
        panic!("Expected 32-bit floating-point pixels");
    };
    let pixels: Vec<f32> = data
        .chunks_exact(image.width().unwrap())
        .take(2048)
        .flat_map(|row| row[44..2092].iter().copied())
        .collect();
    let extraction = CentroidExtractionConfig {
        psf_sigma: 0.8,
        sigma_threshold: 50.0,
        bg_block_size: 128,
        max_elongation: Some(6.0),
        ..Default::default()
    };
    let stars = extract_centroids_from_raw(&pixels, 2048, 2048, &extraction).unwrap();

    let database = GenerateDatabaseConfig {
        max_fov_deg: 15.0,
        pattern_max_error: 0.005,
        patterns_per_lattice_field: 100,
        verification_stars_per_fov: 1000,
        epoch_proper_motion_year: Some(2018.0),
        ..Default::default()
    };
    let db = SolverDatabase::generate_from_gaia("data/gaia_merged.bin", &database).unwrap();
    let config = SolveConfig {
        fov_max_error_rad: Some(0.5_f32.to_radians()),
        ..SolveConfig::new(12_f32.to_radians(), 2048, 2048)
    };
    match db.solve_from_centroids(&stars.centroids, &config) {
        Ok(solution) => {
            let (ra, dec) = solution.pixel_to_world(0.0, 0.0);
            println!(
                "Center ({ra:.3}°, {dec:.3}°), {} matches",
                solution.num_matches
            );
        }
        Err(failure) => panic!("Solve failed: {failure:?}"),
    }
}
