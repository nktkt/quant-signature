//! Demo: Price an Asian call option using the Expected Signature method.
//!
//! This demonstrates the full pipeline:
//! 1. Generate sample paths (GBM)
//! 2. Compute signatures and payoffs
//! 3. Calibrate the signature pricer (linear regression on sig features)
//! 4. Price using expected signature
//!
//! Run: cargo run --example pricing_demo --release

use market_gen::GeometricBrownianMotion;
use signature_core::path::add_time_channel;
use signature_core::signature::SignatureConfig;
use signature_pricing::payoffs::asian_call_arithmetic;
use signature_pricing::SignaturePricer;

fn main() {
    println!("=== Expected Signature Pricing Demo ===\n");

    // Model parameters
    let s0 = 100.0;
    let mu = 0.05;
    let sigma = 0.2;
    let maturity = 1.0;
    let n_steps = 50;
    let strike = 100.0;

    let sig_config = SignatureConfig {
        depth: 3,
        parallel: false,
        ..Default::default()
    };

    // Step 1: Generate training paths
    println!("Generating 5000 training paths (GBM)...");
    let gbm = GeometricBrownianMotion::new(s0, mu, sigma, maturity, n_steps);
    let train_paths: Vec<_> = gbm.sample_paths(5000);

    // Add time augmentation (makes sig capture time-dependence)
    let train_augmented: Vec<_> = train_paths.iter().map(|p| add_time_channel(p)).collect();

    // Step 2: Compute payoffs
    let payoffs: Vec<f64> = train_paths
        .iter()
        .map(|p| asian_call_arithmetic(p, strike))
        .collect();

    let mean_payoff: f64 = payoffs.iter().sum::<f64>() / payoffs.len() as f64;
    println!("Monte Carlo price (direct): {:.4}", mean_payoff);

    // Step 3: Calibrate signature pricer
    println!("\nCalibrating signature pricer (depth={})...", sig_config.depth);
    let pricer =
        SignaturePricer::calibrate(&train_augmented, &payoffs, &sig_config).unwrap();
    println!(
        "Calibrated with {} signature features",
        pricer.weights.len()
    );

    // Step 4: Price using expected signature on test set
    println!("\nGenerating 2000 test paths...");
    let test_paths: Vec<_> = gbm.sample_paths(2000);
    let test_augmented: Vec<_> = test_paths.iter().map(|p| add_time_channel(p)).collect();

    let test_payoffs: Vec<f64> = test_paths
        .iter()
        .map(|p| asian_call_arithmetic(p, strike))
        .collect();
    let mc_price: f64 = test_payoffs.iter().sum::<f64>() / test_payoffs.len() as f64;

    let sig_price = pricer.price_from_paths(&test_augmented).unwrap();

    println!("\n--- Results ---");
    println!("MC price (test set):        {:.4}", mc_price);
    println!("Signature price (test set): {:.4}", sig_price);
    println!("Difference:                 {:.4}", (sig_price - mc_price).abs());
    println!(
        "Relative error:             {:.2}%",
        (sig_price - mc_price).abs() / mc_price * 100.0
    );

    println!("\nDone!");
}
