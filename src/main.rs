use std::{println, time::Instant};

use faer::{Mat, mat};

use crate::neural::{Activation, Network};

mod display;
mod func;
mod neural;

/**
 * Todo =>
 * apprentissage, repartition du dataset global 70 training 15 validation 15 test
 */

fn main() {
    faer::set_global_parallelism(faer::Par::Seq);
    println!("Hello, world!");

    // xor neural network
    let mut network = Network::new(
        1,
        vec![
            (32, Activation::ReLU),
            (16, Activation::ReLU),
            // (16, Activation::ReLU),
            (1, Activation::Tanh),
        ],
    );

    let (x_train, y_train, x_validation, y_validation, x_test, y_test) =
        generate_dataset_train(0, 5000, 0.70, 0.15, 0.15, true, &|x| {
            let angle = x[(0, 0)] / 4999.0 * std::f32::consts::TAU;

            mat![[angle.sin()]]
        });

    let start = Instant::now();

    network.learning(
        0.001f32,
        5_000,
        &x_train,
        &y_train,
        &x_validation,
        &y_validation,
        &x_test,
        &y_test,
        200,
    );

    println!("training duration: {:?}", start.elapsed());

    let x = 48.7f32;

    let expected = (x / 4999.0 * std::f32::consts::TAU).sin();

    let input = normalize(x, 0.0, 4999.0);
    let predicted = network.think(&mat![[input]])[(0, 0)];

    println!("Expected: {expected}");
    println!("Predicted: {predicted}");
    println!("Error: {}", (expected - predicted).abs());

    //    println!("{}", network);
    network.summary();
}

fn normalize(x: f32, min: f32, max: f32) -> f32 {
    2.0 * (x - min) / (max - min) - 1.0
}

use rand::seq::SliceRandom;

fn generate_dataset_train(
    start: u32,
    end: u32,
    train: f32,
    validation: f32,
    test: f32,
    shuffle_all_value_interset: bool,
    func: &dyn Fn(&Mat<f32>) -> Mat<f32>,
) -> (
    Vec<Mat<f32>>,
    Vec<Mat<f32>>,
    Vec<Mat<f32>>,
    Vec<Mat<f32>>,
    Vec<Mat<f32>>,
    Vec<Mat<f32>>,
) {
    assert!(end > start, "Invalid range");

    assert!(
        train >= 0.0 && validation >= 0.0 && test >= 0.0,
        "Invalid ratios"
    );

    assert!(
        (train + validation + test - 1.0).abs() < 1e-6,
        "Ratios must sum to 1.0"
    );

    let size = (end - start) as usize;

    let size_train = (size as f32 * train) as usize;
    let size_validation = (size as f32 * validation) as usize;

    let mut dataset = Vec::with_capacity(size);

    // Generate dataset
    for i in start..end {
        let value = i as f32;

        let input = mat![[value]];
        let output = func(&input);

        let normalized_input = mat![[normalize(value, start as f32, (end - 1) as f32,)]];

        dataset.push((normalized_input, output));
    }

    // Shuffle inputs and outputs together
    if shuffle_all_value_interset {
        dataset.shuffle(&mut rand::rng());
    }

    // Split dataset
    let mut remaining = dataset.split_off(size_train);
    let testing = remaining.split_off(size_validation);

    let training = dataset;
    let validation = remaining;

    // Separate inputs and outputs
    let (x_train, y_train) = training.into_iter().unzip();
    let (x_validation, y_validation) = validation.into_iter().unzip();
    let (x_test, y_test) = testing.into_iter().unzip();

    (x_train, y_train, x_validation, y_validation, x_test, y_test)
}

// /**
//  *
//  * Ton modele a appris sur le dataset entier. c'est une erreur. il faut separer ton dataset en testing et validation 80-20.
//  * Ton modele OVERFIT. Tu entraines sur le testing, puis tu teste ton modele entrainé sur le dataset validation pour verifier que tes resultats sont
//  */ bons et que ton modele a reelement appris au lieu de recracher le dataset
