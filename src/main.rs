use std::time::Instant;

use faer::{Mat, mat};

use crate::neural::{Activation, Network};

mod display;
mod func;
mod neural;

/**
 * Todo =>
 *
 * randomize when create layer
 * backpropagation ( use mse to do it)
 * gradient descending
 */

fn main() {
    faer::set_global_parallelism(faer::Par::Seq);
    println!("Hello, world!");

    // xor neural network
    let mut network = Network::new(
        4,
        vec![
            (8, Activation::Tanh),
            (4, Activation::Tanh),
            // (2, Activation::ReLU),
            (1, Activation::Tanh),
        ],
    );

    let (entrys, wait) = xor4_dataset();

    let start = Instant::now();

    network.learning(0.001f32, 10_000, &entrys, &wait, 2000);
    
    for (x, expected) in entrys.iter().zip(wait.iter()) {
        let result = network.think(x)[(0, 0)];
        let target = expected[(0, 0)];

        println!(
            "{:.0} ^ {:.0} ^ {:.0} ^ {:.0} = {result:.4} | attendu = {target}",
            x[(0, 0)],
            x[(1, 0)],
            x[(2, 0)],
            x[(3, 0)],
        );

        assert!(
            result.is_finite(),
            "La prédiction contient NaN ou Inf"
        );

        assert_eq!(
            result > 0.0,
            target > 0.0,
            "Mauvaise prédiction pour {x:?}"
        );
    }

    println!("total duration: {:?}", start.elapsed());
    // println!("{}", network);
}

fn xor4_dataset() -> (Vec<Mat<f32>>, Vec<Mat<f32>>) {
    let entrys = vec![
        mat![[0.0f32], [0.0], [0.0], [0.0]],
        mat![[0.0f32], [0.0], [0.0], [1.0]],
        mat![[0.0f32], [0.0], [1.0], [0.0]],
        mat![[0.0f32], [0.0], [1.0], [1.0]],
        mat![[0.0f32], [1.0], [0.0], [0.0]],
        mat![[0.0f32], [1.0], [0.0], [1.0]],
        mat![[0.0f32], [1.0], [1.0], [0.0]],
        mat![[0.0f32], [1.0], [1.0], [1.0]],
        mat![[1.0f32], [0.0], [0.0], [0.0]],
        mat![[1.0f32], [0.0], [0.0], [1.0]],
        mat![[1.0f32], [0.0], [1.0], [0.0]],
        mat![[1.0f32], [0.0], [1.0], [1.0]],
        mat![[1.0f32], [1.0], [0.0], [0.0]],
        mat![[1.0f32], [1.0], [0.0], [1.0]],
        mat![[1.0f32], [1.0], [1.0], [0.0]],
        mat![[1.0f32], [1.0], [1.0], [1.0]],
    ];

    let wait = vec![
        mat![[-1.0f32]], // 0000
        mat![[ 1.0f32]], // 0001
        mat![[ 1.0f32]], // 0010
        mat![[-1.0f32]], // 0011
        mat![[ 1.0f32]], // 0100
        mat![[-1.0f32]], // 0101
        mat![[-1.0f32]], // 0110
        mat![[ 1.0f32]], // 0111
        mat![[ 1.0f32]], // 1000
        mat![[-1.0f32]], // 1001
        mat![[-1.0f32]], // 1010
        mat![[ 1.0f32]], // 1011
        mat![[-1.0f32]], // 1100
        mat![[ 1.0f32]], // 1101
        mat![[ 1.0f32]], // 1110
        mat![[-1.0f32]], // 1111
    ];

    (entrys, wait)
}