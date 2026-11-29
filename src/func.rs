use faer::{Mat};

pub type InitFn = fn(usize, usize) -> Mat<f32>;
type ActiFn_ = fn(f32) -> f32;
pub type ActiFn = fn(Mat<f32>) -> Mat<f32>;

/**
 * ReLU f(x) = max(0, x), keep value positive or nul
 * hidden layer
 */
pub const RE_LU: ActiFn_ = |x| x.max(0.0);
/**
 * Sigmoid f(x) = 1/(1+e^(-x)), transform to 0..1 number
 */
pub const SIGMOID: ActiFn_ = |x| {
    1.0 / (1.0 + (-x).exp())
};
/**
 * Tanh f(x) = tanh(x), produce a value to -1..1
 */
pub const TANH: ActiFn_ = |x| x.tanh();

//TODO
/**
 * ReLU f(x) = max(0, x), keep value positive or nul
 * hidden layer
 */
pub const D_RE_LU: ActiFn_ = |z| {
    if z > 0.0 { 1.0 } else { 0.0 }
};
/**
 * Sigmoid f(x) = 1/(1+e^(-x)), transform to 0..1 number
 */
pub const D_SIGMOID: ActiFn_ = |z| {
    let a = SIGMOID(z);
    a * (1.0 - a)
};
/**
 * Tanh f(x) = tanh(x), produce a value to -1..1
 */
pub const D_TANH: ActiFn_ = |z| {
    let a = z.tanh();
    1.0 - a * a
};

pub const HE_INIT: InitFn = he_init;

pub const XAVIER_INIT: InitFn = xavier_init;

fn he_init(neurals: usize, entries: usize) -> Mat<f32> {
    assert!(entries > 0 && neurals > 0);

    let limit = (6.0f32 / entries as f32).sqrt();

    Mat::from_fn(neurals, entries, |_, _| rand::random_range(-limit..limit))
}

fn xavier_init(neurals: usize, entries: usize) -> Mat<f32> {
    assert!(entries > 0 && neurals > 0);

    let limit = (6.0f32 / (entries + neurals) as f32).sqrt();

    Mat::from_fn(neurals, entries, |_, _| rand::random_range(-limit..limit))
}
