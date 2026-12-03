pub mod activation;
pub mod cost;
pub mod layers;
pub mod sequential;

use crate::{
    quick_brain::cost::Cost,
    quick_grad::{grad::Grad, grad_tape::GradTape, var::Var},
    quick_math::matrix::Matrix as RawMatrix,
};
use activation::Activation;

pub type Matrix = RawMatrix<Var>;

/// # Layer
/// A trait that all layers must implement
pub trait Layer {
    /// # Forward
    /// Performs a forward pass on the layer
    fn forward(&self, tape: &GradTape, input: &Matrix) -> Matrix;
    /// # Get Activation
    /// Returns the activation function of the layer
    fn get_activation(&self) -> Activation;

    /// # Get Input Shape
    /// Returns the input shape of the layer
    fn get_input_shape(&self) -> Vec<usize>;
    /// # Get Output Shape
    /// Returns the output shape of the layer
    fn get_output_shape(&self) -> Vec<usize>;

    fn adjust(&mut self, grad: &Grad, learning_rate: f64);

    /// # Get Parameters. Always in the same order
    fn parameters(&mut self) -> Vec<&mut Var>;
}

/// # Model
/// A trait that just defines something that's able to process data, and expose trainable parameters
pub trait Model {
    fn forward(&self, tape: &GradTape, input: &Matrix) -> Matrix;
    fn parameters(&mut self) -> Vec<&mut Var>;
}

/// # Optimizer
/// A trait for something that optimizes model parameters. Potentially with the help of internal
/// state
pub trait Optimizer {
    fn step(&self, parameters: Vec<&mut Var>, y_hat: &Matrix, y: &Matrix);
}

/// # Stochastic Gradient Descent optimizer
pub struct SGD {
    cost: Cost,
    learning_rate: f64,
}
impl SGD {
    pub fn new(cost: Cost, lr: f64) -> Self {
        Self {
            cost,
            learning_rate: lr,
        }
    }
}

impl Optimizer for SGD {
    fn step(&self, parameters: Vec<&mut Var>, y_hat: &Matrix, y: &Matrix) {
        let loss = self.cost.get_f(y.clone(), y_hat.clone());
        let grad = loss.backward();

        for param in parameters {
            let grad = grad[&param];
            *param.value_mut() -= grad * self.learning_rate;
        }
    }
}

#[cfg(test)]
mod test {
    use crate::{
        quick_brain::{layers::Dense, sequential::Sequential},
        quick_math::shape::Shape,
    };

    use super::*;

    #[test]
    pub fn mlpp_simple() {
        let t = GradTape::new();
        let mut m = Sequential::new();
        m.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
        m.add_layer(Dense::new(&t, 3, 5, Activation::ReLU));
        m.add_layer(Dense::new(&t, 5, 5, Activation::ReLU));
        m.add_layer(Dense::new(&t, 5, 3, Activation::ReLU));
        m.add_layer(Dense::new(&t, 3, 3, Activation::ReLU));

        let input = Matrix::g_rand(&t, 2, 1);
        let out_shape = m.forward(&t, &input).get_shape();

        assert_eq!(out_shape, Shape::new([3usize, 1]));
    }

    #[test]
    pub fn mlpp_simple_multiple_entries() {
        let mut t = GradTape::new();
        let mut m = Sequential::new();
        m.add_layer(Dense::new(&mut t, 2, 3, Activation::ReLU));
        m.add_layer(Dense::new(&mut t, 3, 5, Activation::ReLU));
        m.add_layer(Dense::new(&mut t, 5, 5, Activation::ReLU));
        m.add_layer(Dense::new(&mut t, 5, 3, Activation::ReLU));
        m.add_layer(Dense::new(&mut t, 3, 3, Activation::ReLU));

        let input = Matrix::g_rand(&mut t, 2, 10);
        let out_shape = m.forward(&mut t, &input).get_shape();

        assert_eq!(out_shape, Shape::new([3usize, 10]));
    }

    #[test]
    pub fn linear_problem() {
        let t = GradTape::new();
        let mut model = Sequential::new();
        model.add_layer(Dense::new(&t, 1, 2, Activation::NoActivation));

        let x: Matrix = Matrix::g_from_array(&t, [[1.0], [2.0], [3.0]]).transpose(&t);
        let y: Matrix =
            Matrix::g_from_array(&t, [[5.0, 11.0], [9.0, 21.0], [13.0, 31.0]]).transpose(&t);

        let try1 = model.forward(&t, &x);
        println!("Try1: {:?}", try1);
        let loss1 = Cost::MSE.get_f(y.clone(), try1.clone());
        println!("Loss1: {}", loss1.value());
        // model.fit(&t, &mut x, &mut y, 1000, 0.01, Cost::MSE);
        let optimizer = SGD::new(Cost::MSE, 1e-3);
        for _ in 0..1000 {
            let y_hat = model.forward(&t, &x);
            optimizer.step(model.parameters(), &y_hat, &y);
            t.clear(model.parameters());
        }
        let try2 = model.forward(&t, &x);
        println!("Try2: {:?}", try2);
        let loss2 = Cost::MSE.get_f(y.clone(), try2.clone());
        println!("Loss2: {}", loss2.value());
        assert!(loss2.value() < loss1.value());
    }

    #[test]
    pub fn xor_problem() {
        let t = GradTape::new();
        let mut model = Sequential::new();
        model.add_layer(Dense::new(&t, 2, 3, Activation::Sigmoid));
        model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));

        let x: Matrix = Matrix::g_from_array(&t, [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
            .transpose(&t);
        let y: Matrix = Matrix::g_from_array(&t, [[0.0], [1.0], [1.0], [0.0]]).transpose(&t);

        let try1 = model.forward(&t, &x);
        println!("{:?}", try1.get_shape());
        println!("Try1: {:?}", try1);
        let loss1 = Cost::MSE.get_f(y.clone(), try1.clone());
        println!("Loss1: {}", loss1.value());
        // model.fit(&t, &mut x, &mut y, 1000, 0.01, Cost::MSE);
        let optimizer = SGD::new(Cost::MSE, 1e-2);
        for _ in 0..1000 {
            let y_hat = model.forward(&t, &x);
            optimizer.step(model.parameters(), &y_hat, &y);
            t.clear(model.parameters());
        }
        let try2 = model.forward(&t, &x);
        println!("Try2: {:?}", try2);
        let loss2 = Cost::MSE.get_f(y.clone(), try2.clone());
        println!("Loss2: {}", loss2.value());
        assert!(loss2.value() < loss1.value());
    }
}
