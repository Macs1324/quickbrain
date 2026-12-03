use crate::{
    quick_brain::{activation::Activation, Layer, Matrix},
    quick_grad::{grad::Grad, grad_tape::GradTape, var::Var},
};

/// # Dense
/// A fully connected layer
/// ## Fields
/// - weight: The weight matrix of the layer
/// - bias: The bias matrix of the layer
/// - activation: The activation function of the layer
/// ## Methods
/// - new: Creates a new Dense layer
/// - forward: Performs a forward pass on the layer
/// - get_activation: Returns the activation function of the layer
pub struct Dense {
    pub weight: Matrix,
    pub bias: Matrix,
    pub activation: Activation,
}

impl Dense {
    /// # New
    /// Creates a new Dense layer
    /// ## Arguments¨
    /// - input_size: The size of the input
    /// - output_size: The size of the output
    /// - activation: The activation function of the layer
    /// ## Returns
    /// A new Dense layer
    pub fn new(
        tape: &GradTape,
        input_size: usize,
        output_size: usize,
        activation: Activation,
    ) -> Dense {
        Dense {
            weight: Matrix::g_rand(tape, output_size, input_size),
            bias: Matrix::g_rand(tape, 1, output_size),
            activation,
        }
    }
}

impl Layer for Dense {
    fn forward(&self, tape: &GradTape, input: &Matrix) -> Matrix {
        (self.weight.g_dot(tape, input).unwrap() + &self.bias.repeat_h(input.get_cols()))
            .map(self.activation.get_f())
    }

    fn get_activation(&self) -> Activation {
        self.activation
    }

    fn get_input_shape(&self) -> Vec<usize> {
        vec![self.weight.get_cols(), 1]
    }

    fn get_output_shape(&self) -> Vec<usize> {
        vec![self.weight.get_rows(), 1]
    }
    fn adjust(&mut self, grad: &Grad, learning_rate: f64) {
        for w in self.weight.get_data_mut() {
            let grad = grad[&w];
            *w.value_mut() -= learning_rate * grad;
        }
        for b in self.bias.get_data_mut() {
            let grad = grad[&b];
            *b.value_mut() -= learning_rate * grad;
        }
    }

    fn parameters(&mut self) -> Vec<&mut Var> {
        // println!("Dense:");
        // println!("weight:\n {:?}", self.weight);
        // println!("bias:\n {:?}", self.bias);
        let mut params = Vec::new();
        for w in self.weight.get_data_mut() {
            params.push(w);
        }
        for b in self.bias.get_data_mut() {
            params.push(b);
        }

        params
    }
}
