use crate::{
    quick_brain::{
        activation::Activation::{self, NoActivation},
        layers::Dense,
        transformer::TransformerSize,
        Layer, Matrix,
    },
    quick_grad::{grad_tape::GradTape, var::Var},
};

/// # Attention
/// A transformer single head attention block
pub struct Attention {
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
}

impl Attention {
    pub fn new(tape: &GradTape, context_window: usize, embedding_size: usize) -> Attention {
        Attention {
            query: Matrix::g_rand(tape, embedding_size, context_window),
            key: Matrix::g_rand(tape, embedding_size, context_window),
            value: Matrix::g_rand(tape, embedding_size, context_window),
        }
    }
}

impl Layer for Attention {
    fn forward(&self, tape: &GradTape, input: &Matrix) -> Matrix {
        let queries = self.query.g_dot(tape, input).unwrap();
        let keys = self.key.g_dot(tape, input).unwrap();

        let attention_matrix = queries.g_dot(tape, &keys.transpose(tape)).unwrap();

        attention_matrix
    }

    fn get_input_shape(&self) -> Vec<usize> {
        vec![self.query.get_rows(), self.query.get_cols()]
    }

    fn get_output_shape(&self) -> Vec<usize> {
        vec![self.query.get_rows(), self.query.get_cols()]
    }

    fn parameters(&mut self) -> Vec<&mut Var> {
        let mut params = Vec::new();
        for q in self.query.get_data_mut() {
            params.push(q);
        }
        for k in self.key.get_data_mut() {
            params.push(k);
        }
        for v in self.value.get_data_mut() {
            params.push(v);
        }

        params
    }
}
