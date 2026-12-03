use crate::{quick_brain::Matrix, quick_grad::grad_tape::GradTape};

/// # Attention
/// A transformer single head attention block
pub struct Attention {
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    pub output: Matrix,
}

pub struct Mlp {}

impl Attention {
    pub fn new(tape: &GradTape, context_window: usize, embedding_size: usize) -> Attention {
        Attention {
            query: Matrix::g_rand(tape, context_window, embedding_size),
            key: Matrix::g_rand(tape, context_window, embedding_size),
            value: Matrix::g_rand(tape, context_window, embedding_size),
            output: Matrix::g_rand(tape, context_window, context_window),
        }
    }
}
