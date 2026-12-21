use gedk::{Context, IntoElement, Render, Window, div};

pub struct UkfView {
    pub title: String,
    pub state_dim: usize,
    pub meas_dim: usize,
}

impl UkfView {
    pub fn new(state_dim: usize, meas_dim: usize) -> Self {
        Self {
            title: format!("SFWA SR-UKF GEDK: n={state_dim}, m={meas_dim}"),
            state_dim,
            meas_dim,
        }
    }
}

impl Render for UkfView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(self.title.clone())
    }
}
