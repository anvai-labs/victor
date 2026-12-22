//! Static workflow planning. Only node ordinals cross the Python boundary.

use ctrlstep_graph::Graph;
use pyo3::{exceptions::PyValueError, prelude::*};

fn plan(parents: Vec<Vec<usize>>) -> Result<Vec<usize>, String> {
    let nodes: Vec<_> = parents.into_iter().enumerate().collect();
    let graph = Graph::compile(&nodes).map_err(|error| error.to_string())?;
    let mut run = graph.frontier();
    // Simulate a serial run. The prefix is the output, the suffix the FIFO.
    let mut order = run.ready();
    let mut cursor = 0;
    while let Some(&node) = order.get(cursor) {
        order.extend(run.succeed(node).map_err(|error| error.to_string())?);
        cursor += 1;
    }
    Ok(order)
}

/// Derive a serial execution order from prerequisite indices in declaration order.
#[pyfunction]
pub fn workflow_order(py: Python<'_>, parents: Vec<Vec<usize>>) -> PyResult<Vec<usize>> {
    py.detach(move || plan(parents))
        .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::plan;

    #[test]
    fn unequal_join_and_declared_order() {
        let dag = vec![vec![], vec![0], vec![0], vec![1, 4], vec![2]];
        assert_eq!(plan(dag).ok(), Some(vec![0, 1, 2, 4, 3]));
    }

    #[test]
    fn rejects_bad_dependencies() {
        for dag in [vec![vec![1]], vec![vec![0]], vec![vec![], vec![0, 0]]] {
            assert!(plan(dag).is_err());
        }
    }
}
