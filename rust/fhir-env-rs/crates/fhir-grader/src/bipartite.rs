use std::collections::VecDeque;

/// Polynomial O(E * sqrt(V)) Hopcroft-Karp maximum bipartite matching.
/// Fixes B-04: replaces O(N!) recursive set matching in Python `answer_spec.py:481`,
/// eliminating rollout/eval hangs on 12–50+ item medication/lab lists.
pub fn max_bipartite_matching(n_left: usize, n_right: usize, adj: &[Vec<usize>]) -> usize {
    if n_left == 0 || n_right == 0 {
        return 0;
    }
    const NIL: usize = usize::MAX;
    let mut pair_u = vec![NIL; n_left];
    let mut pair_v = vec![NIL; n_right];
    let mut dist = vec![0usize; n_left];
    let mut queue = VecDeque::with_capacity(n_left);

    let bfs = |pair_u: &[usize], pair_v: &[usize], dist: &mut [usize], queue: &mut VecDeque<usize>| -> bool {
        queue.clear();
        let mut found_free = false;
        for u in 0..n_left {
            if pair_u[u] == NIL {
                dist[u] = 0;
                queue.push_back(u);
            } else {
                dist[u] = usize::MAX;
            }
        }
        while let Some(u) = queue.pop_front() {
            let next_d = dist[u] + 1;
            for &v in &adj[u] {
                if v >= n_right {
                    continue;
                }
                let pu = pair_v[v];
                if pu == NIL {
                    found_free = true;
                } else if dist[pu] == usize::MAX {
                    dist[pu] = next_d;
                    queue.push_back(pu);
                }
            }
        }
        found_free
    };

    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        n_right: usize,
        pair_u: &mut [usize],
        pair_v: &mut [usize],
        dist: &mut [usize],
    ) -> bool {
        for &v in &adj[u] {
            if v >= n_right {
                continue;
            }
            let pu = pair_v[v];
            if pu == NIL || (dist[pu] == dist[u] + 1 && dfs(pu, adj, n_right, pair_u, pair_v, dist))
            {
                pair_v[v] = u;
                pair_u[u] = v;
                return true;
            }
        }
        dist[u] = usize::MAX;
        false
    }

    let mut matching = 0usize;
    while bfs(&pair_u, &pair_v, &mut dist, &mut queue) {
        for u in 0..n_left {
            if pair_u[u] == NIL && dfs(u, adj, n_right, &mut pair_u, &mut pair_v, &mut dist) {
                matching += 1;
            }
        }
    }
    matching
}

/// True iff there exists a bijection pairing all `n` left nodes with distinct right nodes.
pub fn has_perfect_matching(n: usize, adj: &[Vec<usize>]) -> bool {
    adj.len() == n && max_bipartite_matching(n, n, adj) == n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_30_item_adversarial_bipartite_without_hang() {
        // Classic O(N!) worst case for naive backtracking: first 29 items match all 30 slots,
        // 30th item matches none -> must return false in microseconds!
        let n = 30;
        let mut adj: Vec<Vec<usize>> = (0..n - 1).map(|_| (0..n).collect()).collect();
        adj.push(vec![]);
        assert!(!has_perfect_matching(n, &adj));

        // Now give the 30th item a single edge -> perfect matching exists!
        adj[n - 1] = vec![17];
        assert!(has_perfect_matching(n, &adj));
    }
}
