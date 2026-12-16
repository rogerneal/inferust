//! Unsupervised clustering: k-means (Lloyd's algorithm with k-means++ init)
//! and agglomerative hierarchical clustering, matching
//! `sklearn.cluster.KMeans` and `sklearn.cluster.AgglomerativeClustering`.

use crate::error::{InferustError, Result};

// ── K-Means ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct KMeansResult {
    pub centroids: Vec<Vec<f64>>,
    pub labels: Vec<usize>,
    pub inertia: f64,
    pub n_iter: usize,
}

impl KMeansResult {
    pub fn predict(&self, x: &[Vec<f64>]) -> Vec<usize> {
        x.iter()
            .map(|row| nearest_centroid(row, &self.centroids).0)
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct KMeans {
    k: usize,
    max_iter: usize,
    n_init: usize,
    tolerance: f64,
    seed: u64,
}

impl KMeans {
    pub fn new(k: usize) -> Self {
        Self {
            k: k.max(1),
            max_iter: 300,
            n_init: 10,
            tolerance: 1e-4,
            seed: 42,
        }
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub fn n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init.max(1);
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, x: &[Vec<f64>]) -> Result<KMeansResult> {
        let n = x.len();
        if n == 0 {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        if self.k > n {
            return Err(InferustError::InvalidInput(format!(
                "k ({}) cannot exceed the number of observations ({n})",
                self.k
            )));
        }
        let mut rng = SplitMix64::new(self.seed);
        type KMeansCandidate = (Vec<Vec<f64>>, Vec<usize>, f64, usize);
        let mut best: Option<KMeansCandidate> = None;

        for _ in 0..self.n_init {
            let mut centroids = kmeans_plus_plus_init(x, self.k, &mut rng);
            let mut labels = vec![0usize; n];
            let mut n_iter = 0;
            for iter in 0..self.max_iter {
                n_iter = iter + 1;
                let mut changed = false;
                for (i, row) in x.iter().enumerate() {
                    let (c, _) = nearest_centroid(row, &centroids);
                    if labels[i] != c {
                        labels[i] = c;
                        changed = true;
                    }
                }
                let new_centroids = recompute_centroids(x, &labels, self.k, &centroids);
                let shift: f64 = centroids
                    .iter()
                    .zip(new_centroids.iter())
                    .map(|(a, b)| squared_dist(a, b))
                    .sum();
                centroids = new_centroids;
                if !changed || shift < self.tolerance {
                    break;
                }
            }
            let inertia: f64 = x
                .iter()
                .enumerate()
                .map(|(i, row)| squared_dist(row, &centroids[labels[i]]))
                .sum();
            if best
                .as_ref()
                .map(|(_, _, best_inertia, _)| inertia < *best_inertia)
                .unwrap_or(true)
            {
                best = Some((centroids, labels, inertia, n_iter));
            }
        }

        let (centroids, labels, inertia, n_iter) = best.expect("n_init >= 1");
        Ok(KMeansResult {
            centroids,
            labels,
            inertia,
            n_iter,
        })
    }
}

fn squared_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

fn nearest_centroid(row: &[f64], centroids: &[Vec<f64>]) -> (usize, f64) {
    centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (i, squared_dist(row, c)))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap()
}

fn recompute_centroids(
    x: &[Vec<f64>],
    labels: &[usize],
    k: usize,
    previous: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let dim = x[0].len();
    let mut sums = vec![vec![0.0; dim]; k];
    let mut counts = vec![0usize; k];
    for (row, &c) in x.iter().zip(labels.iter()) {
        counts[c] += 1;
        for (s, v) in sums[c].iter_mut().zip(row.iter()) {
            *s += v;
        }
    }
    (0..k)
        .map(|c| {
            if counts[c] == 0 {
                previous[c].clone()
            } else {
                sums[c].iter().map(|s| s / counts[c] as f64).collect()
            }
        })
        .collect()
}

fn kmeans_plus_plus_init(x: &[Vec<f64>], k: usize, rng: &mut SplitMix64) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut centroids = Vec::with_capacity(k);
    let first = rng.next_usize(n);
    centroids.push(x[first].clone());
    let mut dist_sq: Vec<f64> = x
        .iter()
        .map(|row| squared_dist(row, &centroids[0]))
        .collect();

    while centroids.len() < k {
        let total: f64 = dist_sq.iter().sum();
        let next_idx = if total <= 0.0 {
            rng.next_usize(n)
        } else {
            let target = rng.next_f64() * total;
            let mut cum = 0.0;
            let mut chosen = n - 1;
            for (i, &d) in dist_sq.iter().enumerate() {
                cum += d;
                if cum >= target {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        centroids.push(x[next_idx].clone());
        for (i, row) in x.iter().enumerate() {
            let d = squared_dist(row, &centroids[centroids.len() - 1]);
            if d < dist_sq[i] {
                dist_sq[i] = d;
            }
        }
    }
    centroids
}

/// Minimal splitmix64 PRNG so clustering has no external RNG dependency and
/// is reproducible across platforms given the same seed.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

// ── Agglomerative hierarchical clustering ──────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linkage {
    Single,
    Complete,
    Average,
    /// Ward's minimum-variance criterion (the common default, as in sklearn).
    Ward,
}

#[derive(Debug, Clone)]
pub struct Merge {
    pub left: usize,
    pub right: usize,
    pub distance: f64,
    pub size: usize,
}

#[derive(Debug, Clone)]
pub struct AgglomerativeResult {
    /// Dendrogram merge history: `n-1` merges, indices `>= n` refer to
    /// earlier merged clusters (as in a scipy linkage matrix).
    pub merges: Vec<Merge>,
    n: usize,
}

impl AgglomerativeResult {
    /// Cluster labels for a flat cut producing exactly `n_clusters` groups.
    pub fn labels(&self, n_clusters: usize) -> Result<Vec<usize>> {
        let n = self.n;
        if n_clusters == 0 || n_clusters > n {
            return Err(InferustError::InvalidInput(format!(
                "n_clusters must be in 1..={n}"
            )));
        }
        let n_merges_to_apply = n.saturating_sub(n_clusters);
        let mut parent: Vec<usize> = (0..2 * n).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for (i, m) in self.merges.iter().take(n_merges_to_apply).enumerate() {
            let new_id = n + i;
            let r1 = find(&mut parent, m.left);
            let r2 = find(&mut parent, m.right);
            parent[r1] = new_id;
            parent[r2] = new_id;
            parent[new_id] = new_id;
        }
        let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        let mut label_map = std::collections::HashMap::new();
        let mut next_label = 0usize;
        Ok(roots
            .into_iter()
            .map(|r| {
                *label_map.entry(r).or_insert_with(|| {
                    let l = next_label;
                    next_label += 1;
                    l
                })
            })
            .collect())
    }
}

/// Agglomerative hierarchical clustering on Euclidean distance using the
/// Lance-Williams update formula (standard, naive O(n^3) implementation —
/// adequate for exploratory use on small-to-moderate n).
pub struct AgglomerativeClustering {
    linkage: Linkage,
}

impl AgglomerativeClustering {
    pub fn new(linkage: Linkage) -> Self {
        Self { linkage }
    }

    pub fn fit(&self, x: &[Vec<f64>]) -> Result<AgglomerativeResult> {
        let n = x.len();
        if n < 2 {
            return Err(InferustError::InsufficientData { needed: 2, got: n });
        }
        // distance[i][j] for i,j in 0..(2n-1), active clusters tracked separately.
        let total = 2 * n - 1;
        let mut dist = vec![vec![f64::INFINITY; total]; total];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = squared_dist(&x[i], &x[j]).sqrt();
                dist[i][j] = d;
                dist[j][i] = d;
            }
        }
        let mut size = vec![0usize; total];
        for s in size.iter_mut().take(n) {
            *s = 1;
        }
        let mut active: Vec<usize> = (0..n).collect();
        let mut merges = Vec::with_capacity(n - 1);

        for step in 0..(n - 1) {
            // Find closest pair among active clusters.
            let mut best = (active[0], active[1], f64::INFINITY);
            for (ai, &a) in active.iter().enumerate() {
                for &b in active.iter().skip(ai + 1) {
                    if dist[a][b] < best.2 {
                        best = (a, b, dist[a][b]);
                    }
                }
            }
            let (a, b, d) = best;
            let new_id = n + step;
            size[new_id] = size[a] + size[b];
            merges.push(Merge {
                left: a,
                right: b,
                distance: d,
                size: size[new_id],
            });

            // Lance-Williams update against every other active cluster.
            for &c in active.iter() {
                if c == a || c == b {
                    continue;
                }
                let d_ac = dist[a][c];
                let d_bc = dist[b][c];
                let (na, nb, nc) = (size[a] as f64, size[b] as f64, size[c] as f64);
                let new_d = match self.linkage {
                    Linkage::Single => d_ac.min(d_bc),
                    Linkage::Complete => d_ac.max(d_bc),
                    Linkage::Average => (na * d_ac + nb * d_bc) / (na + nb),
                    Linkage::Ward => {
                        let sum = na + nb + nc;
                        (((na + nc) * d_ac * d_ac + (nb + nc) * d_bc * d_bc - nc * d.powi(2)) / sum)
                            .max(0.0)
                            .sqrt()
                    }
                };
                dist[new_id][c] = new_d;
                dist[c][new_id] = new_d;
            }
            active.retain(|&v| v != a && v != b);
            active.push(new_id);
        }

        Ok(AgglomerativeResult { merges, n })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_two_obvious_clusters() {
        let x: Vec<Vec<f64>> = vec![
            vec![0.0, 0.0],
            vec![0.1, -0.1],
            vec![-0.1, 0.1],
            vec![10.0, 10.0],
            vec![10.1, 9.9],
            vec![9.9, 10.1],
        ];
        let fit = KMeans::new(2).with_seed(1).fit(&x).unwrap();
        assert_eq!(fit.labels[0], fit.labels[1]);
        assert_eq!(fit.labels[1], fit.labels[2]);
        assert_eq!(fit.labels[3], fit.labels[4]);
        assert_eq!(fit.labels[4], fit.labels[5]);
        assert_ne!(fit.labels[0], fit.labels[3]);
        assert!(fit.inertia < 1.0);
    }

    #[test]
    fn kmeans_rejects_k_larger_than_n() {
        let x = vec![vec![0.0], vec![1.0]];
        assert!(KMeans::new(5).fit(&x).is_err());
    }

    #[test]
    fn agglomerative_ward_separates_two_clusters() {
        let x: Vec<Vec<f64>> = vec![
            vec![0.0, 0.0],
            vec![0.2, -0.1],
            vec![-0.1, 0.2],
            vec![10.0, 10.0],
            vec![10.1, 9.9],
            vec![9.9, 10.1],
        ];
        let result = AgglomerativeClustering::new(Linkage::Ward).fit(&x).unwrap();
        assert_eq!(result.merges.len(), 5);
        let labels = result.labels(2).unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[1], labels[2]);
        assert_eq!(labels[3], labels[4]);
        assert_eq!(labels[4], labels[5]);
        assert_ne!(labels[0], labels[3]);
    }

    #[test]
    fn agglomerative_rejects_single_point() {
        let x = vec![vec![0.0]];
        assert!(AgglomerativeClustering::new(Linkage::Single)
            .fit(&x)
            .is_err());
    }
}
