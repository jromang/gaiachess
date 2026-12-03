//! Bounding volume hierarchies of the pieces, laid out for the path tracer's texture
//! buffers (`shaders/trace.frag`).
//!
//! A node is 4 texels: the box of its left child (min.xyz, ref), (max.xyz, count), then
//! the same for its right child. A child with count > 0 is a leaf of `count` triangles
//! from triangle `ref`; one with count 0 is the node `ref`. `ref` and `count` are
//! integers stored in the bits of a float. The box of a missing child lies far away,
//! where no ray reaches. A triangle is 3 texels (v0, v1 - v0, v2 - v0) and its three
//! corner normals 3 more, in another buffer.

use super::pieces::PieceMesh;

#[derive(Default)]
pub struct GpuBvh {
    /// 16 floats per node.
    pub nodes: Vec<f32>,
    /// 12 floats per triangle.
    pub triangles: Vec<f32>,
    /// 12 floats per triangle.
    pub normals: Vec<f32>,
    /// The root node of each mesh.
    pub roots: Vec<i32>,
}

#[derive(Clone, Copy)]
struct Aabb {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Aabb {
    const EMPTY: Aabb = Aabb {
        lo: [f32::MAX; 3],
        hi: [-f32::MAX; 3],
    };

    fn grow_point(&mut self, p: [f32; 3]) {
        for a in 0..3 {
            self.lo[a] = self.lo[a].min(p[a]);
            self.hi[a] = self.hi[a].max(p[a]);
        }
    }

    fn grow(&mut self, b: &Aabb) {
        for a in 0..3 {
            self.lo[a] = self.lo[a].min(b.lo[a]);
            self.hi[a] = self.hi[a].max(b.hi[a]);
        }
    }

    fn area(&self) -> f32 {
        if self.lo[0] > self.hi[0] {
            return 0.0;
        }
        let (x, y, z) = (
            self.hi[0] - self.lo[0],
            self.hi[1] - self.lo[1],
            self.hi[2] - self.lo[2],
        );
        2.0 * (x * y + y * z + z * x)
    }
}

#[derive(Clone, Copy)]
struct Node {
    bounds: Aabb,
    /// Children, for an inner node.
    left: i32,
    right: i32,
    /// Triangles, for a leaf (`count` is 0 for an inner node).
    first: usize,
    count: usize,
}

const BINS: usize = 16;

struct Builder {
    tri_box: Vec<Aabb>,
    centre: Vec<[f32; 3]>,
    order: Vec<usize>,
    nodes: Vec<Node>,
}

impl Builder {
    fn bin_of(&self, t: usize, axis: usize, lo: f32, extent: f32) -> usize {
        (((self.centre[t][axis] - lo) / extent * BINS as f32) as usize).min(BINS - 1)
    }

    fn build(&mut self, first: usize, count: usize) -> usize {
        let mut bounds = Aabb::EMPTY;
        let mut centres = Aabb::EMPTY;
        for &t in &self.order[first..first + count] {
            bounds.grow(&self.tri_box[t]);
            centres.grow_point(self.centre[t]);
        }
        let index = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            left: -1,
            right: -1,
            first,
            count,
        });
        if count <= 2 {
            return index;
        }

        // Binned surface area heuristic on each axis.
        let mut best_cost = f32::MAX;
        let mut best_axis = None;
        let mut best_split = 0;
        for a in 0..3 {
            let extent = centres.hi[a] - centres.lo[a];
            if extent <= 0.0 {
                continue;
            }
            let mut bin_box = [Aabb::EMPTY; BINS];
            let mut bin_count = [0usize; BINS];
            for &t in &self.order[first..first + count] {
                let b = self.bin_of(t, a, centres.lo[a], extent);
                bin_box[b].grow(&self.tri_box[t]);
                bin_count[b] += 1;
            }
            let mut right_area = [0.0f32; BINS];
            let mut right_count = [0usize; BINS];
            let mut acc = Aabb::EMPTY;
            let mut c = 0;
            for b in (1..BINS).rev() {
                acc.grow(&bin_box[b]);
                c += bin_count[b];
                right_area[b] = acc.area();
                right_count[b] = c;
            }
            acc = Aabb::EMPTY;
            c = 0;
            for b in 0..BINS - 1 {
                acc.grow(&bin_box[b]);
                c += bin_count[b];
                let cost = acc.area() * c as f32 + right_area[b + 1] * right_count[b + 1] as f32;
                if c > 0 && right_count[b + 1] > 0 && cost < best_cost {
                    best_cost = cost;
                    best_axis = Some(a);
                    best_split = b;
                }
            }
        }
        // A leaf when splitting costs more than intersecting every triangle (a step of
        // the traversal counted as one).
        let leaf_cost = bounds.area() * count as f32;
        let Some(axis) = best_axis else {
            return index;
        };
        if count <= 4 && best_cost + bounds.area() >= leaf_cost {
            return index;
        }

        let extent = centres.hi[axis] - centres.lo[axis];
        let (lo, split) = (centres.lo[axis], best_split);
        let mut slice = std::mem::take(&mut self.order);
        let part = &mut slice[first..first + count];
        // A stable partition is not needed; a two-pointer one keeps it in place.
        let mut left_count = 0;
        for i in 0..part.len() {
            if self.bin_of(part[i], axis, lo, extent) <= split {
                part.swap(i, left_count);
                left_count += 1;
            }
        }
        self.order = slice;
        if left_count == 0 || left_count == count {
            left_count = count / 2;
        }

        let left = self.build(first, left_count);
        let right = self.build(first + left_count, count - left_count);
        let node = &mut self.nodes[index];
        node.left = left as i32;
        node.right = right as i32;
        node.count = 0;
        index
    }
}

fn put_texel(out: &mut Vec<f32>, v: [f32; 3], w: f32) {
    out.extend([v[0], v[1], v[2], w]);
}

/// The hierarchies of all the meshes, one after the other in the same buffers.
pub fn build(meshes: &[PieceMesh]) -> GpuBvh {
    let mut out = GpuBvh::default();
    for m in meshes {
        let tri_count = m.indices.len() / 3;
        let vertex = |i: u32| {
            let i = i as usize;
            [
                m.positions[3 * i],
                m.positions[3 * i + 1],
                m.positions[3 * i + 2],
            ]
        };
        let mut b = Builder {
            tri_box: vec![Aabb::EMPTY; tri_count],
            centre: vec![[0.0; 3]; tri_count],
            order: (0..tri_count).collect(),
            nodes: Vec::new(),
        };
        for t in 0..tri_count {
            for k in 0..3 {
                b.tri_box[t].grow_point(vertex(m.indices[3 * t + k]));
            }
            for a in 0..3 {
                b.centre[t][a] = (b.tri_box[t].lo[a] + b.tri_box[t].hi[a]) / 2.0;
            }
        }
        b.build(0, tri_count);

        // The triangles in the order of the leaves.
        let tri_base = out.triangles.len() / 12;
        for &t in &b.order {
            let v0 = vertex(m.indices[3 * t]);
            let v1 = vertex(m.indices[3 * t + 1]);
            let v2 = vertex(m.indices[3 * t + 2]);
            put_texel(&mut out.triangles, v0, 0.0);
            put_texel(
                &mut out.triangles,
                [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]],
                0.0,
            );
            put_texel(
                &mut out.triangles,
                [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]],
                0.0,
            );
            for k in 0..3 {
                let i = m.indices[3 * t + k] as usize;
                put_texel(
                    &mut out.normals,
                    [m.normals[3 * i], m.normals[3 * i + 1], m.normals[3 * i + 2]],
                    0.0,
                );
            }
        }

        // The inner nodes, numbered in the order met; the root first even when it is a
        // leaf.
        let node_base = out.nodes.len() / 16;
        let mut gpu_index = vec![-1i32; b.nodes.len()];
        let mut next = node_base as i32;
        for (i, n) in b.nodes.iter().enumerate() {
            if n.count == 0 || i == 0 {
                gpu_index[i] = next;
                next += 1;
            }
        }
        out.nodes.resize(next as usize * 16, 0.0);
        let far = Aabb {
            lo: [1e30; 3],
            hi: [1e30; 3],
        };
        let child = |at: &mut [f32], c: i32| {
            let (bounds, reference, count) = if c < 0 {
                (far, 0i32, 0i32)
            } else {
                let n = &b.nodes[c as usize];
                if n.count > 0 {
                    (n.bounds, (tri_base + n.first) as i32, n.count as i32)
                } else {
                    (n.bounds, gpu_index[c as usize], 0)
                }
            };
            at[..3].copy_from_slice(&bounds.lo);
            at[3] = f32::from_bits(reference as u32);
            at[4..7].copy_from_slice(&bounds.hi);
            at[7] = f32::from_bits(count as u32);
        };
        for (i, n) in b.nodes.iter().enumerate() {
            if gpu_index[i] < 0 {
                continue;
            }
            let at = &mut out.nodes[gpu_index[i] as usize * 16..][..16];
            if n.count > 0 {
                // A root that is a leaf.
                child(&mut at[..8], i as i32);
                child(&mut at[8..], -1);
            } else {
                child(&mut at[..8], n.left);
                child(&mut at[8..], n.right);
            }
        }
        out.roots.push(node_base as i32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::pieces;
    use super::*;

    /// Walks a hierarchy as the shader does, counting the triangles its leaves hold.
    fn triangles_under(bvh: &GpuBvh, node: usize, seen: &mut Vec<bool>) {
        for side in 0..2 {
            let at = &bvh.nodes[node * 16 + side * 8..][..8];
            let reference = at[3].to_bits() as i32;
            let count = at[7].to_bits() as i32;
            if at[0] >= 1e29 {
                continue;
            }
            if count > 0 {
                for t in reference..reference + count {
                    assert!(!seen[t as usize], "a triangle in two leaves");
                    seen[t as usize] = true;
                }
            } else {
                assert!(reference as usize > node, "children come after their parent");
                triangles_under(bvh, reference as usize, seen);
            }
        }
    }

    #[test]
    fn every_triangle_is_in_exactly_one_leaf() {
        let meshes = pieces::decode(pieces::PACK).unwrap();
        let bvh = build(&meshes);
        let total: usize = meshes.iter().map(|m| m.indices.len() / 3).sum();
        assert_eq!(bvh.triangles.len(), total * 12);
        assert_eq!(bvh.normals.len(), total * 12);
        assert_eq!(bvh.roots.len(), 6);
        let mut seen = vec![false; total];
        for &root in &bvh.roots {
            triangles_under(&bvh, root as usize, &mut seen);
        }
        assert!(seen.iter().all(|&s| s), "every triangle reached");
        assert!(bvh.nodes.len() / 16 <= 1 << 16, "node indices fit the shader's 16-bit stack");
    }
}
