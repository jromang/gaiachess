//! The 3D pieces (`assets/pieces3d.bin`): six meshes measured in squares, the base of
//! each centred on the origin, y up, the knight looking towards -z.
//!
//! The pack: `FCG3`, version 1, the piece count (6), the unit (positions are integers
//! over it), each piece's vertex and index counts, the payload's size, then the payload
//! as a raw deflate stream. In the payload, per piece, five planes of delta-coded,
//! zigzagged 16-bit values (x, y, z, then an octahedral normal), low bytes then high
//! bytes; then the indices as varints, each the distance back from the next new vertex
//! (0 introduces it).

/// The kinds of piece, in the order of the meshes in the pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl Kind {
    pub const ALL: [Kind; 6] = [
        Kind::Pawn,
        Kind::Knight,
        Kind::Bishop,
        Kind::Rook,
        Kind::Queen,
        Kind::King,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Debug, Default)]
pub struct PieceMesh {
    /// x, y, z per vertex.
    pub positions: Vec<f32>,
    /// x, y, z per vertex, of length 1.
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    /// The top of the piece, in squares.
    pub height: f32,
    /// The farthest vertex from the vertical axis.
    pub radius: f32,
}

/// The pack embedded in the program.
pub const PACK: &[u8] = include_bytes!("../assets/pieces3d.bin");

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Option<u32> {
        let bytes = self.data.get(self.at..self.at + 4)?;
        self.at += 4;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.at)?;
        self.at += 1;
        Some(b)
    }

    fn varint(&mut self) -> Option<u32> {
        let mut v = 0u32;
        for shift in (0..35).step_by(7) {
            let b = self.u8()?;
            v |= u32::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }

    /// `count` values delta coded, stored as a plane of low bytes then one of high bytes.
    fn planes(&mut self, count: usize) -> Option<Vec<i32>> {
        let bytes = self.data.get(self.at..self.at + 2 * count)?;
        let mut out = Vec::with_capacity(count);
        let mut prev = 0i32;
        for i in 0..count {
            let v = u16::from(bytes[i]) | u16::from(bytes[count + i]) << 8;
            prev += i32::from(v >> 1) ^ -i32::from(v & 1);
            out.push(prev);
        }
        self.at += 2 * count;
        Some(out)
    }
}

/// The six pieces in the order of [`Kind`]; `None` if the data is not a pack of this
/// version.
pub fn decode(data: &[u8]) -> Option<Vec<PieceMesh>> {
    if data.len() < 16 || &data[..4] != b"FCG3" {
        return None;
    }
    let mut h = Reader { data, at: 4 };
    if h.u32()? != 1 {
        return None;
    }
    let count = h.u32()? as usize;
    let unit = 1.0 / h.u32()? as f32;
    if count != 6 {
        return None;
    }
    let mut verts = [0usize; 6];
    let mut indices = [0usize; 6];
    for p in 0..count {
        verts[p] = h.u32()? as usize;
        indices[p] = h.u32()? as usize;
    }
    let payload_size = h.u32()? as usize;
    let raw = miniz_oxide::inflate::decompress_to_vec(&data[h.at..]).ok()?;
    if raw.len() != payload_size {
        return None;
    }

    let mut r = Reader { data: &raw, at: 0 };
    let mut pieces = Vec::with_capacity(count);
    for p in 0..count {
        let comp: Vec<Vec<i32>> = (0..5)
            .map(|_| r.planes(verts[p]))
            .collect::<Option<_>>()?;
        let mut m = PieceMesh {
            positions: Vec::with_capacity(3 * verts[p]),
            normals: Vec::with_capacity(3 * verts[p]),
            ..PieceMesh::default()
        };
        for v in 0..verts[p] {
            let (x, y, z) = (
                comp[0][v] as f32 * unit,
                comp[1][v] as f32 * unit,
                comp[2][v] as f32 * unit,
            );
            m.positions.extend([x, y, z]);
            m.height = m.height.max(y);
            m.radius = m.radius.max((x * x + z * z).sqrt());
            // Octahedral normal.
            let mut nx = comp[3][v] as f32 / 4095.0 * 2.0 - 1.0;
            let mut ny = comp[4][v] as f32 / 4095.0 * 2.0 - 1.0;
            let nz = 1.0 - nx.abs() - ny.abs();
            if nz < 0.0 {
                let ox = nx;
                nx = (1.0 - ny.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
                ny = (1.0 - ox.abs()) * if ny >= 0.0 { 1.0 } else { -1.0 };
            }
            let l = (nx * nx + ny * ny + nz * nz).sqrt();
            m.normals.extend([nx / l, ny / l, nz / l]);
        }
        let mut next = 0u32;
        m.indices.reserve(indices[p]);
        for _ in 0..indices[p] {
            let d = r.varint()?;
            if d > next {
                return None;
            }
            m.indices.push(next - d);
            if d == 0 {
                next += 1;
            }
        }
        if next as usize > verts[p] {
            return None;
        }
        debug_assert!(m.indices.len() % 3 == 0, "a mesh is made of triangles");
        pieces.push(m);
    }
    Some(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_pack_decodes_into_six_sound_meshes() {
        let pieces = decode(PACK).expect("the embedded pack must decode");
        assert_eq!(pieces.len(), 6);
        for (kind, m) in Kind::ALL.iter().zip(&pieces) {
            assert!(!m.indices.is_empty(), "{kind:?} has triangles");
            let vertices = (m.positions.len() / 3) as u32;
            assert!(m.indices.iter().all(|&i| i < vertices), "{kind:?}");
            assert!(m.height > 0.3 && m.height < 2.0, "{kind:?}: {}", m.height);
            assert!(m.radius > 0.1 && m.radius < 0.5, "{kind:?}: {}", m.radius);
        }
        // The king is the tallest piece, the pawn the shortest.
        let tallest = pieces.iter().map(|m| m.height).fold(0.0, f32::max);
        assert_eq!(pieces[Kind::King.index()].height, tallest);
        let shortest = pieces.iter().map(|m| m.height).fold(f32::MAX, f32::min);
        assert_eq!(pieces[Kind::Pawn.index()].height, shortest);
    }

    #[test]
    fn a_damaged_pack_is_refused() {
        assert!(decode(&PACK[..100]).is_none());
        let mut bad = PACK.to_vec();
        bad[0] = b'X';
        assert!(decode(&bad).is_none());
    }
}
