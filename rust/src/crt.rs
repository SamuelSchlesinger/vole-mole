//! Linear maps used by the CRT VOLE masks, and the bit-matrix transpose.

use std::sync::OnceLock;

use subtle::{Choice, ConditionallySelectable};

use crate::block::Block;
use crate::crt_tables::{F_ROWS, G_ROWS, N_MULT, W_CRT_ROWS, W_GATE_ROWS, W_TREE_ROWS};
use crate::params::{DELTA_BITS, N_MULT_BYTES};

/// The 128-bit row `x · M`, `x` given by its first `rows.len()` bits.
fn row_lift_128(x: Block, rows: &[[u64; 2]]) -> Block {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for (j, r) in rows.iter().enumerate() {
        let c = Choice::from(x.bit(j) as u8);
        lo ^= u64::conditional_select(&0, &r[0], c);
        hi ^= u64::conditional_select(&0, &r[1], c);
    }
    Block::from_u64(lo, hi)
}

pub fn w_crt(x: Block) -> Block {
    row_lift_128(x, &W_CRT_ROWS)
}

pub fn w_tree(x: Block) -> Block {
    row_lift_128(x, &W_TREE_ROWS)
}

pub fn w_gate(row: &[u8; N_MULT_BYTES]) -> Block {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for (&b, chunk) in row.iter().zip(W_GATE_ROWS.chunks_exact(8)) {
        for (bit, r) in chunk.iter().enumerate() {
            let c = Choice::from((b >> bit) & 1);
            lo ^= u64::conditional_select(&0, &r[0], c);
            hi ^= u64::conditional_select(&0, &r[1], c);
        }
    }
    Block::from_u64(lo, hi)
}

/// The 320-bit row `x · M` for a matrix with 320-bit rows, `x` given by its first `rows.len()` bits.
fn row_lift_320(x: Block, rows: &[[u64; 5]]) -> [u64; 5] {
    let mut out = [0u64; 5];
    for (j, r) in rows.iter().enumerate() {
        let c = Choice::from(x.bit(j) as u8);
        for w in 0..5 {
            out[w] ^= u64::conditional_select(&0, &r[w], c);
        }
    }
    out
}

pub fn f_lift(x: Block) -> [u64; 5] {
    row_lift_320(x, &F_ROWS)
}

pub fn g_lift(x: Block) -> [u64; 5] {
    row_lift_320(x, &G_ROWS[..DELTA_BITS])
}

/// `W_CRT_COL_IDX[g][j]`: bits `4*g..4*g+4` of column `j` of `W_CRT`.
static W_CRT_COL_IDX: [[u8; 128]; DELTA_BITS / 4] = {
    let mut idx = [[0u8; 128]; DELTA_BITS / 4];
    let mut g = 0;
    while g < DELTA_BITS / 4 {
        let mut j = 0;
        while j < 128 {
            let mut mask = 0u8;
            let mut k = 0;
            while k < 4 {
                if (W_CRT_ROWS[4 * g + k][j / 64] >> (j % 64)) & 1 == 1 {
                    mask |= 1 << k;
                }
                k += 1;
            }
            idx[g][j] = mask;
            j += 1;
        }
        g += 1;
    }
    idx
};

/// Lift the first `n_blocks` column blocks by `W_CRT` and transpose into `128 * n_blocks` rows.
pub fn w_crt_lift_and_transpose(cols: &[Block], cb: usize, n_blocks: usize) -> Vec<Block> {
    assert!(n_blocks <= cb);
    assert!(cols.len() >= DELTA_BITS * cb);
    let mut rows = crate::block::zeroed(128 * n_blocks);
    let mut a = [0u128; 128];
    for b in 0..n_blocks {
        let mut out = [Block::ZERO; 128];
        for (g, idx) in W_CRT_COL_IDX.iter().enumerate() {
            let c0 = cols[(4 * g) * cb + b];
            let c1 = cols[(4 * g + 1) * cb + b];
            let c2 = cols[(4 * g + 2) * cb + b];
            let c3 = cols[(4 * g + 3) * cb + b];
            let mut t = [Block::ZERO; 16];
            t[1] = c0;
            t[2] = c1;
            t[3] = c0 ^ c1;
            t[4] = c2;
            t[5] = c0 ^ c2;
            t[6] = c1 ^ c2;
            t[7] = t[3] ^ c2;
            t[8] = c3;
            t[9] = c0 ^ c3;
            t[10] = c1 ^ c3;
            t[11] = t[3] ^ c3;
            t[12] = c2 ^ c3;
            t[13] = t[5] ^ c3;
            t[14] = t[6] ^ c3;
            t[15] = t[7] ^ c3;
            for (o, &k) in out.iter_mut().zip(idx) {
                *o ^= t[(k & 15) as usize];
            }
        }
        for c in 0..128 {
            a[c] = out[c].to_u128();
        }
        transpose128(&mut a);
        for r in 0..128 {
            rows[128 * b + r] = Block::from_u128(a[r]);
        }
    }
    rows
}

/// `idx[g][j]`: bits 8g..8g+8 of column j of G.
fn g_column_index() -> &'static [[u8; N_MULT]; DELTA_BITS / 8] {
    static T: OnceLock<Box<[[u8; N_MULT]; DELTA_BITS / 8]>> = OnceLock::new();
    T.get_or_init(|| {
        let mut idx = Box::new([[0u8; N_MULT]; DELTA_BITS / 8]);
        for (i, row) in G_ROWS.iter().enumerate() {
            for j in 0..N_MULT {
                if (row[j / 64] >> (j % 64)) & 1 == 1 {
                    idx[i / 8][j] |= 1 << (i % 8);
                }
            }
        }
        idx
    })
}

/// The gate labels: `out[j] = Σ_i G[i][j] · cols[i]` over the first DELTA_BITS columns.
pub fn g_lift_columns(cols: &[Block]) -> [Block; N_MULT] {
    let idx = g_column_index();
    let mut out = [Block::ZERO; N_MULT];
    for g in 0..DELTA_BITS / 8 {
        let mut t = [Block::ZERO; 256];
        for b in 1..256usize {
            let j = b.trailing_zeros() as usize;
            t[b] = t[b & (b - 1)] ^ cols[8 * g + j];
        }
        for j in 0..N_MULT {
            out[j] ^= t[idx[g][j] as usize];
        }
    }
    out
}

/// Transpose a 128x128 bit matrix: bit c of a[r] moves to bit r of a[c].
pub fn transpose128(a: &mut [u128; 128]) {
    let mut j = 64;
    let mut m: u128 = u64::MAX as u128;
    while j != 0 {
        let mut k = 0;
        while k < 128 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// Transpose blocks `start_block..start_block + n_blocks` of 128 columns (column-major, stride
/// `cb`) into `128 * n_blocks` rows.
pub fn transpose_column_blocks(
    cols: &[Block],
    cb: usize,
    start_block: usize,
    n_blocks: usize,
) -> Vec<Block> {
    assert!(start_block.checked_add(n_blocks).is_some_and(|end| end <= cb));
    assert!(cols.len() >= 128 * cb);
    let mut rows = crate::block::zeroed(128 * n_blocks);
    let mut a = [0u128; 128];
    for b in 0..n_blocks {
        for c in 0..128 {
            a[c] = cols[c * cb + start_block + b].to_u128();
        }
        transpose128(&mut a);
        for r in 0..128 {
            rows[128 * b + r] = Block::from_u128(a[r]);
        }
    }
    rows
}

/// `x mod q` by Barrett reduction, as in faest-arch-opt.
#[inline(always)]
pub fn barrett_reduce(x: u64, q: u64, x64_div_q: u64) -> u64 {
    let xb = Block::from_u64(x, 0);
    let t = Block::clmul_ll(xb, Block::from_u64(x64_div_q, 0));
    x ^ Block::clmul_hl(t, Block::from_u64(q, 0)).lo()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_matches_naive() {
        let mut a = [0u128; 128];
        let mut x = 0x0123456789abcdef_fedcba9876543210u128;
        for v in a.iter_mut() {
            x = x.wrapping_mul(0x2545f4914f6cdd1d_9e3779b97f4a7c15).wrapping_add(7);
            *v = x;
        }
        let orig = a;
        transpose128(&mut a);
        for r in 0..128 {
            for c in 0..128 {
                assert_eq!((a[c] >> r) & 1, (orig[r] >> c) & 1);
            }
        }
    }

    #[test]
    fn lifts_agree() {
        let x = Block::from_u64(0x1234_5678_9abc_def0, 0x00ff_ee00_1122_3344);
        let naive_block = |rows: &[[u64; 2]]| {
            let mut want = Block::ZERO;
            for (j, r) in rows.iter().enumerate() {
                if x.bit(j) == 1 {
                    want ^= Block::from_u64(r[0], r[1]);
                }
            }
            want
        };
        assert_eq!(w_crt(x), naive_block(&W_CRT_ROWS));
        assert_eq!(w_tree(x), naive_block(&W_TREE_ROWS));

        let gate_in: [u8; N_MULT_BYTES] = core::array::from_fn(|i| (i as u8).wrapping_mul(53) ^ 0x3c);
        let mut want_gate = Block::ZERO;
        for (j, r) in W_GATE_ROWS.iter().enumerate() {
            if (gate_in[j / 8] >> (j % 8)) & 1 == 1 {
                want_gate ^= Block::from_u64(r[0], r[1]);
            }
        }
        assert_eq!(w_gate(&gate_in), want_gate);

        // Column lift + transpose of W_CRT matches transposing then lifting each row.
        let cb = 3;
        let cols: Vec<Block> = (0..128 * cb)
            .map(|i| Block::from_u64((i as u64).wrapping_mul(0x9e37_79b9), !(i as u64) << 3))
            .collect();
        let lifted = w_crt_lift_and_transpose(&cols, cb, 2);
        let raw = transpose_column_blocks(&cols, cb, 0, cb);
        for r in 0..256 {
            assert_eq!(lifted[r], w_crt(raw[r]), "row {r}");
        }

        // Column lift of G is the transpose of the row lifts.
        let g_cols: Vec<Block> =
            (0..DELTA_BITS as u64).map(|i| Block::from_u64(i * 0x9e37_79b9, !i << 3)).collect();
        let out = g_lift_columns(&g_cols);
        for r in [0usize, 5, 64, 127] {
            let mut row = 0u128;
            for (i, c) in g_cols.iter().enumerate() {
                row |= (c.bit(r) as u128) << i;
            }
            let lifted = g_lift(Block::from_u128(row));
            for j in 0..N_MULT {
                assert_eq!(out[j].bit(r), (lifted[j / 64] >> (j % 64)) & 1);
            }
        }
    }
}
