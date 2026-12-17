//! Interchange reshapes and permutations to expose adjacent reshapes.
//! The temporary view always carries the corresponding permuted LMAD.
use super::{certify, Binding, Engine};
use crate::gpumem::passes::layout;
use crate::gpumem::{
    BasicOp, DimSplice, GpuMem, LetDecMem, MemInfo, NewShape, StmAux, Stms, SubExp, VName,
};

pub(super) fn all(old_rank: usize, shape: &[SubExp]) -> NewShape<SubExp> {
    NewShape {
        splices: vec![DimSplice {
            start: 0,
            remove: old_rank,
            insert: shape.to_vec(),
        }],
        shape: shape.to_vec(),
    }
}

fn permute(mut dec: LetDecMem, order: &[usize]) -> Option<LetDecMem> {
    let MemInfo::MemArray { shape, memory, .. } = &mut dec else {
        return None;
    };
    if order.len() != shape.len() {
        return None;
    }
    *shape = order.iter().map(|&i| shape.get(i).copied()).collect::<Option<_>>()?;
    memory.lmad.dims = order.iter().map(|&i| memory.lmad.dims.get(i).cloned()).collect::<Option<_>>()?;
    Some(dec)
}

fn inverse(perm: &[usize]) -> Vec<usize> {
    let mut order = vec![0; perm.len()];
    for (i, &j) in perm.iter().enumerate() {
        order[j] = i;
    }
    order
}

/// Collapse a suffix to two dimensions and transpose them. Moving the
/// transpose earlier now permutes the two corresponding groups of axes.
fn flip_before(original: &[SubExp], shape: &[SubExp], perm: &[usize]) -> Option<Vec<usize>> {
    let start = perm.len().checked_sub(2)?;
    if !perm[..start].iter().copied().eq(0..start)
        || perm[start..] != [start + 1, start]
        || original.len() <= start + 1
        || shape.len() != perm.len()
        || original[..start] != shape[..start]
    {
        return None;
    }
    let mut order: Vec<_> = (0..original.len()).collect();
    if original[start] == shape[start] {
        order[start..].rotate_left(1);
    } else if original.last() == shape.last() {
        order[start..].rotate_right(1);
    } else {
        return None;
    }
    Some(order)
}

/// A splice that splits one axis can be performed before a permutation by
/// splitting the corresponding original axis and permuting the whole group.
fn flip_after(perm: &[usize], s: &NewShape<SubExp>) -> Option<(NewShape<SubExp>, Vec<usize>)> {
    let mut order = perm.to_vec();
    let mut splices = vec![];
    for sp in &s.splices {
        if sp.remove != 1 {
            return None;
        }
        let j = *order.get(sp.start)?;
        let n = sp.insert.len();
        for i in &mut order {
            if *i > j {
                *i = *i - 1 + n;
            }
        }
        order.splice(sp.start..sp.start + 1, j..j + n);
        splices.push(DimSplice {
            start: j,
            remove: 1,
            insert: sp.insert.clone(),
        });
    }
    if order.len() != s.shape.len() {
        return None;
    }
    let shape = inverse(&order).into_iter().map(|i| s.shape[i]).collect();
    Some((NewShape { splices, shape }, order))
}

impl Engine<'_> {
    pub(super) fn permuted(&self, v: VName, perm: &[usize]) -> Option<LetDecMem> {
        permute(self.types.get(&v)?.clone(), perm)
    }
    pub(super) fn undo_permutation(&self, p: &Binding, perm: &[usize]) -> Option<LetDecMem> {
        permute(p.dec.clone(), &inverse(perm))
    }
    pub(super) fn interchange(
        &mut self,
        out: &mut Stms<GpuMem>,
        aux: &mut StmAux<()>,
        p: &Binding,
        v: VName,
        s: &NewShape<SubExp>,
    ) -> Option<BasicOp> {
        let (BasicOp::Rearrange(view, perm), cs) = self.def(v)? else {
            return None;
        };
        let (BasicOp::Reshape(src, inner), cs0) = self.def(*view)? else {
            return None;
        };
        if inner.is_coercion() || s.is_coercion() {
            return None;
        }
        let original = self.shape_of(*src)?;
        if let Some(order) = flip_before(original, &inner.shape, perm) {
            let dec = self.permuted(*src, &order)?;
            let shape = all(order.len(), &s.shape);
            certify(&mut aux.certs, cs);
            certify(&mut aux.certs, cs0);
            let x = self.emit(out, aux, dec, BasicOp::Rearrange(*src, order));
            Some(BasicOp::Reshape(x, shape))
        } else {
            let (shape, order) = flip_after(perm, s)?;
            let dec = self.undo_permutation(p, &order)?;
            certify(&mut aux.certs, cs);
            certify(&mut aux.certs, cs0);
            let x = self.emit(out, aux, dec, BasicOp::Reshape(*view, shape));
            Some(BasicOp::Rearrange(x, order))
        }
    }
    pub(super) fn reshaped(&self, v: VName, dims: &[SubExp]) -> Option<LetDecMem> {
        let mut dec = self.types.get(&v)?.clone();
        let MemInfo::MemArray { shape, memory, .. } = &mut dec else {
            return None;
        };
        memory.lmad = layout::reshape(&memory.lmad, dims)?;
        *shape = dims.to_vec();
        Some(dec)
    }
}
