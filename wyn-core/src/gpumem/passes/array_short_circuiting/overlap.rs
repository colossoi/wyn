//! Disjointness of strided regions. Keep products symbolic when the pitch of a
//! matrix is a run-time extent. The proofs use interval bounds, congruences,
//! and subdivision of a dimension whose span overlaps another stride.
use super::access::Bounds;
use super::layout::{constant, Size, I64};
use crate::gpumem::{Lmad, PrimExp, VName};
use crate::op::primitive::{BinOp, IntType, IntValue, PrimValue};
use std::collections::{HashMap, HashSet};

// Monomials are sorted by identity. For example, (rows-1)*cols + cols and
// rows*cols reduce to the same key even when the operands were commuted.
#[derive(Clone, Default, PartialEq, Eq)]
struct Sum(HashMap<Vec<VName>, i128>);

impl Sum {
    fn atom(vars: Vec<VName>, k: i128) -> Self {
        if k == 0 {
            return Self::default();
        }
        Self(HashMap::from([(vars, k)]))
    }

    fn one() -> Self {
        Self::atom(vec![], 1)
    }

    fn from_exp(e: &PrimExp<VName>) -> Option<Self> {
        match e {
            PrimExp::Leaf(v, t) if *t == I64 => Some(Self::atom(vec![*v], 1)),
            PrimExp::Value(PrimValue::Int(IntValue::I64(n))) => Some(Self::atom(vec![], i128::from(*n))),
            PrimExp::BinOp(op, x, y) => {
                let (a, b) = (Self::from_exp(x)?, Self::from_exp(y)?);
                match op {
                    BinOp::Add(IntType::I64, _) => a.plus(&b),
                    BinOp::Sub(IntType::I64, _) => a.minus(&b),
                    BinOp::Mul(IntType::I64, _) => a.times(&b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn accumulate(&mut self, vars: Vec<VName>, k: i128) -> Option<()> {
        let c = self.0.get(&vars).copied().unwrap_or(0).checked_add(k)?;
        if c == 0 {
            self.0.remove(&vars);
        } else {
            self.0.insert(vars, c);
        }
        Some(())
    }

    fn plus(&self, b: &Self) -> Option<Self> {
        let mut result = self.clone();
        for (vs, &k) in &b.0 {
            result.accumulate(vs.clone(), k)?;
        }
        Some(result)
    }

    fn minus(&self, b: &Self) -> Option<Self> {
        let mut result = self.clone();
        for (vs, &k) in &b.0 {
            result.accumulate(vs.clone(), k.checked_neg()?)?;
        }
        Some(result)
    }

    fn times(&self, b: &Self) -> Option<Self> {
        // Avoid exponential expansion of products of unrelated sums.
        if self.0.len().saturating_mul(b.0.len()) > 256 {
            return None;
        }
        let mut result = Self::default();
        for (xs, &x) in &self.0 {
            for (ys, &y) in &b.0 {
                let mut vars = xs.clone();
                vars.extend(ys);
                vars.sort_unstable_by_key(|v| v.0);
                result.accumulate(vars, x.checked_mul(y)?)?;
            }
        }
        Some(result)
    }

    fn number(&self) -> Option<i128> {
        if self.0.is_empty() {
            return Some(0);
        }
        if self.0.len() != 1 {
            return None;
        }
        self.0.get(&Vec::new()).copied()
    }

    fn nonnegative(&self, facts: &Bounds) -> bool {
        self.prove(facts, &mut HashSet::new()).is_some()
    }

    fn prove(&self, facts: &Bounds, seen: &mut HashSet<VName>) -> Option<()> {
        // For a negative term, replace any bounded factor by its upper
        // bound, provided all the other factors are nonnegative.
        let Some((vars, &k)) = self
            .0
            .iter()
            .filter(|(_, k)| **k < 0)
            .min_by(|(x, _), (y, _)| x.iter().map(|v| v.0).cmp(y.iter().map(|v| v.0)))
        else {
            return self.0.keys().flatten().all(|v| facts.nonnegative.contains(v)).then_some(());
        };
        for (i, &v) in vars.iter().enumerate() {
            let Some(limit) = facts.upper.get(&v) else {
                continue;
            };
            let mut rest = vars.clone();
            rest.remove(i);
            if !rest.iter().all(|w| facts.nonnegative.contains(w)) || !seen.insert(v) {
                continue;
            }
            let mut smaller = self.clone();
            smaller.0.remove(vars);
            let substitution = Self::from_exp(&limit.0)?.times(&Self::atom(rest, k))?;
            let ok = smaller.plus(&substitution)?.prove(facts, seen);
            seen.remove(&v);
            if ok.is_some() {
                return ok;
            }
        }
        None
    }

    fn greater(&self, b: &Self, facts: &Bounds) -> bool {
        self.minus(b).and_then(|d| d.minus(&Self::one())).is_some_and(|d| d.nonnegative(facts))
    }

    // Drop whole multiples of a pitch, including symbolic ones (i*n mod n).
    // Any representative of the same congruence class is sufficient.
    fn remainder(&self, period: &Self) -> Option<Self> {
        if self == period {
            return Some(Self::default());
        }
        if period.0.len() != 1 {
            return Some(self.clone());
        }
        let (divisor, &d) = period.0.iter().next()?;
        let d = d.checked_abs()?;
        let mut result = Self::default();
        for (vs, &coefficient) in &self.0 {
            let mut vars = vs.clone();
            let divisible = divisor.iter().all(|v| {
                if let Some(i) = vars.iter().position(|w| v == w) {
                    vars.remove(i);
                    true
                } else {
                    false
                }
            });
            let k = if divisible { coefficient % d } else { coefficient };
            result.accumulate(vs.clone(), k)?;
        }
        Some(result)
    }
}

pub(super) fn nonnegative(x: &Size, facts: &Bounds) -> bool {
    Sum::from_exp(&x.0).is_some_and(|n| n.nonnegative(facts))
}

pub(super) fn less(a: &Size, b: &Size, facts: &Bounds) -> bool {
    let (Some(a), Some(b)) = (Sum::from_exp(&a.0), Sum::from_exp(&b.0)) else {
        return false;
    };
    b.greater(&a, facts)
}

// Compute the endpoint over mathematical integers. Folding here with the
// target's wrapping arithmetic would turn some invalid slices into valid ones.
pub(super) fn endpoint_in_bounds(
    start: &Size,
    length: &Size,
    stride: &Size,
    bound: &Size,
    facts: &Bounds,
) -> bool {
    let endpoint = || {
        let k = Sum::from_exp(&length.0)?.minus(&Sum::one())?;
        let step = Sum::from_exp(&stride.0)?;
        if !k.0.is_empty() && !step.greater(&Sum::default(), facts) && !Sum::default().greater(&step, facts)
        {
            return None;
        }
        let end = Sum::from_exp(&start.0)?.plus(&step.times(&k)?)?;
        Some(end.nonnegative(facts) && Sum::from_exp(&bound.0)?.greater(&end, facts))
    };
    endpoint() == Some(true)
}

pub(super) fn equal(a: &Size, b: &Size) -> bool {
    a == b || matches!((Sum::from_exp(&a.0),Sum::from_exp(&b.0)),(Some(x),Some(y)) if x==y)
}

#[derive(Clone)]
struct Axis {
    stride: Sum,
    count: Sum,
}

impl Axis {
    fn span(&self) -> Option<Sum> {
        self.stride.times(&self.count.minus(&Sum::one())?)
    }
}

#[derive(Clone)]
struct Region {
    base: Sum,
    axes: Vec<Axis>,
}

impl Region {
    fn from_lmad(l: &Lmad, facts: &Bounds) -> Option<Self> {
        let mut base = Sum::from_exp(&l.offset.0)?;
        let mut axes = Vec::new();
        for dim in &l.dims {
            let mut axis = Axis {
                stride: Sum::from_exp(&dim.stride.0)?,
                count: Sum::from_exp(&dim.shape.0)?,
            };
            if axis.stride.0.is_empty() || axis.count == Sum::one() {
                continue;
            }
            if !axis.stride.nonnegative(facts) {
                base = base.plus(&axis.span()?)?;
                axis.stride = Sum::default().minus(&axis.stride)?;
                if !axis.stride.nonnegative(facts) {
                    return None;
                }
            }
            axes.push(axis);
        }
        let mut region = Self { base, axes };
        region.join()?;
        Some(region)
    }

    // Collapse adjacent dense dimensions and merge repeated strides.
    fn join(&mut self) -> Option<()> {
        'again: loop {
            for i in 0..self.axes.len() {
                for j in 0..self.axes.len() {
                    if i == j {
                        continue;
                    }
                    let (a, b) = (&self.axes[i], &self.axes[j]);
                    let count = if a.stride == b.stride {
                        a.count.plus(&b.count)?.minus(&Sum::one())?
                    } else if a.stride.times(&a.count)? == b.stride {
                        a.count.times(&b.count)?
                    } else {
                        continue;
                    };
                    self.axes[i].count = count;
                    self.axes.remove(j);
                    continue 'again;
                }
            }
            return Some(());
        }
    }

    fn width(&self, period: Option<&Sum>) -> Option<Sum> {
        let mut width = Sum::default();
        for axis in &self.axes {
            if let Some(p) = period {
                if axis.stride.remainder(p)?.0.is_empty() {
                    continue;
                }
            }
            width = width.plus(&axis.span()?)?;
        }
        Some(width)
    }

    fn split(&self, i: usize) -> Option<(Self, Self)> {
        let mut head = self.clone();
        let mut tail = self.clone();
        let axis = tail.axes.remove(i);
        tail.base = tail.base.plus(&axis.span()?)?;
        let reduced = axis.count.minus(&Sum::one())?;
        if reduced == Sum::one() {
            head.axes.remove(i);
        } else {
            head.axes[i].count = reduced;
            head.join()?;
        }
        Some((head, tail))
    }
}

fn separated(a: &Region, b: &Region, p: &Sum, facts: &Bounds) -> Option<bool> {
    let gap = b.base.minus(&a.base)?.remainder(p)?;
    let aw = a.width(Some(p))?;
    let bw = b.width(Some(p))?;
    for start in [gap.clone(), gap.plus(p)?] {
        if start.greater(&aw, facts) && p.greater(&start.plus(&bw)?, facts) {
            return Some(true);
        }
    }
    Some(false)
}

fn distinct(a: &Region, b: &Region, facts: &Bounds, depth: u8) -> Option<bool> {
    if a.base.greater(&b.base.plus(&b.width(None)?)?, facts)
        || b.base.greater(&a.base.plus(&a.width(None)?)?, facts)
    {
        return Some(true);
    }
    if a.base == b.base {
        return Some(false);
    }
    let mut gcd = 0i128;
    for d in a.axes.iter().chain(&b.axes) {
        if separated(a, b, &d.stride, facts)? || separated(b, a, &d.stride, facts)? {
            return Some(true);
        }
        let Some(mut n) = d.stride.number() else {
            gcd = 1;
            continue;
        };
        while n != 0 {
            (gcd, n) = (n, gcd % n);
        }
    }
    if gcd > 1 && separated(a, b, &Sum::atom(vec![], gcd), facts)? {
        return Some(true);
    }
    if depth == 0 {
        return Some(false);
    }
    // Like LMAD.disjoint3, peel off a final point when a dimension spans
    // another stride. Both subproblems must prove separation.
    for (x, y) in [(a, b), (b, a)] {
        for (i, axis) in x.axes.iter().enumerate() {
            if !axis.count.greater(&Sum::one(), facts) {
                continue;
            }
            let span = axis.span()?;
            if matches!(axis.count.number(), Some(2..=4))
                || x.axes.iter().chain(&y.axes).any(|d| {
                    d.stride.greater(&axis.stride, facts)
                        && span.minus(&d.stride).is_some_and(|n| n.nonnegative(facts))
                })
            {
                let (head, tail) = x.split(i)?;
                if distinct(&tail, y, facts, depth - 1)? && distinct(&head, y, facts, depth - 1)? {
                    return Some(true);
                }
            }
        }
    }
    Some(false)
}

pub(super) fn disjoint(a: &Lmad, b: &Lmad, facts: &Bounds) -> bool {
    if a.dims.iter().chain(&b.dims).any(|d| constant(&d.shape) == Some(0)) {
        return true;
    }
    let (Some(x), Some(y)) = (Region::from_lmad(a, facts), Region::from_lmad(b, facts)) else {
        return false;
    };
    distinct(&x, &y, facts, 3) == Some(true)
}
