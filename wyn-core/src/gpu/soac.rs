//! Residual array combinators in GPU. These must be lowered before allocation.
use super::{Commutativity, Lambda, Rep, Shape, SubExp, VName};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Soac<R: Rep> {
    Stream(SubExp, Vec<VName>, Vec<SubExp>, Lambda<R>),
    Hist(SubExp, Vec<VName>, Vec<HistOp<R>>, Lambda<R>),
    Jvp(Vec<SubExp>, Vec<SubExp>, Lambda<R>),
    Vjp(Vec<SubExp>, Vec<SubExp>, Lambda<R>),
    Screma(SubExp, Vec<VName>, ScremaForm<R>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScremaForm<R: Rep> {
    pub lambda: Lambda<R>,
    pub scans: Vec<Scan<R>>,
    pub reduces: Vec<Reduce<R>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Scan<R: Rep> {
    pub lambda: Lambda<R>,
    pub neutral: Vec<SubExp>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Reduce<R: Rep> {
    pub commutativity: Commutativity,
    pub lambda: Lambda<R>,
    pub neutral: Vec<SubExp>,
}

/// Unlike a segmented histogram this has no vectorised operator shape.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HistOp<R: Rep> {
    pub shape: Shape,
    pub race_factor: SubExp,
    pub destinations: Vec<VName>,
    pub neutral: Vec<SubExp>,
    pub op: Lambda<R>,
}
