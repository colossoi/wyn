//! Scheduled GPU operations.
use super::expressions::SubExp;
use super::rep::Rep;
use super::syntax::{Body, Certs, GBody, Lambda, Name, Shape, Type, VName};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NoOp {}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum HostOp<R: Rep, Other = NoOp> {
    OtherOp(Other),
    SegOp(SegOp<R>),
    SizeOp(SizeOp),
    /// Sequential code executing on one GPU thread.
    GpuBody(Vec<Type>, Body<R>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SizeClass {
    Threshold {
        path: Vec<(Name, bool)>,
        default: Option<i64>,
    },
    ThreadBlock,
    Grid,
    Tile,
    RegTile,
    SharedMemory,
    Bespoke(Name, i64),
    Registers,
    Cache,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SizeOp {
    GetSize(Name, SizeClass),
    GetSizeMax(SizeClass),
    CmpSizeLe(Name, SizeClass, SubExp),
    CalcNumBlocks {
        width: SubExp,
        max_blocks: Name,
        block_size: SubExp,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SegVirt {
    Virtualized,
    NoVirt,
    /// Every physical thread participates. The listed dimensions are sequential.
    NoVirtFull(Vec<usize>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NumBlocks(pub SubExp);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockSize(pub SubExp);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelGrid {
    pub num_blocks: NumBlocks,
    pub block_size: BlockSize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SegLevel {
    Thread(SegVirt, Option<KernelGrid>),
    Block(SegVirt, Option<KernelGrid>),
    ThreadInBlock(SegVirt),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SegSpace {
    pub flat: VName,
    pub dimensions: Vec<(VName, SubExp)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Commutativity {
    Noncommutative,
    Commutative,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SegBinOp<R: Rep> {
    pub commutativity: Commutativity,
    pub lambda: Lambda<R>,
    pub neutral: Vec<SubExp>,
    pub shape: Shape,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HistOp<R: Rep> {
    pub shape: Shape,
    pub race_factor: SubExp,
    pub destinations: Vec<VName>,
    pub neutral: Vec<SubExp>,
    pub op_shape: Shape,
    pub op: Lambda<R>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResultManifest {
    NoSimplify,
    MaySimplify,
    Private,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelResult {
    Returns(ResultManifest, Certs, SubExp),
    TileReturns {
        certs: Certs,
        /// Total extent and tile extent per dimension.
        dims: Vec<(SubExp, SubExp)>,
        tile: VName,
    },
    RegTileReturns {
        certs: Certs,
        /// Total, block tile and register tile extents per dimension.
        dims: Vec<(SubExp, SubExp, SubExp)>,
        tile: VName,
    },
}

pub type KernelBody<R> = GBody<R, KernelResult>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SegOp<R: Rep> {
    SegMap(SegLevel, SegSpace, Vec<Type>, KernelBody<R>),
    SegRed(SegLevel, SegSpace, Vec<Type>, KernelBody<R>, Vec<SegBinOp<R>>),
    SegScan(SegLevel, SegSpace, Vec<Type>, KernelBody<R>, Vec<SegBinOp<R>>),
    SegHist(SegLevel, SegSpace, Vec<Type>, KernelBody<R>, Vec<HistOp<R>>),
}
