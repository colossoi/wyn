//! Source result types and their storage-buffer layouts.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultKind {
    Value,
    RecordField,
    TupleField,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultScalar {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Bool,
}

impl ResultScalar {
    pub fn bytes(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 | Self::Bool => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultField {
    pub name: String,
    pub offset: u32,
    pub layout: ResultLayout,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResultLayout {
    Scalar(ResultScalar),
    /// Fixed-size vectors, matrix columns, and embedded arrays.
    Sequence {
        element: Box<ResultLayout>,
        count: u32,
        stride: u32,
    },
    Record {
        fields: Vec<ResultField>,
        size: u32,
    },
    Tuple {
        fields: Vec<ResultField>,
        size: u32,
    },
    /// A returned array view. Clients require its logical element range in
    /// the backing buffer; allocation capacity does not determine that range.
    Array {
        element: Box<ResultLayout>,
        stride: u32,
        length: Option<u32>,
    },
    /// An inline pair of little-endian u32 values. The first is a byte
    /// offset from the start of the result buffer. The second is the number
    /// of elements at that offset.
    BufferSlice {
        element: Box<ResultLayout>,
        stride: u32,
    },
    /// A source type whose complete storage layout has not been published.
    Unsupported(String),
}

impl ResultLayout {
    /// Replace a flat array's shape without changing its element storage stride.
    pub fn rectangular(self, dimensions: &[u32]) -> Option<Self> {
        let Self::Array {
            element, mut stride, ..
        } = self
        else {
            return None;
        };
        let mut layout = *element;
        for &count in dimensions.iter().rev() {
            layout = Self::Sequence {
                element: Box::new(layout),
                count,
                stride,
            };
            stride = count.checked_mul(stride)?;
        }
        Some(layout)
    }

    pub fn byte_size(&self) -> Option<u32> {
        match self {
            Self::Scalar(scalar) => Some(scalar.bytes()),
            Self::Sequence { count, stride, .. } => count.checked_mul(*stride),
            Self::Record { size, .. } | Self::Tuple { size, .. } => Some(*size),
            Self::BufferSlice { .. } => Some(8),
            Self::Array { .. } | Self::Unsupported(_) => None,
        }
    }
}
