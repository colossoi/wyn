//! Logical result roots and their structural projections, shared by TLC and egglog.
use crate::error::{CompilerError, Result};
use crate::types::{strip_existentials, Type, TypeExt, TypeName};
use crate::LookupMap;
use wyn_base::IdArena;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DestinationId(u32);

impl From<u32> for DestinationId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl DestinationId {
    pub fn index(self) -> u32 {
        self.0
    }
}

/// A field path always belongs to one root; projections cannot acquire independent storage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Destination {
    root: DestinationId,
    fields: Vec<u32>,
}

impl Destination {
    pub fn root(&self) -> DestinationId {
        self.root
    }

    pub fn whole(&self) -> Self {
        Self {
            root: self.root,
            fields: Vec::new(),
        }
    }

    pub fn fields(&self) -> &[u32] {
        &self.fields
    }
}

#[derive(Clone, Debug, Default)]
pub struct Destinations(IdArena<DestinationId, Type>);

impl Destinations {
    pub fn alloc(&mut self, ty: Type) -> Destination {
        Destination {
            root: self.0.alloc(ty),
            fields: Vec::new(),
        }
    }

    pub fn ty(&self, destination: &Destination) -> Result<&Type> {
        let Some(mut ty) = self.0.get(destination.root) else {
            return Err(CompilerError::Internal(
                "destination root is not in this program".into(),
            ));
        };
        for &field in &destination.fields {
            let child = match strip_existentials(ty) {
                Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) => {
                    fields.get(field as usize)
                }
                array if array.is_array() && array.array_rank() == Some(1) => match array.array_size() {
                    Some(Type::Constructed(TypeName::Size(count), _)) if (field as usize) < *count => {
                        array.elem_type()
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some(child) = child else {
                return Err(CompilerError::Internal(
                    "destination projection is out of bounds".into(),
                ));
            };
            ty = child;
        }
        Ok(ty)
    }

    pub fn project(&self, parent: &Destination, field: u32) -> Result<Destination> {
        let mut destination = parent.clone();
        destination.fields.push(field);
        self.ty(&destination)?;
        Ok(destination)
    }

    /// Clone roots from this arena, preserving shared projections within one syntax clone.
    pub fn clone_local(
        &mut self,
        destination: &Destination,
        roots: &mut LookupMap<DestinationId, DestinationId>,
    ) -> Destination {
        let root = *roots
            .entry(destination.root)
            .or_insert_with(|| self.0.alloc(self.0[destination.root].clone()));
        Destination {
            root,
            fields: destination.fields.clone(),
        }
    }

    pub fn rewrite_root_type(&mut self, root: DestinationId, map: &mut impl FnMut(&Type) -> Type) {
        self.0[root] = map(&self.0[root]);
    }

    pub fn rewrite_types(&mut self, map: &mut impl FnMut(&Type) -> Type) {
        for (_, ty) in &mut self.0 {
            *ty = map(ty);
        }
    }

    /// One remap is shared across a cloned body. A supplied root may itself be a field.
    pub fn freshen(
        &mut self,
        destination: &Destination,
        roots: &mut LookupMap<DestinationId, Destination>,
    ) -> Result<Destination> {
        self.ty(destination)?;
        let mut replacement = if let Some(root) = roots.get(&destination.root) {
            root.clone()
        } else {
            let Some(ty) = self.0.get(destination.root).cloned() else {
                return Err(CompilerError::Internal(
                    "cannot clone an unknown destination".into(),
                ));
            };
            let root = self.alloc(ty);
            roots.insert(destination.root, root.clone());
            root
        };
        replacement.fields.extend_from_slice(&destination.fields);
        if self.ty(&replacement)? != self.ty(destination)? {
            return Err(CompilerError::Internal(
                "cloned destination changes its type".into(),
            ));
        }
        Ok(replacement)
    }
}

#[cfg(test)]
#[path = "destination_tests.rs"]
mod tests;
