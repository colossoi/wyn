//! Program resource identity and entry-specific ABI exports.
use crate::interface::{Attribute, ResolvedAttribute};
use crate::types::Type;
use crate::{BindingRef, LookupMap, SymbolId};
use wyn_base::IdArena;
use wyn_host::ResourceId;

#[derive(Clone, Debug)]
pub struct Resource {
    pub ty: Type,
    pub backing: Option<ResourceId>,
}

#[derive(Clone, Debug, Default)]
pub struct Resources {
    pub arena: IdArena<ResourceId, Resource>,
    origins: LookupMap<(SymbolId, Vec<usize>), ResourceId>,
    pub interfaces: LookupMap<SymbolId, LookupMap<ResourceId, Vec<ResolvedAttribute>>>,
}

impl Resources {
    pub fn source_id(&self, symbol: SymbolId, fields: &[usize]) -> Option<ResourceId> {
        self.origins.get(&(symbol, fields.to_vec())).copied()
    }

    pub fn descriptor_bindings(&self, entry: SymbolId) -> LookupMap<ResourceId, BindingRef> {
        self.interfaces
            .get(&entry)
            .into_iter()
            .flat_map(|exports| exports.iter())
            .filter_map(|(&resource, attributes)| {
                attributes.iter().find_map(|attribute| match attribute {
                    Attribute::Storage { set, binding, .. }
                    | Attribute::Uniform { set, binding, .. }
                    | Attribute::Texture { set, binding, .. }
                    | Attribute::Sampler { set, binding }
                    | Attribute::StorageImage { set, binding, .. } => {
                        Some((resource, BindingRef::new(*set, *binding)))
                    }
                    _ => None,
                })
            })
            .collect()
    }

    /// Captured projections keep their identity across generated stage parameters.
    pub fn source(&mut self, symbol: SymbolId, fields: &[usize], ty: &Type) -> ResourceId {
        *self.origins.entry((symbol, fields.to_vec())).or_insert_with(|| {
            self.arena.alloc(Resource {
                ty: ty.clone(),
                backing: None,
            })
        })
    }

    pub fn alias(&mut self, symbol: SymbolId, resource: ResourceId) {
        let previous = self.origins.insert((symbol, Vec::new()), resource);
        assert!(
            previous.is_none_or(|previous| previous == resource),
            "resource capture changes identity"
        );
    }
}
