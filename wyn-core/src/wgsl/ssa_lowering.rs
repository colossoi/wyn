//! WGSL SSA-to-text lowering.
//!
//! Entry points carry `@vertex` / `@fragment` / `@compute` attributes;
//! module-scope types and bindings precede function definitions.
//!
//! This file provides:
//! - [`wgsl_mangle`]: injective identifier mangler, aware of WGSL reserved words.
//! - [`validate_wgsl_identifier`]: host-contract identifier validator.
//! - [`TypeEmitter`]: Wyn polytype → WGSL type string, with cached tuple structs.
//! - [`lower`]: entry point.

#![deny(clippy::expect_used, clippy::let_underscore_must_use, clippy::unwrap_used)]

use crate::builtins;
use crate::builtins::{by_id, catalog, BuiltinId};
use crate::err_wgsl;
use crate::err_wgsl_at;
use crate::host;
use crate::interface;
use crate::op;
use crate::ssa;
use crate::structured;
use crate::types;
use crate::EntryId;
use crate::FunctionId;
use crate::ResourceAccess;
use crate::{LookupMap, LookupSet};
use std::fmt::Write as _;
use wyn_host::ResourceId;

use polytype::Type as PolyType;

use crate::ast::{Span, TypeName};
use crate::builtins::lowering::{BuiltinLowering, PrimOp};
use crate::error::Result;
use crate::interface::IoDecoration;
use crate::ssa::storage_function_variants::StorageFunctionVariants;
use crate::ssa::types::{
    ConstantValue, EntryPoint, ExecutionModel, FuncBody, Function, InstKind, ValueId, ValueRef, WynInstNode,
};
use crate::types::as_soa_tuple;
use crate::types::TypeExt;
use crate::wgsl::bindings::is_scalar_literal;
use crate::wgsl::int64_emulation::{self, U64Emulation};
use crate::wgsl::{WgslInt64Mode, WgslOptions};
use crate::BindingRef;

/// Lower an SSA program to a WGSL module. The module contains all entry
/// points (distinguished by `@vertex` / `@fragment` / `@compute`
/// attributes), module-scope types, bindings, and helper functions.
pub fn lower(program: &ssa::stage::WgslReady) -> Result<String> {
    lower_with_options(program, WgslOptions::default())
}

/// Lower an SSA program using an explicit WGSL backend policy.
pub fn lower_with_options(program: &ssa::stage::WgslReady, options: WgslOptions) -> Result<String> {
    Ok(lower_with_abi(program, options)?.source)
}

/// WGSL source plus the WebGPU bindings synthesized while adapting backend
/// features that WGSL does not expose directly.
pub(crate) struct LoweredModule {
    pub source: String,
    pub parameter_blocks: Vec<ParameterBlock>,
}

/// A read-only storage block replacing one compute entry's push constants.
#[derive(Clone, Debug)]
pub(crate) struct ParameterBlock {
    pub entry_point: String,
    pub set: u32,
    pub binding: u32,
    pub size: u32,
    pub members: Vec<ParameterMember>,
}

#[derive(Clone, Debug)]
pub(crate) struct ParameterMember {
    pub name: String,
    pub push_constant_offset: u32,
    pub offset: u32,
    pub size: u32,
}

pub(crate) fn lower_with_abi(
    program: &ssa::stage::WgslReady,
    options: WgslOptions,
) -> Result<LoweredModule> {
    let mut ctx = LowerCtx::new(program, options);
    let source = ctx.lower_program()?;
    let mut blocks = ctx.pc_blocks.values().collect::<Vec<_>>();
    blocks.sort_by_key(|block| (block.set, block.binding));
    let parameter_blocks = blocks
        .into_iter()
        .map(|block| ParameterBlock {
            entry_point: block.entry_point.clone(),
            set: block.set,
            binding: block.binding,
            size: block.size,
            members: block
                .fields
                .iter()
                .map(|field| ParameterMember {
                    name: field.source_name.clone(),
                    push_constant_offset: field.push_constant_offset,
                    offset: field.offset,
                    size: field.size,
                })
                .collect(),
        })
        .collect();
    Ok(LoweredModule {
        source,
        parameter_blocks,
    })
}

// -----------------------------------------------------------------------------
// Identifier mangling
// -----------------------------------------------------------------------------

/// Injective mangle from any Rust/Wyn identifier to a legal WGSL identifier.
pub fn wgsl_mangle(name: &str) -> String {
    let leads_with_alnum =
        name.chars().next().is_some_and(|c| matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9'));
    let mut out = String::with_capacity(name.len() + 2);
    out.push('w');
    if leads_with_alnum {
        out.push('_');
    }
    for c in name.chars() {
        match c {
            'A'..='Z' | 'a'..='z' | '0'..='9' => out.push(c),
            '_' => out.push_str("_U"),
            '.' => out.push_str("_D"),
            '$' => out.push_str("_S"),
            _ => out.push_str(&format!("_X{:x}_", c as u32)),
        }
    }
    if wgsl_keyword_set().contains(out.as_str()) {
        out.push_str("_R");
    }
    out
}

/// Validate that a host-contract name is a legal WGSL identifier.
pub fn validate_wgsl_identifier(name: &str) -> core::result::Result<(), String> {
    if name.is_empty() {
        return Err("identifier must not be empty".to_string());
    }
    let mut chars = name.chars();
    match chars.next() {
        Some('A'..='Z' | 'a'..='z' | '_') => {}
        Some(c) => {
            return Err(format!(
                "identifier '{}' must start with a letter or underscore, got '{}'",
                name, c
            ));
        }
        None => return Err("identifier must not be empty".to_string()),
    }
    for c in chars {
        if !matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '_') {
            return Err(format!(
                "identifier '{}' contains illegal character '{}'",
                name, c
            ));
        }
    }
    if name == "_" || name.starts_with("__") {
        return Err(format!("identifier '{}' is reserved by WGSL", name));
    }
    if wgsl_keyword_set().contains(name) {
        return Err(format!("identifier '{}' is a WGSL keyword", name));
    }
    Ok(())
}

fn wgsl_keyword_set() -> &'static LookupSet<&'static str> {
    use std::sync::OnceLock;
    static SET: OnceLock<LookupSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            // Keywords (WGSL §2.4)
            "alias",
            "break",
            "case",
            "const",
            "const_assert",
            "continue",
            "continuing",
            "default",
            "diagnostic",
            "discard",
            "else",
            "enable",
            "false",
            "fn",
            "for",
            "if",
            "let",
            "loop",
            "override",
            "requires",
            "return",
            "struct",
            "switch",
            "true",
            "var",
            "while",
            // Type predeclared names (§6)
            "array",
            "atomic",
            "bool",
            "f16",
            "f32",
            "i32",
            "mat2x2",
            "mat2x3",
            "mat2x4",
            "mat3x2",
            "mat3x3",
            "mat3x4",
            "mat4x2",
            "mat4x3",
            "mat4x4",
            "ptr",
            "sampler",
            "sampler_comparison",
            "texture_1d",
            "texture_2d",
            "texture_2d_array",
            "texture_3d",
            "texture_cube",
            "texture_cube_array",
            "texture_depth_2d",
            "texture_depth_2d_array",
            "texture_depth_cube",
            "texture_depth_cube_array",
            "texture_depth_multisampled_2d",
            "texture_external",
            "texture_multisampled_2d",
            "texture_storage_1d",
            "texture_storage_2d",
            "texture_storage_2d_array",
            "texture_storage_3d",
            "u32",
            "vec2",
            "vec3",
            "vec4",
            // Reserved words (§2.5) — practical subset.
            "NULL",
            "Self",
            "abstract",
            "active",
            "addressof",
            "as",
            "async",
            "attribute",
            "auto",
            "await",
            "become",
            "binding_array",
            "cast",
            "catch",
            "class",
            "co_await",
            "co_return",
            "co_yield",
            "coherent",
            "column_major",
            "common",
            "compile",
            "compile_fragment",
            "concept",
            "const_cast",
            "consteval",
            "constexpr",
            "constinit",
            "crate",
            "debugger",
            "decltype",
            "delete",
            "demote",
            "demote_to_helper",
            "do",
            "dynamic_cast",
            "enum",
            "explicit",
            "export",
            "extends",
            "extern",
            "external",
            "fallthrough",
            "filter",
            "final",
            "finally",
            "friend",
            "from",
            "fxgroup",
            "get",
            "goto",
            "groupshared",
            "highp",
            "impl",
            "implements",
            "import",
            "inline",
            "instanceof",
            "interface",
            "layout",
            "lowp",
            "macro",
            "macro_rules",
            "match",
            "mediump",
            "meta",
            "mod",
            "module",
            "move",
            "mut",
            "mutable",
            "namespace",
            "new",
            "nil",
            "noexcept",
            "noinline",
            "nointerpolation",
            "noperspective",
            "null",
            "nullptr",
            "of",
            "operator",
            "package",
            "packoffset",
            "partition",
            "pass",
            "patch",
            "pixelfragment",
            "precise",
            "precision",
            "premerge",
            "priv",
            "protected",
            "pub",
            "public",
            "readonly",
            "ref",
            "regardless",
            "register",
            "reinterpret_cast",
            "require",
            "resource",
            "restrict",
            "self",
            "set",
            "shared",
            "sizeof",
            "smooth",
            "snorm",
            "static",
            "static_assert",
            "static_cast",
            "std",
            "subroutine",
            "super",
            "target",
            "template",
            "this",
            "thread_local",
            "throw",
            "trait",
            "try",
            "type",
            "typedef",
            "typeid",
            "typename",
            "typeof",
            "union",
            "unless",
            "unorm",
            "unsafe",
            "unsized",
            "use",
            "using",
            "varying",
            "virtual",
            "volatile",
            "wgsl",
            "where",
            "with",
            "writeonly",
            "yield",
        ]
        .iter()
        .copied()
        .collect()
    })
}

// -----------------------------------------------------------------------------
// Type lowering
// -----------------------------------------------------------------------------

/// Lower Wyn polytypes to WGSL type strings, caching generated tuple structs.
pub struct TypeEmitter {
    tuple_type_cache: LookupMap<String, String>,
    pub tuple_structs: LookupMap<String, Vec<String>>,
    tuple_counter: usize,
    /// Virtual-array range structs, cached by element type string. A
    /// virtual array (produced by `ArrayRange`) lowers to a struct
    /// `{ f0: T, f1: T, f2: T }` holding `(start, step, len)`. The `fN`
    /// names match `Project`'s `.f{index}` emission so start/step/len
    /// project naturally; `Index` and `_w_intrinsic_length` have
    /// dedicated handling.
    virtual_range_cache: LookupMap<String, String>,
    pub virtual_range_structs: Vec<(String, String)>, // (struct_name, elem_ty)
    virtual_range_counter: usize,
    /// `array_variant_bounded` arrays — function-local fixed-capacity
    /// buffer plus a runtime length. Lowers to `{ buffer: array<T, N>,
    /// len: u32 }`. Key: `(elem_wgsl_ty, capacity)`.
    bounded_cache: LookupMap<(String, u32), String>,
    /// `(struct_name, elem_ty, capacity)` for emission.
    pub bounded_structs: Vec<(String, String, u32)>,
    bounded_counter: usize,
    int64_mode: WgslInt64Mode,
    uses_f16: bool,
}

impl Default for TypeEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeEmitter {
    pub fn new() -> Self {
        Self::with_options(WgslOptions::default())
    }

    pub fn with_options(options: WgslOptions) -> Self {
        Self {
            tuple_type_cache: LookupMap::new(),
            tuple_structs: LookupMap::new(),
            tuple_counter: 0,
            virtual_range_cache: LookupMap::new(),
            virtual_range_structs: Vec::new(),
            virtual_range_counter: 0,
            bounded_cache: LookupMap::new(),
            bounded_structs: Vec::new(),
            bounded_counter: 0,
            int64_mode: options.int64_mode,
            uses_f16: false,
        }
    }

    pub fn uses_f16(&self) -> bool {
        self.uses_f16
    }

    /// Look up or create the WGSL struct name for a bounded array with
    /// element type `elem` (already WGSL-lowered) and capacity `n`.
    fn bounded_struct(&mut self, elem: &str, n: u32) -> String {
        let key = (elem.to_string(), n);
        if let Some(name) = self.bounded_cache.get(&key) {
            return name.clone();
        }
        let name = format!("Bounded{}", self.bounded_counter);
        self.bounded_counter += 1;
        self.bounded_cache.insert(key, name.clone());
        self.bounded_structs.push((name.clone(), elem.to_string(), n));
        name
    }

    /// Look up or create the WGSL struct name for a virtual-array range
    /// whose start/step/len are all of `elem`'s WGSL type.
    fn virtual_range_struct(&mut self, elem: &str) -> String {
        if let Some(name) = self.virtual_range_cache.get(elem) {
            return name.clone();
        }
        let name = format!("VirtRange{}", self.virtual_range_counter);
        self.virtual_range_counter += 1;
        self.virtual_range_cache.insert(elem.to_string(), name.clone());
        self.virtual_range_structs.push((name.clone(), elem.to_string()));
        name
    }

    pub fn type_to_wgsl(&mut self, ty: &PolyType<TypeName>) -> Result<String> {
        match ty {
            PolyType::Constructed(name, args) => match name {
                TypeName::Float(16) => {
                    self.uses_f16 = true;
                    Ok("f16".to_string())
                }
                TypeName::Float(32) => Ok("f32".to_string()),
                TypeName::Int(32) => Ok("i32".to_string()),
                TypeName::UInt(32) => Ok("u32".to_string()),
                TypeName::UInt(64) if self.int64_mode == WgslInt64Mode::EmulateU64 => {
                    Ok(int64_emulation::WGSL_U64_TYPE.to_string())
                }
                TypeName::Bool => Ok("bool".to_string()),
                // Opaque GPU resources (v1: 2D float texture + sampler).
                TypeName::Texture2D => Ok("texture_2d<f32>".to_string()),
                TypeName::Sampler => Ok("sampler".to_string()),
                TypeName::Raster => Err(err_wgsl!(
                    "raster<V> reached runtime WGSL type lowering; raster stage tokens must be \
                     eliminated before backend lowering"
                )),
                TypeName::StorageTexture => Err(err_wgsl!(
                    "StorageTexture reached runtime WGSL type lowering; terminal compiler resource \
                     erasure must remove image handles from SSA"
                )),
                TypeName::Float(bits) | TypeName::Int(bits) | TypeName::UInt(bits) if *bits != 32 => Err(
                    err_wgsl!("WGSL does not support {}-bit scalars (found {:?})", bits, ty),
                ),
                TypeName::Unit => Ok("/* unit */".to_string()),
                // Record labels have been erased at the SSA boundary.
                TypeName::Tuple(_) => {
                    let elem_types: Result<Vec<String>> =
                        args.iter().map(|a| self.type_to_wgsl(a)).collect();
                    let elem_types = elem_types?;
                    let sig = elem_types.join(",");
                    if let Some(name) = self.tuple_type_cache.get(&sig) {
                        return Ok(name.clone());
                    }
                    let struct_name = format!("T{}", self.tuple_counter);
                    self.tuple_counter += 1;
                    self.tuple_structs.insert(struct_name.clone(), elem_types);
                    self.tuple_type_cache.insert(sig, struct_name.clone());
                    Ok(struct_name)
                }
                TypeName::Vec => {
                    let elem = self.type_to_wgsl(
                        ty.elem_type().ok_or_else(|| err_wgsl!("Vec type missing elem arg: {:?}", ty))?,
                    )?;
                    let n = ty
                        .vec_size()
                        .ok_or_else(|| err_wgsl!("Vec type has non-concrete size: {:?}", ty))?;
                    if !(2..=4).contains(&n) {
                        return Err(err_wgsl!("WGSL vector size must be 2/3/4, got {}", n));
                    }
                    Ok(format!("vec{}<{}>", n, elem))
                }
                TypeName::Mat => {
                    let elem = self.type_to_wgsl(
                        ty.elem_type().ok_or_else(|| err_wgsl!("Mat type missing elem arg: {:?}", ty))?,
                    )?;
                    let cols = ty
                        .mat_cols()
                        .ok_or_else(|| err_wgsl!("Mat type has non-concrete cols: {:?}", ty))?;
                    let rows = ty
                        .mat_rows()
                        .ok_or_else(|| err_wgsl!("Mat type has non-concrete rows: {:?}", ty))?;
                    if elem != "f32" {
                        return Err(err_wgsl!("WGSL matrices are f32-only (got {})", elem));
                    }
                    Ok(format!("mat{}x{}<{}>", cols, rows, elem))
                }
                TypeName::Array => {
                    let elem = self.type_to_wgsl(
                        ty.elem_type().ok_or_else(|| err_wgsl!("Array type missing elem arg: {:?}", ty))?,
                    )?;
                    // Virtual arrays (ranges) are `{start, step, len}` triples
                    // in the same elem type; lower to a generated struct.
                    if let Some(PolyType::Constructed(TypeName::ArrayVariantVirtual, _)) =
                        ty.array_variant()
                    {
                        return Ok(self.virtual_range_struct(&elem));
                    }
                    // View arrays are runtime `{offset, len}` handles into a
                    // backing storage buffer. The buffer is static (recovered
                    // from the type's region), so the VALUE is just the runtime
                    // pair — modelled as `vec2<u32>` (`.x` = offset, `.y` = len).
                    // (The storage *binding* is declared `array<T>` separately;
                    // this is the type of a view VALUE that flows through lets,
                    // function params, and block params.)
                    if let Some(PolyType::Constructed(TypeName::ArrayVariantView, _)) = ty.array_variant() {
                        let rank = ty.array_rank().unwrap_or(1);
                        return Ok(if rank == 1 {
                            "vec2<u32>".into()
                        } else {
                            format!("array<u32, {}>", rank + 1)
                        });
                    }
                    // Bounded arrays are `{buffer: array<T, N>, len: u32}` —
                    // function-local fixed-capacity buffer plus a runtime
                    // count.
                    if let Some(PolyType::Constructed(TypeName::ArrayVariantBounded, _)) =
                        ty.array_variant()
                    {
                        let n = match ty.array_size() {
                            Some(PolyType::Constructed(TypeName::Size(n), _)) => *n as u32,
                            _ => {
                                return Err(err_wgsl!(
                                    "Bounded array must have Size(N) capacity, got {:?}",
                                    ty
                                ));
                            }
                        };
                        return Ok(self.bounded_struct(&elem, n.max(1)));
                    }
                    match ty.array_size() {
                        Some(PolyType::Constructed(TypeName::Size(n), _)) => {
                            Ok(format!("array<{}, {}>", elem, (*n).max(1)))
                        }
                        // Runtime-sized `array<T>`. Legal in WGSL only at
                        // storage-binding sites; naga will reject it
                        // elsewhere, which is the correct signal.
                        _ => Ok(format!("array<{}>", elem)),
                    }
                }
                _ => Err(err_wgsl!("unsupported type in WGSL lowering: {:?}", ty)),
            },
            _ => Err(err_wgsl!("unsupported type in WGSL lowering: {:?}", ty)),
        }
    }
}

// -----------------------------------------------------------------------------
// Module-level lowering
// -----------------------------------------------------------------------------

// WGSL parses the minus separately: the positive magnitude of i32::MIN
// cannot itself be an i32 literal. Both operands below are representable.
fn i32_literal(value: &str) -> String {
    if value == "-2147483648" {
        "(-2147483647i - 1i)".into()
    } else {
        format!("{value}i")
    }
}

fn wgsl_var(id: ValueId) -> String {
    use crate::ssa::ir::Key;
    let ffi = id.data().as_ffi();
    let idx = ffi & 0xFFFFFFFF;
    let ver = ffi >> 32;
    format!("v{}_{}", idx, ver)
}

fn storage_image_global_name(binding: BindingRef) -> String {
    format!("_img_{}_{}", binding.set, binding.binding)
}

fn storage_buffer_name(binding: BindingRef, writable: bool, mixed: bool) -> String {
    let base = format!("_buf_{}_{}", binding.set, binding.binding);
    if !mixed {
        base
    } else if writable {
        format!("{base}_read_write")
    } else {
        format!("{base}_read")
    }
}

fn wgsl_place(id: ssa::types::PlaceId) -> String {
    use crate::ssa::ir::Key;
    let ffi = id.data().as_ffi();
    let idx = ffi & 0xFFFFFFFF;
    let ver = ffi >> 32;
    format!("p{}_{}", idx, ver)
}

/// True if `ty` is a view-variant array. Its runtime value is an
/// `(offset, len)` function value while its elements live in the static
/// `@group @binding` storage buffer recorded by the type's region.
fn is_view_array_ty(ty: &polytype::Type<TypeName>) -> bool {
    ty.array_variant().is_some_and(types::is_array_variant_view)
}

fn atomic_storage_bindings(program: &ssa::stage::WgslReady) -> LookupSet<(BindingRef, types::Type)> {
    fn collect(
        program: &ssa::stage::WgslReady,
        body: &FuncBody,
        bindings: &mut LookupSet<(BindingRef, types::Type)>,
    ) {
        for (_, atomic) in body.inner.insts.iter() {
            let InstKind::Atomic { place, .. } = &atomic.data else {
                continue;
            };
            let view = body.inner.insts.iter().find_map(|(_, inst)| match &inst.data {
                InstKind::ViewIndex { view, result, .. } if result == place => view.as_ssa(),
                _ => None,
            });
            if let Some(view) = view {
                let ty = body.get_value_type(view);
                if let (Some(binding), Some(element)) = (types::array_view_buffer(ty), ty.elem_type()) {
                    for entry in &program.entry_points {
                        if let Some(binding) = entry.resource_bindings.get(&binding) {
                            bindings.insert((*binding, element.clone()));
                        }
                    }
                }
            }
        }
    }

    let mut bindings = LookupSet::new();
    for function in &program.functions {
        collect(program, &function.body, &mut bindings);
    }
    for entry in &program.entry_points {
        collect(program, &entry.body, &mut bindings);
    }
    bindings
}
struct LowerCtx<'a> {
    program: &'a ssa::stage::WgslReady,
    function_variants: StorageFunctionVariants,
    current_function_names: LookupMap<FunctionId, String>,
    current_storage_accesses: LookupMap<BindingRef, ResourceAccess>,
    storage_access_variants: LookupMap<BindingRef, (bool, bool)>,
    current_entry: Option<EntryId>,
    storage_names: LookupMap<(Option<EntryId>, BindingRef, bool), String>,
    atomic_bindings: LookupSet<(BindingRef, types::Type)>,
    type_emitter: TypeEmitter,
    lowered: LookupSet<String>,
    indent: usize,
    /// Track mangled names for collision detection.
    mangled_names: LookupMap<String, String>,
    /// Entry-point output structs keyed by their field signature
    /// ("attr0+ty0,attr1+ty1,..."). Maps sig → (struct_name, fields).
    /// `fields` is an ordered list of (field_name, attribute_prefix,
    /// wgsl_type) tuples.
    output_structs: LookupMap<String, (String, Vec<(String, String, String)>)>,
    output_struct_counter: usize,
    /// Push-constant block info per entry-point name. Compute entries
    /// whose inputs carry `push_constant_offset` are backed by a read-only
    /// storage block in WGSL (WebGPU has no push constants). Each block holds
    /// one field per push-constant input; fields are keyed by the input
    /// index in `entry.inputs` so `lower_entry_point` can route the
    /// corresponding SSA `ValueId` to `<block_var>.<field_name>`.
    pc_blocks: LookupMap<EntryId, PcBlock>,
    /// If the current compute entry's source declared its own
    /// `#[builtin(global_invocation_id)]` param, this holds that param's
    /// mangled WGSL name. `_w_intrinsic_thread_id()` lowering reads from
    /// this in preference to the synthesized `_wgsl_gid`, since WGSL
    /// rejects duplicate `@builtin` declarations on the same entry.
    wgsl_gid_alias: Option<String>,
    wgsl_workgroup_alias: Option<String>,
    int64_mode: WgslInt64Mode,
    u64_emulation: U64Emulation,
    int_pow: [bool; 2],
}

/// Read-only storage-block stand-in for a compute entry's push-constant inputs.
struct PcBlock {
    entry_point: String,
    struct_name: String,
    var_name: String,
    /// Synthesized `@group(set) @binding(binding)`.
    set: u32,
    binding: u32,
    /// Natural byte size of the emitted storage struct.
    size: u32,
    /// Per push-constant input, preserving source order.
    fields: Vec<PcField>,
}

struct PcField {
    input_index: usize,
    source_name: String,
    wgsl_name: String,
    wgsl_type: String,
    push_constant_offset: u32,
    offset: u32,
    size: u32,
}

impl<'a> LowerCtx<'a> {
    fn new(program: &'a ssa::stage::WgslReady, options: WgslOptions) -> Self {
        let function_variants = StorageFunctionVariants::new(program);
        let mut current_storage_accesses = LookupMap::new();
        let mut storage_access_variants = LookupMap::new();
        for entry in &program.entry_points {
            for (binding, access) in entry.shader_storage_accesses() {
                current_storage_accesses
                    .entry(binding)
                    .and_modify(|current: &mut ResourceAccess| *current = current.merge(access))
                    .or_insert(access);
                let variants = storage_access_variants.entry(binding).or_insert((false, false));
                if access.writes() {
                    variants.1 = true;
                } else {
                    variants.0 = true;
                }
            }
        }
        let atomic_bindings = atomic_storage_bindings(program);
        Self {
            program,
            function_variants,
            current_function_names: LookupMap::new(),
            current_storage_accesses,
            storage_access_variants,
            current_entry: None,
            storage_names: LookupMap::new(),
            atomic_bindings,
            type_emitter: TypeEmitter::with_options(options),
            lowered: LookupSet::new(),
            indent: 0,
            mangled_names: LookupMap::new(),
            output_structs: LookupMap::new(),
            output_struct_counter: 0,
            pc_blocks: LookupMap::new(),
            wgsl_gid_alias: None,
            wgsl_workgroup_alias: None,
            int64_mode: options.int64_mode,
            u64_emulation: U64Emulation::default(),
            int_pow: [false; 2],
        }
    }

    /// Get or create an entry-output struct for a list of
    /// `(attribute_prefix, wgsl_type)` pairs. Attribute prefix includes
    /// the trailing space (e.g. `"@builtin(position) "`).
    fn get_or_create_output_struct(&mut self, fields: Vec<(String, String)>) -> String {
        let sig = fields.iter().map(|(a, t)| format!("{}{}", a, t)).collect::<Vec<_>>().join(",");
        if let Some((name, _)) = self.output_structs.get(&sig) {
            return name.clone();
        }
        let name = format!("VsOut{}", self.output_struct_counter);
        self.output_struct_counter += 1;
        let numbered: Vec<(String, String, String)> =
            fields.into_iter().enumerate().map(|(i, (attr, ty))| (format!("f{}", i), attr, ty)).collect();
        self.output_structs.insert(sig, (name.clone(), numbered));
        name
    }

    fn indent_str(&self) -> String {
        "    ".repeat(self.indent)
    }

    fn addressable_constant_expr(
        &mut self,
        value: &ssa::types::AddressableConstantValue,
    ) -> Result<String> {
        use ssa::types::{AddressableConstantKind, ConstantValue};
        match &value.kind {
            AddressableConstantKind::Scalar(ConstantValue::I32(value)) => {
                Ok(i32_literal(&value.to_string()))
            }
            AddressableConstantKind::Scalar(ConstantValue::U32(value)) => Ok(format!("{value}u")),
            AddressableConstantKind::Scalar(ConstantValue::F32(bits)) => {
                let value = f32::from_bits(*bits);
                if !value.is_finite() {
                    return Err(err_wgsl!("WGSL does not support NaN/Infinity constants: {value}"));
                }
                let text = value.to_string();
                Ok(
                    if text.contains('.') || text.contains('e') || text.contains('E') {
                        format!("{text}f")
                    } else {
                        format!("{text}.0f")
                    },
                )
            }
            AddressableConstantKind::Scalar(ConstantValue::Bool(value))
            | AddressableConstantKind::Bool(value) => Ok(value.to_string()),
            AddressableConstantKind::Signed(literal) => {
                if self.int64_mode == WgslInt64Mode::EmulateU64 && int64_emulation::is_u64(&value.ty) {
                    int64_emulation::lower_literal(literal).map_err(|message| err_wgsl!("{message}"))
                } else {
                    Ok(i32_literal(literal))
                }
            }
            AddressableConstantKind::Unsigned(literal) => {
                if self.int64_mode == WgslInt64Mode::EmulateU64 && int64_emulation::is_u64(&value.ty) {
                    int64_emulation::lower_literal(literal).map_err(|message| err_wgsl!("{message}"))
                } else {
                    Ok(format!("{literal}u"))
                }
            }
            AddressableConstantKind::Float(literal) => {
                let suffix = if matches!(&value.ty, PolyType::Constructed(TypeName::Float(16), _)) {
                    "h"
                } else {
                    "f"
                };
                Ok(
                    if literal.contains('.') || literal.contains('e') || literal.contains('E') {
                        format!("{literal}{suffix}")
                    } else {
                        format!("{literal}.0{suffix}")
                    },
                )
            }
            AddressableConstantKind::Composite(elements) => {
                let elements = elements
                    .iter()
                    .map(|element| self.addressable_constant_expr(element))
                    .collect::<Result<Vec<_>>>()?;
                self.addressable_composite_expr(&value.ty, &elements)
            }
        }
    }

    fn addressable_composite_expr(
        &mut self,
        ty: &PolyType<TypeName>,
        elements: &[String],
    ) -> Result<String> {
        let Some(components) = as_soa_tuple(ty) else {
            let wgsl_ty = self.type_emitter.type_to_wgsl(ty)?;
            return Ok(format!("{}({})", wgsl_ty, elements.join(", ")));
        };
        let mut fields = Vec::with_capacity(components.len());
        for (field, component_ty) in components.iter().enumerate() {
            let projected =
                elements.iter().map(|element| format!("({element}).f{field}")).collect::<Vec<_>>();
            fields.push(self.addressable_composite_expr(component_ty, &projected)?);
        }
        let wgsl_ty = self.type_emitter.type_to_wgsl(ty)?;
        Ok(format!("{}({})", wgsl_ty, fields.join(", ")))
    }

    fn mangle_tracked(&mut self, name: &str) -> Result<String> {
        let mangled = wgsl_mangle(name);
        if let Some(existing) = self.mangled_names.get(&mangled) {
            if existing != name {
                return Err(err_wgsl!(
                    "Identifier mangling collision: '{}' and '{}' both produced '{}'",
                    existing,
                    name,
                    mangled
                ));
            }
        } else {
            self.mangled_names.insert(mangled.clone(), name.to_string());
        }
        Ok(mangled)
    }

    fn lower_program(&mut self) -> Result<String> {
        let storage_declarations = self.storage_buffer_declarations()?;
        // Body: emit referenced functions + entry points into `code`, then
        // prepend accumulated tuple struct declarations and bindings.
        let mut code = String::new();

        // Emit storage-dependent helpers once per distinct entry access
        // signature; ordinary helpers still have exactly one emission.
        for emission in self.function_variants.emissions().to_vec() {
            self.current_entry = Some(emission.entry_context);
            self.current_storage_accesses =
                self.function_variants.accesses_for(emission.entry_context).clone();
            self.current_function_names =
                self.function_variants.names_for_entry(emission.entry_context).clone();
            let function = self
                .program
                .functions
                .iter()
                .find(|function| function.id == emission.function)
                .ok_or_else(|| err_wgsl!("unknown function {}", emission.function))?;
            self.lower_function(function, &emission.name, &mut code)?;
        }

        // Emit entry points.
        for entry in &self.program.entry_points {
            self.current_function_names = self.function_variants.names_for_entry(entry.id).clone();
            self.lower_entry_point(entry, &mut code)?;
        }

        // Module-scope resource declarations are emitted after the generated
        // tuple/record structs below. Pre-register uniform types now so a
        // record used only as an entry resource cannot introduce a `Tn` name
        // after the struct-declaration snapshot has already been written.
        for entry in &self.program.entry_points {
            for input in &entry.inputs {
                if input.uniform_binding().is_some() {
                    self.type_emitter.type_to_wgsl(&input.ty)?;
                }
            }
        }
        for constant in &self.program.addressable_constants {
            self.type_emitter.type_to_wgsl(&constant.value.ty)?;
        }

        let mut output = String::new();
        writeln!(output, "// Generated by the Wyn compiler — WGSL backend")?;
        if self.type_emitter.uses_f16() {
            writeln!(output, "enable f16;")?;
        }
        writeln!(output)?;

        // Tuple struct declarations (cached from type_to_wgsl calls).
        let mut structs: Vec<_> = self.type_emitter.tuple_structs.iter().collect();
        structs.sort_by_key(|(name, _)| (*name).clone());
        for (name, field_types) in structs {
            writeln!(output, "struct {} {{", name)?;
            for (i, ft) in field_types.iter().enumerate() {
                writeln!(output, "    f{}: {},", i, ft)?;
            }
            writeln!(output, "}}")?;
            writeln!(output)?;
        }

        // Virtual-array range struct declarations (from ArrayRange
        // creation sites / `type_to_wgsl` on `Array[_, _, Virtual]`).
        // Field layout mirrors the tuple layout (`f0`/`f1`/`f2`) so
        // `Project` can emit `.fN` without special-casing, matching
        // SPIR-V's `composite_extract` indices 0/1/2 for start/step/len.
        for (name, elem) in &self.type_emitter.virtual_range_structs {
            writeln!(output, "struct {} {{", name)?;
            writeln!(output, "    f0: {},", elem)?;
            writeln!(output, "    f1: {},", elem)?;
            writeln!(output, "    f2: {},", elem)?;
            writeln!(output, "}}")?;
            writeln!(output)?;
        }

        // Bounded-array struct declarations. Field layout mirrors the
        // tuple `f0`/`f1` convention so `Project` reaches buffer/len via
        // `.f0`/`.f1` without special-casing, matching SPIR-V's
        // `composite_extract` indices 0/1.
        for (name, elem, n) in &self.type_emitter.bounded_structs {
            writeln!(output, "struct {} {{", name)?;
            writeln!(output, "    f0: array<{}, {}>,", elem, n)?;
            writeln!(output, "    f1: i32,")?;
            writeln!(output, "}}")?;
            writeln!(output)?;
        }

        // Helpers are registered while lowering reachable bodies above. No
        // emulation support is emitted for ordinary WGSL modules or for u64
        // programs rejected under the default backend policy.
        self.u64_emulation.emit_helpers(&mut output);
        for (used, ty) in self.int_pow.into_iter().zip(["i32", "u32"]) {
            if used {
                // Match SPIR-V's modular integer power, including returning
                // one for negative signed exponents.
                writeln!(output, "fn _wyn_pow_{ty}(base: {ty}, exponent: {ty}) -> {ty} {{")?;
                writeln!(
                    output,
                    "    var b = base; var e = exponent; var result = {ty}(1);"
                )?;
                writeln!(output, "    while e > {ty}(0) {{")?;
                writeln!(output, "        if (e & {ty}(1)) != {ty}(0) {{ result *= b; }}")?;
                writeln!(output, "        b *= b; e >>= 1u;")?;
                writeln!(output, "    }}")?;
                writeln!(output, "    return result;\n}}\n")?;
            }
        }

        // Entry-point output struct declarations — each field carries
        // its `@builtin(...)` or `@location(N)` attribute inline,
        // since WGSL requires the decoration to sit on the struct
        // member rather than a free module-scope variable.
        let mut structs: Vec<_> = self.output_structs.values().collect();
        structs.sort_by_key(|(name, _)| name.clone());
        for (name, fields) in structs {
            writeln!(output, "struct {} {{", name)?;
            for (field_name, attr, ty) in fields {
                writeln!(output, "    {}{}: {},", attr, field_name, ty)?;
            }
            writeln!(output, "}}")?;
            writeln!(output)?;
        }

        // Compile-time-constant arrays hoisted to shared module-scope
        // `var<private>` globals (the WGSL analog of the SPIR-V Private-global
        // hoist): a runtime index addresses one materialization instead of a
        // per-occurrence `var<function>`. Populated while lowering bodies
        // above; emitted here, after the struct declarations its types may
        // reference. Sorted by name for deterministic output.
        for constant in &self.program.addressable_constants {
            let name = format!("_const_global_{}", constant.id.0);
            let ty = self.type_emitter.type_to_wgsl(&constant.value.ty)?;
            let init = self.addressable_constant_expr(&constant.value)?;
            writeln!(output, "var<private> {}: {} = {};", name, ty, init)?;
            writeln!(output)?;
        }

        // Compute push-constant blocks — compiled to `var<storage, read>`
        // bindings since WGSL has no push constants and its uniform
        // address space imposes 16-byte array stride alignment (an
        // `array<u32, N>` field would be rejected). Storage-read
        // bindings accept natural scalar/array strides. Each compute
        // entry with `push_constant_offset`-tagged inputs gets its own
        // struct and binding. Sorted by binding for determinism.
        let mut blocks: Vec<_> = self.pc_blocks.values().collect();
        blocks.sort_by_key(|b| (b.set, b.binding));
        for b in blocks {
            writeln!(output, "struct {} {{", b.struct_name)?;
            for field in &b.fields {
                writeln!(output, "    {}: {},", field.wgsl_name, field.wgsl_type)?;
            }
            writeln!(output, "}}")?;
            writeln!(output)?;
            writeln!(
                output,
                "@group({}) @binding({}) var<storage, read> {}: {};",
                b.set, b.binding, b.var_name, b.struct_name
            )?;
            writeln!(output)?;
        }

        output.push_str(&storage_declarations);

        self.emit_remaining_declarations(&mut output)?;
        output.push_str(&code);
        Ok(output)
    }

    /// Share globals only when binding, access, and element type agree. Entries
    /// may reuse a descriptor slot with different types; their bodies and helper
    /// variants select the declaration belonging to their entry context.
    fn storage_buffer_declarations(&mut self) -> Result<String> {
        let mut synth: LookupMap<(BindingRef, bool, String, bool), Vec<EntryId>> = LookupMap::new();
        for entry in &self.program.entry_points {
            let accesses = entry.shader_storage_accesses();
            // Explicit compiler-inserted bindings (e.g. parallelize's
            // partial-sum buffer).
            for sb in &entry.storage_bindings {
                let ty_str = self.type_emitter.type_to_wgsl(&sb.elem_ty)?;
                synth
                    .entry((
                        sb.binding,
                        accesses[&sb.binding].writes(),
                        ty_str,
                        accesses[&sb.binding].writes()
                            && self.atomic_bindings.contains(&(sb.binding, sb.elem_ty.clone())),
                    ))
                    .or_default()
                    .push(entry.id);
            }
            // Entry inputs marked with storage_binding — compute shader
            // runtime-sized array parameters. The element type is the
            // array element type; the WGSL binding holds the full
            // `array<T>`.
            for input in &entry.inputs {
                if let Some(br) = input.storage_binding() {
                    let elem_ty = input
                        .ty
                        .elem_type()
                        .ok_or_else(|| {
                            err_wgsl!("storage-bound input '{}' has no element type", input.name)
                        })?
                        .clone();
                    let ty_str = self.type_emitter.type_to_wgsl(&elem_ty)?;
                    let atomic = accesses[&br].writes() && self.atomic_bindings.contains(&(br, elem_ty));
                    synth.entry((br, accesses[&br].writes(), ty_str, atomic)).or_default().push(entry.id);
                }
            }
            // Entry outputs likewise. For scalar-valued compute outputs
            // (e.g. reduce → f32), the user-level type isn't an array
            // but the underlying binding still holds a runtime-sized
            // array of that scalar — the SOAC parallelize pass packs
            // the result into a single-element slot.
            for out in &entry.outputs {
                if let Some(br) = out.storage_binding() {
                    // Array-shaped output (`[]T`) → elem is `T`; scalar / vec /
                    // struct-valued compute output (e.g. reduce → f32) packs
                    // into a single-element `[]T` binding where `out.ty` IS
                    // the elem. `array_elem` returns None for the latter.
                    let elem_ty = match types::array_elem(&out.ty) {
                        Some(elem) => elem.clone(),
                        None => out.ty.clone(),
                    };
                    let ty_str = self.type_emitter.type_to_wgsl(&elem_ty)?;
                    let atomic = accesses[&br].writes() && self.atomic_bindings.contains(&(br, elem_ty));
                    synth.entry((br, accesses[&br].writes(), ty_str, atomic)).or_default().push(entry.id);
                }
            }
        }
        // Sort for determinism.
        let mut synth_sorted: Vec<_> = synth.into_iter().collect();
        synth_sorted.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut type_counts = LookupMap::new();
        for ((br, writable, _, _), _) in &synth_sorted {
            *type_counts.entry((*br, *writable)).or_insert(0) += 1;
        }
        let mut type_indices = LookupMap::new();
        let mut output = String::new();
        for ((br, writable, elem_ty, atomic), entries) in synth_sorted {
            let (set, binding) = (br.set, br.binding);
            let access = if writable { "read_write" } else { "read" };
            let elem_ty = if atomic { format!("atomic<{}>", elem_ty) } else { elem_ty };
            let mixed = self
                .storage_access_variants
                .get(&br)
                .is_some_and(|(read_only, read_write)| *read_only && *read_write);
            let mut name = storage_buffer_name(br, writable, mixed);
            if type_counts[&(br, writable)] > 1 {
                let index = type_indices.entry((br, writable)).or_insert(0);
                name = format!("{name}_type_{index}");
                *index += 1;
            }
            for entry in entries {
                let key = (Some(entry), br, writable);
                if self.storage_names.get(&key).is_some_and(|previous| previous != &name) {
                    return Err(err_wgsl!(
                        "entry {:?} has conflicting storage types at {}",
                        entry,
                        br
                    ));
                }
                self.storage_names.insert(key, name.clone());
            }
            self.storage_names.entry((None, br, writable)).or_insert_with(|| name.clone());
            writeln!(
                output,
                "@group({}) @binding({}) var<storage, {}> {}: array<{}>;",
                set, binding, access, name, elem_ty
            )?;
            writeln!(output)?;
        }
        Ok(output)
    }

    fn emit_remaining_declarations(&mut self, output: &mut String) -> Result<()> {
        // Workgroup IDs are local to an entry point; WGSL declarations are not.
        let mut wg_arrays: std::collections::BTreeMap<(EntryId, u32), (String, u32)> =
            std::collections::BTreeMap::new();
        for entry in &self.program.entry_points {
            for (_, inst) in entry.body.inner.insts.iter() {
                if let InstKind::Op {
                    tag: op::OpTag::StorageView(op::PureViewSource::Workgroup { id, count }),
                    ..
                } = &inst.data
                {
                    let Some(result) = inst.result else {
                        return Err(err_wgsl!(
                            "workgroup StorageView instruction is missing its result"
                        ));
                    };
                    let view_ty = entry.body.get_value_type(result);
                    // Array-shaped workgroup view → elem; scalar / vec /
                    // struct-shaped (single-element reduce) → view IS the elem.
                    let elem_ty = match types::array_elem(view_ty) {
                        Some(elem) => elem.clone(),
                        None => view_ty.clone(),
                    };
                    let elem_str = self.type_emitter.type_to_wgsl(&elem_ty)?;
                    wg_arrays.entry((entry.id, *id)).or_insert((elem_str, *count));
                }
            }
        }
        for ((entry, id), (elem_str, count)) in wg_arrays {
            writeln!(
                output,
                "var<workgroup> _wg_{}_{}: array<{}, {}>;",
                entry.0, id, elem_str, count
            )?;
            writeln!(output)?;
        }

        // Entry-param `#[uniform(set, binding)]` declarations become
        // module-scope `var<uniform>` in WGSL. The variable's name is
        // the mangled form of the param name so it matches body
        // references. Dedupe by mangled name across entries — same
        // name in two entries must agree on (set, binding, type).
        let mut uniforms: LookupMap<String, (u32, u32, String)> = LookupMap::new();
        for entry in &self.program.entry_points {
            for input in &entry.inputs {
                if let Some(br) = input.uniform_binding() {
                    let (set, binding) = (br.set, br.binding);
                    let ty_str = self.type_emitter.type_to_wgsl(&input.ty)?;
                    let key = self.mangle_tracked(&input.name)?;
                    if let Some(prev) = uniforms.get(&key) {
                        if *prev != (set, binding, ty_str.clone()) {
                            return Err(err_wgsl!(
                                "uniform '{}' declared with conflicting (set, binding, type) across entries",
                                input.name
                            ));
                        }
                    }
                    uniforms.insert(key, (set, binding, ty_str));
                }
            }
        }
        let mut uniforms_sorted: Vec<_> = uniforms.into_iter().collect();
        uniforms_sorted.sort_by_key(|(_, (set, binding, _))| (*set, *binding));
        for (name, (set, binding, ty_str)) in uniforms_sorted {
            writeln!(
                output,
                "@group({}) @binding({}) var<uniform> {}: {};",
                set, binding, name, ty_str
            )?;
            writeln!(output)?;
        }

        // Entry-param `#[texture]` / `#[sampler]` declarations become
        // module-scope handle vars (no address space). Same dedupe-by-name
        // discipline as uniforms. The WGSL type comes from the param type
        // (`texture_2d<f32>` / `sampler`).
        let mut handles: LookupMap<String, (u32, u32, String)> = LookupMap::new();
        for entry in &self.program.entry_points {
            for input in &entry.inputs {
                let set_binding = input.texture_binding().or(input.sampler_binding());
                if let Some(br) = set_binding {
                    let (set, binding) = (br.set, br.binding);
                    let ty_str = self.type_emitter.type_to_wgsl(&input.ty)?;
                    let key = self.mangle_tracked(&input.name)?;
                    if let Some(prev) = handles.get(&key) {
                        if *prev != (set, binding, ty_str.clone()) {
                            return Err(err_wgsl!(
                                "texture/sampler '{}' declared with conflicting (set, binding, type) \
                                 across entries",
                                input.name
                            ));
                        }
                    }
                    handles.insert(key, (set, binding, ty_str));
                }
            }
        }
        let mut handles_sorted: Vec<_> = handles.into_iter().collect();
        handles_sorted.sort_by_key(|(_, (set, binding, _))| (*set, *binding));
        for (name, (set, binding, ty_str)) in handles_sorted {
            writeln!(
                output,
                "@group({}) @binding({}) var {}: {};",
                set, binding, name, ty_str
            )?;
            writeln!(output)?;
        }

        // Storage-image bindings. WGSL renders the format and access
        // mode on the binding's type: `texture_storage_2d<format,
        // access>`. Resource identity is the binding, not an entry-local
        // parameter name, so shared bindings receive one canonical global.
        let mut storage_images: LookupMap<BindingRef, String> = LookupMap::new();
        for entry in &self.program.entry_points {
            for input in &entry.inputs {
                let Some((br, format, access)) = input.storage_image_binding() else {
                    continue;
                };
                let ty_str = format!(
                    "texture_storage_2d<{}, {}>",
                    wgsl_storage_image_format(format),
                    wgsl_storage_access(access),
                );
                if let Some(previous_ty) = storage_images.get(&br) {
                    if previous_ty != &ty_str {
                        return Err(err_wgsl!(
                            "storage_image binding ({}, {}) has conflicting format/access across entries",
                            br.set,
                            br.binding
                        ));
                    }
                }
                storage_images.insert(br, ty_str);
            }
        }
        let mut storage_images_sorted: Vec<_> = storage_images.into_iter().collect();
        storage_images_sorted.sort_by_key(|(binding, _)| (binding.set, binding.binding));
        for (binding, ty_str) in storage_images_sorted {
            writeln!(
                output,
                "@group({}) @binding({}) var {}: {};",
                binding.set,
                binding.binding,
                storage_image_global_name(binding),
                ty_str
            )?;
            writeln!(output)?;
        }

        Ok(())
    }

    fn lower_function(&mut self, func: &Function, emitted_name: &str, output: &mut String) -> Result<()> {
        if func.linkage_name.is_some() {
            // Extern functions cross-reference another shader language; we
            // can't emit them from SSA. Skip — the Wyn frontend should have
            // warned already.
            return Ok(());
        }
        if self.lowered.contains(emitted_name) {
            return Ok(());
        }
        self.lowered.insert(emitted_name.to_string());

        let body = &func.body;
        let name = self.mangle_tracked(emitted_name)?;
        // View-array params are runtime `(offset, len)` handles, emitted as
        // `vec2<u32>`. Their backing binding is static in the array type's
        // trailing region argument, so indexing resolves the module-scope
        // buffer from the parameter type.
        let mut params = Vec::with_capacity(body.params().len());
        for (value_id, ty) in body.params() {
            let ty_str = self.type_emitter.type_to_wgsl(ty)?;
            let emitted_name = wgsl_var(value_id);
            params.push(format!("{}: {}", emitted_name, ty_str));
        }

        if let Some(place) = body.destination {
            let ty = self.type_emitter.type_to_wgsl(body.place_elem_ty(place))?;
            params.push(format!("_result: ptr<function, {}>", ty));
        }
        writeln!(output, "fn {}({}) {{", name, params.join(", "))?;
        self.indent += 1;

        let mut body_ctx = BodyLowerCtx::new(self, body, func.span);
        body_ctx.lower(output)?;

        self.indent -= 1;
        writeln!(output, "}}")?;
        writeln!(output)?;
        Ok(())
    }

    fn lower_entry_point(&mut self, entry: &EntryPoint, output: &mut String) -> Result<()> {
        self.current_entry = Some(entry.id);
        self.current_storage_accesses = entry.shader_storage_accesses();
        let body = &entry.body;

        // Build the entry attribute (`@vertex`, `@fragment`, `@compute ...`).
        let entry_attr = match &entry.execution_model {
            ExecutionModel::Vertex => "@vertex".to_string(),
            ExecutionModel::Fragment => "@fragment".to_string(),
            ExecutionModel::Compute { local_size } => format!(
                "@compute @workgroup_size({}, {}, {})",
                local_size.0, local_size.1, local_size.2
            ),
        };
        let stage_is_fragment = matches!(entry.execution_model, ExecutionModel::Fragment);
        let stage_is_vertex = matches!(entry.execution_model, ExecutionModel::Vertex);

        // Parameters: one per entry input. Each gets an attribute based on
        // its decoration (@builtin(...) or @location(N)). Interface names
        // are mapped to the corresponding SSA parameter identities.
        //
        // When a builtin's WGSL-mandated type differs from Wyn's declared
        // type (e.g. vertex_index must be `u32`, but Wyn may declare it
        // `i32`), we emit the param under an internal name with the WGSL
        // type and queue a cast statement at the start of the body that
        // binds the user's name to the converted value.
        let mut param_strs: Vec<String> = Vec::new();
        // Each entry: (user_mangled_name, internal_name, user_ty_str).
        let mut builtin_casts: Vec<(String, String, String)> = Vec::new();
        // Build a push-constant block for this entry if any input carries
        // `push_constant_offset`. SPIR-V packs these into a PushConstant
        // storage-class struct; WGSL has no push constants, so we emit
        // a read-only storage block instead. Collected here so
        // `lower_program`'s module-scope pass can emit the struct + binding.
        let pc_inputs: Vec<(usize, &interface::EntryInput)> =
            entry.inputs.iter().enumerate().filter(|(_, inp)| inp.push_constant().is_some()).collect();
        let pc_block: Option<PcBlock> = if !pc_inputs.is_empty() {
            // Synthetic (set, binding) chosen to avoid colliding with
            // user-declared storage/uniform bindings: set = 1 (user
            // bindings conventionally sit at set 0), binding counts up
            // per entry that needs a block.
            let binding = self.pc_blocks.len() as u32;
            let struct_name = format!("_PcBlock{}", binding);
            let var_name = format!("_pc{}", binding);
            let field_types = pc_inputs.iter().map(|(_, input)| &input.ty).collect::<Vec<_>>();
            let layout = ssa::layout::std430_struct_layout(&field_types).ok_or_else(|| {
                err_wgsl!(
                    "entry '{}': push-constant inputs cannot be represented by a WGSL storage parameter block",
                    entry.name
                )
            })?;
            let mut fields = Vec::new();
            for ((i, inp), &offset) in pc_inputs.iter().zip(&layout.member_offsets) {
                // Mangle through the same pass the rest of the backend
                // uses — raw user names may collide with WGSL reserved
                // words like `target` or `loop`.
                let field_name = self.mangle_tracked(&inp.name)?;
                let ty_str = self.type_emitter.type_to_wgsl(&inp.ty)?;
                let Some(slot) = inp.push_constant() else {
                    return Err(err_wgsl!(
                        "push-constant input `{}` is missing its ABI slot",
                        inp.name
                    ));
                };
                fields.push(PcField {
                    input_index: *i,
                    source_name: inp.name.clone(),
                    wgsl_name: field_name,
                    wgsl_type: ty_str,
                    push_constant_offset: slot.offset,
                    offset,
                    size: slot.size,
                });
            }
            Some(PcBlock {
                entry_point: entry.name.clone(),
                struct_name,
                var_name,
                set: 1,
                binding,
                size: layout.size,
                fields,
            })
        } else {
            None
        };

        for input in &entry.inputs {
            // Storage-backed inputs (compute shader runtime-sized array
            // params) become module-scope bindings, not function params.
            if input.storage_binding().is_some() {
                continue;
            }
            // Push-constant inputs are routed through the synthesized
            // uniform block — no function parameter emitted.
            if input.push_constant().is_some() {
                continue;
            }
            // `#[uniform]`-attributed inputs become module-scope
            // `var<uniform>` declarations; the body references them by
            // name directly.
            if input.uniform_binding().is_some() {
                continue;
            }
            // `#[texture]` / `#[sampler]` / `#[storage_image]` inputs
            // become module-scope handle vars (emitted in `lower_program`);
            // the body references them by the same mangled name, so no
            // function param.
            if input.texture_binding().is_some()
                || input.sampler_binding().is_some()
                || input.storage_image_binding().is_some()
            {
                continue;
            }
            let param_name = &input.name;
            let mangled_name = self.mangle_tracked(&param_name)?;
            let user_ty_str = self.type_emitter.type_to_wgsl(&input.ty)?;
            let (attr, param_ty_str, internal_name) = match input.decoration() {
                Some(IoDecoration::BuiltIn(b)) => {
                    let wgsl_b = map_builtin_to_wgsl(&b, stage_is_fragment).ok_or_else(|| {
                        err_wgsl!(
                            "entry input {}: WGSL has no @builtin mapping for {:?}",
                            param_name,
                            b
                        )
                    })?;
                    let attr = format!("@builtin({}) ", wgsl_b);
                    match wgsl_builtin_type(&b) {
                        Some(required) if required != user_ty_str => {
                            let internal = format!("_builtin_{}", wgsl_b);
                            builtin_casts.push((
                                mangled_name.clone(),
                                internal.clone(),
                                user_ty_str.clone(),
                            ));
                            (attr, required.to_string(), internal)
                        }
                        _ => (attr, user_ty_str.clone(), mangled_name.clone()),
                    }
                }
                Some(IoDecoration::Location(n)) => (
                    location_attribute(n, &input.ty, stage_is_fragment),
                    user_ty_str.clone(),
                    mangled_name.clone(),
                ),
                None => (String::new(), user_ty_str.clone(), mangled_name.clone()),
            };
            param_strs.push(format!("{}{}: {}", attr, internal_name, param_ty_str));
        }

        // Return type: either a single output with a decoration, or a
        // generated struct for multi-output fragment shaders. Compute
        // shaders have no function-return value (outputs bind at module
        // scope via `@group/@binding`).
        //
        // Filter out storage-backed outputs before counting — they're
        // written via `Store` to module-scope bindings, not returned.
        // Indices (into `entry.outputs`) of the non-storage outputs, so
        // we can route `OutputPtr { index: N }` to the right struct field
        // for multi-output entries.
        let non_storage_outputs: Vec<(usize, &interface::EntryOutput)> =
            entry.outputs.iter().enumerate().filter(|(_, o)| o.storage_binding().is_none()).collect();
        // For multi-output: the generated struct name and the per-output
        // field mapping (orig_index → field_name), which pre-declares
        // `var _out_struct: VsOutN;` in the body prelude and routes
        // `OutputPtr` targets into its fields.
        let mut multi_output_struct: Option<(String, LookupMap<usize, String>)> = None;
        let (ret_type_str, is_compute_void) = match entry.execution_model {
            ExecutionModel::Compute { .. } => (String::new(), true),
            _ => {
                if non_storage_outputs.is_empty() {
                    return Err(err_wgsl!(
                        "entry '{}' has no non-storage outputs but is not a compute shader",
                        entry.name
                    ));
                }
                if non_storage_outputs.len() == 1 {
                    let (_, out) = non_storage_outputs[0];
                    let ty_str = self.type_emitter.type_to_wgsl(&out.ty)?;
                    let attr = match out.decoration() {
                        Some(IoDecoration::BuiltIn(b)) => {
                            let wgsl_b = map_builtin_to_wgsl(&b, stage_is_fragment).ok_or_else(|| {
                                err_wgsl!("entry output: WGSL has no @builtin mapping for {:?}", b)
                            })?;
                            format!("@builtin({}) ", wgsl_b)
                        }
                        Some(IoDecoration::Location(n)) => location_attribute(n, &out.ty, stage_is_vertex),
                        // A `#[target(name)]` render output takes its color
                        // attachment slot from its position in the return tuple.
                        None => String::new(),
                    };
                    (format!("{}{}", attr, ty_str), false)
                } else {
                    // Multi-output: pack outputs into a generated struct.
                    // Each field carries its own `@builtin(...)` or
                    // `@location(N)` attribute (WGSL requires these on
                    // struct members, not on the return type).
                    let mut field_specs: Vec<(String, String)> = Vec::new();
                    let mut index_to_field: LookupMap<usize, String> = LookupMap::new();
                    for (orig_index, out) in &non_storage_outputs {
                        let ty_str = self.type_emitter.type_to_wgsl(&out.ty)?;
                        let attr = match out.decoration() {
                            Some(IoDecoration::BuiltIn(b)) => {
                                let wgsl_b =
                                    map_builtin_to_wgsl(&b, stage_is_fragment).ok_or_else(|| {
                                        err_wgsl!("entry output: WGSL has no @builtin mapping for {:?}", b)
                                    })?;
                                format!("@builtin({}) ", wgsl_b)
                            }
                            Some(IoDecoration::Location(n)) => {
                                location_attribute(n, &out.ty, stage_is_vertex)
                            }
                            None => {
                                return Err(err_wgsl!(
                                    "entry '{}' output #{} has no decoration; multi-output \
                                     WGSL entries require `@builtin(...)`, `@location(N)`, or \
                                     `#[target(name)]` on every field",
                                    entry.name,
                                    orig_index
                                ));
                            }
                        };
                        field_specs.push((attr, ty_str));
                    }
                    let struct_name = self.get_or_create_output_struct(field_specs);
                    // Field names (`f0`, `f1`, ...) are assigned in
                    // `get_or_create_output_struct` by struct-field
                    // position, which mirrors the order we pushed above
                    // (i.e. the order of `non_storage_outputs`).
                    for (pos, (orig_index, _)) in non_storage_outputs.iter().enumerate() {
                        index_to_field.insert(*orig_index, format!("_out_struct.f{}", pos));
                    }
                    multi_output_struct = Some((struct_name.clone(), index_to_field));
                    (struct_name, false)
                }
            }
        };

        // Compute shaders always get a synthetic
        // `@builtin(global_invocation_id) _wgsl_gid: vec3<u32>` parameter
        // so `_w_intrinsic_thread_id()` can read `_wgsl_gid.x`. Skip if
        // the user already declared one with `#[builtin(global_invocation_id)]`
        // — WGSL rejects duplicate `@builtin` declarations on the same
        // entry, and the intrinsic dispatch can read from the user's
        // param via the alias added below.
        self.wgsl_gid_alias = None;
        self.wgsl_workgroup_alias = None;
        if entry.execution_model.is_compute() {
            let user_gid = entry.inputs.iter().find(|i| {
                matches!(
                    i.decoration(),
                    Some(IoDecoration::BuiltIn(spirv::BuiltIn::GlobalInvocationId))
                )
            });
            if let Some(input) = user_gid {
                let mangled = self.mangle_tracked(&input.name)?;
                self.wgsl_gid_alias = Some(mangled);
            } else {
                param_strs.push("@builtin(global_invocation_id) _wgsl_gid: vec3<u32>".to_string());
            }
            let known = catalog().known();
            for (id, builtin, name) in [
                (known.subgroup_id, "subgroup_id", "_wgsl_subgroup"),
                (known.num_subgroups, "num_subgroups", "_wgsl_subgroups"),
            ] {
                if body.inner.insts.iter().any(|(_, inst)| {
                    matches!(&inst.data,
                    InstKind::Op { tag: op::OpTag::Intrinsic { id: found, .. }, .. } if *found == id)
                }) {
                    param_strs.push(format!("@builtin({builtin}) {name}: u32"));
                }
            }
            // Likewise `_w_intrinsic_local_id()` → `_wgsl_lid.x`, the thread's
            // index within its workgroup (used by the workgroup-parallel
            // phase2 reduce for shared-memory addressing).
            param_strs.push("@builtin(local_invocation_id) _wgsl_lid: vec3<u32>".to_string());
            // Likewise for `_w_intrinsic_num_workgroups()` → `_wgsl_nwg.x`,
            // the runtime dispatch grid width the parallelize chunk math
            // divides the input by.
            param_strs.push("@builtin(num_workgroups) _wgsl_nwg: vec3<u32>".to_string());
            if let Some(input) = entry.inputs.iter().find(|input| {
                matches!(
                    input.decoration(),
                    Some(IoDecoration::BuiltIn(spirv::BuiltIn::WorkgroupId))
                )
            }) {
                self.wgsl_workgroup_alias = Some(self.mangle_tracked(&input.name)?);
            } else {
                param_strs.push("@builtin(workgroup_id) _wgsl_group: vec3<u32>".to_string());
            }
        }

        // Entry-point names are kept verbatim so the pipeline descriptor's
        // `entry_point` strings match what's actually in the WGSL output.
        // Internal symbols still go through `mangle_tracked`; entries are
        // user-written and the parser's identifier rules already restrict
        // them to a subset of legal WGSL identifiers — we re-check here.
        let name = entry.name.clone();
        validate_wgsl_identifier(&name).map_err(|e| {
            err_wgsl!(
                "entry-point name '{}' is not a legal WGSL identifier: {}",
                name,
                e
            )
        })?;
        if let Some(prev) = self.mangled_names.insert(name.clone(), name.clone()) {
            if prev != name {
                return Err(err_wgsl!(
                    "entry-point name '{}' collides with mangled symbol from '{}'",
                    name,
                    prev
                ));
            }
        }
        writeln!(output, "{}", entry_attr)?;
        if is_compute_void {
            writeln!(output, "fn {}({}) {{", name, param_strs.join(", "))?;
        } else {
            writeln!(
                output,
                "fn {}({}) -> {} {{",
                name,
                param_strs.join(", "),
                ret_type_str
            )?;
        }

        self.indent += 1;

        // Emit builtin-type casts first — `let <user_name>: <user_ty> = <user_ty>(<internal>);`
        // — so the body sees the user-declared name bound to the cast.
        // Later code inside the body refers to the user's mangled name
        // via its ValueId in value_map.
        for (user_name, internal_name, user_ty_str) in &builtin_casts {
            writeln!(
                output,
                "{}let {}: {} = {}({});",
                self.indent_str(),
                user_name,
                user_ty_str,
                user_ty_str,
                internal_name
            )?;
        }

        // Pre-declare `var<function>` locals for each location-decorated
        // output so the body's `OutputPtr` can alias into them. Skip
        // storage-bound outputs — those are written via direct Store
        // to module-scope bindings, not returned through the function.
        // Multi-output entries share a single `_out_struct` var and
        // alias each `OutputPtr { index }` into a distinct field.
        let mut output_locals: Vec<(usize, String, String)> = Vec::new(); // (index, name, wgsl_type)
        if !is_compute_void {
            match &multi_output_struct {
                Some((struct_name, _)) => {
                    writeln!(output, "{}var _out_struct: {};", self.indent_str(), struct_name)?;
                }
                None => {
                    for (i, out) in entry.outputs.iter().enumerate() {
                        if out.storage_binding().is_some() {
                            continue;
                        }
                        let ty_str = self.type_emitter.type_to_wgsl(&out.ty)?;
                        let name = format!("_out{}", i);
                        writeln!(output, "{}var {}: {};", self.indent_str(), name, ty_str)?;
                        output_locals.push((i, name, ty_str));
                    }
                }
            }
        }

        let mut body_ctx = BodyLowerCtx::new(self, body, entry.span);
        for ((value_id, _), input) in body.params().zip(&entry.inputs) {
            let name = body_ctx.ctx.mangle_tracked(&input.name)?;
            body_ctx.addressable.insert(name.clone());
            body_ctx.value_map.insert(value_id, ValueBinding::Alias(name));
        }
        if let Some((_, index_to_field)) = &multi_output_struct {
            body_ctx.output_target_names = index_to_field.clone();
        }
        // Pre-seed `value_map` for push-constant inputs. Push-constant
        // fields don't appear as function parameters in the emitted
        // WGSL; the body refers to them as `<pc_var>.<field>` instead.
        if let Some(pc) = &pc_block {
            for field in &pc.fields {
                if let Some((value_id, _)) = body.param(field.input_index) {
                    let expr = format!("{}.{}", pc.var_name, field.wgsl_name);
                    body_ctx.addressable.insert(expr.clone());
                    body_ctx.immutable_addresses.insert(expr.clone());
                    body_ctx.value_map.insert(value_id, ValueBinding::Alias(expr));
                }
            }
        }
        body_ctx.return_statement = if is_compute_void {
            "return;".into()
        } else if multi_output_struct.is_some() {
            "return _out_struct;".into()
        } else if output_locals.len() == 1 {
            "return _out0;".into()
        } else {
            return Err(err_wgsl!("entry '{}' has no output destination", entry.name));
        };
        body_ctx.lower(output)?;
        self.indent -= 1;
        writeln!(output, "}}")?;
        writeln!(output)?;
        // Register the PC block (after emitting the fn body so state
        // additions can't accidentally leak into the fn emission).
        if let Some(pc) = pc_block {
            self.pc_blocks.insert(entry.id, pc);
        }
        Ok(())
    }
}

/// Map a SPIR-V `BuiltIn` decoration to its WGSL `@builtin(...)` spelling.
/// Returns `None` for builtins WGSL doesn't expose (caller should error).
fn location_attribute(location: u32, ty: &types::Type, interpolated: bool) -> String {
    let integer = match ty {
        PolyType::Constructed(TypeName::Int(_) | TypeName::UInt(_), _) => true,
        PolyType::Constructed(TypeName::Vec, components) => {
            components.first().is_some_and(types::is_integer_type)
        }
        _ => false,
    };
    let interpolation = if interpolated && integer { " @interpolate(flat)" } else { "" };
    format!("@location({location}){interpolation} ")
}

fn map_builtin_to_wgsl(b: &spirv::BuiltIn, _stage_is_fragment: bool) -> Option<&'static str> {
    Some(match b {
        spirv::BuiltIn::Position => "position",
        spirv::BuiltIn::FragCoord => "position",
        spirv::BuiltIn::VertexIndex => "vertex_index",
        spirv::BuiltIn::InstanceIndex => "instance_index",
        spirv::BuiltIn::FrontFacing => "front_facing",
        spirv::BuiltIn::FragDepth => "frag_depth",
        spirv::BuiltIn::SampleMask => "sample_mask",
        spirv::BuiltIn::PointSize => return None, // no WGSL equivalent
        spirv::BuiltIn::GlobalInvocationId => "global_invocation_id",
        spirv::BuiltIn::LocalInvocationId => "local_invocation_id",
        spirv::BuiltIn::LocalInvocationIndex => "local_invocation_index",
        spirv::BuiltIn::WorkgroupId => "workgroup_id",
        spirv::BuiltIn::NumWorkgroups => "num_workgroups",
        _ => return None,
    })
}

/// The WGSL-mandated type for a given `@builtin(...)` parameter. WGSL
/// fixes these by spec (vertex_index is always `u32`, position is always
/// `vec4<f32>`, etc.). Wyn's user-level types may differ (e.g., `i32`
/// for vertex_index); the entry-point wrapper inserts a cast when they
/// don't match.
fn wgsl_builtin_type(b: &spirv::BuiltIn) -> Option<&'static str> {
    Some(match b {
        spirv::BuiltIn::Position | spirv::BuiltIn::FragCoord => "vec4<f32>",
        spirv::BuiltIn::VertexIndex | spirv::BuiltIn::InstanceIndex => "u32",
        spirv::BuiltIn::LocalInvocationIndex => "u32",
        spirv::BuiltIn::FrontFacing => "bool",
        spirv::BuiltIn::FragDepth => "f32",
        spirv::BuiltIn::SampleMask => "u32",
        spirv::BuiltIn::GlobalInvocationId
        | spirv::BuiltIn::LocalInvocationId
        | spirv::BuiltIn::WorkgroupId
        | spirv::BuiltIn::NumWorkgroups => "vec3<u32>",
        _ => return None,
    })
}

// -----------------------------------------------------------------------------
// Body-level lowering
// -----------------------------------------------------------------------------

/// An emitted expression or a variable declared by an enclosing scope.
#[derive(Clone)]
enum ValueBinding {
    /// Either a local `let`/`var` name (`v3_1`) or a buffer identifier
    /// that `ViewIndex` dereferences into a place expression.
    Alias(String),
    Variable(String),
}

impl ValueBinding {
    fn expr(&self) -> &str {
        match self {
            ValueBinding::Alias(s) | ValueBinding::Variable(s) => s,
        }
    }
}

struct BodyLowerCtx<'a, 'b> {
    ctx: &'a mut LowerCtx<'b>,
    body: &'a FuncBody,
    /// Derived def-use information used to inline cheap single-use values.
    uses: ssa::ValueUses,
    /// Emitted WGSL expression or previously declared variable per ValueId.
    value_map: LookupMap<ValueId, ValueBinding>,
    inline_values: LookupSet<ValueId>,
    next_copy: usize,
    /// Names that can be used as addressable storage. Ordinary SSA
    /// results are immutable `let` bindings and deliberately absent.
    addressable: LookupSet<String>,
    immutable_addresses: LookupSet<String>,
    /// Addressable names that can also appear on the left-hand side of
    /// an assignment. Function parameters are addressable but immutable.
    writable: LookupSet<String>,
    /// SSA values whose storage is updated by `array_with_in_place`.
    /// These must be introduced with `var`, even though SSA itself does
    /// not reassign the ValueId.
    needs_mutable_binding: LookupSet<ValueId>,
    /// Workgroup view name (`_wg_<entry>_<id>`) keyed by `StorageView` result ValueId.
    /// Storage views recover their buffer name from the type's region; only
    /// workgroup views (whose name isn't in any type) need this.
    local_view_name: LookupMap<ValueId, String>,
    /// WGSL place expression per `PlaceId` — output variable name,
    /// `_alloca_N` for function-local `Alloca`s, or `buf[offset+idx]`
    /// for `ViewIndex`. Consumed by `Load` / `Store` in `emit_nodes`.
    place_targets: LookupMap<ssa::types::PlaceId, String>,
    return_statement: String,
    /// Override for the name each `OutputSlot { index }` resolves to. If
    /// an index is present here, that name is used as the store target;
    /// otherwise the default `_out{index}` is used. Populated by
    /// `lower_entry_point` when it's packing outputs into a struct —
    /// then the name is `_out_struct.f{index}`.
    output_target_names: LookupMap<usize, String>,
    /// Span of the instruction currently being lowered.
    current_span: Option<Span>,
    func_span: Span,
}

impl<'a, 'b> BodyLowerCtx<'a, 'b> {
    fn new(ctx: &'a mut LowerCtx<'b>, body: &'a FuncBody, func_span: Span) -> Self {
        let array_with_in_place = catalog().known().array_with_in_place;
        let needs_mutable_binding = body
            .inner
            .insts
            .iter()
            .filter_map(|(_, inst)| match &inst.data {
                InstKind::Op {
                    tag: op::OpTag::Intrinsic { id, .. },
                    operands,
                } if *id == array_with_in_place => operands.first()?.as_ssa(),
                _ => None,
            })
            .filter(|value| !is_view_array_ty(body.get_value_type(*value)))
            .collect();
        Self {
            ctx,
            body,
            uses: ssa::ValueUses::analyze(&body.inner),
            value_map: LookupMap::new(),
            inline_values: LookupSet::new(),
            next_copy: 0,
            addressable: LookupSet::new(),
            immutable_addresses: LookupSet::new(),
            writable: LookupSet::new(),
            needs_mutable_binding,
            local_view_name: LookupMap::new(),
            place_targets: LookupMap::new(),
            return_statement: "return;".into(),
            output_target_names: LookupMap::new(),
            current_span: None,
            func_span,
        }
    }

    fn is_atomic_place(&self, place: ssa::types::PlaceId) -> bool {
        self.body.inner.insts.iter().any(|(_, inst)| match &inst.data {
            InstKind::ViewIndex { view, result, .. } if *result == place => {
                view.as_ssa().is_some_and(|view| {
                    let ty = self.body.get_value_type(view);
                    types::array_view_buffer(ty).zip(ty.elem_type()).is_some_and(|(resource, element)| {
                        let Ok(binding) = self.resource_binding(resource) else {
                            return false;
                        };
                        self.ctx
                            .current_storage_accesses
                            .get(&binding)
                            .is_some_and(|access| access.writes())
                            && self.ctx.atomic_bindings.contains(&(binding, element.clone()))
                    })
                })
            }
            _ => false,
        })
    }

    fn emit_ssa_binding(
        &mut self,
        output: &mut String,
        result: ValueId,
        ty: &str,
        expr: &str,
    ) -> Result<()> {
        let var = wgsl_var(result);
        if matches!(self.value_map.get(&result), Some(ValueBinding::Variable(_))) {
            writeln!(output, "{}{} = {};", self.ctx.indent_str(), var, expr)?;
            return Ok(());
        } else if self.needs_mutable_binding.contains(&result) {
            writeln!(output, "{}var {}: {} = {};", self.ctx.indent_str(), var, ty, expr)?;
            self.addressable.insert(var.clone());
            self.writable.insert(var.clone());
        } else {
            writeln!(output, "{}let {}: {} = {};", self.ctx.indent_str(), var, ty, expr)?;
        }
        self.value_map.insert(result, ValueBinding::Alias(var));
        Ok(())
    }

    fn emit_mutable_binding(
        &mut self,
        output: &mut String,
        result: ValueId,
        ty: &str,
        expr: &str,
    ) -> Result<String> {
        self.needs_mutable_binding.insert(result);
        self.emit_ssa_binding(output, result, ty, expr)?;
        Ok(wgsl_var(result))
    }

    /// An alias may omit a binding only within the scope analyzed for it.
    /// Values exported from a lexical block need their planned storage.
    fn emit_alias_or_binding(&mut self, output: &mut String, result: ValueId, expr: String) -> Result<()> {
        if self.value_map.get(&result).is_some_and(|binding| binding.expr() == expr) {
            return Ok(());
        }
        if self.inline_values.contains(&result) {
            self.value_map.insert(result, ValueBinding::Alias(expr));
        } else {
            let ty = self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(result))?;
            self.emit_ssa_binding(output, result, &ty, &expr)?;
        }
        Ok(())
    }

    /// Substitute cheap pure single-use expressions. The emitted-text limit
    /// naturally inserts a binding into long chains, avoiding both expression
    /// blow-up and recursive cost analysis on very large shaders.
    fn should_inline(&self, value: ValueId, inst: &WynInstNode, expr: &str) -> bool {
        const MAX_INLINE_TEXT: usize = 192;
        self.inline_values.contains(&value)
            && self.uses.is_used_once(value)
            && expr.len() <= MAX_INLINE_TEXT
            && matches!(
                inst.data,
                InstKind::Op {
                    tag: op::OpTag::BinOp(_)
                        | op::OpTag::UnaryOp(_)
                        | op::OpTag::Tuple
                        | op::OpTag::Vector
                        | op::OpTag::ArrayLit
                        | op::OpTag::Project { .. }
                        | op::OpTag::Intrinsic { .. },
                    ..
                }
            )
    }
    /// Resolve a ValueRef to a compile-time integer, if possible. Returns
    /// None for runtime values. Used by storage-intrinsic dispatch where
    /// `set` and `binding` must be compile-time constants.
    fn resolve_const_u32(&self, v: ValueRef) -> Option<u32> {
        match v {
            ValueRef::Const(ssa::types::ConstantValue::I32(n)) => Some(n as u32),
            ValueRef::Const(ssa::types::ConstantValue::U32(n)) => Some(n),
            ValueRef::Ssa(id) => {
                // Walk the body's insts looking for one whose result is
                // `id` and whose data is a literal Int. Rare path —
                // called only for `_w_intrinsic_storage_len`'s set and
                // binding args, which monomorphization folds to constants.
                for (_, inst) in self.body.inner.insts.iter() {
                    if inst.result == Some(id) {
                        if let InstKind::Op {
                            tag: op::OpTag::Int(s) | op::OpTag::Uint(s),
                            ..
                        } = &inst.data
                        {
                            return s.parse::<u32>().ok();
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Build an array constructor, transposing nested structure-of-arrays
    /// values when the SSA result is a tuple of array components.
    fn array_literal_expr(
        &mut self,
        result_ty: &PolyType<TypeName>,
        elements: &[String],
    ) -> Result<String> {
        let Some(components) = as_soa_tuple(result_ty) else {
            let wgsl_ty = self.ctx.type_emitter.type_to_wgsl(result_ty)?;
            return Ok(format!("{}({})", wgsl_ty, elements.join(", ")));
        };

        let mut fields = Vec::with_capacity(components.len());
        for (field, component_ty) in components.iter().enumerate() {
            let projected =
                elements.iter().map(|element| format!("({element}).f{field}")).collect::<Vec<_>>();
            fields.push(self.array_literal_expr(component_ty, &projected)?);
        }
        let wgsl_ty = self.ctx.type_emitter.type_to_wgsl(result_ty)?;
        Ok(format!("{}({})", wgsl_ty, fields.join(", ")))
    }

    /// Resolve a storage binding (set, binding) to its module-scope name.
    /// Uses the synthesized `_buf_{set}_{binding}` naming used for
    /// compiler-introduced compute-entry bindings.
    /// The WGSL buffer identifier a view value reads. A storage view's
    /// descriptor is the concrete `Buffer(set, binding)` in its type, so the
    /// name comes from there — authoritative regardless of how the view was
    /// derived (slice, block param, call). A workgroup view's type is
    /// `NoBuffer`; its `_wg_<id>` name isn't in any type, so it is recovered
    /// from the `ViewHandle` set when the view was created.
    fn view_buffer_name(&self, view_ssa: ValueId) -> Result<String> {
        match types::array_view_buffer(self.body.get_value_type(view_ssa)) {
            Some(resource) => {
                let binding = self.resource_binding(resource)?;
                self.storage_name(binding.set, binding.binding)
            }
            None => self.local_view_name.get(&view_ssa).cloned().ok_or_else(|| {
                err_wgsl_at!(
                    self.blame_span(),
                    "view {:?} has neither a concrete buffer nor a workgroup name",
                    view_ssa
                )
            }),
        }
    }

    fn storage_name(&self, set: u32, binding: u32) -> Result<String> {
        let br = BindingRef::new(set, binding);
        let writable = self.ctx.current_storage_accesses.get(&br).is_none_or(|access| access.writes());
        if let Some(name) = self.ctx.storage_names.get(&(self.ctx.current_entry, br, writable)) {
            return Ok(name.clone());
        }
        Err(err_wgsl_at!(
            self.blame_span(),
            "no storage binding at (set={}, binding={}) in entry {:?}",
            set,
            binding,
            self.ctx.current_entry
        ))
    }

    fn resource_binding(&self, resource: ResourceId) -> Result<BindingRef> {
        let binding = self
            .ctx
            .program
            .entry_points
            .iter()
            .find(|entry| Some(entry.id) == self.ctx.current_entry)
            .and_then(|entry| entry.resource_bindings.get(&resource));
        let Some(binding) = binding else {
            return Err(err_wgsl_at!(
                self.blame_span(),
                "resource {resource} has no entry descriptor"
            ));
        };
        Ok(*binding)
    }

    fn storage_image_name(&self, resource: ResourceId) -> Result<String> {
        let binding = self.resource_binding(resource)?;
        let declared =
            self.ctx.program.entry_points.iter().flat_map(|entry| &entry.inputs).any(|input| {
                input.storage_image_binding().is_some_and(|(candidate, ..)| candidate == binding)
            });
        if !declared {
            return Err(err_wgsl_at!(
                self.blame_span(),
                "no storage-image binding at (set={}, binding={})",
                binding.set,
                binding.binding
            ));
        }
        Ok(storage_image_global_name(binding))
    }

    fn blame_span(&self) -> Span {
        self.current_span.unwrap_or(self.func_span)
    }

    /// Resolve a ValueRef to its WGSL expression text. Constants inline;
    /// SSA values look up the `value_map`.
    fn get_value(&self, v: ValueRef) -> Result<String> {
        match v {
            ValueRef::Ssa(id) => self.get_value_ref(id),
            ValueRef::Const(c) => self.format_constant(&c),
        }
    }

    fn logical_value_type(&self, value: ValueRef) -> PolyType<TypeName> {
        use crate::ssa::types::ConstantValue;

        match value {
            ValueRef::Ssa(id) => self.body.get_value_type(id).clone(),
            ValueRef::Const(ConstantValue::I32(_)) => PolyType::Constructed(TypeName::Int(32), vec![]),
            ValueRef::Const(ConstantValue::U32(_)) => PolyType::Constructed(TypeName::UInt(32), vec![]),
            ValueRef::Const(ConstantValue::F32(_)) => PolyType::Constructed(TypeName::Float(32), vec![]),
            ValueRef::Const(ConstantValue::Bool(_)) => PolyType::Constructed(TypeName::Bool, vec![]),
        }
    }

    fn get_value_ref(&self, id: ValueId) -> Result<String> {
        self.binding(id).map(|b| b.expr().to_string())
    }

    /// Resolve `v` to a WGSL expression, inserting an explicit scalar
    /// cast if its type doesn't already match `result_ty`. Only coerces
    /// between the scalar integer / float types — vectors, matrices,
    /// and structs pass through unchanged (a non-scalar mismatch is a
    /// real error, not a coercion target).
    fn coerce_operand_to_result_ty(
        &mut self,
        v: ValueRef,
        result_ty: Option<&polytype::Type<TypeName>>,
    ) -> Result<String> {
        let expr = self.get_value(v)?;
        let Some(result_ty) = result_ty else {
            return Ok(expr);
        };
        let operand_ty = self.logical_value_type(v);
        if &operand_ty == result_ty {
            return Ok(expr);
        }
        if self.ctx.int64_mode == WgslInt64Mode::EmulateU64
            && (int64_emulation::is_u64(&operand_ty) || int64_emulation::is_u64(result_ty))
        {
            return Err(err_wgsl_at!(
                self.blame_span(),
                "implicit coercion between {operand_ty:?} and {result_ty:?} cannot use WGSL u64 emulation; use an explicit conversion"
            ));
        }
        let both_scalar = matches!(
            result_ty,
            polytype::Type::Constructed(TypeName::Int(_) | TypeName::UInt(_) | TypeName::Float(_), _)
        ) && matches!(
            operand_ty,
            polytype::Type::Constructed(TypeName::Int(_) | TypeName::UInt(_) | TypeName::Float(_), _)
        );
        if !both_scalar {
            return Ok(expr);
        }
        let cast_ty = self.ctx.type_emitter.type_to_wgsl(result_ty)?;
        Ok(format!("{}({})", cast_ty, expr))
    }

    fn binding(&self, id: ValueId) -> Result<&ValueBinding> {
        self.value_map
            .get(&id)
            .ok_or_else(|| err_wgsl_at!(self.blame_span(), "value {:?} not bound in WGSL value_map", id))
    }

    fn format_constant(&self, c: &ssa::types::ConstantValue) -> Result<String> {
        use crate::ssa::types::ConstantValue;
        Ok(match c {
            ConstantValue::I32(v) => i32_literal(&v.to_string()),
            ConstantValue::U32(v) => format!("{}u", v),
            ConstantValue::F32(bits) => {
                let v = f32::from_bits(*bits);
                if v.is_nan() || v.is_infinite() {
                    return Err(err_wgsl_at!(
                        self.blame_span(),
                        "WGSL does not support NaN/Infinity constants: {}",
                        v
                    ));
                }
                let s = format!("{}", v);
                if s.contains('.') || s.contains('e') || s.contains('E') {
                    format!("{}f", s)
                } else {
                    format!("{}.0f", s)
                }
            }
            ConstantValue::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
        })
    }

    fn lower(&mut self, output: &mut String) -> Result<()> {
        // Parameters use SSA identifiers unless entry lowering has assigned
        // an interface alias, such as a push-constant block member.
        for (value_id, _) in self.body.params() {
            if self.value_map.contains_key(&value_id) {
                continue;
            }
            let mangled = wgsl_var(value_id);
            self.value_map.insert(value_id, ValueBinding::Alias(mangled.clone()));
            self.addressable.insert(mangled);
        }
        for (place, info) in &self.body.places {
            let ssa::types::PlaceOrigin::Parameter { index } = info.origin else {
                continue;
            };
            let (parameter, _) = self.body.param(index).ok_or_else(|| {
                err_wgsl_at!(
                    self.func_span,
                    "place parameter {:?} names missing physical parameter {}",
                    place,
                    index
                )
            })?;
            let target =
                self.value_map.get(&parameter).map(|binding| binding.expr().to_owned()).ok_or_else(
                    || {
                        err_wgsl_at!(
                            self.func_span,
                            "place parameter {:?} has no addressable WGSL binding",
                            place
                        )
                    },
                )?;
            self.place_targets.insert(place, target);
        }

        if let Some(place) = self.body.destination {
            self.place_targets.insert(place, "(*_result)".into());
        }

        // Structured walk via the shared structurize pass.
        let mut tree = structured::structurize(self.body);
        self.inline_values = super::bindings::place_bindings(self.body, &mut tree);
        // Places have function scope even when their allocation lifetime starts
        // in a branch. A later guarded read may be outside that lexical branch.
        for block in self.body.inner.blocks.values() {
            for &inst in &block.insts {
                if let InstKind::Alloca { result } = self.body.get_inst(inst).data {
                    let ty = self.ctx.type_emitter.type_to_wgsl(self.body.place_elem_ty(result))?;
                    let var = wgsl_place(result);
                    writeln!(output, "{}var {}: {};", self.ctx.indent_str(), var, ty)?;
                    self.addressable.insert(var.clone());
                    self.writable.insert(var.clone());
                    self.place_targets.insert(result, var);
                }
            }
        }
        self.emit_scope(&tree.root, output)
    }

    fn emit_scope(&mut self, scope: &structured::Scope, output: &mut String) -> Result<()> {
        for &value in &scope.declarations {
            let var = wgsl_var(value);
            let ty = self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(value))?;
            writeln!(output, "{}var {}: {};", self.ctx.indent_str(), var, ty)?;
            self.addressable.insert(var.clone());
            self.writable.insert(var.clone());
            self.value_map.insert(value, ValueBinding::Variable(var));
        }
        self.emit_nodes(&scope.nodes, output)
    }

    fn emit_nodes(&mut self, nodes: &[structured::Node], output: &mut String) -> Result<()> {
        use crate::structured::Node;

        for node in nodes {
            match node {
                Node::Inst(inst_id) => {
                    let inst = self.body.get_inst(*inst_id);
                    self.current_span = inst.span;

                    // Memory-style operations emit statements (not
                    // expressions that bind into `let`), so we handle
                    // them at the emit_nodes level.
                    match &inst.data {
                        // Alloca: `var<function> x: T;` — register the
                        // local var's name as the place expression.
                        InstKind::Call {
                            function,
                            arguments,
                            destination,
                        } => {
                            let mut args = arguments
                                .iter()
                                .map(|arg| self.get_value(*arg))
                                .collect::<Result<Vec<_>>>()?;
                            if let Some(place) = destination {
                                let target = self.place_targets.get(place).ok_or_else(|| {
                                    err_wgsl_at!(self.blame_span(), "call destination has no target")
                                })?;
                                args.push(format!("&{}", target));
                            }
                            let callee = self
                                .ctx
                                .program
                                .functions
                                .iter()
                                .find(|callee| callee.id == *function)
                                .ok_or_else(|| {
                                    err_wgsl_at!(self.blame_span(), "unknown function {}", function)
                                })?;
                            let emitted = self
                                .ctx
                                .current_function_names
                                .get(function)
                                .cloned()
                                .unwrap_or_else(|| callee.name.clone());
                            let name = self.ctx.mangle_tracked(&emitted)?;
                            writeln!(output, "{}{}({});", self.ctx.indent_str(), name, args.join(", "))?;
                            continue;
                        }
                        InstKind::Alloca { .. } => continue,

                        // OutputSlot: bind the place to the entry's
                        // output variable name (`_out0` or struct-field
                        // override).
                        InstKind::OutputSlot { index, result } => {
                            let out_name = self
                                .output_target_names
                                .get(index)
                                .cloned()
                                .unwrap_or_else(|| format!("_out{}", index));
                            self.place_targets.insert(*result, out_name);
                            continue;
                        }

                        // PlaceIndex: `{parent}[idx]` — index into another
                        // place's expression. Addresses one element of an
                        // Alloca'd function-local array without going
                        // through a whole-array Load.
                        InstKind::PlaceIndex { place, index, result } => {
                            let parent = self.place_targets.get(place).cloned().ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "PlaceIndex: parent place {:?} has no target expression",
                                    place
                                )
                            })?;
                            let expr = if matches!(
                                self.body.place_elem_ty(*place),
                                PolyType::Constructed(TypeName::Tuple(_), _)
                            ) {
                                let Some(field) = self.resolve_const_u32(*index) else {
                                    return Err(err_wgsl_at!(
                                        self.blame_span(),
                                        "aggregate place requires a constant field"
                                    ));
                                };
                                format!("{parent}.f{field}")
                            } else {
                                let idx = self.get_value(*index)?;
                                format!("{parent}[{idx}]")
                            };
                            self.place_targets.insert(*result, expr);
                            continue;
                        }

                        // ViewIndex: `buf[base_offset + idx]`.
                        InstKind::ViewIndex { view, index, result } => {
                            let view_id = view.as_ssa().ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "ViewIndex: view operand must be an SSA value"
                                )
                            })?;
                            // Buffer name from the type's region; offset is the
                            // `.x` of the view's `vec2<u32>` value.
                            let buffer_name = self.view_buffer_name(view_id)?;
                            let view_val = self.get_value(*view)?;
                            let idx = self.get_value(*index)?;
                            let expr = format!("{}[(i32(({}).x)) + (i32({}))]", buffer_name, view_val, idx);
                            self.place_targets.insert(*result, expr);
                            continue;
                        }

                        // Load: materialize the place's current value
                        // into a stable binding. It remains immutable
                        // unless an in-place array update consumes it.
                        InstKind::Load { place } | InstKind::WorkgroupUniformLoad { place } => {
                            let result_id = inst.result.ok_or_else(|| {
                                err_wgsl_at!(self.blame_span(), "Load must have a result")
                            })?;
                            let target = self.place_targets.get(place).cloned().ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "Load: place {:?} has no target expression",
                                    place
                                )
                            })?;
                            let target = if matches!(inst.data, InstKind::WorkgroupUniformLoad { .. }) {
                                format!("workgroupUniformLoad(&{})", target)
                            } else if self.is_atomic_place(*place) {
                                format!("atomicLoad(&{})", target)
                            } else {
                                target
                            };
                            let ty =
                                self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(result_id))?;
                            self.emit_ssa_binding(output, result_id, &ty, &target)?;
                            continue;
                        }

                        // Store: `target = value;` where target is the
                        // place's WGSL expression (output var name,
                        // alloca var, or `buf[idx]`).
                        InstKind::Store { place, value } => {
                            let target = self.place_targets.get(place).cloned().ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "Store: place {:?} has no target expression",
                                    place
                                )
                            })?;
                            let val = self.get_value(*value)?;
                            if self.is_atomic_place(*place) {
                                writeln!(
                                    output,
                                    "{}atomicStore(&{}, {});",
                                    self.ctx.indent_str(),
                                    target,
                                    val
                                )?;
                            } else {
                                writeln!(output, "{}{} = {};", self.ctx.indent_str(), target, val)?;
                            }
                            continue;
                        }

                        InstKind::Atomic { place, op, values } => {
                            use crate::ssa::types::AtomicOp;
                            let result_id = inst.result.ok_or_else(|| {
                                err_wgsl_at!(self.blame_span(), "Atomic must have a result")
                            })?;
                            let target = self.place_targets.get(place).cloned().ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "Atomic: place {:?} has no target expression",
                                    place
                                )
                            })?;
                            let values = values
                                .iter()
                                .map(|value| self.get_value(*value))
                                .collect::<Result<Vec<_>>>()?;
                            let ty =
                                self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(result_id))?;
                            let var = wgsl_var(result_id);
                            let expression = match (op, values.as_slice()) {
                                (AtomicOp::Load, []) => format!("atomicLoad(&{target})"),
                                (AtomicOp::Add, [value]) => format!("atomicAdd(&{target}, {value})"),
                                (AtomicOp::SignedMin | AtomicOp::UnsignedMin, [value]) => {
                                    format!("atomicMin(&{target}, {value})")
                                }
                                (AtomicOp::SignedMax | AtomicOp::UnsignedMax, [value]) => {
                                    format!("atomicMax(&{target}, {value})")
                                }
                                (AtomicOp::And, [value]) => format!("atomicAnd(&{target}, {value})"),
                                (AtomicOp::Or, [value]) => format!("atomicOr(&{target}, {value})"),
                                (AtomicOp::Xor, [value]) => format!("atomicXor(&{target}, {value})"),
                                (AtomicOp::Exchange, [value]) => {
                                    format!("atomicExchange(&{target}, {value})")
                                }
                                (AtomicOp::CompareExchange, [comparison, replacement]) => {
                                    let cas = format!("{var}_cas");
                                    writeln!(
                                        output,
                                        "{}let {} = atomicCompareExchangeWeak(&{}, {}, {});",
                                        self.ctx.indent_str(),
                                        cas,
                                        target,
                                        comparison,
                                        replacement,
                                    )?;
                                    format!("{ty}({cas}.old_value, {cas}.exchanged)")
                                }
                                _ => {
                                    return Err(err_wgsl_at!(
                                        self.blame_span(),
                                        "atomic {:?} received {} values",
                                        op,
                                        values.len()
                                    ));
                                }
                            };
                            self.emit_ssa_binding(output, result_id, &ty, &expression)?;
                            continue;
                        }

                        InstKind::ControlBarrier => {
                            writeln!(output, "{}workgroupBarrier();", self.ctx.indent_str())?;
                            continue;
                        }

                        // `_w_intrinsic_uninit()` returns an
                        // uninitialized composite. In WGSL that's just a
                        // `var<function> x: T;` — no initializer, no
                        // function call.
                        InstKind::Op {
                            tag: op::OpTag::Intrinsic { id, .. },
                            ..
                        } if *id == catalog().known().uninit => {
                            let result_id = inst.result.ok_or_else(|| {
                                err_wgsl_at!(self.blame_span(), "_w_intrinsic_uninit must have a result")
                            })?;
                            let ty =
                                self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(result_id))?;
                            self.emit_mutable_binding(output, result_id, &ty, &format!("{ty}()"))?;
                            continue;
                        }

                        InstKind::Op {
                            tag: op::OpTag::Intrinsic { id, .. },
                            operands,
                        } if *id == catalog().known().record_with => {
                            let record = operands[0];
                            let index = operands[1];
                            let replacement = operands[2];
                            let Some(ConstantValue::I32(index)) = index.as_const() else {
                                return Err(err_wgsl_at!(
                                    self.blame_span(),
                                    "record update requires a constant field index"
                                ));
                            };
                            let original = self.get_value(record)?;
                            let replacement = self.get_value(replacement)?;
                            let result_id = inst.result.ok_or_else(|| {
                                err_wgsl_at!(self.blame_span(), "record update must have a result")
                            })?;
                            let result_ty = self.body.get_value_type(result_id);
                            let ty = self.ctx.type_emitter.type_to_wgsl(result_ty)?;
                            if self.body.value_ref_type(record) != *result_ty {
                                let PolyType::Constructed(TypeName::Tuple(_), fields) = result_ty else {
                                    return Err(err_wgsl_at!(
                                        self.blame_span(),
                                        "record update requires a record"
                                    ));
                                };
                                let fields: Vec<_> = (0..fields.len())
                                    .map(|i| {
                                        if i == index as usize {
                                            replacement.clone()
                                        } else {
                                            format!("{original}.f{i}")
                                        }
                                    })
                                    .collect();
                                self.emit_ssa_binding(
                                    output,
                                    result_id,
                                    &ty,
                                    &format!("{ty}({})", fields.join(", ")),
                                )?;
                                continue;
                            }
                            let result = self.emit_mutable_binding(output, result_id, &ty, &original)?;
                            writeln!(
                                output,
                                "{}{}.f{} = {};",
                                self.ctx.indent_str(),
                                result,
                                index,
                                replacement
                            )?;
                            continue;
                        }

                        // `_w_intrinsic_array_with_inplace(arr, i, v)`:
                        // alias the result to the source array and emit
                        // `arr[i] = v;`. SOAC-generated output arrays
                        // are loop-carried, so mutating the live copy
                        // is always safe (previous iteration's value
                        // dies on the back-edge phi).
                        //
                        // `_w_intrinsic_array_with(arr, i, v)`:
                        // functional update. Declare a fresh `var` copy
                        // of the source, then patch the one element.
                        InstKind::Op {
                            tag: op::OpTag::Intrinsic { id, .. },
                            operands,
                        } if *id == catalog().known().array_with_in_place
                            || *id == catalog().known().array_with =>
                        {
                            let known = catalog().known();
                            let is_inplace = *id == known.array_with_in_place;
                            let func_name = by_id(*id).dispatch_name();
                            if operands.len() != 3 {
                                return Err(err_wgsl_at!(
                                    self.blame_span(),
                                    "{} expects 3 args, got {}",
                                    func_name,
                                    operands.len()
                                ));
                            }
                            let arr_src = self.get_value(operands[0])?;
                            let idx = self.get_value(operands[1])?;
                            let val = self.get_value(operands[2])?;
                            let result_id = inst.result.ok_or_else(|| {
                                err_wgsl_at!(self.blame_span(), "{} must have a result", func_name)
                            })?;
                            if is_inplace {
                                let view_target = match operands[0].as_ssa() {
                                    Some(array_id)
                                        if is_view_array_ty(self.body.get_value_type(array_id)) =>
                                    {
                                        let buffer_name = self.view_buffer_name(array_id)?;
                                        Some(format!(
                                            "{}[(i32(({}).x)) + (i32({}))]",
                                            buffer_name, arr_src, idx
                                        ))
                                    }
                                    _ => None,
                                };
                                if let Some(target) = view_target {
                                    writeln!(output, "{}{} = {};", self.ctx.indent_str(), target, val)?;
                                    self.emit_alias_or_binding(output, result_id, arr_src)?;
                                } else {
                                    let writable_alias = operands[0].as_ssa().and_then(|array_id| {
                                        self.value_map
                                            .get(&array_id)
                                            .map(ValueBinding::expr)
                                            .filter(|name| self.writable.contains(*name))
                                            .map(str::to_owned)
                                    });
                                    let target = if let Some(alias) = writable_alias {
                                        alias
                                    } else {
                                        // Parameters and immutable expressions cannot
                                        // be updated in place in WGSL. Materialize the
                                        // logical result as writable storage instead.
                                        let ty = self
                                            .ctx
                                            .type_emitter
                                            .type_to_wgsl(self.body.get_value_type(result_id))?;
                                        self.emit_mutable_binding(output, result_id, &ty, &arr_src)?
                                    };
                                    writeln!(
                                        output,
                                        "{}{}[{}] = {};",
                                        self.ctx.indent_str(),
                                        target,
                                        idx,
                                        val
                                    )?;
                                    self.emit_alias_or_binding(output, result_id, target)?;
                                }
                            } else {
                                let ty = self
                                    .ctx
                                    .type_emitter
                                    .type_to_wgsl(self.body.get_value_type(result_id))?;
                                let var = self.emit_mutable_binding(output, result_id, &ty, &arr_src)?;
                                writeln!(output, "{}{}[{}] = {};", self.ctx.indent_str(), var, idx, val)?;
                            }
                            continue;
                        }

                        // Materialize: make a value addressable so
                        // DynamicExtract can subscript it with `x[i]`.
                        // Function parameters and previously declared local
                        // `var`s are already addressable, so alias them rather
                        // than copying an entire fixed array. Constant cases
                        // have already become `AddressableConstant` during
                        // target preparation.
                        InstKind::Op {
                            tag: op::OpTag::Materialize,
                            operands,
                        } => {
                            let result_id = inst.result.ok_or_else(|| {
                                err_wgsl_at!(self.blame_span(), "Materialize must have a result")
                            })?;
                            let ty =
                                self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(result_id))?;
                            let addressable_alias = match operands[0] {
                                ValueRef::Ssa(value_id) => self
                                    .value_map
                                    .get(&value_id)
                                    .map(ValueBinding::expr)
                                    .filter(|name| self.addressable.contains(*name))
                                    .map(str::to_owned),
                                ValueRef::Const(_) => None,
                            };
                            if let Some(alias) = addressable_alias.filter(|_| {
                                !matches!(self.value_map.get(&result_id), Some(ValueBinding::Variable(_)))
                            }) {
                                self.value_map.insert(result_id, ValueBinding::Alias(alias));
                            } else {
                                let val = self.get_value(operands[0])?;
                                self.emit_mutable_binding(output, result_id, &ty, &val)?;
                            }
                            continue;
                        }

                        _ => {}
                    }

                    let expr = self.lower_inst(inst)?;
                    if let Some(result) = inst.result {
                        // StorageView: the result is a handle value whose
                        // name captures the buffer identity; alias it so
                        // later ViewIndex lookups can resolve via
                        // `view_handles`.
                        if matches!(
                            inst.data,
                            InstKind::Op {
                                tag: op::OpTag::StorageView(_) | op::OpTag::AddressableConstant(_),
                                ..
                            }
                        ) {
                            if matches!(
                                inst.data,
                                InstKind::Op {
                                    tag: op::OpTag::AddressableConstant(_),
                                    ..
                                }
                            ) {
                                self.addressable.insert(expr.clone());
                            }
                            self.emit_alias_or_binding(output, result, expr)?;
                            continue;
                        }
                        // Unit / SideEffect results have no usable value
                        // — emit the expression as a bare statement
                        // (`textureStore(...);`) rather than a
                        // `var name: type = expr;` that WGSL would
                        // reject (the comment-typed `var v: /* unit */`
                        // shape fails to parse).
                        let result_ty = self.body.get_value_type(result);
                        if matches!(
                            result_ty,
                            polytype::Type::Constructed(TypeName::Unit, _)
                                | polytype::Type::Constructed(TypeName::SideEffect, _)
                        ) {
                            writeln!(output, "{}{};", self.ctx.indent_str(), expr)?;
                            continue;
                        }
                        if result_ty.array_variant().is_some()
                            && !is_view_array_ty(result_ty)
                            && matches!(
                                inst.data,
                                InstKind::Op {
                                    tag: op::OpTag::Index | op::OpTag::Project { .. },
                                    ..
                                }
                            )
                        {
                            if let InstKind::Op { operands, .. } = &inst.data {
                                let base = self.get_value(operands[0])?;
                                if self.addressable.contains(&base) {
                                    // Subscripts and fields of an addressable array remain
                                    // addressable when retained as lexical aliases.
                                    self.addressable.insert(expr.clone());
                                    if self.immutable_addresses.contains(&base) {
                                        self.immutable_addresses.insert(expr.clone());
                                    }
                                    if self.immutable_addresses.contains(&expr)
                                        && !self.inline_values.contains(&result)
                                        && !matches!(
                                            self.value_map.get(&result),
                                            Some(ValueBinding::Variable(_))
                                        )
                                    {
                                        // Retain the address across nested scopes without copying
                                        // an immutable row. The pointer freezes its index here.
                                        let pointer = wgsl_var(result);
                                        writeln!(
                                            output,
                                            "{}let {pointer} = &{expr};",
                                            self.ctx.indent_str()
                                        )?;
                                        let alias = format!("(*{pointer})");
                                        self.addressable.insert(alias.clone());
                                        self.immutable_addresses.insert(alias.clone());
                                        self.value_map.insert(result, ValueBinding::Alias(alias));
                                        continue;
                                    }
                                }
                            }
                            self.emit_alias_or_binding(output, result, expr)?;
                            continue;
                        }
                        if (is_scalar_literal(inst) && self.inline_values.contains(&result))
                            || self.should_inline(result, inst, &expr)
                        {
                            self.value_map.insert(result, ValueBinding::Alias(expr));
                            continue;
                        }
                        let ty = self.ctx.type_emitter.type_to_wgsl(result_ty)?;
                        self.emit_ssa_binding(output, result, &ty, &expr)?;
                    }
                }

                Node::ParallelCopy(copies) => {
                    let mut assignments = Vec::new();
                    // Snapshot all sources before updating any destination.
                    // This also protects expressions that reference mutable
                    // loop state through an inlined alias.
                    for &(target, value) in copies {
                        let mut expr = self.get_value(value)?;
                        if copies.len() > 1 {
                            let temporary = format!("_copy{}", self.next_copy);
                            self.next_copy += 1;
                            let ty =
                                self.ctx.type_emitter.type_to_wgsl(self.body.get_value_type(target))?;
                            writeln!(
                                output,
                                "{}let {}: {} = {};",
                                self.ctx.indent_str(),
                                temporary,
                                ty,
                                expr
                            )?;
                            expr = temporary;
                        }
                        assignments.push((target, expr));
                    }
                    for (target, expr) in assignments {
                        writeln!(
                            output,
                            "{}{} = {};",
                            self.ctx.indent_str(),
                            wgsl_var(target),
                            expr
                        )?;
                    }
                }

                Node::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let cond_val = self.get_value(*cond)?;
                    writeln!(output, "{}if {} {{", self.ctx.indent_str(), cond_val)?;
                    self.ctx.indent += 1;
                    self.emit_scope(then_body, output)?;
                    self.ctx.indent -= 1;
                    writeln!(output, "{}}} else {{", self.ctx.indent_str())?;
                    self.ctx.indent += 1;
                    self.emit_scope(else_body, output)?;
                    self.ctx.indent -= 1;
                    writeln!(output, "{}}}", self.ctx.indent_str())?;
                }

                Node::Loop { body } => {
                    writeln!(output, "{}loop {{", self.ctx.indent_str())?;
                    self.ctx.indent += 1;
                    self.emit_scope(body, output)?;
                    self.ctx.indent -= 1;
                    writeln!(output, "{}}}", self.ctx.indent_str())?;
                }

                Node::BreakIf { cond, when_true } => {
                    let condition = self.get_value(*cond)?;
                    let negation = if *when_true { "" } else { "!" };
                    writeln!(
                        output,
                        "{}if {}({}) {{ break; }}",
                        self.ctx.indent_str(),
                        negation,
                        condition
                    )?;
                }

                Node::Return => {
                    writeln!(output, "{}{}", self.ctx.indent_str(), self.return_statement)?;
                }
            }
        }

        Ok(())
    }

    fn lower_inst(&mut self, inst: &WynInstNode) -> Result<String> {
        let result_ty = inst.result.map(|r| self.body.get_value_type(r).clone());
        self.current_span = inst.span;

        match &inst.data {
            InstKind::Op { tag, operands } => match tag {
                // Integer literals carry their type in the suffix:
                //   `Nu` for `u32`, `Ni` for `i32`. WGSL has no implicit
                //   int conversion, so respecting the SSA value's type is
                //   load-bearing for subsequent uses.
                op::OpTag::Int(s) | op::OpTag::Uint(s) => match result_ty.as_ref() {
                    Some(ty)
                        if self.ctx.int64_mode == WgslInt64Mode::EmulateU64
                            && int64_emulation::is_u64(ty) =>
                    {
                        int64_emulation::lower_literal(s)
                            .map_err(|message| err_wgsl_at!(self.blame_span(), "{message}"))
                    }
                    Some(PolyType::Constructed(TypeName::UInt(32), _)) => Ok(format!("{}u", s)),
                    Some(PolyType::Constructed(TypeName::Int(32), _)) | _ => Ok(i32_literal(s)),
                },
                op::OpTag::Float(s) => {
                    let suffix = if matches!(
                        result_ty.as_ref(),
                        Some(PolyType::Constructed(TypeName::Float(16), _))
                    ) {
                        "h"
                    } else {
                        "f"
                    };
                    if s.contains('.') || s.contains('e') || s.contains('E') {
                        Ok(format!("{}{}", s, suffix))
                    } else {
                        Ok(format!("{}.0{}", s, suffix))
                    }
                }
                op::OpTag::Bool(b) => Ok((if *b { "true" } else { "false" }).to_string()),
                op::OpTag::Unit => Err(err_wgsl_at!(
                    self.blame_span(),
                    "unit values aren't materializable in WGSL"
                )),

                op::OpTag::BinOp(op) => {
                    let lhs = operands[0];
                    let rhs = operands[1];
                    let lhs_ty = self.logical_value_type(lhs);
                    let rhs_ty = self.logical_value_type(rhs);
                    if self.ctx.int64_mode == WgslInt64Mode::EmulateU64
                        && (int64_emulation::is_u64(&lhs_ty) || int64_emulation::is_u64(&rhs_ty))
                    {
                        if !int64_emulation::is_u64(&lhs_ty) || !int64_emulation::is_u64(&rhs_ty) {
                            return Err(err_wgsl_at!(
                                self.blame_span(),
                                "mixed-width u64 operation requires explicit conversions (left {lhs_ty:?}, right {rhs_ty:?})"
                            ));
                        }
                        let left = self.get_value(lhs)?;
                        let right = self.get_value(rhs)?;
                        if let Some(count) = self.resolve_const_u32(rhs) {
                            if let Some(expression) =
                                self.ctx.u64_emulation.lower_constant_shift(*op, &left, count)
                            {
                                return Ok(expression);
                            }
                        }
                        return self
                            .ctx
                            .u64_emulation
                            .lower_binary(*op, &left, &right)
                            .map_err(|message| err_wgsl_at!(self.blame_span(), "{message}"));
                    }
                    // WGSL has no implicit numeric coercion (`i32 + u32` is an
                    // error), so when an operand's type doesn't match the
                    // BinOp's declared result type we wrap it in an explicit
                    // cast. This comes up e.g. when a slice's offset (i32
                    // literal) gets added to a parent `StorageView` offset
                    // (u32 arrayLength result).
                    let l = self.coerce_operand_to_result_ty(lhs, result_ty.as_ref())?;
                    let r = self.coerce_operand_to_result_ty(rhs, result_ty.as_ref())?;
                    match op {
                        op::BinaryOperator::ShiftLeft | op::BinaryOperator::ShiftRight => {
                            let count_ty = match lhs_ty.vec_size() {
                                Some(size) => format!("vec{size}<u32>"),
                                None => "u32".into(),
                            };
                            Ok(format!("({l} {} {count_ty}({r}))", op.symbol()))
                        }
                        op::BinaryOperator::Power => match lhs_ty {
                            PolyType::Constructed(TypeName::Int(32), _) => {
                                self.ctx.int_pow[0] = true;
                                Ok(format!("_wyn_pow_i32({l}, {r})"))
                            }
                            PolyType::Constructed(TypeName::UInt(32), _) => {
                                self.ctx.int_pow[1] = true;
                                Ok(format!("_wyn_pow_u32({l}, {r})"))
                            }
                            _ => Ok(format!("pow({l}, {r})")),
                        },
                        op::BinaryOperator::FloorDivide
                        | op::BinaryOperator::FloorRemainder
                        | op::BinaryOperator::ShiftRightLogical => Err(err_wgsl_at!(
                            self.blame_span(),
                            "binary operator '{}' has no direct WGSL lowering",
                            op.symbol()
                        )),
                        _ => Ok(format!("({} {} {})", l, op.symbol(), r)),
                    }
                }

                op::OpTag::UnaryOp(op) => {
                    let inner = self.get_value(operands[0])?;
                    let operand_ty = self.logical_value_type(operands[0]);
                    if self.ctx.int64_mode == WgslInt64Mode::EmulateU64
                        && int64_emulation::is_u64(&operand_ty)
                    {
                        return match op {
                            op::UnaryOperator::Negate => self
                                .ctx
                                .u64_emulation
                                .lower_binary(op::BinaryOperator::Subtract, "vec2<u32>(0u, 0u)", &inner)
                                .map_err(|message| err_wgsl_at!(self.blame_span(), "{message}")),
                            op::UnaryOperator::LogicalNot => Err(err_wgsl_at!(
                                self.blame_span(),
                                "logical negation is not defined for emulated u64 values"
                            )),
                        };
                    }
                    Ok(format!("({}{})", op, inner))
                }

                op::OpTag::Tuple => {
                    if operands.is_empty() {
                        return Err(err_wgsl_at!(
                            self.blame_span(),
                            "empty tuple not supported in WGSL"
                        ));
                    }
                    let parts: Result<Vec<_>> = operands.iter().map(|e| self.get_value(*e)).collect();
                    let ty = result_ty
                        .as_ref()
                        .ok_or_else(|| err_wgsl_at!(self.blame_span(), "Tuple must have a result type"))?;
                    let struct_name = self.ctx.type_emitter.type_to_wgsl(ty)?;
                    Ok(format!("{}({})", struct_name, parts?.join(", ")))
                }

                op::OpTag::Vector => {
                    let parts: Result<Vec<_>> = operands.iter().map(|e| self.get_value(*e)).collect();
                    let ty = result_ty
                        .as_ref()
                        .ok_or_else(|| err_wgsl_at!(self.blame_span(), "Vector must have a result type"))?;
                    let wgsl_ty = self.ctx.type_emitter.type_to_wgsl(ty)?;
                    Ok(format!("{}({})", wgsl_ty, parts?.join(", ")))
                }

                op::OpTag::ArrayLit => {
                    let parts: Result<Vec<_>> = operands.iter().map(|e| self.get_value(*e)).collect();
                    let ty = result_ty.as_ref().ok_or_else(|| {
                        err_wgsl_at!(self.blame_span(), "ArrayLit must have a result type")
                    })?;
                    self.array_literal_expr(ty, &parts?)
                }

                op::OpTag::Project { index } => {
                    let base = operands[0];
                    let base_val = self.get_value(base)?;
                    // Determine base type: SSA → look up via body; Const's type
                    // isn't accessible that way so we error (projects on consts
                    // would be folded earlier).
                    let base_id = base.as_ssa().ok_or_else(|| {
                        err_wgsl_at!(self.blame_span(), "Project base must be an SSA value")
                    })?;
                    let base_ty = self.body.get_value_type(base_id);
                    if matches!(base_ty, PolyType::Constructed(TypeName::Vec, _)) {
                        let swizzle = match index {
                            0 => "x",
                            1 => "y",
                            2 => "z",
                            3 => "w",
                            _ => {
                                return Err(err_wgsl_at!(
                                    self.blame_span(),
                                    "invalid vector swizzle index: {}",
                                    index
                                ));
                            }
                        };
                        Ok(format!("{}.{}", base_val, swizzle))
                    } else if base_ty.array_variant().is_some_and(types::is_array_variant_view) {
                        Ok(format!("{}[{}]", base_val, index))
                    } else if matches!(
                        types::get_array_variant(base_ty),
                        Some(TypeName::ArrayVariantComposite)
                    ) {
                        // A Composite array is a WGSL `array<T, N>`: project by
                        // subscript. (View/Bounded/Virtual variants are emitted
                        // as structs, so they keep the `.fN` field access below.)
                        Ok(format!("{}[{}]", base_val, index))
                    } else {
                        Ok(format!("{}.f{}", base_val, index))
                    }
                }

                op::OpTag::Index => {
                    let base = operands[0];
                    let index = operands[1];
                    let base_val = self.get_value(base)?;
                    let index_val = self.get_value(index)?;
                    // Virtual arrays are `{start, step, len}` triples in a
                    // generated struct; indexing computes `start + i*step`
                    // (matching SPIR-V's `lower_virtual_index`). Composite
                    // and view arrays just subscript normally.
                    if let Some(id) = base.as_ssa() {
                        let base_ty = self.body.get_value_type(id);
                        if let Some(PolyType::Constructed(TypeName::ArrayVariantVirtual, _)) =
                            base_ty.array_variant()
                        {
                            return Ok(format!("({}.f0 + {} * {}.f1)", base_val, index_val, base_val));
                        }
                        if let Some(PolyType::Constructed(TypeName::ArrayVariantBounded, _)) =
                            base_ty.array_variant()
                        {
                            // Bounded `{buffer, len}`: index into the buffer
                            // member (no bounds check against `len` — same
                            // contract as Composite).
                            return Ok(format!("{}.f0[{}]", base_val, index_val));
                        }
                        if is_view_array_ty(base_ty) {
                            let buffer_name = self.view_buffer_name(id)?;
                            return Ok(format!(
                                "{}[(i32(({}).x)) + (i32({}))]",
                                buffer_name, base_val, index_val
                            ));
                        }
                    }
                    Ok(format!("{}[{}]", base_val, index_val))
                }

                op::OpTag::Intrinsic { id, overload_idx } => {
                    let args: &[ValueRef] = operands;
                    let known = catalog().known();
                    let arg_strs: Result<Vec<_>> = args.iter().map(|a| self.get_value(*a)).collect();
                    let arg_strs = arg_strs?;

                    // Honor the type-checker's overload choice for the
                    // operand-splatting ext-insts (`smoothstep(scalar,
                    // scalar, vec)`, `step(scalar, vec)`): mirror the SPIR-V
                    // backend by splatting the named scalar operands to the
                    // result vector width before emitting the same WGSL call.
                    // The chosen overload's scheme guarantees those operands
                    // are scalar, so the splat is unconditional. The name-keyed
                    // `lower_intrinsic` below only ever sees overload 0, so it
                    // can't reach this case on its own.
                    if let BuiltinLowering::ExtInstSplat { ext, splat_args } =
                        &builtins::by_id(*id).overloads()[*overload_idx].lowering
                    {
                        if let (Some(name), Some(rty)) = (glsl_std450_wgsl_name(*ext), result_ty.as_ref()) {
                            let rty_str = self.ctx.type_emitter.type_to_wgsl(rty)?;
                            let mut splatted = arg_strs.clone();
                            for &pos in *splat_args {
                                splatted[pos] = format!("{}({})", rty_str, arg_strs[pos]);
                            }
                            return Ok(format!("{}({})", name, splatted.join(", ")));
                        }
                    }
                    // `_w_intrinsic_storage_len(set, binding)` → runtime
                    // length of the storage buffer at those coordinates.
                    // Both args are compile-time integer constants.
                    // WGSL's `arrayLength(&x)` returns `u32`. We cast to `i32`
                    // only when the result slot actually wants `i32`, which
                    // keeps the emitted declaration type consistent with the
                    // expression type (a mismatch is a naga parse error, not
                    // just a style issue).
                    let wants_i32 = matches!(
                        result_ty.as_ref(),
                        Some(PolyType::Constructed(TypeName::Int(32), _))
                    );
                    // `_w_intrinsic_thread_id()` → `_wgsl_gid.x` from the
                    // compute entry's auto-injected builtin parameter, or
                    // from the user-declared global-invocation-id param
                    // when one exists (`wgsl_gid_alias`). The SSA result
                    // type is always `u32` (see
                    // `parallelize::intrinsic_term(..., u32_ty)`), so no
                    // cast is needed.
                    if *id == known.thread_id && args.is_empty() {
                        let base = self.ctx.wgsl_gid_alias.as_deref().unwrap_or("_wgsl_gid");
                        return Ok(format!("{base}.x"));
                    }
                    if *id == known.thread_id_y && args.is_empty() {
                        let base = self.ctx.wgsl_gid_alias.as_deref().unwrap_or("_wgsl_gid");
                        return Ok(format!("{base}.y"));
                    }
                    if *id == known.thread_id_z && args.is_empty() {
                        let base = self.ctx.wgsl_gid_alias.as_deref().unwrap_or("_wgsl_gid");
                        return Ok(format!("{base}.z"));
                    }
                    // `_w_intrinsic_local_id()` → `_wgsl_lid.x` (also u32).
                    if *id == known.local_id && args.is_empty() {
                        return Ok("_wgsl_lid.x".to_string());
                    }
                    if *id == known.subgroup_id {
                        return Ok("_wgsl_subgroup".to_string());
                    }
                    if *id == known.num_subgroups {
                        return Ok("_wgsl_subgroups".to_string());
                    }
                    for (operation, name) in [
                        (known.subgroup_add, "subgroupAdd"),
                        (known.subgroup_inclusive_add, "subgroupInclusiveAdd"),
                        (known.subgroup_exclusive_add, "subgroupExclusiveAdd"),
                    ] {
                        if *id == operation {
                            let [value] = arg_strs.as_slice() else {
                                return Err(err_wgsl!("subgroup arithmetic requires one operand"));
                            };
                            return Ok(format!("{name}({value})"));
                        }
                    }
                    // `_w_intrinsic_num_workgroups()` → `_wgsl_nwg.x` (also u32).
                    if *id == known.num_workgroups && args.is_empty() {
                        return Ok("_wgsl_nwg.x".to_string());
                    }
                    if *id == known.workgroup_id && args.is_empty() {
                        return Ok(self
                            .ctx
                            .wgsl_workgroup_alias
                            .as_deref()
                            .unwrap_or("_wgsl_group")
                            .to_owned());
                    }
                    // texture_load(tex, coord, lod) → textureLoad. Raw texel
                    // fetch (no filtering); referentially transparent.
                    if *id == known.texture_load && args.len() == 3 {
                        return Ok(format!(
                            "textureLoad({}, {}, {})",
                            arg_strs[0], arg_strs[1], arg_strs[2]
                        ));
                    }
                    // texture_sample(tex, samp, uv, lod) → textureSampleLevel.
                    // v1 uses EXPLICIT LOD (the trailing arg), not implicit
                    // `textureSample`, so the result is a pure function of its
                    // arguments — referentially transparent and valid in any
                    // stage. See the texture plan's v2 note for gradient-based
                    // filtering (`texture_sample_grad` → `textureSampleGrad`).
                    if *id == known.texture_sample && args.len() == 4 {
                        return Ok(format!(
                            "textureSampleLevel({}, {}, {}, {})",
                            arg_strs[0], arg_strs[1], arg_strs[2], arg_strs[3]
                        ));
                    }
                    // `_w_intrinsic_length(arr)` is array length, semantically
                    // distinct from WGSL's vector-magnitude `length`. For a
                    // fixed-size composite array we emit the statically-known
                    // size as a literal; runtime-sized (storage) arrays route
                    // through WGSL's `arrayLength(&x)` (u32). Cast only when
                    // the SSA result expects `i32`.
                    // `_w_intrinsic_slice(arr, start, end)` → sub-view or
                    // materialized sub-array. Three cases mirror SPIR-V's
                    // `"slice"` arm: view→view (new handle), view→composite
                    // (materialize a `array<T,N>(...)` literal), and
                    // composite→composite (also a literal). Start/end are
                    // constants for the materialization cases; runtime
                    // start/end are allowed for view→view.
                    if *id == known.slice && args.len() == 3 {
                        let arr_id = args[0].as_ssa().ok_or_else(|| {
                            err_wgsl_at!(
                                self.blame_span(),
                                "_w_intrinsic_slice: array arg must be an SSA value"
                            )
                        })?;
                        let result_ty_ref = result_ty.as_ref().ok_or_else(|| {
                            err_wgsl_at!(self.blame_span(), "_w_intrinsic_slice must have a result type")
                        })?;
                        let result_is_composite = matches!(
                            result_ty_ref.array_variant(),
                            Some(PolyType::Constructed(TypeName::ArrayVariantComposite, _))
                        );
                        // Source is a view iff its type is the View variant.
                        let src_is_view = self
                            .body
                            .get_value_type(arr_id)
                            .array_variant()
                            .map(types::is_array_variant_view)
                            .unwrap_or(false);
                        if src_is_view {
                            // Buffer name from the source view's type region; its
                            // runtime offset is the `.x` of its `vec2<u32>` value.
                            let buffer_name = self.view_buffer_name(arr_id)?;
                            let view_val = self.get_value(args[0])?;
                            if result_is_composite {
                                // View → Composite: materialize as
                                // `array<T,N>(buf[off+s], buf[off+s+1], ...)`.
                                let start = self.resolve_const_u32(args[1]).ok_or_else(|| {
                                    err_wgsl_at!(
                                        self.blame_span(),
                                        "_w_intrinsic_slice(view → composite): start must be a constant"
                                    )
                                })?;
                                let end = self.resolve_const_u32(args[2]).ok_or_else(|| {
                                    err_wgsl_at!(
                                        self.blame_span(),
                                        "_w_intrinsic_slice(view → composite): end must be a constant"
                                    )
                                })?;
                                let ty_str = self.ctx.type_emitter.type_to_wgsl(result_ty_ref)?;
                                let elems: Vec<String> = (start..end)
                                    .map(|i| format!("{}[(i32(({}).x) + {}i)]", buffer_name, view_val, i))
                                    .collect();
                                return Ok(format!("{}({})", ty_str, elems.join(", ")));
                            } else {
                                // View → View: a fresh `vec2<u32>` whose offset is
                                // `source.x + start` and len is `end - start`. Its
                                // type carries the same region, so downstream
                                // consumers recover the buffer from it.
                                let new_offset =
                                    format!("u32(i32(({}).x) + i32({}))", view_val, arg_strs[1]);
                                let new_len = format!("u32(i32({}) - i32({}))", arg_strs[2], arg_strs[1]);
                                return Ok(format!("vec2<u32>({}, {})", new_offset, new_len));
                            }
                        }
                        // Composite → Composite: `array<T,N>(arr[s], arr[s+1], ...)`.
                        if result_is_composite {
                            let start = self.resolve_const_u32(args[1]).ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "_w_intrinsic_slice: start must be a constant for composite slice"
                                )
                            })?;
                            let end = self.resolve_const_u32(args[2]).ok_or_else(|| {
                                err_wgsl_at!(
                                    self.blame_span(),
                                    "_w_intrinsic_slice: end must be a constant for composite slice"
                                )
                            })?;
                            let ty_str = self.ctx.type_emitter.type_to_wgsl(result_ty_ref)?;
                            let elems: Vec<String> =
                                (start..end).map(|i| format!("{}[{}i]", arg_strs[0], i)).collect();
                            return Ok(format!("{}({})", ty_str, elems.join(", ")));
                        }
                        return Err(err_wgsl_at!(
                            self.blame_span(),
                            "_w_intrinsic_slice: unsupported slice shape (src not view, dst not composite)"
                        ));
                    }
                    if *id == known.length && args.len() == 1 {
                        if let Some(id) = args[0].as_ssa() {
                            let ty = self.body.get_value_type(id);
                            // Virtual arrays carry their length in the `f2`
                            // field of the range struct, element-typed. Length
                            // consumers may request either index type, so cast
                            // whenever the range element and result signedness
                            // differ.
                            if let Some(PolyType::Constructed(TypeName::ArrayVariantVirtual, _)) =
                                ty.array_variant()
                            {
                                let expr = format!("{}.f2", arg_strs[0]);
                                let range_len_is_i32 = matches!(
                                    ty.elem_type(),
                                    Some(PolyType::Constructed(TypeName::Int(32), _))
                                );
                                return Ok(match (range_len_is_i32, wants_i32) {
                                    (true, false) => format!("u32({expr})"),
                                    (false, true) => format!("i32({expr})"),
                                    _ => expr,
                                });
                            }
                            // Bounded arrays carry their runtime length in
                            // the `f1` field of the `{buffer, len}` struct
                            // (already i32).
                            if let Some(PolyType::Constructed(TypeName::ArrayVariantBounded, _)) =
                                ty.array_variant()
                            {
                                let expr = format!("{}.f1", arg_strs[0]);
                                return Ok(if wants_i32 { expr } else { format!("u32({})", expr) });
                            }
                            if let Some(PolyType::Constructed(TypeName::Size(n), _)) = ty.array_size() {
                                return Ok(if wants_i32 { format!("{}i", n) } else { format!("{}u", n) });
                            }
                            // View: the length is the `.y` of its `vec2<u32>`
                            // value (a whole-buffer entry view's `.y` is the
                            // buffer's `arrayLength`).
                            if let Some(PolyType::Constructed(TypeName::ArrayVariantView, _)) =
                                ty.array_variant()
                            {
                                let expr = format!("({}).y", arg_strs[0]);
                                return Ok(if wants_i32 { format!("i32({})", expr) } else { expr });
                            }
                            // Runtime-sized storage array: `arrayLength(&x)` is u32.
                            let expr = format!("arrayLength(&{})", arg_strs[0]);
                            return Ok(if wants_i32 { format!("i32({})", expr) } else { expr });
                        }
                        return Err(err_wgsl_at!(
                            self.blame_span(),
                            "_w_intrinsic_length requires an SSA array argument"
                        ));
                    }
                    self.lower_intrinsic(*id, *overload_idx, &arg_strs, args, result_ty.as_ref())
                }

                op::OpTag::StorageImageLoad(binding) => {
                    let image = self.storage_image_name(*binding)?;
                    let coord = self.get_value(operands[0])?;
                    Ok(format!("textureLoad({}, {})", image, coord))
                }

                op::OpTag::StorageImageStore(binding) => {
                    let image = self.storage_image_name(*binding)?;
                    let coord = self.get_value(operands[0])?;
                    let texel = self.get_value(operands[1])?;
                    Ok(format!("textureStore({}, {}, {})", image, coord, texel))
                }

                op::OpTag::ArrayRange { has_step } => {
                    let start = operands[0];
                    let len = operands[1];
                    // Virtual array lowered as a `VirtRangeN` struct whose
                    // fields are (start, step, len) — field order matches
                    // SPIR-V's composite_construct so `Project { index: 0/1/2 }`
                    // extracts start/step/len naturally. Default step is `1`
                    // in the element's type when absent.
                    let start_s = self.get_value(start)?;
                    let len_s = self.get_value(len)?;
                    let ty = result_ty.as_ref().ok_or_else(|| {
                        err_wgsl_at!(self.blame_span(), "ArrayRange must have a result type")
                    })?;
                    let elem_ty = ty.elem_type().ok_or_else(|| {
                        err_wgsl_at!(self.blame_span(), "ArrayRange result missing elem type")
                    })?;
                    let elem_str = self.ctx.type_emitter.type_to_wgsl(elem_ty)?;
                    let struct_name = self.ctx.type_emitter.type_to_wgsl(ty)?;
                    let step_s = if *has_step {
                        self.get_value(operands[2])?
                    } else {
                        match elem_ty {
                            PolyType::Constructed(TypeName::UInt(_), _) => "1u".to_string(),
                            PolyType::Constructed(TypeName::Float(_), _) => "1.0f".to_string(),
                            _ => "1i".to_string(),
                        }
                    };
                    // Fields emit in struct order: f0=start, f1=step, f2=len.
                    // `elem_str` is used only for its existence (ensures the
                    // type is cached before constructor emits).
                    let _ = elem_str;
                    Ok(format!("{}({}, {}, {})", struct_name, start_s, step_s, len_s))
                }

                // Materialize is handled in emit_nodes so it becomes a
                // `var<function>` (subscriptable) instead of a `let`.
                op::OpTag::Materialize => Err(err_wgsl_at!(
                    self.blame_span(),
                    "internal: Materialize should be handled in emit_nodes"
                )),

                op::OpTag::AddressableConstant(id) => Ok(format!("_const_global_{}", id.0)),

                op::OpTag::DynamicExtract => {
                    let base = operands[0];
                    let index = operands[1];
                    let base_val = self.get_value(base)?;
                    let index_val = self.get_value(index)?;
                    // For a Bounded base the materialized value is a
                    // `{f0: array<T,N>, f1: i32}` struct, so the dynamic
                    // index has to traverse the `f0` member first.
                    if let Some(id) = base.as_ssa() {
                        let base_ty = self.body.get_value_type(id);
                        if matches!(
                            base_ty.array_variant(),
                            Some(PolyType::Constructed(TypeName::ArrayVariantBounded, _))
                        ) {
                            return Ok(format!("{}.f0[{}]", base_val, index_val));
                        }
                    }
                    Ok(format!("{}[{}]", base_val, index_val))
                }

                // Storage view: a runtime `{offset, len}` handle into a backing
                // buffer, reified as a `vec2<u32>` value (`.x` = offset, `.y` =
                // len). The backing buffer is static — recovered from the value
                // type's region at the consumer (`view_buffer_name`) — so it's
                // NOT part of the value. Workgroup views are the one exception:
                // their name isn't in any type, so record it.
                op::OpTag::StorageView(src) => {
                    let result_id = inst
                        .result
                        .ok_or_else(|| err_wgsl_at!(self.blame_span(), "StorageView must have a result"))?;
                    if let op::PureViewSource::Workgroup { id, .. } = src {
                        let Some(entry) = self.ctx.current_entry else {
                            return Err(err_wgsl_at!(self.blame_span(), "workgroup view outside an entry"));
                        };
                        self.local_view_name.insert(result_id, format!("_wg_{}_{}", entry.0, id));
                    }
                    let inherited = matches!(src, op::PureViewSource::Inherited);
                    let count = operands.len() - usize::from(inherited);
                    let mut fields = operands[..count]
                        .iter()
                        .map(|&value| self.get_value(value).map(|v| format!("u32({v})")))
                        .collect::<Result<Vec<_>>>()?;
                    if inherited {
                        if let Some(parent) = operands[count].as_ssa() {
                            if let Some(name) = self.local_view_name.get(&parent).cloned() {
                                self.local_view_name.insert(result_id, name);
                            }
                        }
                        let parent = self.get_value(operands[count])?;
                        fields[0] = format!("({parent}[0] + {})", fields[0]);
                    }
                    let ty = if count == 2 { "vec2<u32>".into() } else { format!("array<u32, {count}>") };
                    Ok(format!("{ty}({})", fields.join(", ")))
                }

                op::OpTag::StorageLength(resource) => {
                    let binding = self.resource_binding(*resource)?;
                    let name = self.storage_name(binding.set, binding.binding)?;
                    let expression = format!("arrayLength(&{name})");
                    Ok(
                        if matches!(result_ty, Some(PolyType::Constructed(TypeName::Int(32), _))) {
                            format!("i32({expression})")
                        } else {
                            expression
                        },
                    )
                }
                op::OpTag::StorageViewLen => {
                    // Length is the `.y` of the view's `vec2<u32>` value.
                    let view = operands[0];
                    let view_val = self.get_value(view)?;
                    Ok(format!("({}).y", view_val))
                }
            },

            InstKind::PlaceView { place, length } => {
                let Some(result) = inst.result else {
                    return Err(err_wgsl_at!(self.blame_span(), "local view requires a result"));
                };
                let Some(target) = self.place_targets.get(place).cloned() else {
                    return Err(err_wgsl_at!(
                        self.blame_span(),
                        "local view requires an allocated place"
                    ));
                };
                self.local_view_name.insert(result, target);
                let length = self.get_value(*length)?;
                Ok(format!("vec2<u32>(0u, u32({length}))"))
            }
            // OutputSlot / Alloca / ViewIndex / PlaceIndex / Load / Store are
            // all handled specially in `emit_nodes` (they produce places or
            // emit statements, not let-binding expressions). Reaching
            // lower_inst for any of them is an internal bug.
            InstKind::OutputSlot { .. }
            | InstKind::ViewIndex { .. }
            | InstKind::PlaceIndex { .. }
            | InstKind::Call { .. }
            | InstKind::Alloca { .. }
            | InstKind::Load { .. }
            | InstKind::WorkgroupUniformLoad { .. }
            | InstKind::Store { .. }
            | InstKind::Atomic { .. }
            | InstKind::ControlBarrier
            | InstKind::Copy { .. } => Err(err_wgsl_at!(
                self.blame_span(),
                "internal: {:?} should be handled in emit_nodes",
                inst.data
            )),
        }
    }

    fn lower_intrinsic(
        &mut self,
        id: BuiltinId,
        overload_idx: usize,
        args: &[String],
        arg_refs: &[ValueRef],
        ret_ty: Option<&PolyType<TypeName>>,
    ) -> Result<String> {
        let builtin = by_id(id);
        let overload = builtin.overloads().get(overload_idx).ok_or_else(|| {
            err_wgsl_at!(
                self.blame_span(),
                "builtin '{}' has no overload {}",
                builtin.dispatch_name(),
                overload_idx
            )
        })?;
        let prim_op = match &overload.lowering {
            BuiltinLowering::PrimOp(p) => p,
            BuiltinLowering::LinkedSpirv(_)
            | BuiltinLowering::ByBuiltinId
            | BuiltinLowering::ExtInstSplat { .. }
            | BuiltinLowering::NotLowered => {
                return Err(err_wgsl_at!(
                    self.blame_span(),
                    "builtin '{}' (id {:?}, overload {}) is not yet implemented in WGSL lowering",
                    builtin.dispatch_name(),
                    id,
                    overload_idx
                ));
            }
        };
        if self.ctx.int64_mode == WgslInt64Mode::EmulateU64
            && matches!(prim_op, PrimOp::SConvert | PrimOp::UConvert | PrimOp::Bitcast)
            && args.len() == 1
            && arg_refs.len() == 1
        {
            if let Some(target_ty) = ret_ty {
                let source_ty = self.logical_value_type(arg_refs[0]);
                if let Some(lowered) = int64_emulation::lower_conversion(&source_ty, target_ty, &args[0]) {
                    return lowered.map_err(|message| err_wgsl_at!(self.blame_span(), "{message}"));
                }
            }
        }
        if let PrimOp::FloatBound { negative } = prim_op {
            let magnitude = match ret_ty {
                Some(ty) if ty.is_f32() && args.len() == 1 => "0x1.fffffep+127f",
                // Naga 26/27 reject the equivalent hex literal with an h suffix.
                // This exactly representable f32 literal converts to the same f16.
                Some(ty) if ty.is_f16() && args.len() == 1 => "f16(0x1.ffcp+15f)",
                _ => {
                    return Err(err_wgsl_at!(
                        self.blame_span(),
                        "float bound requires one f16 or f32 precision witness"
                    ))
                }
            };
            return Ok(format!("{}{magnitude}", if *negative { "-" } else { "" }));
        }
        if matches!(
            prim_op,
            PrimOp::SIToFP
                | PrimOp::UIToFP
                | PrimOp::FPToSI
                | PrimOp::FPToUI
                | PrimOp::FPConvert
                | PrimOp::SConvert
                | PrimOp::UConvert
                | PrimOp::Bitcast
        ) {
            let (Some(target_ty), [arg]) = (ret_ty, args) else {
                return Err(err_wgsl_at!(
                    self.blame_span(),
                    "conversion requires one operand and a result type"
                ));
            };
            // Render the type only where WGSL cast syntax requires it.
            let target = self.ctx.type_emitter.type_to_wgsl(target_ty)?;
            return Ok(if matches!(prim_op, PrimOp::Bitcast) {
                format!("bitcast<{target}>({arg})")
            } else {
                format!("{target}({arg})")
            });
        }
        lower_primop_wgsl(prim_op, args).ok_or_else(|| {
            err_wgsl_at!(
                self.blame_span(),
                "builtin '{}' (id {:?}, overload {}) is not yet implemented in WGSL lowering",
                builtin.dispatch_name(),
                id,
                overload_idx
            )
        })
    }
}

fn wgsl_storage_image_format(format: host::StorageImageFormat) -> &'static str {
    use crate::host::StorageImageFormat;
    match format {
        StorageImageFormat::Rgba8Unorm => "rgba8unorm",
        StorageImageFormat::Rgba16Float => "rgba16float",
        StorageImageFormat::Rgba32Float => "rgba32float",
        StorageImageFormat::R32Float => "r32float",
    }
}

fn wgsl_storage_access(access: interface::StorageAccess) -> &'static str {
    use crate::interface::StorageAccess;
    match access {
        StorageAccess::ReadOnly => "read",
        StorageAccess::WriteOnly => "write",
        StorageAccess::ReadWrite => "read_write",
    }
}

/// GLSL.std.450 ext-inst number → its WGSL builtin spelling. Shared by
/// the `GlslExt` PrimOp arm and the `ExtInstSplat` lowering (which splats
/// scalar operands before emitting the same call). Returns `None` for
/// numbers with no direct WGSL equivalent.
fn glsl_std450_wgsl_name(n: u32) -> Option<&'static str> {
    Some(match n {
        1 => "round",
        3 => "trunc",
        4 | 5 => "abs",
        6 | 7 => "sign",
        8 => "floor",
        9 => "ceil",
        10 => "fract",
        11 => "radians",
        12 => "degrees",
        13 => "sin",
        14 => "cos",
        15 => "tan",
        16 => "asin",
        17 => "acos",
        18 => "atan",
        19 => "sinh",
        20 => "cosh",
        21 => "tanh",
        22 => "asinh",
        23 => "acosh",
        24 => "atanh",
        25 => "atan2",
        26 => "pow",
        27 => "exp",
        28 => "log",
        29 => "exp2",
        30 => "log2",
        31 => "sqrt",
        32 => "inverseSqrt",
        33 => "determinant",
        34 => "inverse",
        37 | 38 | 39 => "min",
        40 | 41 | 42 => "max",
        43 | 44 | 45 => "clamp",
        46 => "mix",
        48 => "step",
        49 => "smoothstep",
        50 => "fma",
        53 => "ldexp",
        66 => "length",
        67 => "distance",
        68 => "cross",
        69 => "normalize",
        71 => "reflect",
        72 => "refract",
        _ => return None,
    })
}

/// Emit primitive expressions that do not need a result type. Type-dependent
/// bounds and casts are handled by `BodyLowerCtx::lower_intrinsic`.
/// Surface spellings such as `f32.cos` are diagnostic metadata only;
/// emission depends on the structural `PrimOp`.
/// Returns `None` for unsupported operations so the caller can report an error.
fn lower_primop_wgsl(prim_op: &PrimOp, args: &[String]) -> Option<String> {
    use PrimOp::*;
    match prim_op {
        Select => {
            let [no, yes, condition] = args else { return None };
            Some(format!("select({no}, {yes}, {condition})"))
        }
        // GLSL.std.450 ops with direct WGSL builtin equivalents.
        // Numbers come from the GLSL.std.450 extended-instruction set;
        // WGSL spells most of them identically (sin/cos/floor/…) and
        // collapses signed/unsigned/float variants into a single
        // overloaded builtin (FMin/UMin/SMin → `min`).
        GlslExt(n) => {
            let name = glsl_std450_wgsl_name(*n)?;
            Some(format!("{}({})", name, args.join(", ")))
        }

        // Wyn's `mod` is GLSL-style FMod (always non-negative when the
        // divisor is positive). WGSL has no direct equivalent — `%` is
        // FRem semantics — so synthesize via the math identity:
        //   mod(x, y) = x - y * floor(x / y)
        // Works for scalar and same-shape vector operands (WGSL's `/`,
        // `*`, and `floor` are all componentwise).
        FMod => {
            if args.len() == 2 {
                Some(format!("({0} - {1} * floor({0} / {1}))", args[0], args[1]))
            } else {
                None
            }
        }

        // Screen-space derivatives map to WGSL's native spellings.
        Fwidth => Some(format!("fwidth({})", args.join(", "))),
        DPdx => Some(format!("dpdx({})", args.join(", "))),
        DPdy => Some(format!("dpdy({})", args.join(", "))),

        // WGSL has no `isNan` / `isInf` builtins, so synthesize them from
        // the standard floating-point identities. `x != x` is true only
        // for NaN; a finite |x| ceiling detects ±Inf. Both spellings are
        // componentwise, so they also work for vector operands.
        IsNan => Some(format!("({0} != {0})", args[0])),
        IsInf => Some(format!("(abs({0}) > 3.4028235e38)", args[0])),

        Dot => Some(format!("dot({})", args.join(", "))),

        // Matrix / vector multiplications: WGSL's `*` operator handles
        // matrix×matrix, matrix×vector, vector×scalar, etc., picking
        // the right overload from operand types.
        MatrixTimesMatrix | MatrixTimesVector | VectorTimesMatrix | VectorTimesScalar
        | MatrixTimesScalar => {
            if args.len() == 2 {
                Some(format!("({} * {})", args[0], args[1]))
            } else {
                None
            }
        }

        // Arithmetic, comparisons, and bitwise operations normally reach
        // BinOp/UnaryOp emission. Other unsupported operations report an error.
        _ => None,
    }
}

#[cfg(test)]
#[path = "ssa_lowering_tests.rs"]
mod ssa_lowering_tests;
