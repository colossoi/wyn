//! Reuse kernel allocations by coloring the interference graph. Each segment
//! owns its colors, including allocations in its branches and sequential loops.
use super::analysis::Analysis;
use super::walk::{children, Child, Names};
use super::{rename, used_names, visit_bodies, Fresh};
use crate::gpumem::{
    BasicOp, Exp, GpuMem, GpuMemProgram, HostOp, KernelBody, MemBound, MemInfo, MemOp, PatElem, SegLevel,
    SegOp, Space, Statement, StmAux, Stms, SubExp, VName,
};
use crate::op::primitive::{BinOp, IntType, IntValue, PrimType, PrimValue};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

type Blocks = HashSet<VName>;
type Graph = HashMap<VName, Blocks>;
type Owners = HashMap<VName, VName>;

fn parts(seg: &mut SegOp<GpuMem>) -> (&SegLevel, VName, &mut KernelBody<GpuMem>) {
    match seg {
        SegOp::SegMap(l, s, _, k)
        | SegOp::SegRed(l, s, _, k, _)
        | SegOp::SegScan(l, s, _, k, _)
        | SegOp::SegHist(l, s, _, k, _) => (l, s.flat, k),
    }
}

#[cfg(test)]
pub(super) fn memory_block_merging(program: &mut GpuMemProgram) {
    let mut fresh = Fresh::new(program);
    run_pass(program, &mut fresh)
}

pub(super) fn run_pass(program: &mut GpuMemProgram, fresh: &mut Fresh) {
    let analysis = Analysis::new(program);
    let mut owners = Owners::new();
    let mut graph = Interference::default();
    let mut segments = HashMap::new();
    // Visit inner segments first. Expansion needs every size computation
    // to be available at the beginning of the outermost kernel.
    visit_bodies(program, |stms, _| {
        for stm in stms {
            let Exp::Op(op) = &mut stm.exp else { continue };
            if let MemOp::Inner(HostOp::SegOp(seg)) = &mut **op {
                let (_, root, _) = parts(seg);
                seg.names(&mut |&name, binder| {
                    if binder {
                        owners.insert(name, root);
                    }
                });
                let (_, _, kernel) = parts(seg);
                let allocations = segments.entry(root).or_default();
                graph.stms(&kernel.stms, Blocks::new(), &analysis, allocations);
            }
        }
    });
    let mut constraints = graph.resolve();
    let mut maxima = HashMap::new();
    visit_bodies(program, |stms, _| {
        for stm in stms {
            let Exp::Op(op) = &mut stm.exp else { continue };
            let MemOp::Inner(HostOp::SegOp(seg)) = &mut **op else {
                continue;
            };
            let (level, flat, kernel) = parts(seg);
            let owner = owners[&flat];
            let prefix = maxima.entry(owner).or_default();
            if let Some(mut allocations) = segments.remove(&flat) {
                allocations.retain(|a| !matches!(a.bytes, SubExp::Var(v) if owners.contains_key(&v)));
                let colors = constraints.color(allocations, level);
                merge(kernel, colors, &stm.aux, fresh, prefix);
            }
            if owner == flat {
                kernel.stms.splice(..0, prefix.drain(..));
            }
        }
    });
}

struct Allocation {
    block: VName,
    bytes: SubExp,
    space: Space,
}

#[derive(Default)]
struct Interference {
    aliases: Graph,
    neighbors: Graph,
    widths: Vec<(VName, i64)>,
}

impl Interference {
    fn array<U>(&mut self, ty: &MemBound<U>, live: &mut Blocks) {
        if let MemInfo::MemArray { element, memory, .. } = ty {
            self.widths.push((memory.block, element.storage_bytes()));
            live.insert(memory.block);
        }
    }

    fn source(&mut self, name: VName, value: SubExp) {
        if let SubExp::Var(v) = value {
            self.aliases.entry(name).or_default().insert(v);
        }
    }

    fn conflict(&mut self, a: &Blocks, b: &Blocks) {
        for &x in a {
            self.neighbors.entry(x).or_default().extend(b.iter().copied().filter(|&y| y != x));
        }
    }

    // A lifted allocation becomes live at the first array placed in it.
    // Analyze alternatives independently. Loop parameters must survive every
    // iteration, even if their last direct read occurs early in the body.
    fn stms(
        &mut self,
        stms: &[Statement<GpuMem>],
        mut live: Blocks,
        analysis: &Analysis,
        allocations: &mut Vec<Allocation>,
    ) -> Blocks {
        let mut touched = Blocks::new();
        for stm in stms {
            let Some(first) = stm.pattern.first() else {
                continue;
            };
            if let Exp::Op(op) = &stm.exp {
                if let MemOp::Alloc { bytes, space } = &**op {
                    if !matches!(space, Space::Scalar(..)) {
                        allocations.push(Allocation {
                            block: first.name,
                            bytes: *bytes,
                            space: space.clone(),
                        });
                    }
                    continue;
                }
            }
            let mut new = Blocks::new();
            let mut returned = Blocks::new();
            for p in &stm.pattern {
                self.array(&p.dec, &mut new);
                if matches!(p.dec, MemInfo::MemMem(_)) {
                    returned.insert(p.name);
                    self.aliases.entry(p.name).or_default().extend(analysis.aliases(p.name));
                }
            }
            // An existential block returned by a branch is defined on exit.
            // It must not make allocations in different arms interfere.
            let mut outside = live.clone();
            outside.extend(new.difference(&returned));
            match &stm.exp {
                Exp::Match { cases, default, .. } => {
                    for body in cases.iter().map(|c| &c.body).chain([default]) {
                        for (p, res) in stm.pattern.iter().zip(&body.results) {
                            if returned.contains(&p.name) {
                                self.source(p.name, res.value);
                            }
                        }
                        let inner = self.stms(&body.stms, outside.clone(), analysis, allocations);
                        self.conflict(&outside, &inner);
                        touched.extend(inner);
                    }
                }
                Exp::Loop { params, body, .. } => {
                    for ((p, init), (out, res)) in params.iter().zip(stm.pattern.iter().zip(&body.results))
                    {
                        self.array(&p.dec, &mut outside);
                        if matches!(p.dec, MemInfo::MemMem(_)) {
                            self.source(p.name, *init);
                            self.source(p.name, res.value);
                            self.source(out.name, *init);
                            self.source(out.name, res.value);
                            outside.insert(p.name);
                            if let SubExp::Var(v) = init {
                                outside.insert(*v);
                            }
                        }
                    }
                    let inner = self.stms(&body.stms, outside.clone(), analysis, allocations);
                    self.conflict(&outside, &outside);
                    self.conflict(&outside, &inner);
                    touched.extend(inner);
                    touched.extend(outside);
                }
                Exp::Op(_) | Exp::WithAcc(..) => {
                    // A nested kernel may write directly into an outer block.
                    let used = used_names(&stm.exp);
                    new.extend(allocations.iter().map(|a| a.block).filter(|b| used.contains(b)));
                }
                _ => {}
            }
            new.extend(returned);
            live.extend(&new);
            self.conflict(&new, &live);
            touched.extend(new);
            live.retain(|&v| !analysis.last_use(first.name, v));
        }
        touched
    }

    // Project each edge onto its allocation origins. Following aliases in
    // the incoming direction keeps distinct alternatives separate.
    fn origins(&self, name: VName) -> Blocks {
        let mut pending = vec![name];
        let mut seen = Blocks::new();
        while let Some(x) = pending.pop() {
            if seen.insert(x) {
                if let Some(sources) = self.aliases.get(&x) {
                    pending.extend(sources);
                }
            }
        }
        seen
    }

    fn resolve(self) -> Constraints {
        let mut neighbors = Graph::new();
        for (&name, others) in &self.neighbors {
            let xs = self.origins(name);
            for &other in others {
                let ys = self.origins(other);
                for &x in &xs {
                    neighbors.entry(x).or_default().extend(&ys);
                }
                for &y in &ys {
                    neighbors.entry(y).or_default().extend(&xs);
                }
            }
        }
        let mut widths = HashMap::<_, HashSet<_>>::new();
        for &(name, size) in &self.widths {
            for origin in self.origins(name) {
                widths.entry(origin).or_default().insert(size);
            }
        }
        Constraints { neighbors, widths }
    }
}

// Widths and interference cover the whole program. Only allocations from
// the same segment can be assigned the same physical block.
struct Constraints {
    neighbors: Graph,
    widths: HashMap<VName, HashSet<i64>>,
}

impl Constraints {
    fn color(&mut self, mut allocations: Vec<Allocation>, level: &SegLevel) -> Vec<Color> {
        let mut colors: Vec<Color> = vec![];
        allocations.sort_unstable_by_key(|a| Reverse(a.block.0));
        for alloc in allocations {
            let conflicts = self.neighbors.entry(alloc.block).or_default();
            // Expansion interleaves elements, so different byte widths can
            // overlap across threads. Block-local shared arrays stay contiguous.
            let mut sizes = self.widths.remove(&alloc.block).unwrap_or_default();
            if matches!(level, SegLevel::Block(..))
                && matches!(&alloc.space, Space::Named(s) if s == "shared")
            {
                sizes.clear();
            }
            let color = colors.iter_mut().find(|c| {
                c.space == alloc.space
                    && conflicts.is_disjoint(&c.blocks)
                    && c.widths.union(&sizes).take(2).count() <= 1
            });
            if let Some(c) = color {
                c.blocks.insert(alloc.block);
                c.widths.extend(sizes);
                c.bytes.push(alloc.bytes);
            } else {
                colors.push(Color {
                    space: alloc.space,
                    blocks: Blocks::from([alloc.block]),
                    widths: sizes,
                    bytes: vec![alloc.bytes],
                });
            }
        }
        colors
    }
}

fn merge(
    kernel: &mut KernelBody<GpuMem>,
    colors: Vec<Color>,
    aux: &StmAux<()>,
    fresh: &mut Fresh,
    maxima: &mut Stms<GpuMem>,
) {
    if colors.is_empty() {
        return;
    }
    let mut allocations = vec![];
    let mut replacements = HashMap::new();
    let mut aux = aux.clone();
    aux.certs.clear();
    aux.attrs.clear();
    for mut color in colors {
        let bytes = color.maximum(maxima, &aux, fresh);
        let name = fresh.name();
        replacements.extend(color.blocks.into_iter().map(|block| (block, name)));
        let space = color.space;
        allocations.push(Statement {
            pattern: vec![PatElem {
                name,
                dec: MemInfo::MemMem(space.clone()),
            }],
            aux: aux.clone(),
            exp: Exp::Op(Box::new(MemOp::Alloc { bytes, space })),
        });
    }
    replace(&mut kernel.stms, &mut replacements);
    rename(kernel, |name| replacements.get(&name).copied().unwrap_or(name));
    kernel.stms.splice(..0, allocations);
}

struct Color {
    blocks: Blocks,
    space: Space,
    widths: HashSet<i64>,
    bytes: Vec<SubExp>,
}

impl Color {
    fn maximum(&mut self, stms: &mut Stms<GpuMem>, aux: &StmAux<()>, fresh: &mut Fresh) -> SubExp {
        self.bytes.sort_unstable_by_key(|&size| match size {
            SubExp::Constant(PrimValue::Int(IntValue::I64(n))) => (0, Reverse(n as u64)),
            SubExp::Var(v) => (1, Reverse(v.0 as u64)),
            _ => (2, Reverse(0)),
        });
        self.bytes.dedup();
        let mut bytes = self.bytes[0];
        for &size in &self.bytes[1..] {
            // Literals come first in descending unsigned order.
            if matches!(size, SubExp::Constant(_)) {
                continue;
            }
            let name = fresh.name();
            stms.push(Statement {
                pattern: vec![PatElem {
                    name,
                    dec: MemInfo::MemPrim(PrimType::Int(IntType::I64)),
                }],
                aux: aux.clone(),
                exp: Exp::BasicOp(BasicOp::BinOp(BinOp::UMax(IntType::I64), bytes, size)),
            });
            bytes = SubExp::Var(name);
        }
        bytes
    }
}

fn replace(stms: &mut Stms<GpuMem>, replacements: &mut HashMap<VName, VName>) {
    stms.retain_mut(|stm| {
        if let [p] = &stm.pattern[..] {
            if let Some(&name) = replacements.get(&p.name) {
                if stm.aux.attrs.is_empty() && stm.aux.certs.is_empty() {
                    return false;
                }
                // Keep scoped metadata on the original alias.
                stm.exp = Exp::BasicOp(BasicOp::SubExp(SubExp::Var(name)));
                replacements.remove(&p.name);
            }
        }
        children(&mut stm.exp, |child| {
            if let Child::Local(body) = child {
                replace(&mut body.stms, replacements);
            }
        });
        true
    });
}

#[cfg(test)]
#[path = "memory_block_merging_tests.rs"]
mod memory_block_merging_tests;
