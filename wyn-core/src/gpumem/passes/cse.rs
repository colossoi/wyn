//! Share exact expressions. The simplifier removes the resulting aliases.
use super::analysis::{consumed_in, unique, Analysis};
use super::walk::{children, Child, Names};
use super::{rename, used_names};
use crate::gpumem::{
    BasicOp, Body, Certs, Exp, GpuMem, GpuMemProgram, LetDecMem, MemInfo, Pat, PatElem, Statement, Stms,
    SubExp, VName,
};
use std::collections::{HashMap, HashSet};

pub(super) fn cse(program: &mut GpuMemProgram) {
    let analysis = Analysis::new(program);
    // Treat constants visible to functions as escaping results.
    if !program.constants.is_empty() {
        statements(
            &analysis,
            None,
            &mut program.constants,
            used_names(&program.functions),
        );
    }
    for function in &mut program.functions {
        let consume = function.return_types.iter().map(|(ty, _)| !matches!(ty, MemInfo::MemPrim(_)));
        body(&analysis, None, &mut function.body, consume);
    }
}

type Available = (Pat<LetDecMem>, Certs);

struct Scope<'a> {
    parent: Option<&'a Scope<'a>>,
    expressions: HashMap<Exp<GpuMem>, Available>,
}

impl Scope<'_> {
    fn lookup(&self, exp: &Exp<GpuMem>) -> Option<&Available> {
        self.expressions.get(exp).or_else(|| self.parent?.lookup(exp))
    }
}

fn body(
    analysis: &Analysis,
    parent: Option<&Scope>,
    body: &mut Body<GpuMem>,
    consume: impl IntoIterator<Item = bool>,
) {
    let escaping = body
        .results
        .iter()
        .zip(consume)
        .filter_map(|(result, taken)| match (taken, result.value) {
            (true, SubExp::Var(v)) => Some(v),
            _ => None,
        })
        .collect();
    let aliases = statements(analysis, parent, &mut body.stms, escaping);
    rename(&mut body.results, |v| aliases.get(&v).copied().unwrap_or(v));
}

fn statements(
    analysis: &Analysis,
    parent: Option<&Scope>,
    stms: &mut Stms<GpuMem>,
    escaping: HashSet<VName>,
) -> HashMap<VName, VName> {
    let mut consumed = HashSet::new();
    for name in escaping {
        consumed.insert(name);
        consumed.extend(analysis.aliases(name));
    }
    for stm in stms.iter() {
        if let Some(first) = stm.pattern.first() {
            consumed.extend(analysis.consumed(first.name));
        } else {
            consumed.extend(consumed_in(std::slice::from_ref(stm)));
        }
    }

    let mut scope = Scope {
        parent,
        expressions: HashMap::new(),
    };
    let mut aliases = HashMap::new();
    for mut stm in std::mem::take(stms) {
        if !aliases.is_empty() {
            let resolve = |v| aliases.get(&v).copied().unwrap_or(v);
            rename(&mut stm.pattern, resolve);
            rename(&mut stm.exp, resolve);
        }
        if shareable(&stm, &consumed) {
            if let Some((pattern, certs)) = scope.lookup(&stm.exp) {
                // Keep the alias on the use path if it adds a certificate dependency.
                let subsumes = stm.aux.certs.iter().all(|cert| certs.contains(cert));
                for (out, prev) in stm.pattern.iter().zip(pattern) {
                    if subsumes {
                        aliases.insert(out.name, prev.name);
                    }
                    stms.push(Statement {
                        pattern: vec![PatElem {
                            name: out.name,
                            dec: prev.dec.clone(),
                        }],
                        aux: stm.aux.clone(),
                        exp: Exp::BasicOp(BasicOp::SubExp(SubExp::Var(prev.name))),
                    });
                }
                continue;
            }
            scope.expressions.insert(stm.exp.clone(), (stm.pattern.clone(), stm.aux.certs.clone()));
        }

        // Branches inherit the outer substitutions. GPU operations have their
        // own scope because sharing with host expressions would add transfers.
        if let Exp::Loop {
            params, body: inner, ..
        } = &mut stm.exp
        {
            let consume = params.iter().map(|(param, _)| unique(&param.dec));
            body(analysis, Some(&scope), inner, consume);
        } else {
            let consume = || stm.pattern.iter().map(|p| consumed.contains(&p.name));
            children(&mut stm.exp, |child| match child {
                Child::Local(inner) => body(analysis, Some(&scope), inner, consume()),
                Child::Lambda(op) => body(analysis, Some(&scope), &mut op.body, consume()),
                Child::GpuBody(inner) => body(analysis, None, inner, []),
                Child::Combiner(op) => body(analysis, None, &mut op.body, []),
                Child::Kernel(inner) => {
                    // Kernel result descriptors continue to name the local bindings.
                    statements(analysis, None, &mut inner.stms, HashSet::new());
                }
            });
        }
        stms.push(stm);
    }
    aliases
}

fn shareable(stm: &Statement<GpuMem>, consumed: &HashSet<VName>) -> bool {
    // Index and reshape already alias their source, so sharing them cannot
    // introduce new aliases. Other materialized results have storage identity.
    if matches!(stm.exp, Exp::BasicOp(BasicOp::Index(..) | BasicOp::Reshape(..))) {
        return true;
    }
    if stm.pattern.iter().any(|p| {
        matches!(p.dec, MemInfo::MemMem(_) | MemInfo::MemArray { .. }) || consumed.contains(&p.name)
    }) {
        return false;
    }
    // Globally fresh binders preclude structural equality. Avoid copying
    // entire loops and kernels into the expression table.
    let mut binds = false;
    stm.exp.names(&mut |_, binder| binds |= binder);
    !binds
}

#[cfg(test)]
#[path = "cse_tests.rs"]
mod cse_tests;
