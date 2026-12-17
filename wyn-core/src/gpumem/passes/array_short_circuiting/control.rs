//! A merged result has one placement. The seed, parameters, and every
//! result that can flow to it must implement that same placement.
use super::{layout, Placement, Plan, Region, Stm};
use crate::gpumem::passes::used_names;
use crate::gpumem::{
    ArrayIn, Body, DimIndex, Exp, GpuMem, HistOp, HostOp, KernelBody, KernelResult, Lambda, LoopForm,
    MemInfo, MemOp, SegLevel, SegOp, SubExp, VName,
};

impl Region<'_> {
    pub(super) fn control(
        &self,
        stmt: &Stm,
        at: usize,
        src: VName,
        place: &Placement,
        plan: &Plan,
        trial: &mut Plan,
    ) -> Option<()> {
        let slot = stmt.pattern.iter().position(|p| p.name == src)?;
        match &stmt.exp {
            Exp::Match { cases, default, .. } => {
                let mut captured = None;
                let mut branches = Vec::new();
                for body in cases.iter().map(|c| &c.body).chain([default]) {
                    let child = Region::new(self.analysis, &self.scope, &body.stms);
                    let result = child.result(body, stmt.pattern.first()?.name, slot, place, trial)?;
                    let outer = child.root(result).filter(|v| !child.defs.contains_key(v));
                    if let Some(input) = outer {
                        if captured.is_some_and(|prior| prior != input) {
                            return None;
                        }
                        captured = Some(input);
                    }
                    branches.push((child, result, outer));
                }
                let mut read_plan = plan.for_reads();
                if let Some(input) = captured {
                    let key = stmt.pattern.first()?.name;
                    if !self.analysis.last_use(key, input) {
                        return None;
                    }
                    self.redirect(input, place.clone(), at, plan, trial)?;
                    read_plan.arrays.extend(trial.arrays.clone());
                }
                // An arm may use the incoming block while a sibling creates
                // a new value. The latter cannot overwrite a late capture.
                for (child, result, outer) in branches {
                    child.forward_aliases(0, child.stms.len(), plan, trial)?;
                    if outer.is_none() {
                        read_plan.arrays.extend(trial.arrays.clone());
                    }
                    child.redirect(result, place.clone(), child.stms.len(), &read_plan, trial)?;
                }
            }
            Exp::Loop { params, body, form } => {
                let (p, SubExp::Var(seed)) = params.get(slot)? else {
                    return None;
                };
                let names = used_names(&p.dec);
                if params.iter().any(|(q, _)| names.contains(&q.name))
                    || !self.analysis.last_use(p.name, *seed)
                {
                    return None;
                }
                self.redirect(*seed, place.clone(), at, plan, trial)?;
                let mut scope = self.scope.clone();
                if let LoopForm::For { index, bound, .. } = form {
                    scope.bounds.dimension(*index, *bound);
                }
                for (param, _) in params {
                    scope.bind(param.name, &param.dec);
                }
                let child = Region::new(self.analysis, &scope, &body.stms);
                let result = child.result(body, stmt.pattern.first()?.name, slot, place, trial)?;
                trial.arrays.insert(p.name, place.clone());
                child.forward_aliases(0, body.stms.len(), plan, trial)?;
                // While the new array is being produced, old parameter reads
                // are reads of the proposed destination. A stencil, for example,
                // cannot be placed over its input as a pointwise map can.
                if !trial.arrays.contains_key(&result) {
                    let mut current = plan.for_reads();
                    for (&name, placement) in &trial.arrays {
                        if name == p.name || child.defs.contains_key(&name) {
                            current.arrays.insert(name, placement.clone());
                        }
                    }
                    child.redirect(result, place.clone(), body.stms.len(), &current, trial)?;
                } else if trial.arrays.get(&result)?.memory != place.memory {
                    return None;
                }
            }
            Exp::Op(op) => match &**op {
                MemOp::Inner(HostOp::SegOp(SegOp::SegHist(_, _, _, kernel, ops))) => {
                    let dest = *ops.iter().flat_map(|o| &o.destinations).nth(slot)?;
                    if !self.analysis.consumed(stmt.pattern.first()?.name).contains(&dest)
                        || !self.hist_dest(dest, kernel, ops, plan)
                    {
                        return None;
                    }
                    self.redirect(dest, place.clone(), at, plan, trial)?;
                }
                MemOp::Inner(HostOp::SegOp(_) | HostOp::GpuBody(..)) => {}
                _ => return None,
            },
            _ => return None,
        }
        Some(())
    }

    // Histograms consume their destinations. A kernel or combining
    // function capturing one of those blocks prevents in-place redirection.
    fn hist_dest(
        &self,
        dest: VName,
        kernel: &KernelBody<GpuMem>,
        ops: &[HistOp<GpuMem>],
        plan: &Plan,
    ) -> bool {
        let Some(m) = self.memory(plan, dest) else {
            return false;
        };
        let aliases = |v| {
            v == m.block
                || self.memory(plan, v).is_some_and(|a| a.block == m.block)
                || self.analysis.aliases(v).contains(&dest)
        };
        !used_names(kernel).into_iter().any(aliases)
            && !ops.iter().any(|o| used_names(&o.op).into_iter().chain(used_names(&o.neutral)).any(aliases))
            && ops.iter().flat_map(|o| &o.destinations).copied().filter(|&v| aliases(v)).count() == 1
    }

    fn captured_results(
        &self,
        body: &Body<GpuMem>,
        plan: &Plan,
        trial: &mut Plan,
    ) -> Option<Vec<Option<Placement>>> {
        self.forward_aliases(0, self.stms.len(), plan, trial)?;
        let mut returned = Vec::new();
        for r in &body.results {
            let selected = match r.value {
                SubExp::Var(v) => trial.arrays.get(&v),
                _ => None,
            };
            let mut entry = selected.cloned();
            if let Some(p) = &mut entry {
                if self.defs.contains_key(&p.memory.block)
                    || p.certs.iter().any(|c| self.defs.contains_key(c))
                {
                    return None;
                }
                p.memory.lmad = layout::translate(&p.memory.lmad, |v, t| self.available(v, t, 0))?;
            }
            returned.push(entry);
        }
        Some(returned)
    }

    fn bind_capture(
        &self,
        stmt: &Stm,
        slot: usize,
        place: Placement,
        plan: &Plan,
        trial: &mut Plan,
    ) -> Option<()> {
        let out = stmt.pattern.get(slot)?.name;
        let old = self.scope.arrays.get(&out)?;
        if plan.arrays.get(&out).is_some_and(|p| p.memory != place.memory) {
            return None;
        }
        if let Some(index) = stmt.pattern.iter().position(|p| p.name == old.memory.block) {
            let Exp::Match { cases, default, .. } = &stmt.exp else {
                return None;
            };
            for body in cases.iter().map(|c| &c.body).chain([default]) {
                let SubExp::Var(block) = body.results.get(index)?.value else {
                    return None;
                };
                if trial
                    .returns
                    .insert((stmt.pattern.first()?.name, block), place.memory.block)
                    .is_some_and(|previous| previous != place.memory.block)
                {
                    return None;
                }
            }
        }
        trial.arrays.insert(out, place);
        Some(())
    }

    // A view inside a nested region can capture a moved array. Rebase all
    // such aliases, or reject an operation whose memory contract is fixed.
    pub(super) fn nested_aliases(&self, stmt: &Stm, plan: &Plan, trial: &mut Plan) -> Option<()> {
        let names = used_names(&stmt.exp);
        if !names.iter().any(|v| trial.arrays.contains_key(v)) {
            return Some(());
        }
        let descend = |stms: &[Stm], trial: &mut Plan| {
            let child = Region::new(self.analysis, &self.scope, stms);
            child.forward_aliases(0, stms.len(), plan, trial)
        };
        match &stmt.exp {
            Exp::Match { cases, default, .. } => {
                let mut outputs = Region::new(self.analysis, &self.scope, &default.stms)
                    .captured_results(default, plan, trial)?;
                for c in cases {
                    let arm = Region::new(self.analysis, &self.scope, &c.body.stms)
                        .captured_results(&c.body, plan, trial)?;
                    if outputs.len() != arm.len() {
                        return None;
                    }
                    for (merged, p) in outputs.iter_mut().zip(arm) {
                        match (merged, p) {
                            (Some(a), Some(b)) if a.memory == b.memory => a.certs.extend(b.certs),
                            (None, None) => {}
                            _ => return None,
                        }
                    }
                }
                for (i, value) in outputs.into_iter().enumerate() {
                    if let Some(p) = value {
                        self.bind_capture(stmt, i, p, plan, trial)?;
                    }
                }
            }
            Exp::Loop { params, body, .. } => {
                let mut scope = self.scope.clone();
                for (param, seed) in params {
                    scope.bind(param.name, &param.dec);
                    if let SubExp::Var(x) = seed {
                        if let Some(p) = trial.arrays.get(x).cloned() {
                            let names = used_names(&param.dec);
                            if !matches!(param.dec, MemInfo::MemArray { .. })
                                || params.iter().any(|(q, _)| names.contains(&q.name))
                            {
                                return None;
                            }
                            trial.arrays.insert(param.name, p);
                        }
                    }
                }
                let child = Region::new(self.analysis, &scope, &body.stms);
                let results = child.captured_results(body, plan, trial)?;
                for (i, ((param, _), value)) in params.iter().zip(results).enumerate() {
                    match (trial.arrays.get(&param.name), value) {
                        (Some(a), Some(b)) if a.memory == b.memory => {
                            self.bind_capture(stmt, i, b, plan, trial)?
                        }
                        (None, None) => {}
                        _ => return None,
                    }
                }
            }
            Exp::Op(op) => match &**op {
                MemOp::Inner(HostOp::GpuBody(_, body)) => descend(&body.stms, trial)?,
                MemOp::Inner(HostOp::SegOp(seg)) => {
                    let kernel = match seg {
                        SegOp::SegMap(_, _, _, k) => k,
                        SegOp::SegRed(_, _, _, k, ops) | SegOp::SegScan(_, _, _, k, ops) => {
                            if ops.iter().any(|op| {
                                used_names(&op.lambda).iter().any(|v| trial.arrays.contains_key(v))
                            }) {
                                return None;
                            }
                            k
                        }
                        SegOp::SegHist(_, _, _, k, ops) => {
                            for (i, &dest) in ops.iter().flat_map(|o| &o.destinations).enumerate() {
                                if let Some(p) = trial.arrays.get(&dest).cloned() {
                                    if !self.hist_dest(dest, k, ops, plan) {
                                        return None;
                                    }
                                    self.bind_capture(stmt, i, p, plan, trial)?;
                                }
                            }
                            for op in ops {
                                if used_names(&op.op).iter().any(|v| trial.arrays.contains_key(v)) {
                                    return None;
                                }
                            }
                            k
                        }
                    };
                    descend(&kernel.stms, trial)?;
                }
                _ => {}
            },
            Exp::Apply { .. } | Exp::WithAcc(..) => return None,
            Exp::BasicOp(_) => {}
        }
        Some(())
    }

    pub(super) fn root(&self, mut name: VName) -> Option<VName> {
        while let Some(&i) = self.defs.get(&name) {
            let Exp::BasicOp(op) = &self.stms[i].exp else {
                break;
            };
            let Some(parent) = layout::alias(op) else { break };
            name = parent;
        }
        Some(name)
    }

    fn result(
        &self,
        body: &Body<GpuMem>,
        key: VName,
        slot: usize,
        place: &Placement,
        trial: &mut Plan,
    ) -> Option<VName> {
        let SubExp::Var(v) = body.results.get(slot)?.value else {
            return None;
        };
        let block = self.scope.arrays.get(&v)?.memory.block;
        for (i, res) in body.results.iter().enumerate() {
            let SubExp::Var(other) = res.value else { continue };
            if other == block {
                if trial
                    .returns
                    .insert((key, block), place.memory.block)
                    .is_some_and(|previous| previous != place.memory.block)
                {
                    return None;
                }
            } else if i != slot && self.scope.arrays.get(&other).is_some_and(|a| a.memory.block == block) {
                return None;
            }
        }
        Some(v)
    }

    fn lambda(&self, lambda: &Lambda<GpuMem>, plan: &mut Plan) {
        let mut scope = self.scope.clone();
        for p in &lambda.params {
            scope.bind(p.name, &p.dec);
        }
        Region::new(self.analysis, &scope, &lambda.body.stms).select(plan);
    }

    pub(super) fn nested(&self, stmt: &Stm, plan: &mut Plan) {
        match &stmt.exp {
            Exp::Match { cases, default, .. } => {
                for body in cases.iter().map(|c| &c.body).chain([default]) {
                    Region::new(self.analysis, &self.scope, &body.stms).select(plan);
                }
            }
            Exp::Loop { params, body, form } => {
                let mut scope = self.scope.clone();
                if let LoopForm::For { index, bound, .. } = form {
                    scope.bounds.dimension(*index, *bound);
                }
                for (p, _) in params {
                    scope.bind(p.name, &p.dec);
                }
                Region::new(self.analysis, &scope, &body.stms).select(plan);
            }
            Exp::WithAcc(inputs, lambda) => {
                self.lambda(lambda, plan);
                for input in inputs {
                    if let Some((combine, _)) = &input.combine {
                        self.lambda(combine, plan);
                    }
                }
            }
            Exp::Op(op) => match &**op {
                MemOp::Inner(HostOp::GpuBody(_, body)) => {
                    let child = Region::new(self.analysis, &self.scope, &body.stms);
                    let results: Vec<_> = body.results.iter().map(|r| r.value).collect();
                    child.outputs(stmt, &results, &[], plan);
                    child.select(plan);
                }
                MemOp::Inner(HostOp::SegOp(seg)) => {
                    let (level, space, kernel, can_place) = match seg {
                        SegOp::SegMap(level, space, _, k) => (level, space, k, true),
                        SegOp::SegRed(level, space, _, k, ops)
                        | SegOp::SegScan(level, space, _, k, ops) => {
                            for op in ops {
                                self.lambda(&op.lambda, plan);
                            }
                            (
                                level,
                                space,
                                k,
                                matches!(seg, SegOp::SegScan(..)) || ops.is_empty(),
                            )
                        }
                        SegOp::SegHist(level, space, _, k, ops) => {
                            for op in ops {
                                self.lambda(&op.op, plan);
                            }
                            (level, space, k, false)
                        }
                    };
                    let mut scope = self.scope.clone();
                    for &(i, n) in &space.dimensions {
                        scope.bounds.dimension(i, n);
                    }
                    let child = Region::new(self.analysis, &scope, &kernel.stms);
                    if can_place && matches!(level, SegLevel::Thread(..)) {
                        let indices: Vec<_> =
                            space.dimensions.iter().map(|&(v, _)| DimIndex::Fix(SubExp::Var(v))).collect();
                        let results: Vec<_> = kernel
                            .results
                            .iter()
                            .map(|r| match r {
                                KernelResult::Returns(_, _, x) => *x,
                                KernelResult::TileReturns { tile, .. }
                                | KernelResult::RegTileReturns { tile, .. } => SubExp::Var(*tile),
                            })
                            .collect();
                        for (i, (p, r)) in stmt.pattern.iter().zip(&kernel.results).enumerate() {
                            if matches!(r, KernelResult::Returns(..)) {
                                child.output(stmt, p.name, i, &results, &indices, plan);
                            }
                        }
                    }
                    child.select(plan);
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn outputs(&self, stmt: &Stm, results: &[SubExp], indices: &[DimIndex<SubExp>], plan: &mut Plan) {
        for (i, p) in stmt.pattern.iter().enumerate() {
            self.output(stmt, p.name, i, results, indices, plan);
        }
    }

    fn output(
        &self,
        stmt: &Stm,
        out: VName,
        slot: usize,
        results: &[SubExp],
        indices: &[DimIndex<SubExp>],
        plan: &mut Plan,
    ) {
        let Some(&SubExp::Var(src)) = results.get(slot) else {
            return;
        };
        let Some(dst) = self.memory(plan, out) else { return };
        let Some(lmad) = layout::slice(&dst.lmad, indices) else {
            return;
        };
        let Some(array) = self.scope.arrays.get(&src) else {
            return;
        };
        if !self.defs.contains_key(&src)
            || !self.compatible(out, src)
            || results.iter().enumerate().any(|(i, x)| {
                i != slot
                    && matches!(x,SubExp::Var(v)
                if self.scope.arrays.get(v).is_some_and(|a|a.memory.block==array.memory.block))
            })
        {
            return;
        }
        let mut certs = stmt.aux.certs.clone();
        if let Some(placed) = plan.arrays.get(&out) {
            certs.extend(&placed.certs);
        }
        let target = Placement {
            memory: ArrayIn {
                block: dst.block,
                lmad,
            },
            certs,
        };
        self.propose(src, out, target, self.stms.len(), plan);
    }
}
