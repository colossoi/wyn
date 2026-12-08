//! Stream the leaves of uniform nested lane traversals into a contiguous output.
use super::iteration::*;
use super::*;
use crate::egglog::region::Event;
use crate::SymbolId;

struct Axis {
    op: TermId,
    width: TermId,
    indexed: Vec<TermId>,
    actuals: Vec<TermId>,
    params: Vec<(SymbolId, Type)>,
    callback: TermId,
    prefix: Vec<Event>,
}

fn axes(src: &Decode<'_>, mut op: TermId, rank: usize) -> Result<Option<Vec<Axis>>, OptimizeError> {
    let mut axes = Vec::new();
    for depth in 0..rank {
        let ("Screma", [width, indexed, steps, states, outputs]) = src.app(op)? else {return Ok(None)};
        let ([step], [], [output]) = (src.vector(*steps)?, src.vector(*states)?, src.vector(*outputs)?) else { return Ok(None) };
        let ("WriteEach", [gate, value]) = src.app(*output)? else { return Ok(None) };
        let ("FromLane", [step_value]) = src.app(*value)? else { return Ok(None) };
        let ("StepValue", [n]) = src.app(*step_value)? else { return Ok(None) };
        let ("InvokeLane", [g, f, refs]) = src.app(*step)? else { return Ok(None) };
        if src.number(*n)? != 0 || src.app(*gate)?.0 != "FullDomain" || *g != *gate {return Ok(None)}
        let (params, body) = super::super::values::callback_body(src,*f)?;
        let mut axis = Axis {op, width:*width, indexed:src.vector(*indexed)?.to_vec(), actuals:src.vector(*refs)?.to_vec(), params, callback:*f, prefix: vec![]};
        if depth+1 < rank {
            let schedule = src.schedule(body)?;
            let Some((last,prefix)) = schedule.events.split_last() else {return Ok(None)};
            if !matches!(src.app(schedule.result)?, ("Result",[id,slot]) if *id == last.id && src.number(*slot)? == 0) {return Ok(None)}
            op = last.op;
            axis.prefix = prefix.to_vec();
        }
        axes.push(axis);
    }
    Ok(Some(axes))
}

pub(super) fn emit_rows(
    src: &Decode<'_>, op: TermId, scalars: &ScalarScope, params: &[(SymbolId,Type)], inputs:&[EntryInput],
    b: &mut FuncBuilder, target:&Target, stage:&str, module:&mut ModuleInterface, next:&mut u32,
    bindings:&mut Vec<StorageBindingDecl>
) -> Result<Option<(Vec<ScalarExpr>,ScalarExpr, Type)>, OptimizeError> {
    let mut leaf = types::strip_existentials(&target.ty);
    let mut rank = 0;
    let mut dynamic_inner = false;
    while leaf.is_array() {
        if rank > 0 && crate::egglog::collections::fixed_collection_size(leaf).is_none() { dynamic_inner = true; }
        rank += leaf.array_rank().unwrap_or(1);
        if rank > 1 && leaf.array_dims().is_some_and(|dims| dims.iter().skip(1).any(|d| !matches!(d,Type::Constructed(TypeName::Size(_),_)))) {dynamic_inner=true;}
        leaf = leaf.elem_type().ok_or_else(||invalid("rectangular element"))?;
    }
    if !dynamic_inner || rank < 2 {return Ok(None)}
    let Some(axes) = axes(src,op,rank)? else {return Ok(None)};
    let mut dimensions = Vec::new();
    let mut widths = Vec::new();
    let mut host_params = params.to_vec();
    let mut host_inputs = inputs.to_vec();
    let mut host_scope = scalars.clone();
    let sizes = LookupMap::default();
    for axis in &axes {
        let scope = Scope {src, scalars:&host_scope,params:&host_params,inputs:&host_inputs,bound:LookupMap::default(),sizes:&sizes};
        let count = scope.width(axis.width)?;
        let (width, inputs) = device_width(b,&count,stage,module,next)?;
        dimensions.push(count);
        widths.push(width);
        bindings.extend(inputs);
        let mut aliases = Vec::new();
        for (formal, actual) in axis.params.iter().zip(&axis.actuals) {
            if let ("BoundValue",[v]) = src.app(*actual)? {
                if let ("Param",[sym,_]) = src.app(*v)? {
                    let sym = src.symbol(*sym)?;
                    if let Some(i) = host_params.iter().position(|(s,_)| *s == sym) {
                        aliases.push((formal.clone(),host_inputs[i].clone()));
                    }
                }
            }
        }
        for (formal,input) in aliases {host_params.push(formal);host_inputs.push(input);}
        for ev in &axis.prefix {host_scope.events.insert(ev.id,*ev);}
    }
    let total = dimensions.iter().cloned().reduce(|a,b|ScalarExpr::Apply{op:"mul".into(),ty:ScalarType::U32,args:vec![a,b]}).ok_or_else(||invalid("rectangular extent"))?;
    let mut length = widths[0];
    for &width in &widths[1..] {length=super::super::values::binary(b,crate::op::BinaryOperator::Multiply,length,width,&types::u32())?;}
    let dest = view(b,target.binding()?,leaf,length)?;
    write_rows(src,&axes,&widths,scalars,b,ValueRef::Const(ConstantValue::U32(0)),dest)?;
    Ok(Some((dimensions,total,leaf.clone())))
}

fn write_rows(src:&Decode<'_>, axes:&[Axis], widths:&[ValueRef], scalars:&ScalarScope, b:&mut FuncBuilder, offset:ValueRef,dest:ValueRef)->Result<(),OptimizeError>{
    use super::super::values::{binary, element_place, serial_range, store};
    let axis=&axes[0];
    let sizes=LookupMap::default();
    let mut scope=Scope{src,scalars,sizes:&sizes,params:&[],inputs:&[],bound:LookupMap::default()};
    scope.bind(b,axis.op)?;
    let arrays=axis.indexed.iter().map(|v| scope.value(b,*v)).collect::<Result<Vec<_>,_>>()?;
    serial_range(b,widths[0],|b,i|{
        let base=binary(b,crate::op::BinaryOperator::Multiply,offset,widths[0],&types::u32())?;
        let index=binary(b,crate::op::BinaryOperator::Add,base,i,&types::u32())?;
        let items=arrays.iter().map(|v|coordinates(b,*v,&[0],&[i])).collect::<Result<_,_>>()?;
        let lane=Lane{scope:&scope,steps:vec![],items,repeat:None};
        let args=axis.actuals.iter().map(|r|lane.value(b,*r)).collect::<Result<Vec<_>,_>>()?;
        if axes.len()==1{
            let value=scope.invoke(b,axis.callback,args)?;
            let p=element_place(b,dest,index)?;
            return store(b,p,value);
        }
        let mut inner=ScalarScope::new(axis.params.iter().map(|(s,_)|*s).zip(args).collect());
        for ev in &axis.prefix{
            let v=inner.event(src,*ev,b)?;
            inner.results.insert(event_number(src.dag,ev.id)?,v);
        }
        write_rows(src,&axes[1..],&widths[1..],&inner,b,index,dest)
    })
}
