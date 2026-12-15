use super::{BuilderError, FuncBuilder};
use crate::flow::{BlockId, ControlHeader};
use crate::op::BinaryOperator;
use crate::ssa::types::{Terminator, ValueRef};
use crate::types;

/// Structured edges shared by counted loops and loops with carried values.
pub(crate) struct LoopBlocks {
    pub(crate) header: BlockId,
    body: BlockId,
    continuing: BlockId,
    merge: BlockId,
}

impl LoopBlocks {
    pub(crate) fn enter(&self, b: &mut FuncBuilder, initial: Vec<ValueRef>) -> Result<(), BuilderError> {
        b.terminate(Terminator::Branch {
            target: self.header,
            args: initial,
        })?;
        b.switch_to_block(self.header)?;
        b.set_control_header(
            self.header,
            ControlHeader::Loop {
                merge: self.merge,
                continue_block: self.continuing,
            },
        );
        Ok(())
    }

    pub(crate) fn enter_body(&self, b: &mut FuncBuilder, condition: ValueRef) -> Result<(), BuilderError> {
        b.branch_if(condition, self.body, self.merge)?;
        b.switch_to_block(self.body)
    }

    pub(crate) fn enter_continuing(&self, b: &mut FuncBuilder) -> Result<(), BuilderError> {
        b.terminate(Terminator::Branch {
            target: self.continuing,
            args: vec![],
        })?;
        b.switch_to_block(self.continuing)
    }

    pub(crate) fn finish(self, b: &mut FuncBuilder, backedge: Vec<ValueRef>) -> Result<(), BuilderError> {
        b.terminate(Terminator::Branch {
            target: self.header,
            args: backedge,
        })?;
        b.switch_to_block(self.merge)
    }
}

impl FuncBuilder {
    pub(crate) fn create_loop(&mut self) -> LoopBlocks {
        LoopBlocks {
            header: self.create_block(),
            body: self.create_block(),
            continuing: self.create_block(),
            merge: self.create_block(),
        }
    }

    pub(crate) fn selection(
        &mut self,
        cond: ValueRef,
    ) -> Result<(BlockId, BlockId, BlockId), BuilderError> {
        let header = self.selection_header()?;
        let yes = self.create_block();
        let no = self.create_block();
        let merge = self.create_block();
        self.set_control_header(header, ControlHeader::Selection { merge });
        self.branch_if(cond, yes, no)?;
        Ok((yes, no, merge))
    }

    fn selection_header(&mut self) -> Result<BlockId, BuilderError> {
        let current = self.current_block().ok_or(BuilderError::NoCurrentBlock)?;
        if self.func().blocks[current].control_header.is_none() {
            return Ok(current);
        }
        // A branch inside a loop condition needs its own header to preserve the loop back-edge.
        let header = self.create_block();
        self.terminate(Terminator::Branch {
            target: header,
            args: vec![],
        })?;
        self.switch_to_block(header)?;
        Ok(header)
    }

    fn branch_if(
        &mut self,
        cond: ValueRef,
        then_target: BlockId,
        else_target: BlockId,
    ) -> Result<(), BuilderError> {
        self.terminate(Terminator::CondBranch {
            cond,
            then_target,
            else_target,
            then_args: vec![],
            else_args: vec![],
        })?;
        Ok(())
    }

    pub(crate) fn guard_if<E: From<BuilderError>>(
        &mut self,
        cond: ValueRef,
        emit: impl FnOnce(&mut FuncBuilder) -> Result<(), E>,
    ) -> Result<(), E> {
        let header = self.selection_header()?;
        let update = self.create_block();
        let done = self.create_block();
        self.set_control_header(header, ControlHeader::Selection { merge: done });
        self.branch_if(cond, update, done)?;
        self.switch_to_block(update)?;
        emit(self)?;
        self.terminate(Terminator::Branch {
            target: done,
            args: vec![],
        })?;
        self.switch_to_block(done)?;
        Ok(())
    }

    pub(crate) fn serial_range<E: From<BuilderError>>(
        &mut self,
        length: ValueRef,
        emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), E>,
    ) -> Result<(), E> {
        if length == ValueRef::u32(1) {
            return emit(self, ValueRef::u32(0));
        }
        self.strided_range(length, ValueRef::u32(0), ValueRef::u32(1), emit)
    }

    pub(crate) fn strided_range<E: From<BuilderError>>(
        &mut self,
        length: ValueRef,
        first: ValueRef,
        stride: ValueRef,
        emit: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<(), E>,
    ) -> Result<(), E> {
        if length == ValueRef::u32(0) {
            return Ok(());
        }
        let uint = types::u32();
        let blocks = self.create_loop();
        let index = self.add_block_param(blocks.header, uint.clone()).into();
        blocks.enter(self, vec![first])?;
        let cond = self.binary(BinaryOperator::Less, index, length, &types::bool_type())?;
        blocks.enter_body(self, cond)?;
        emit(self, index)?;
        blocks.enter_continuing(self)?;
        let next = self.binary(BinaryOperator::Add, index, stride, &uint)?;
        // A grid stride may wrap on the last iteration of a u32-sized domain.
        let next = if stride == ValueRef::u32(1) {
            next
        } else {
            let wrapped = self.binary(BinaryOperator::Less, next, index, &types::bool_type())?;
            self.push_inst(crate::ssa::types::InstKind::select(next, length, wrapped), uint)?.into()
        };
        blocks.finish(self, vec![next])?;
        Ok(())
    }
}
