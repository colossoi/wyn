use crate::egglog::OptimizeError;
use egglog_engine::ast::FunctionSubtype;
use egglog_engine::{EGraph, IntoValues, Read, Value};

#[derive(Clone, Copy)]
pub(super) struct Query<'a>(pub &'a EGraph);

impl Query<'_> {
    pub fn for_each(
        &self,
        name: &str,
        mut f: impl FnMut(&[Value]) -> Result<(), OptimizeError>,
    ) -> Result<(), OptimizeError> {
        let mut result = Ok(());
        self.0.read(|r| match r.table_subtype(name) {
            Some(FunctionSubtype::Constructor) => r.constructor_enodes_while(name, |row| {
                result = f(row.children);
                result.is_ok()
            }),
            Some(FunctionSubtype::Custom) => r.function_entries_while(name, |row| {
                let mut fields = row.inputs.to_vec();
                fields.push(row.output);
                result = f(&fields);
                result.is_ok()
            }),
            None => {
                result = Err(OptimizeError::Output(format!("unregistered graph table {name}")));
                Ok(())
            }
        })?;
        result
    }
    pub fn lookup(&self, name: &str, keys: impl IntoValues) -> Result<Option<Value>, OptimizeError> {
        Ok(self.0.read(|r| r.lookup(name, keys))?)
    }

    pub fn constructor(&self, name: &str, keys: impl IntoValues) -> Result<Option<Value>, OptimizeError> {
        Ok(self.0.read(|r| r.eclass_of(name, keys))?)
    }

    pub fn required(&self, name: &str, keys: impl IntoValues) -> Result<Value, OptimizeError> {
        let Some(value) = self.lookup(name, keys)? else {
            return Err(OptimizeError::Output(format!("missing selected {name}")));
        };
        Ok(value)
    }

    #[cfg(test)]
    pub fn contains(&self, name: &str, keys: impl IntoValues) -> Result<bool, OptimizeError> {
        Ok(self.0.read(|r| r.contains(name, keys))?)
    }

    pub fn row(
        &self,
        name: &str,
        matches: impl Fn(&[Value]) -> bool,
    ) -> Result<Option<Vec<Value>>, OptimizeError> {
        let mut fields = None;
        let mut ambiguous = false;
        self.for_each(name, |row| {
            if matches(row) {
                ambiguous |= fields.is_some();
                fields = Some(row.to_vec());
            }
            Ok(())
        })?;
        if ambiguous {
            return Err(OptimizeError::Output(format!("ambiguous {name}")));
        }
        Ok(fields)
    }
}
