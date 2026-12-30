//! Placeholder before Wave 2 LLVM IR `.ll` lowerer implementation.
use gpucxx_ir::IrModule;

#[derive(Debug, Clone, Default)]
pub struct LlvmImportReport {
    pub total_fns: usize,
    pub imported_fns: usize,
    pub skipped_fns: usize,
}

pub fn parse_llvm_ir_with_report(_ll: &str) -> Result<(IrModule, LlvmImportReport), String> {
    Ok((IrModule::default(), LlvmImportReport::default()))
}

pub fn parse_llvm_ir(ll: &str) -> Result<IrModule, String> {
    Ok(parse_llvm_ir_with_report(ll)?.0)
}
