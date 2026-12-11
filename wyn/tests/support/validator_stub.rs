// Compiled in an isolated directory by shader_validation.
fn main() {
    if std::env::current_exe().unwrap().with_extension("reject").exists() {
        eprintln!("validation-rejected");
        std::process::exit(1);
    }
}
