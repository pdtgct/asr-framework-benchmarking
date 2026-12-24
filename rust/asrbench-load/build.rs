//! Compiles the public Riva ASR definitions (`nvidia-riva/common`, MIT; see
//! `riva/LICENSE`) into a gRPC client. `protox` compiles in-process, so the
//! build needs no `protoc` binary.

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    println!(
        "cargo:rerun-if-changed={}",
        root.join("riva/proto").display()
    );
    let descriptors = protox::compile([root.join("riva/proto/riva_asr.proto")], [&root])?;
    tonic_prost_build::configure()
        .build_server(false)
        .build_client(true)
        .compile_fds(descriptors)?;
    Ok(())
}
