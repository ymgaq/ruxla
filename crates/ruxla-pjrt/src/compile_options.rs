//! Compile options, serialized as `xla.CompileOptionsProto`.

/// Options for [`Client::compile_with_options`](crate::Client::compile_with_options).
///
/// Programs are always compiled for one replica and one partition, without a
/// fixed device.
///
/// XLA's debug options cannot be overridden one by one: if the proto carries
/// any `debug_options`, XLA replaces all of the plugin's defaults with it, and
/// unset fields become zero (which, for example, makes the CPU compiler fail
/// with `parallel_codegen_split_count (0)`). Behavior that would need a debug
/// option is therefore handled in the lowering instead (see
/// `ruxla_ir::lowering::Target`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompileOptions {}

impl CompileOptions {
    /// Creates options with the plugin's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Serializes the options as `xla.CompileOptionsProto`.
    pub(crate) fn encode(&self) -> Vec<u8> {
        // xla.ExecutableBuildOptionsProto
        let mut build = Vec::new();
        write_varint_field(&mut build, 1, -1i64 as u64); // device_ordinal
        write_varint_field(&mut build, 4, 1); // num_replicas
        write_varint_field(&mut build, 5, 1); // num_partitions
        // xla.CompileOptionsProto
        let mut out = Vec::new();
        write_bytes_field(&mut out, 3, &build); // executable_build_options
        out
    }
}

fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn write_varint_field(out: &mut Vec<u8>, field: u32, value: u64) {
    write_varint(out, u64::from(field) << 3);
    write_varint(out, value);
}

fn write_bytes_field(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    write_varint(out, (u64::from(field) << 3) | 2);
    write_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_match_the_hand_encoded_proto() {
        // executable_build_options { device_ordinal: -1 num_replicas: 1 num_partitions: 1 }
        let expected = [
            0x1a, 0x0f, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x20,
            0x01, 0x28, 0x01,
        ];
        assert_eq!(CompileOptions::new().encode(), expected);
    }
}
