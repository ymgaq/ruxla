//! A small MessagePack decoder, for the weights that Flax serializes
//! (`flax.serialization.to_bytes`).

/// A decoded MessagePack value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum MsgValue {
    Nil,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<MsgValue>),
    Map(Vec<(MsgValue, MsgValue)>),
    Ext(i8, Vec<u8>),
}

/// Decodes one value from the start of `bytes` and returns it with the
/// number of bytes read.
pub(crate) fn decode(bytes: &[u8]) -> Result<(MsgValue, usize), String> {
    let mut r = Reader { bytes, pos: 0 };
    let v = r.value(0)?;
    Ok((v, r.pos))
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| String::from("unexpected end of the data"))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn uint(&mut self, n: usize) -> Result<u64, String> {
        Ok(self
            .take(n)?
            .iter()
            .fold(0u64, |a, &b| (a << 8) | u64::from(b)))
    }

    fn value(&mut self, depth: usize) -> Result<MsgValue, String> {
        if depth > 64 {
            return Err(String::from("the data is nested too deeply"));
        }
        let tag = self.take(1)?[0];
        let str_of = |r: &mut Self, n: usize| -> Result<MsgValue, String> {
            let s = r.take(n)?;
            String::from_utf8(s.to_vec())
                .map(MsgValue::Str)
                .map_err(|_| String::from("a string is not UTF-8"))
        };
        Ok(match tag {
            0x00..=0x7f => MsgValue::Int(i128::from(tag)),
            0x80..=0x8f => self.map(usize::from(tag & 0x0f), depth)?,
            0x90..=0x9f => self.array(usize::from(tag & 0x0f), depth)?,
            0xa0..=0xbf => str_of(self, usize::from(tag & 0x1f))?,
            0xc0 => MsgValue::Nil,
            0xc2 => MsgValue::Bool(false),
            0xc3 => MsgValue::Bool(true),
            0xc4..=0xc6 => {
                let n = self.uint(1 << (tag - 0xc4))? as usize;
                MsgValue::Bin(self.take(n)?.to_vec())
            }
            0xc7..=0xc9 => {
                let n = self.uint(1 << (tag - 0xc7))? as usize;
                let ty = self.take(1)?[0] as i8;
                MsgValue::Ext(ty, self.take(n)?.to_vec())
            }
            0xca => MsgValue::Float(f64::from(f32::from_bits(self.uint(4)? as u32))),
            0xcb => MsgValue::Float(f64::from_bits(self.uint(8)?)),
            0xcc..=0xcf => MsgValue::Int(i128::from(self.uint(1 << (tag - 0xcc))?)),
            0xd0..=0xd3 => {
                let n = 1 << (tag - 0xd0);
                let u = self.uint(n)?;
                let shift = 64 - 8 * n as u32;
                MsgValue::Int(i128::from(((u << shift) as i64) >> shift))
            }
            0xd4..=0xd8 => {
                let n = 1 << (tag - 0xd4);
                let ty = self.take(1)?[0] as i8;
                MsgValue::Ext(ty, self.take(n)?.to_vec())
            }
            0xd9..=0xdb => {
                let n = self.uint(1 << (tag - 0xd9))? as usize;
                str_of(self, n)?
            }
            0xdc | 0xdd => {
                let n = self.uint(if tag == 0xdc { 2 } else { 4 })? as usize;
                self.array(n, depth)?
            }
            0xde | 0xdf => {
                let n = self.uint(if tag == 0xde { 2 } else { 4 })? as usize;
                self.map(n, depth)?
            }
            0xe0..=0xff => MsgValue::Int(i128::from(tag as i8)),
            other => return Err(format!("unsupported MessagePack type 0x{other:02x}")),
        })
    }

    fn array(&mut self, n: usize, depth: usize) -> Result<MsgValue, String> {
        let mut v = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            v.push(self.value(depth + 1)?);
        }
        Ok(MsgValue::Array(v))
    }

    fn map(&mut self, n: usize, depth: usize) -> Result<MsgValue, String> {
        let mut v = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            let k = self.value(depth + 1)?;
            let x = self.value(depth + 1)?;
            v.push((k, x));
        }
        Ok(MsgValue::Map(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_basic_values() {
        // {"a": [1, -2, 300], "b": true}
        let bytes = [
            0x82, 0xa1, b'a', 0x93, 0x01, 0xfe, 0xcd, 0x01, 0x2c, 0xa1, b'b', 0xc3,
        ];
        let (v, n) = decode(&bytes).unwrap();
        assert_eq!(n, bytes.len());
        assert_eq!(
            v,
            MsgValue::Map(vec![
                (
                    MsgValue::Str("a".into()),
                    MsgValue::Array(vec![
                        MsgValue::Int(1),
                        MsgValue::Int(-2),
                        MsgValue::Int(300)
                    ])
                ),
                (MsgValue::Str("b".into()), MsgValue::Bool(true)),
            ])
        );
        assert!(decode(&[0x92, 0x01]).is_err());
    }
}
