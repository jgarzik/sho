//! Pure-Rust `zlib` / `gzip` / `deflate` one-shot and streaming handlers.

use std::io::{self, Read, Write};

use flate2::Compression;
use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use flate2::write::{DeflateEncoder, GzEncoder, ZlibEncoder};

use super::{
    BoundedSink, BoundedWriter, HostServiceBroker, MAX_ZLIB_OUTPUT_BYTES, ServiceError, SliceReader,
};

pub(super) enum ZlibStreamSession {
    GzEnc(Box<GzEncoder<BoundedSink>>),
    GzDec(Box<flate2::write::GzDecoder<BoundedSink>>),
    ZlibEnc(Box<ZlibEncoder<BoundedSink>>),
    ZlibDec(Box<flate2::write::ZlibDecoder<BoundedSink>>),
    DeflateEnc(Box<DeflateEncoder<BoundedSink>>),
    DeflateDec(Box<flate2::write::DeflateDecoder<BoundedSink>>),
}

macro_rules! delegate_zlib_stream {
    ($self:expr, $s:pat_param, $op_label:ident => $body:expr) => {
        match $self {
            Self::GzEnc($s) => {
                let $op_label = "zlib write error";
                $body
            }
            Self::GzDec($s) => {
                let $op_label = "zlib decompress error";
                $body
            }
            Self::ZlibEnc($s) => {
                let $op_label = "zlib write error";
                $body
            }
            Self::ZlibDec($s) => {
                let $op_label = "zlib decompress error";
                $body
            }
            Self::DeflateEnc($s) => {
                let $op_label = "zlib write error";
                $body
            }
            Self::DeflateDec($s) => {
                let $op_label = "zlib decompress error";
                $body
            }
        }
    };
}

impl ZlibStreamSession {
    fn open(mode: u8, level: Compression) -> Result<Self, ServiceError> {
        let sink = BoundedSink::new(MAX_ZLIB_OUTPUT_BYTES);
        match mode {
            0 => Ok(Self::GzEnc(Box::new(GzEncoder::new(sink, level)))),
            1 => Ok(Self::GzDec(Box::new(flate2::write::GzDecoder::new(sink)))),
            2 => Ok(Self::ZlibEnc(Box::new(ZlibEncoder::new(sink, level)))),
            3 => Ok(Self::ZlibDec(Box::new(flate2::write::ZlibDecoder::new(
                sink,
            )))),
            4 => Ok(Self::DeflateEnc(Box::new(DeflateEncoder::new(sink, level)))),
            5 => Ok(Self::DeflateDec(Box::new(
                flate2::write::DeflateDecoder::new(sink),
            ))),
            _ => Err(ServiceError::new(format!("unsupported zlib mode {mode}"))),
        }
    }

    fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, ServiceError> {
        delegate_zlib_stream!(self, s, label => {
            if let Err(e) = s.write_all(chunk) {
                s.get_mut().release();
                return Err(ServiceError::new(format!("{label}: {e}")));
            }
            Ok(s.get_mut().take())
        })
    }

    fn finish(self, tail: &[u8]) -> Result<Vec<u8>, ServiceError> {
        delegate_zlib_stream!(self, mut s, label => {
            if !tail.is_empty()
                && let Err(e) = s.write_all(tail)
            {
                s.get_mut().release();
                return Err(ServiceError::new(format!("{label}: {e}")));
            }
            s.finish()
                .map(|sink| sink.buf)
                .map_err(|e| ServiceError::new(format!("zlib finish error: {e}")))
        })
    }
}

impl HostServiceBroker {
    pub(super) fn handle_zlib_open(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        self.zlib_sessions.check_capacity()?;
        let mut r = SliceReader::new(body);
        let mode = r.read_u8()?;
        let level_u8 = r.read_u8()?;
        let level = Compression::new(u32::from(level_u8.min(9)));
        let sess = ZlibStreamSession::open(mode, level)?;
        let id = self.zlib_sessions.insert(sess)?;
        out.extend_from_slice(&id.to_le_bytes());
        Ok(())
    }

    pub(super) fn handle_zlib_feed(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        let finish = r.read_u8()? != 0;
        let chunk = r.read_rest();
        let data = if finish {
            let sess = self
                .zlib_sessions
                .remove(id)
                .ok_or_else(|| ServiceError::new(format!("unknown zlib session {id}")))?;
            sess.finish(chunk)?
        } else {
            let sess = self
                .zlib_sessions
                .get_mut(id)
                .ok_or_else(|| ServiceError::new(format!("unknown zlib session {id}")))?;
            match sess.feed(chunk) {
                Ok(data) => data,
                Err(e) => {
                    // Evict poisoned/errored session immediately so buffers and
                    // slot quota are reclaimed after corrupt input or bombs.
                    self.zlib_sessions.remove(id);
                    return Err(e);
                }
            }
        };
        out.extend_from_slice(&data);
        Ok(())
    }

    pub(super) fn handle_zlib_close(&mut self, body: &[u8]) -> Result<(), ServiceError> {
        let mut r = SliceReader::new(body);
        let id = r.read_u32()?;
        self.zlib_sessions.remove(id);
        Ok(())
    }
}

fn read_bounded<R: Read>(mut reader: R, out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut writer = BoundedWriter::new(out, MAX_ZLIB_OUTPUT_BYTES);
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| ServiceError::new(format!("zlib decompress error: {e}")))?;
        if n == 0 {
            return Ok(());
        }
        writer
            .write_all(&chunk[..n])
            .map_err(|_| ServiceError::new("zlib output exceeds 15 MiB safety limit"))?;
    }
}

fn compress_bounded<'a, E: Write>(
    mut enc: E,
    input: &[u8],
    label: &str,
    finish: impl FnOnce(E) -> io::Result<BoundedWriter<'a>>,
) -> Result<(), ServiceError> {
    enc.write_all(input)
        .map_err(|e| ServiceError::new(format!("{label} write error: {e}")))?;
    finish(enc)
        .map(|_| ())
        .map_err(|e| ServiceError::new(format!("{label} finish error: {e}")))
}

pub(super) fn handle_zlib(body: &[u8], out: &mut Vec<u8>) -> Result<(), ServiceError> {
    let mut r = SliceReader::new(body);
    let mode = r.read_u8()?;
    let level_u8 = r.read_u8()?;
    let input = r.read_rest();
    let level = Compression::new(u32::from(level_u8.min(9)));
    match mode {
        0 => {
            let w = BoundedWriter::new(out, MAX_ZLIB_OUTPUT_BYTES);
            compress_bounded(GzEncoder::new(w, level), input, "gzip", |e| e.finish())
        }
        1 => read_bounded(GzDecoder::new(input), out),
        2 => {
            let w = BoundedWriter::new(out, MAX_ZLIB_OUTPUT_BYTES);
            compress_bounded(ZlibEncoder::new(w, level), input, "deflate", |e| e.finish())
        }
        3 => read_bounded(ZlibDecoder::new(input), out),
        4 => {
            let w = BoundedWriter::new(out, MAX_ZLIB_OUTPUT_BYTES);
            compress_bounded(DeflateEncoder::new(w, level), input, "deflateRaw", |e| {
                e.finish()
            })
        }
        5 => read_bounded(DeflateDecoder::new(input), out),
        _ => Err(ServiceError::new(format!("unsupported zlib mode {mode}"))),
    }
}
