//! PCM16 WAV reading and chunking, as `asrbench.audio` does it.

use std::path::Path;

pub const BYTES_PER_SAMPLE: usize = 2;

/// Read one mono PCM16 WAV at `sample_rate` and return its sample bytes.
/// Refuses any other shape with the reason, as `read_pcm16` does.
pub fn read_pcm16(path: &Path, sample_rate: u32) -> Result<Vec<u8>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_wav(&data, sample_rate).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse_wav(data: &[u8], sample_rate: u32) -> Result<Vec<u8>, String> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut offset = 12;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    while offset + 8 <= data.len() {
        let id = &data[offset..offset + 4];
        let size = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let body_start = offset + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or("chunk size overflows")?
            .min(data.len());
        let body = &data[body_start..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err("short fmt chunk".into());
            }
            let tag = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([body[14], body[15]]);
            format = Some((tag, channels, rate, bits));
        } else if id == b"data" {
            let (tag, channels, rate, bits) = format.ok_or("data before fmt")?;
            if tag != 1 || bits != 16 {
                return Err("need PCM16".into());
            }
            if channels != 1 {
                return Err("need mono".into());
            }
            if rate != sample_rate {
                return Err(format!("need {sample_rate} Hz, got {rate}"));
            }
            let usable = body.len() - body.len() % BYTES_PER_SAMPLE;
            return Ok(body[..usable].to_vec());
        }
        // Chunks are padded to an even size.
        offset = body_start + size + (size & 1);
    }
    Err("no data chunk".into())
}

/// Split PCM into transmission pieces of `chunk_ms` each; the last piece is
/// short when the clip does not divide evenly and is sent as-is.
pub fn chunk_pcm16(pcm: &[u8], chunk_ms: u32, sample_rate: u32) -> Vec<&[u8]> {
    let frame_bytes = (sample_rate as u64 * chunk_ms as u64 / 1000) as usize * BYTES_PER_SAMPLE;
    if frame_bytes == 0 {
        return vec![pcm];
    }
    pcm.chunks(frame_bytes).collect()
}

/// Duration of `bytes` of PCM16 at `sample_rate`, in seconds.
pub fn seconds(bytes: usize, sample_rate: u32) -> f64 {
    bytes as f64 / BYTES_PER_SAMPLE as f64 / sample_rate as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, channels: u16, bits: u16, samples: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn reads_mono_pcm16() {
        let pcm = parse_wav(&wav(16_000, 1, 16, &[1, -2, 3]), 16_000).unwrap();
        assert_eq!(pcm, vec![1, 0, 254, 255, 3, 0]);
    }

    #[test]
    fn refuses_wrong_shapes() {
        assert_eq!(
            parse_wav(&wav(8_000, 1, 16, &[0]), 16_000).unwrap_err(),
            "need 16000 Hz, got 8000"
        );
        assert_eq!(
            parse_wav(&wav(16_000, 2, 16, &[0]), 16_000).unwrap_err(),
            "need mono"
        );
        assert_eq!(
            parse_wav(&wav(16_000, 1, 8, &[0]), 16_000).unwrap_err(),
            "need PCM16"
        );
    }

    #[test]
    fn chunks_like_python() {
        // 160 ms at 16 kHz is 2,560 samples, 5,120 bytes.
        let pcm = vec![0u8; 5_120 * 2 + 100];
        let chunks = chunk_pcm16(&pcm, 160, 16_000);
        assert_eq!(
            chunks.iter().map(|c| c.len()).collect::<Vec<_>>(),
            vec![5_120, 5_120, 100]
        );
        // 8 kHz: 80 ms is 640 samples.
        assert_eq!(chunk_pcm16(&vec![0u8; 1_280], 80, 8_000).len(), 1);
    }
}
