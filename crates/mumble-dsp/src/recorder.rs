use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::INTERNAL_SAMPLE_RATE;

const MAX_WAV_DATA_BYTES: u32 = 0x7FFF_0000;

/// Streaming 48 kHz stereo 16-bit PCM WAV recorder for the non-RT RX mixer thread.
pub struct WavRecorder {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    data_bytes: u32,
    finalized: bool,
}

impl WavRecorder {
    pub fn start(path: PathBuf) -> io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(&path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let header = build_wav_header(INTERNAL_SAMPLE_RATE, 2, 16, 0);
        writer.write_all(&header)?;
        writer.flush()?;
        Ok(Self {
            path,
            writer: Some(writer),
            data_bytes: 0,
            finalized: false,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write_stereo_f32(&mut self, interleaved: &[f32]) -> io::Result<()> {
        let Some(writer) = self.writer.as_mut() else {
            return Ok(());
        };
        if self.data_bytes >= MAX_WAV_DATA_BYTES {
            return Err(io::Error::other("WAV 2 GiB recording limit reached"));
        }
        let mut buf = [0u8; 1920];
        for chunk in interleaved.chunks(960) {
            let max_samples = ((MAX_WAV_DATA_BYTES - self.data_bytes) / 2) as usize;
            let count = chunk.len().min(max_samples);
            if count == 0 {
                return Err(io::Error::other("WAV 2 GiB recording limit reached"));
            }
            for (i, &s) in chunk[..count].iter().enumerate() {
                let clamped = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let pcm = (clamped * 32767.0).round() as i16;
                buf[i * 2..i * 2 + 2].copy_from_slice(&pcm.to_le_bytes());
            }
            writer.write_all(&buf[..count * 2])?;
            self.data_bytes = self.data_bytes.saturating_add((count * 2) as u32);
            if count < chunk.len() {
                return Err(io::Error::other("WAV 2 GiB recording limit reached"));
            }
        }
        Ok(())
    }

    fn finalize_inner(&mut self) -> io::Result<()> {
        if self.finalized {
            return Ok(());
        }
        self.finalized = true;
        let Some(mut writer) = self.writer.take() else {
            return Ok(());
        };
        writer.flush()?;
        let mut file = writer.into_inner().map_err(io::Error::other)?;
        let riff_size = 36u32.saturating_add(self.data_bytes);
        file.seek(SeekFrom::Start(4))?;
        file.write_all(&riff_size.to_le_bytes())?;
        file.seek(SeekFrom::Start(40))?;
        file.write_all(&self.data_bytes.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    pub fn stop(mut self) -> io::Result<PathBuf> {
        self.finalize_inner()?;
        Ok(self.path.clone())
    }
}

impl Drop for WavRecorder {
    fn drop(&mut self) {
        let _ = self.finalize_inner();
    }
}

fn build_wav_header(sample_rate: u32, channels: u16, bits_per_sample: u16, data_bytes: u32) -> [u8; 44] {
    let mut h = [0u8; 44];
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let riff_size = 36u32.saturating_add(data_bytes);

    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff_size.to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn writes_valid_wav_header_and_data_size() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("mumble_lite_rec_{nonce}.wav"));

        let mut rec = WavRecorder::start(path.clone()).expect("start wav recorder");
        let frame = [0.25f32; 960]; // 480 stereo frames = 1920 bytes
        rec.write_stereo_f32(&frame).expect("write stereo frame");
        let saved = rec.stop().expect("stop wav recorder");

        let bytes = fs::read(&saved).expect("read written wav");
        assert_eq!(bytes.len(), 44 + 1920);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 36 + 1920);
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 1920);

        let _ = fs::remove_file(&saved);
    }
}
