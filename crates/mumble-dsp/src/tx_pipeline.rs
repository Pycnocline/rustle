use aec3::graph::NodeControlState;
use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use bytes::Bytes;

use crate::codec::VoiceEncoder;
use crate::diagnostics::AtomicAudioDiagnostics;
use crate::vad::EarshotVad;
use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransmitMode {
    Vad,
    PushToTalk,
    Continuous,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TxConfig {
    pub enable_hpf: bool,
    pub enable_aec3: bool,
    pub enable_ns: bool,
    pub enable_agc2: bool,
    pub aec_initial_delay_ms: i32,
    pub transmit_mode: TransmitMode,
    pub vad_threshold: f32,
    pub vad_hangover_ms: u32,
    pub bitrate_bps: i32,
}

impl Default for TxConfig {
    fn default() -> Self {
        Self {
            enable_hpf: true,
            enable_aec3: true,
            enable_ns: true,
            enable_agc2: true,
            aec_initial_delay_ms: 40,
            transmit_mode: TransmitMode::Vad,
            vad_threshold: 0.50,
            vad_hangover_ms: 300,
            bitrate_bps: 40_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TxEncodedPacket {
    pub payload: Bytes,
    pub frames_10ms: u8,
    pub is_last: bool,
}

/// Complete TX DSP chain:
/// Capture 48 kHz mono -> HPF -> AEC3 (with loopback ref) -> WebRTC NS -> AGC2 -> Earshot VAD -> Opus (20 ms).
pub struct TxPipeline {
    config: TxConfig,
    aec_chain: LinearPipeline,
    vad: EarshotVad,
    encoder: VoiceEncoder,
    processed_10ms: [f32; FRAME_SAMPLES_10MS],
    frame_20ms_buf: [f32; FRAME_SAMPLES_20MS],
    accum_samples: usize,
    encode_buf: [u8; 1500],
    was_transmitting: bool,
    pending_terminator: bool,
    frame_counter: u64,
}

impl TxPipeline {
    pub fn new(config: TxConfig) -> Result<Self, String> {
        let fmt = AudioFormat::ten_ms(INTERNAL_SAMPLE_RATE, 1);
        let mut aec_chain = linear::builder(fmt, fmt)
            .initial_delay_ms(config.aec_initial_delay_ms)
            .export_metrics(true)
            .build()
            .map_err(|e| format!("failed to build AEC3 linear pipeline: {e}"))?;

        apply_node_toggles(&mut aec_chain, &config);

        let vad = EarshotVad::new(config.vad_threshold, config.vad_hangover_ms);
        let encoder = VoiceEncoder::new(config.bitrate_bps).map_err(|e| e.to_string())?;

        Ok(Self {
            config,
            aec_chain,
            vad,
            encoder,
            processed_10ms: [0.0; FRAME_SAMPLES_10MS],
            frame_20ms_buf: [0.0; FRAME_SAMPLES_20MS],
            accum_samples: 0,
            encode_buf: [0u8; 1500],
            was_transmitting: false,
            pending_terminator: false,
            frame_counter: 0,
        })
    }

    pub fn update_config(&mut self, config: TxConfig) {
        self.config = config;
        apply_node_toggles(&mut self.aec_chain, &config);
        self.vad.set_params(config.vad_threshold, config.vad_hangover_ms);
        self.encoder.set_bitrate(config.bitrate_bps);
    }

    pub fn set_bitrate(&mut self, bitrate_bps: i32) {
        self.config.bitrate_bps = bitrate_bps;
        self.encoder.set_bitrate(bitrate_bps);
    }

    pub fn set_packet_loss_hint(&mut self, loss_perc: i32) {
        self.encoder.set_packet_loss_perc(loss_perc);
    }

    /// Feeds one 10 ms 48 kHz mono render reference frame (from loopback or mixer) into AEC3.
    pub fn feed_render_10ms(&mut self, render_48k_mono: &[f32; FRAME_SAMPLES_10MS]) {
        if self.config.enable_aec3 {
            let _ = self.aec_chain.handle_render_frame(render_48k_mono);
        }
    }

    /// Processes one 10 ms 48 kHz mono microphone frame and optionally yields an encoded 20 ms Opus packet.
    pub fn process_capture_10ms(
        &mut self,
        capture_48k_mono: &[f32; FRAME_SAMPLES_10MS],
        ptt_active: bool,
        self_muted: bool,
        diagnostics: Option<&AtomicAudioDiagnostics>,
    ) -> Option<TxEncodedPacket> {
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let ptt_idle = self.config.transmit_mode == TransmitMode::PushToTalk && !ptt_active;
        if self_muted || ptt_idle {
            if let Some(diag) = diagnostics {
                diag.set_tx_state(0.0, false, ptt_active, false);
            }
            if self.was_transmitting {
                self.was_transmitting = false;
                if self.accum_samples == FRAME_SAMPLES_10MS {
                    self.frame_20ms_buf[FRAME_SAMPLES_10MS..].fill(0.0);
                    self.accum_samples = 0;
                    return self.encode_chunk(2, true);
                } else {
                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS].fill(0.0);
                    self.accum_samples = 0;
                    return self.encode_chunk(1, true);
                }
            }
            self.accum_samples = 0;
            return None;
        }

        let any_frontend = self.config.enable_hpf
            || self.config.enable_aec3
            || self.config.enable_ns
            || self.config.enable_agc2;

        let produced = if any_frontend {
            self.aec_chain
                .process_capture_frame(capture_48k_mono, &mut self.processed_10ms)
                .unwrap_or(false)
        } else {
            false
        };

        if !produced {
            self.processed_10ms.copy_from_slice(capture_48k_mono);
        }

        if any_frontend
            && self.config.enable_aec3
            && self.frame_counter.is_multiple_of(10)
            && let Ok(Some(metrics_pkt)) = self.aec_chain.try_pull_metrics()
            && let Some(diag) = diagnostics
        {
            let m = metrics_pkt.payload();
            diag.set_aec_metrics(m.echo_return_loss_enhancement as f32, m.delay_ms);
        }

        let (should_tx, vad_prob, vad_open, vad_just_opened) = match self.config.transmit_mode {
            TransmitMode::Vad => {
                let d = self.vad.process_10ms(&self.processed_10ms);
                (d.gate_open, d.probability, d.gate_open, d.just_opened)
            }
            TransmitMode::PushToTalk => (ptt_active, if ptt_active { 1.0 } else { 0.0 }, ptt_active, false),
            TransmitMode::Continuous => (true, 1.0, true, false),
        };

        if let Some(diag) = diagnostics {
            diag.set_tx_state(vad_prob, vad_open, ptt_active, should_tx);
        }

        // Transition: Active -> Idle => send remaining / silent terminator frame
        if self.was_transmitting && !should_tx {
            self.was_transmitting = false;
            if self.accum_samples == FRAME_SAMPLES_10MS {
                self.frame_20ms_buf[FRAME_SAMPLES_10MS..].fill(0.0);
                self.accum_samples = 0;
                return self.encode_chunk(2, true);
            } else {
                // Flush one silent terminator frame (Mumble expects is_last=true)
                self.frame_20ms_buf[..FRAME_SAMPLES_10MS].fill(0.0);
                self.accum_samples = 0;
                return self.encode_chunk(1, true);
            }
        }

        if !should_tx {
            self.accum_samples = 0;
            return None;
        }

        if !self.was_transmitting {
            self.was_transmitting = true;
            // On VAD onset, prepend buffered pre-roll frame if available
            if self.config.transmit_mode == TransmitMode::Vad && vad_just_opened {
                let (_p0, p1, count) = self.vad.take_preroll();
                if count >= 1 && self.accum_samples == 0 {
                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&p1);
                    self.accum_samples = FRAME_SAMPLES_10MS;
                }
            }
        }

        let end = self.accum_samples + FRAME_SAMPLES_10MS;
        self.frame_20ms_buf[self.accum_samples..end].copy_from_slice(&self.processed_10ms);
        self.accum_samples = end;

        if self.accum_samples >= FRAME_SAMPLES_20MS {
            self.accum_samples = 0;
            let is_last = self.pending_terminator;
            self.pending_terminator = false;
            return self.encode_chunk(2, is_last);
        }

        None
    }

    fn encode_chunk(&mut self, frames_10ms: u8, is_last: bool) -> Option<TxEncodedPacket> {
        let sample_count = usize::from(frames_10ms) * FRAME_SAMPLES_10MS;
        match self
            .encoder
            .encode(&self.frame_20ms_buf[..sample_count], &mut self.encode_buf)
        {
            Ok(len) if len > 0 => Some(TxEncodedPacket {
                payload: Bytes::copy_from_slice(&self.encode_buf[..len]),
                frames_10ms,
                is_last,
            }),
            _ => None,
        }
    }
}

fn apply_node_toggles(pipeline: &mut LinearPipeline, config: &TxConfig) {
    let h = *pipeline.handles();
    let state = |on: bool| {
        if on {
            NodeControlState::Active
        } else {
            NodeControlState::Bypassed
        }
    };
    if let Some(n) = h.high_pass {
        let _ = pipeline.set_node_state(n.node_id(), state(config.enable_hpf));
    }
    let _ = pipeline.set_node_state(h.aec3.node_id(), state(config.enable_aec3));
    if let Some(n) = h.noise_suppression {
        let _ = pipeline.set_node_state(n.node_id(), state(config.enable_ns));
    }
    if let Some(n) = h.gain_controller2 {
        let _ = pipeline.set_node_state(n.node_id(), state(config.enable_agc2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tx_pipeline_ptt_emits_20ms_packets_and_terminator_on_release() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::PushToTalk,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        let render = [0.0f32; FRAME_SAMPLES_10MS];
        let mut tone = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in tone.iter_mut().enumerate() {
            *s = (i as f32 * 0.1).sin() * 0.25;
        }

        tx.feed_render_10ms(&render);
        assert!(tx.process_capture_10ms(&tone, true, false, Some(&diag)).is_none());
        let pkt = tx
            .process_capture_10ms(&tone, true, false, Some(&diag))
            .expect("second 10ms frame should emit 20ms packet");
        assert_eq!(pkt.frames_10ms, 2);
        assert!(!pkt.is_last);

        let term = tx
            .process_capture_10ms(&tone, false, false, Some(&diag))
            .expect("PTT release should emit terminator");
        assert!(term.is_last);
        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_none());
    }

    #[test]
    fn tx_pipeline_self_mute_skips_dsp_and_emits_terminator() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        let tone = [0.2f32; FRAME_SAMPLES_10MS];

        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_none());
        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_some());

        // Muting mid-stream emits terminator and stops all further processing
        let term = tx
            .process_capture_10ms(&tone, false, true, Some(&diag))
            .expect("mute should emit terminator");
        assert!(term.is_last);
        assert!(tx.process_capture_10ms(&tone, false, true, Some(&diag)).is_none());
        assert!(!diag.snapshot().tx_active);
    }
}
