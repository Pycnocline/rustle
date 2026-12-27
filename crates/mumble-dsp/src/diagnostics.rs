use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, Ordering};

/// Snapshot of audio diagnostics safe to read from the UI thread without locking.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AudioDiagnosticsSnapshot {
    pub input_rms_db: f32,
    pub input_peak_db: f32,
    pub output_peak_db: f32,
    pub vad_probability: f32,
    pub vad_active: bool,
    pub ptt_active: bool,
    pub tx_active: bool,
    pub capture_sample_rate: u32,
    pub capture_channels: u16,
    pub render_sample_rate: u32,
    pub render_channels: u16,
    pub playback_sample_rate: u32,
    pub playback_channels: u16,
    /// True when capture delivered 1.5+ seconds of continuous pure zeros / WASAPI SILENT frames.
    pub capture_silent_alert: bool,
    pub capture_silent_ms: u32,
    pub capture_xruns: u64,
    pub playback_xruns: u64,
    pub aec_erle_db: f32,
    pub aec_delay_ms: i32,
    /// Estimated TX noise suppression attenuation in dB (0.0 when inactive/off).
    pub tx_ns_reduction_db: f32,
    /// Post-DF3, pre-AGC RMS level used for near-field energy gating (`dBFS`).
    pub tx_gate_rms_db: f32,
    /// `0 = Idle, 1 = Open, 2 = BlockedByLevel, 3 = BlockedByVoiceprint`.
    pub vad_gate_reason: u8,
    /// `-1.0` when inactive / no voiced frame scored yet; otherwise `0.0..=1.0`.
    pub voiceprint_score: f32,
    pub voiceprint_enrolling: bool,
    pub voiceprint_enroll_progress: u8,
    /// `TseBackendStatus as u8` (`0=Off, 1=MissingAssets, 2=MissingReference, 3=Loading, 4=ActiveCpu, 5=ActiveDirectMl, 6=Failed`).
    pub tse_status: u8,
    /// Smoothed real-time factor × 1000 (`1000 = 1.0x`).
    pub tse_rtf_x1000: u32,
    /// Algorithmic TSE chunk latency in milliseconds.
    pub tse_latency_ms: u16,
    /// Count of TSE worker queue/output FIFO overruns or transient underruns.
    pub tse_overruns: u64,
}

/// Lock-free, allocation-free diagnostics shared between WASAPI RT threads, DSP threads, and UI.
#[derive(Debug)]
pub struct AtomicAudioDiagnostics {
    raw_input_rms_db_bits: AtomicU32,
    raw_input_peak_db_bits: AtomicU32,
    processed_input_rms_db_bits: AtomicU32,
    processed_input_peak_db_bits: AtomicU32,
    has_processed_tx: AtomicBool,
    tx_ns_reduction_db_bits: AtomicU32,
    tx_gate_rms_db_bits: AtomicU32,
    vad_gate_reason: AtomicU8,
    voiceprint_score_bits: AtomicU32,
    voiceprint_enrolling: AtomicBool,
    voiceprint_enroll_progress: AtomicU8,
    tse_status: AtomicU8,
    tse_rtf_x1000: AtomicU32,
    tse_latency_ms: AtomicU32,
    tse_overruns: AtomicU64,
    output_peak_db_bits: AtomicU32,
    vad_prob_bits: AtomicU32,
    vad_active: AtomicBool,
    ptt_active: AtomicBool,
    tx_active: AtomicBool,

    capture_sample_rate: AtomicU32,
    capture_channels: AtomicU32,
    render_sample_rate: AtomicU32,
    render_channels: AtomicU32,
    playback_sample_rate: AtomicU32,
    playback_channels: AtomicU32,

    consecutive_zero_frames: AtomicU64,
    capture_silent_ms: AtomicU32,
    capture_silent_alert: AtomicBool,

    capture_xruns: AtomicU64,
    playback_xruns: AtomicU64,
    aec_erle_db_bits: AtomicU32,
    aec_delay_ms: AtomicI32,
}

impl Default for AtomicAudioDiagnostics {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicAudioDiagnostics {
    /// Trigger capture silent alert after 1,500 ms (1.5 s) of continuous all-zero frames.
    pub const SILENT_ALERT_THRESHOLD_MS: u64 = 1500;
    const ZERO_EPSILON: f32 = 1e-7;
    const FLOOR_DB: f32 = -96.0;

    pub fn new() -> Self {
        let floor_bits = Self::FLOOR_DB.to_bits();
        Self {
            raw_input_rms_db_bits: AtomicU32::new(floor_bits),
            raw_input_peak_db_bits: AtomicU32::new(floor_bits),
            processed_input_rms_db_bits: AtomicU32::new(floor_bits),
            processed_input_peak_db_bits: AtomicU32::new(floor_bits),
            has_processed_tx: AtomicBool::new(false),
            tx_ns_reduction_db_bits: AtomicU32::new(0.0f32.to_bits()),
            tx_gate_rms_db_bits: AtomicU32::new(floor_bits),
            vad_gate_reason: AtomicU8::new(0),
            voiceprint_score_bits: AtomicU32::new((-1.0f32).to_bits()),
            voiceprint_enrolling: AtomicBool::new(false),
            voiceprint_enroll_progress: AtomicU8::new(0),
            tse_status: AtomicU8::new(0),
            tse_rtf_x1000: AtomicU32::new(0),
            tse_latency_ms: AtomicU32::new(0),
            tse_overruns: AtomicU64::new(0),
            output_peak_db_bits: AtomicU32::new(floor_bits),
            vad_prob_bits: AtomicU32::new(0.0f32.to_bits()),
            vad_active: AtomicBool::new(false),
            ptt_active: AtomicBool::new(false),
            tx_active: AtomicBool::new(false),
            capture_sample_rate: AtomicU32::new(48_000),
            capture_channels: AtomicU32::new(1),
            render_sample_rate: AtomicU32::new(48_000),
            render_channels: AtomicU32::new(2),
            playback_sample_rate: AtomicU32::new(48_000),
            playback_channels: AtomicU32::new(2),
            consecutive_zero_frames: AtomicU64::new(0),
            capture_silent_ms: AtomicU32::new(0),
            capture_silent_alert: AtomicBool::new(false),
            capture_xruns: AtomicU64::new(0),
            playback_xruns: AtomicU64::new(0),
            aec_erle_db_bits: AtomicU32::new(0.0f32.to_bits()),
            aec_delay_ms: AtomicI32::new(0),
        }
    }

    pub fn set_capture_format(&self, sample_rate: u32, channels: u16) {
        self.capture_sample_rate
            .store(sample_rate.max(1), Ordering::Relaxed);
        self.capture_channels
            .store(u32::from(channels.max(1)), Ordering::Relaxed);
        self.reset_silent_monitor();
    }

    pub fn set_render_format(&self, sample_rate: u32, channels: u16) {
        self.render_sample_rate
            .store(sample_rate.max(1), Ordering::Relaxed);
        self.render_channels
            .store(u32::from(channels.max(1)), Ordering::Relaxed);
    }

    pub fn set_playback_format(&self, sample_rate: u32, channels: u16) {
        self.playback_sample_rate
            .store(sample_rate.max(1), Ordering::Relaxed);
        self.playback_channels
            .store(u32::from(channels.max(1)), Ordering::Relaxed);
    }

    pub fn reset_silent_monitor(&self) {
        self.consecutive_zero_frames.store(0, Ordering::Relaxed);
        self.capture_silent_ms.store(0, Ordering::Relaxed);
        self.capture_silent_alert.store(false, Ordering::Relaxed);
    }

    /// Observe raw mono-downmixed capture samples inside the real-time capture loop.
    /// Zero allocations, zero locks, wait-free atomics only.
    #[inline]
    pub fn observe_capture_samples(&self, mono_samples: &[f32], wasapi_silent_flag: bool) {
        if mono_samples.is_empty() {
            return;
        }

        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut any_nonzero = false;

        if !wasapi_silent_flag {
            for &s in mono_samples {
                if s.is_finite() {
                    let a = s.abs();
                    if a > Self::ZERO_EPSILON {
                        any_nonzero = true;
                    }
                    if a > peak {
                        peak = a;
                    }
                    sum_sq += s * s;
                }
            }
        }

        let rms = if wasapi_silent_flag {
            0.0
        } else {
            (sum_sq / mono_samples.len() as f32).sqrt()
        };

        self.raw_input_rms_db_bits
            .store(linear_to_dbfs(rms, Self::FLOOR_DB).to_bits(), Ordering::Relaxed);
        self.raw_input_peak_db_bits
            .store(linear_to_dbfs(peak, Self::FLOOR_DB).to_bits(), Ordering::Relaxed);

        if any_nonzero {
            self.consecutive_zero_frames.store(0, Ordering::Relaxed);
            self.capture_silent_ms.store(0, Ordering::Relaxed);
            self.capture_silent_alert.store(false, Ordering::Relaxed);
        } else {
            let sr = u64::from(self.capture_sample_rate.load(Ordering::Relaxed).max(1));
            let total_frames = self
                .consecutive_zero_frames
                .fetch_add(mono_samples.len() as u64, Ordering::Relaxed)
                + mono_samples.len() as u64;
            let silent_ms = (total_frames.saturating_mul(1000)) / sr;
            self.capture_silent_ms
                .store(silent_ms.min(u32::MAX as u64) as u32, Ordering::Relaxed);
            if silent_ms >= Self::SILENT_ALERT_THRESHOLD_MS {
                self.capture_silent_alert.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Observe post-DSP TX samples and noise suppression attenuation without racing capture.
    #[inline]
    pub fn observe_tx_processed(&self, post_samples: &[f32], ns_reduction_db: f32) {
        if post_samples.is_empty() {
            return;
        }
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for &s in post_samples {
            if s.is_finite() {
                let a = s.abs();
                if a > peak {
                    peak = a;
                }
                sum_sq += s * s;
            }
        }
        let rms = (sum_sq / post_samples.len() as f32).sqrt();
        self.processed_input_rms_db_bits
            .store(linear_to_dbfs(rms, Self::FLOOR_DB).to_bits(), Ordering::Relaxed);
        self.processed_input_peak_db_bits
            .store(linear_to_dbfs(peak, Self::FLOOR_DB).to_bits(), Ordering::Relaxed);
        let ns_clean = if ns_reduction_db.is_finite() {
            ns_reduction_db.clamp(0.0, 48.0)
        } else {
            0.0
        };
        self.tx_ns_reduction_db_bits
            .store(ns_clean.to_bits(), Ordering::Relaxed);
        self.has_processed_tx.store(true, Ordering::Release);
    }

    /// Reverts input meter readout back to raw capture when TX DSP is bypassed/idle.
    #[inline]
    pub fn clear_tx_processed(&self) {
        self.has_processed_tx.store(false, Ordering::Release);
        self.tx_ns_reduction_db_bits
            .store(0.0f32.to_bits(), Ordering::Relaxed);
        self.tx_gate_rms_db_bits
            .store(Self::FLOOR_DB.to_bits(), Ordering::Relaxed);
        self.vad_gate_reason.store(0, Ordering::Relaxed);
        self.voiceprint_score_bits
            .store((-1.0f32).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_tx_gate_metrics(&self, gate_rms_db: f32, gate_reason: u8, vp_score: f32) {
        let rms = if gate_rms_db.is_finite() {
            gate_rms_db.clamp(Self::FLOOR_DB, 0.0)
        } else {
            Self::FLOOR_DB
        };
        let score = if vp_score.is_finite() {
            if vp_score < 0.0 {
                -1.0
            } else {
                vp_score.clamp(0.0, 1.0)
            }
        } else {
            -1.0
        };
        self.tx_gate_rms_db_bits
            .store(rms.to_bits(), Ordering::Relaxed);
        self.vad_gate_reason.store(gate_reason, Ordering::Relaxed);
        self.voiceprint_score_bits
            .store(score.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_voiceprint_enroll_state(&self, enrolling: bool, progress_pct: u8) {
        self.voiceprint_enrolling
            .store(enrolling, Ordering::Relaxed);
        self.voiceprint_enroll_progress
            .store(progress_pct.min(100), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_tse_metrics(&self, status: u8, rtf_x1000: u32, latency_ms: u16, overruns: u64) {
        self.tse_status.store(status, Ordering::Release);
        self.tse_rtf_x1000.store(rtf_x1000, Ordering::Relaxed);
        self.tse_latency_ms
            .store(u32::from(latency_ms), Ordering::Relaxed);
        self.tse_overruns.store(overruns, Ordering::Relaxed);
    }

    #[inline]
    pub fn observe_output_stereo(&self, stereo_samples: &[f32]) {
        let mut peak = 0.0f32;
        for &s in stereo_samples {
            if s.is_finite() {
                let a = s.abs();
                if a > peak {
                    peak = a;
                }
            }
        }
        self.output_peak_db_bits
            .store(linear_to_dbfs(peak, Self::FLOOR_DB).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn set_tx_state(&self, vad_prob: f32, vad_active: bool, ptt_active: bool, tx_active: bool) {
        self.vad_prob_bits
            .store(vad_prob.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.vad_active.store(vad_active, Ordering::Relaxed);
        self.ptt_active.store(ptt_active, Ordering::Relaxed);
        self.tx_active.store(tx_active, Ordering::Relaxed);
    }

    #[inline]
    pub fn is_tx_active(&self) -> bool {
        self.tx_active.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn capture_silent_alert(&self) -> bool {
        self.capture_silent_alert.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_aec_metrics(&self, erle_db: f32, delay_ms: i32) {
        self.aec_erle_db_bits
            .store(erle_db.to_bits(), Ordering::Relaxed);
        self.aec_delay_ms.store(delay_ms, Ordering::Relaxed);
    }

    #[inline]
    pub fn capture_sample_rate(&self) -> u32 {
        self.capture_sample_rate.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn render_sample_rate(&self) -> u32 {
        self.render_sample_rate.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn playback_sample_rate(&self) -> u32 {
        self.playback_sample_rate.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn inc_capture_xrun(&self) {
        self.capture_xruns.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_playback_xrun(&self) {
        self.playback_xruns.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> AudioDiagnosticsSnapshot {
        let use_proc = self.has_processed_tx.load(Ordering::Acquire);
        let (input_rms_db, input_peak_db) = if use_proc {
            (
                f32::from_bits(self.processed_input_rms_db_bits.load(Ordering::Relaxed)),
                f32::from_bits(self.processed_input_peak_db_bits.load(Ordering::Relaxed)),
            )
        } else {
            (
                f32::from_bits(self.raw_input_rms_db_bits.load(Ordering::Relaxed)),
                f32::from_bits(self.raw_input_peak_db_bits.load(Ordering::Relaxed)),
            )
        };
        AudioDiagnosticsSnapshot {
            input_rms_db,
            input_peak_db,
            output_peak_db: f32::from_bits(self.output_peak_db_bits.load(Ordering::Relaxed)),
            vad_probability: f32::from_bits(self.vad_prob_bits.load(Ordering::Relaxed)),
            vad_active: self.vad_active.load(Ordering::Relaxed),
            ptt_active: self.ptt_active.load(Ordering::Relaxed),
            tx_active: self.tx_active.load(Ordering::Relaxed),
            capture_sample_rate: self.capture_sample_rate.load(Ordering::Relaxed),
            capture_channels: self.capture_channels.load(Ordering::Relaxed) as u16,
            render_sample_rate: self.render_sample_rate.load(Ordering::Relaxed),
            render_channels: self.render_channels.load(Ordering::Relaxed) as u16,
            playback_sample_rate: self.playback_sample_rate.load(Ordering::Relaxed),
            playback_channels: self.playback_channels.load(Ordering::Relaxed) as u16,
            capture_silent_alert: self.capture_silent_alert.load(Ordering::Relaxed),
            capture_silent_ms: self.capture_silent_ms.load(Ordering::Relaxed),
            capture_xruns: self.capture_xruns.load(Ordering::Relaxed),
            playback_xruns: self.playback_xruns.load(Ordering::Relaxed),
            aec_erle_db: f32::from_bits(self.aec_erle_db_bits.load(Ordering::Relaxed)),
            aec_delay_ms: self.aec_delay_ms.load(Ordering::Relaxed),
            tx_ns_reduction_db: f32::from_bits(self.tx_ns_reduction_db_bits.load(Ordering::Relaxed)),
            tx_gate_rms_db: f32::from_bits(self.tx_gate_rms_db_bits.load(Ordering::Relaxed)),
            vad_gate_reason: self.vad_gate_reason.load(Ordering::Relaxed),
            voiceprint_score: f32::from_bits(self.voiceprint_score_bits.load(Ordering::Relaxed)),
            voiceprint_enrolling: self.voiceprint_enrolling.load(Ordering::Relaxed),
            voiceprint_enroll_progress: self.voiceprint_enroll_progress.load(Ordering::Relaxed),
            tse_status: self.tse_status.load(Ordering::Acquire),
            tse_rtf_x1000: self.tse_rtf_x1000.load(Ordering::Relaxed),
            tse_latency_ms: self.tse_latency_ms.load(Ordering::Relaxed).min(u16::MAX as u32) as u16,
            tse_overruns: self.tse_overruns.load(Ordering::Relaxed),
        }
    }
}

#[inline]
pub fn linear_to_dbfs(linear: f32, floor_db: f32) -> f32 {
    if !linear.is_finite() || linear <= 1e-10 {
        floor_db
    } else {
        (20.0 * linear.log10()).max(floor_db)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_monitor_triggers_after_1500ms_and_clears_on_signal() {
        let diag = AtomicAudioDiagnostics::new();
        diag.set_capture_format(48_000, 1);

        let zeros = [0.0f32; 480]; // 10 ms
        for _ in 0..149 {
            diag.observe_capture_samples(&zeros, false);
            assert!(!diag.snapshot().capture_silent_alert);
        }

        // Crosses 1,500 ms boundary
        diag.observe_capture_samples(&zeros, false);
        let snap = diag.snapshot();
        assert!(snap.capture_silent_alert);
        assert!(snap.capture_silent_ms >= 1500);

        // Non-zero signal clears immediately
        let mut active = [0.0f32; 480];
        active[10] = 0.05;
        diag.observe_capture_samples(&active, false);
        let snap2 = diag.snapshot();
        assert!(!snap2.capture_silent_alert);
        assert_eq!(snap2.capture_silent_ms, 0);
    }

    #[test]
    fn wasapi_silent_flag_counts_as_silent_even_if_buffer_has_garbage() {
        let diag = AtomicAudioDiagnostics::new();
        diag.set_capture_format(16_000, 1);
        let non_zero = [0.5f32; 1600]; // 100 ms
        for _ in 0..15 {
            diag.observe_capture_samples(&non_zero, true);
        }
        assert!(diag.snapshot().capture_silent_alert);
    }

    #[test]
    fn tx_processed_diagnostics_do_not_clobber_raw_silent_monitor() {
        let diag = AtomicAudioDiagnostics::new();
        diag.set_capture_format(48_000, 1);

        let noisy_raw = [0.2f32; 480];
        diag.observe_capture_samples(&noisy_raw, false);
        let raw_snap = diag.snapshot();
        assert!(raw_snap.input_peak_db > -16.0);

        let quiet_post = [0.02f32; 480];
        diag.observe_tx_processed(&quiet_post, 14.5);
        let proc_snap = diag.snapshot();
        assert!(proc_snap.input_peak_db < -30.0);
        assert!((proc_snap.tx_ns_reduction_db - 14.5).abs() < 1e-4);

        // Raw silent monitoring keeps working independently
        let zeros = [0.0f32; 480];
        for _ in 0..150 {
            diag.observe_capture_samples(&zeros, false);
        }
        assert!(diag.snapshot().capture_silent_alert);

        diag.clear_tx_processed();
        let cleared = diag.snapshot();
        assert_eq!(cleared.tx_ns_reduction_db, 0.0);
        assert_eq!(cleared.input_rms_db, -96.0);
    }
}
