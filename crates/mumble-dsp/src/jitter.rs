use std::collections::BTreeMap;
use std::time::Instant;

use bytes::Bytes;

use crate::time_scale::TimeScaleAction;

#[derive(Debug, Clone)]
pub struct QueuedPacket {
    pub seq: u64,
    pub payload: Bytes,
    pub frames_10ms: u8,
    pub is_last: bool,
}

#[derive(Debug, Clone)]
pub enum JitterPop {
    Packet {
        payload: Bytes,
        frames_10ms: u8,
        is_last: bool,
    },
    UseFec {
        next_payload: Bytes,
        missing_frames_10ms: u8,
    },
    UseDred {
        future_payload: Bytes,
        future_seq: u64,
        offset_10ms: u8,
        missing_frames_10ms: u8,
    },
    Plc {
        frames_10ms: u8,
        consecutive: u32,
    },
    Silence,
}

/// WebRTC NetEQ-inspired adaptive jitter buffer for Mumble voice packets
/// (sequence numbers advance by `frames_10ms`), tracking inter-arrival jitter,
/// Opus LBRR FEC, DRED burst-loss recovery, and pitch-preserving WSOLA time-scaling hints.
pub struct AdaptiveJitterBuffer {
    packets: BTreeMap<u64, QueuedPacket>,
    next_seq: Option<u64>,
    primed: bool,
    unprimed_ticks: u32,
    target_delay_frames_10ms: u64,
    consecutive_plc: u32,
    clean_in_order_packets: u32,
    max_packets: usize,
    last_packet_frames: u8,
    last_arrival: Option<(Instant, u64)>,
    jitter_ms: f32,
}

impl Default for AdaptiveJitterBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveJitterBuffer {
    pub fn new() -> Self {
        Self {
            packets: BTreeMap::new(),
            next_seq: None,
            primed: false,
            unprimed_ticks: 0,
            target_delay_frames_10ms: 4, // 40 ms initial cushion (2 standard 20 ms packets)
            consecutive_plc: 0,
            clean_in_order_packets: 0,
            max_packets: 24,
            last_packet_frames: 2,
            last_arrival: None,
            jitter_ms: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.packets.clear();
        self.next_seq = None;
        self.primed = false;
        self.unprimed_ticks = 0;
        self.consecutive_plc = 0;
        self.clean_in_order_packets = 0;
        self.last_arrival = None;
    }

    pub fn is_active(&self) -> bool {
        self.next_seq.is_some() || !self.packets.is_empty()
    }

    #[inline]
    pub const fn target_delay_frames_10ms(&self) -> u64 {
        self.target_delay_frames_10ms
    }

    #[inline]
    pub const fn jitter_ms(&self) -> f32 {
        self.jitter_ms
    }

    /// Total 10 ms units currently buffered inside queued compressed packets.
    pub fn buffered_packet_10ms(&self) -> u64 {
        self.packets
            .values()
            .fold(0u64, |acc, p| acc.saturating_add(u64::from(p.frames_10ms)))
    }

    /// Recommends whether WSOLA should accelerate (drain excess backlog) or
    /// preemptively expand (stretch tail smoothly right before buffer underrun).
    pub fn recommend_time_scale(&self, fifo_samples: usize) -> TimeScaleAction {
        if !self.primed {
            return TimeScaleAction::Normal;
        }
        let pkt_10ms = self.buffered_packet_10ms();
        let fifo_10ms = (fifo_samples / crate::FRAME_SAMPLES_10MS) as u64;
        let total_10ms = pkt_10ms.saturating_add(fifo_10ms);

        // Excess backlog (>= target + 40 ms): pitch-preserving Accelerate removes 1 pitch cycle
        if total_10ms >= self.target_delay_frames_10ms.saturating_add(4)
            && (fifo_samples >= 1440 || pkt_10ms > 0)
        {
            return TimeScaleAction::Accelerate;
        }
        // Empty packet queue mid-stream while PCM FIFO has >= 20 ms left (< 30 ms): Preemptive Expand!
        if self.packets.is_empty()
            && self.consecutive_plc == 0
            && (960..1440).contains(&fifo_samples)
        {
            return TimeScaleAction::PreemptiveExpand;
        }
        TimeScaleAction::Normal
    }

    pub fn push(&mut self, seq: u64, payload: Bytes, frames_10ms: u8, is_last: bool) {
        let frames_10ms = frames_10ms.max(1);
        self.last_packet_frames = frames_10ms;

        // Track RFC 3550-style inter-arrival jitter when packets arrive in same talkspurt
        let now = Instant::now();
        if let Some((prev_at, prev_seq)) = self.last_arrival
            && seq > prev_seq
            && seq - prev_seq <= 10
        {
            let expected_ms = (seq - prev_seq) as f32 * 10.0;
            let actual_ms = now.saturating_duration_since(prev_at).as_secs_f32() * 1000.0;
            let d = (actual_ms - expected_ms).abs();
            // Clamp huge clock pauses to prevent single scheduler stall inflating delay
            if d < 120.0 {
                self.jitter_ms += (d - self.jitter_ms) / 16.0;
            }
        }
        self.last_arrival = Some((now, seq));

        // If a brand new talkspurt starts far ahead of old state or after idle, resync cleanly.
        if let Some(expected) = self.next_seq {
            if seq.saturating_add(self.max_packets as u64 * 4) < expected
                || seq > expected.saturating_add(100)
            {
                self.packets.clear();
                self.next_seq = Some(seq);
                self.primed = false;
                self.unprimed_ticks = 0;
                self.consecutive_plc = 0;
                self.clean_in_order_packets = 0;
            } else if seq < expected {
                if !self.primed && expected - seq <= 20 {
                    self.next_seq = Some(seq);
                } else {
                    // Too late; adjust jitter cushion upward
                    self.target_delay_frames_10ms = (self.target_delay_frames_10ms + 1).min(12);
                    self.clean_in_order_packets = 0;
                    return;
                }
            }
        } else {
            self.next_seq = Some(seq);
            self.primed = false;
            self.unprimed_ticks = 0;
            self.consecutive_plc = 0;
            self.clean_in_order_packets = 0;
        }

        self.packets.insert(
            seq,
            QueuedPacket {
                seq,
                payload,
                frames_10ms,
                is_last,
            },
        );

        while self.packets.len() > self.max_packets {
            if let Some((&oldest_seq, _)) = self.packets.iter().next() {
                self.packets.remove(&oldest_seq);
                if let Some(next) = self.next_seq
                    && oldest_seq >= next
                {
                    self.next_seq = self.packets.keys().next().copied();
                }
            }
        }
    }

    /// Pops next packet (or FEC / DRED / PLC instruction).
    pub fn pop_next(&mut self) -> JitterPop {
        let Some(expected) = self.next_seq else {
            return JitterPop::Silence;
        };

        if !self.primed {
            let buffered_10ms = self.buffered_packet_10ms();
            let has_last = self.packets.values().any(|p| p.is_last);
            if buffered_10ms < self.target_delay_frames_10ms && !has_last {
                self.unprimed_ticks += 1;
                if self.unprimed_ticks < self.target_delay_frames_10ms.max(5) as u32 {
                    return JitterPop::Silence;
                }
            }
            self.primed = true;
            self.unprimed_ticks = 0;
        }

        // Drop any stale packets behind expected
        while let Some((&first_seq, _)) = self.packets.iter().next() {
            if first_seq < expected {
                self.packets.remove(&first_seq);
            } else {
                break;
            }
        }

        if let Some(pkt) = self.packets.remove(&expected) {
            self.consecutive_plc = 0;
            if pkt.is_last {
                self.next_seq = self.packets.keys().next().copied();
                self.primed = false;
                self.unprimed_ticks = 0;
                self.clean_in_order_packets = 0;
            } else {
                self.next_seq = Some(expected.saturating_add(u64::from(pkt.frames_10ms)));
                self.clean_in_order_packets = self.clean_in_order_packets.saturating_add(1);
                let jitter_floor = if self.jitter_ms > 22.0 {
                    6
                } else if self.jitter_ms > 10.0 {
                    5
                } else {
                    4
                };
                if self.target_delay_frames_10ms > jitter_floor && self.clean_in_order_packets >= 50 {
                    self.target_delay_frames_10ms -= 1;
                    self.clean_in_order_packets = 0;
                }
            }
            return JitterPop::Packet {
                payload: pkt.payload,
                frames_10ms: pkt.frames_10ms,
                is_last: pkt.is_last,
            };
        }

        // Expected packet missing! Check next sequential packet for LBRR FEC, then ahead for DRED.
        self.clean_in_order_packets = 0;
        self.consecutive_plc += 1;

        let step = u64::from(self.last_packet_frames);
        if let Some(next_pkt) = self.packets.get(&expected.saturating_add(step)) {
            let next_payload = next_pkt.payload.clone();
            self.next_seq = Some(expected.saturating_add(step));
            return JitterPop::UseFec {
                next_payload,
                missing_frames_10ms: self.last_packet_frames,
            };
        }

        if let Some((&ahead_seq, ahead_pkt)) = self.packets.iter().next() {
            let gap = ahead_seq.saturating_sub(expected);
            let missing_10ms = gap.min(step) as u8;
            self.next_seq = Some(expected.saturating_add(u64::from(missing_10ms)));
            if gap <= 20 && !ahead_pkt.payload.is_empty() {
                return JitterPop::UseDred {
                    future_payload: ahead_pkt.payload.clone(),
                    future_seq: ahead_seq,
                    offset_10ms: gap as u8,
                    missing_frames_10ms: missing_10ms,
                };
            }
            if self.consecutive_plc > 6 {
                // Gap exceeds DRED horizon (>200 ms): jump cleanly to ahead_seq instead of looping PLC
                self.next_seq = Some(ahead_seq);
                self.consecutive_plc = 0;
                return self.pop_next();
            }
            return JitterPop::Plc {
                frames_10ms: missing_10ms,
                consecutive: self.consecutive_plc,
            };
        }

        if self.consecutive_plc > 6 {
            // Talkspurt ended abruptly without terminator packet (>120 ms lost)
            self.reset();
            return JitterPop::Silence;
        }

        // Buffer ran dry mid-stream -> short PLC until packet arrives or timeout resets
        self.next_seq = Some(expected.saturating_add(step));
        JitterPop::Plc {
            frames_10ms: self.last_packet_frames,
            consecutive: self.consecutive_plc,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_buffer_orders_packets_and_recovers_missing_via_fec() {
        let mut jb = AdaptiveJitterBuffer::new();
        jb.push(10, Bytes::from_static(b"p1"), 2, false);
        // Packet seq=12 missing, packet seq=14 arrives out-of-order
        jb.push(14, Bytes::from_static(b"p3"), 2, true);

        match jb.pop_next() {
            JitterPop::Packet { payload, .. } => assert_eq!(payload.as_ref(), b"p1"),
            other => panic!("expected p1, got {other:?}"),
        }
        match jb.pop_next() {
            JitterPop::UseFec { next_payload, .. } => assert_eq!(next_payload.as_ref(), b"p3"),
            other => panic!("expected FEC from p3, got {other:?}"),
        }
        match jb.pop_next() {
            JitterPop::Packet { payload, is_last, .. } => {
                assert_eq!(payload.as_ref(), b"p3");
                assert!(is_last);
            }
            other => panic!("expected p3, got {other:?}"),
        }
        assert!(matches!(jb.pop_next(), JitterPop::Silence));
    }

    #[test]
    fn jitter_buffer_emits_dred_offsets_across_multi_packet_gap() {
        let mut jb = AdaptiveJitterBuffer::new();
        jb.push(10, Bytes::from_static(b"p10"), 2, false);
        // Lose seq=12 and seq=14 (40 ms burst); seq=16 arrives with DRED!
        jb.push(16, Bytes::from_static(b"p16_dred"), 2, true);

        assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        match jb.pop_next() {
            JitterPop::UseDred {
                future_seq,
                offset_10ms,
                missing_frames_10ms,
                ..
            } => {
                assert_eq!(future_seq, 16);
                assert_eq!(offset_10ms, 4);
                assert_eq!(missing_frames_10ms, 2);
            }
            other => panic!("expected UseDred at seq=12, got {other:?}"),
        }
        // seq=14 is 2 x 10 ms units behind seq=16 -> UseFec (or UseDred fallback inside decoder)
        assert!(matches!(jb.pop_next(), JitterPop::UseFec { .. }));
        assert!(matches!(jb.pop_next(), JitterPop::Packet { is_last: true, .. }));
    }

    #[test]
    fn jitter_buffer_recommends_accelerate_on_backlog_and_expand_before_underrun() {
        let mut jb = AdaptiveJitterBuffer::new();
        // Prime and queue 5 packets (100 ms in queue) + 1920 FIFO samples (40 ms) = 140 ms >> target+40ms
        for i in 0..6u64 {
            jb.push(i * 2, Bytes::from_static(b"p"), 2, false);
        }
        assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        assert_eq!(jb.recommend_time_scale(1920), TimeScaleAction::Accelerate);

        // Drain queue until empty while mid-talkspurt FIFO is running low (960 samples left)
        while !jb.packets.is_empty() {
            let _ = jb.pop_next();
        }
        assert_eq!(jb.recommend_time_scale(960), TimeScaleAction::PreemptiveExpand);
    }

    #[test]
    fn jitter_buffer_streams_20ms_packets_with_zero_plc_and_handles_jitter() {
        let mut jb = AdaptiveJitterBuffer::new();
        let total_packets = 25u64;
        let mut arrival_ticks: Vec<(u64, u64)> = (0..total_packets)
            .map(|i| {
                let nominal_tick = i * 2;
                let jitter: i64 = match i % 5 {
                    1 | 2 | 4 => 1,
                    _ => 0,
                };
                let tick = (nominal_tick as i64 + jitter).max(0) as u64;
                (tick, i * 2)
            })
            .collect();
        arrival_ticks.sort_by_key(|(tick, seq)| (*tick, *seq));

        let mut next_push = 0usize;
        let mut decoded_fifo_10ms = 0u8;
        let mut popped_packets = Vec::new();
        let mut plc_count = 0usize;

        for tick in 0..80u64 {
            while next_push < arrival_ticks.len() && arrival_ticks[next_push].0 <= tick {
                let seq = arrival_ticks[next_push].1;
                let is_last = seq == (total_packets - 1) * 2;
                jb.push(seq, Bytes::from(vec![seq as u8]), 2, is_last);
                next_push += 1;
            }

            if decoded_fifo_10ms == 0 {
                match jb.pop_next() {
                    JitterPop::Packet { payload, frames_10ms, .. } => {
                        popped_packets.push(payload[0]);
                        decoded_fifo_10ms += frames_10ms;
                    }
                    JitterPop::UseFec { missing_frames_10ms, .. }
                    | JitterPop::UseDred { missing_frames_10ms, .. } => {
                        decoded_fifo_10ms += missing_frames_10ms;
                    }
                    JitterPop::Plc { frames_10ms, .. } => {
                        plc_count += 1;
                        decoded_fifo_10ms += frames_10ms;
                    }
                    JitterPop::Silence => {}
                }
            }
            decoded_fifo_10ms = decoded_fifo_10ms.saturating_sub(1);
        }

        assert_eq!(plc_count, 0, "expected 0 PLC frames under +/-10ms jitter");
        let expected: Vec<u8> = (0..total_packets).map(|i| (i * 2) as u8).collect();
        assert_eq!(popped_packets, expected, "expected 0 dropped or reordered packets");
    }

    #[test]
    fn overflow_drop_preserves_even_20ms_packet_alignment() {
        let mut jb = AdaptiveJitterBuffer::new();
        for i in 0..30u64 {
            let seq = i * 2;
            jb.push(seq, Bytes::from(vec![seq as u8]), 2, false);
        }
        match jb.pop_next() {
            JitterPop::Packet { payload, .. } => assert_eq!(payload[0], 12),
            other => panic!("expected aligned packet seq=12 without PLC, got {other:?}"),
        }
    }

    #[test]
    fn jitter_cushion_decays_after_smooth_reception() {
        let mut jb = AdaptiveJitterBuffer::new();
        jb.push(10, Bytes::from_static(b"a"), 2, false);
        jb.push(12, Bytes::from_static(b"b"), 2, false);
        assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        jb.push(8, Bytes::from_static(b"late1"), 2, false);
        jb.push(8, Bytes::from_static(b"late2"), 2, false);
        assert_eq!(jb.target_delay_frames_10ms, 6);

        for i in 0..52u64 {
            let seq = 14 + i * 2;
            jb.push(seq, Bytes::from_static(b"ok"), 2, false);
            jb.push(seq + 2, Bytes::from_static(b"ok"), 2, false);
            assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        }
        assert!(
            jb.target_delay_frames_10ms < 6,
            "expected jitter cushion decay, got {}",
            jb.target_delay_frames_10ms
        );
    }

    #[test]
    fn jitter_buffer_handles_u64_max_and_back_to_back_talkspurts() {
        let mut jb = AdaptiveJitterBuffer::new();
        jb.push(u64::MAX - 2, Bytes::from_static(b"hi"), 2, true);
        match jb.pop_next() {
            JitterPop::Packet { payload, is_last, .. } => {
                assert_eq!(payload.as_ref(), b"hi");
                assert!(is_last);
            }
            other => panic!("expected hi, got {other:?}"),
        }

        let mut jb2 = AdaptiveJitterBuffer::new();
        jb2.push(10, Bytes::from_static(b"t1"), 2, true);
        jb2.push(20, Bytes::from_static(b"t2"), 2, true);
        match jb2.pop_next() {
            JitterPop::Packet { payload, is_last, .. } => {
                assert_eq!(payload.as_ref(), b"t1");
                assert!(is_last);
            }
            other => panic!("expected t1, got {other:?}"),
        }
        match jb2.pop_next() {
            JitterPop::Packet { payload, is_last, .. } => {
                assert_eq!(payload.as_ref(), b"t2");
                assert!(is_last);
            }
            other => panic!("expected buffered back-to-back talkspurt t2, got {other:?}"),
        }
    }

    #[test]
    fn jitter_buffer_reorders_pre_prime_packets_and_scales_prime_timeout() {
        let mut jb = AdaptiveJitterBuffer::new();
        jb.push(100, Bytes::from_static(b"p0"), 2, false);
        jb.push(102, Bytes::from_static(b"p1"), 2, false);
        assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        jb.push(98, Bytes::from_static(b"late"), 2, false);
        jb.push(98, Bytes::from_static(b"late"), 2, false);
        jb.push(98, Bytes::from_static(b"late"), 2, false);
        assert_eq!(jb.target_delay_frames_10ms, 7);
        jb.push(104, Bytes::from_static(b"end"), 2, true);
        assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        assert!(matches!(jb.pop_next(), JitterPop::Packet { is_last: true, .. }));

        jb.push(202, Bytes::from_static(b"b"), 2, false);
        jb.push(200, Bytes::from_static(b"a"), 2, false);
        for _ in 0..6 {
            assert!(matches!(jb.pop_next(), JitterPop::Silence));
        }
        match jb.pop_next() {
            JitterPop::Packet { payload, .. } => assert_eq!(payload.as_ref(), b"a"),
            other => panic!("expected reordered seq=200 first, got {other:?}"),
        }
        match jb.pop_next() {
            JitterPop::Packet { payload, .. } => assert_eq!(payload.as_ref(), b"b"),
            other => panic!("expected seq=202 second, got {other:?}"),
        }
    }

    #[test]
    fn jitter_buffer_recovers_160ms_burst_loss_with_dred_without_early_reset() {
        let mut jb = AdaptiveJitterBuffer::new();
        for k in 0..4u64 {
            jb.push(k * 2, Bytes::from_static(b"ok"), 2, false);
        }
        for _ in 0..4 {
            assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        }

        // Lose 8 packets (seq 8..=22, 160 ms) and receive seq 24 carrying DRED recovery data.
        jb.push(24, Bytes::from_static(b"dred24"), 2, false);

        for i in 0..7u64 {
            let expected_offset = (16 - i * 2) as u8;
            match jb.pop_next() {
                JitterPop::UseDred {
                    future_payload,
                    future_seq,
                    offset_10ms,
                    missing_frames_10ms,
                } => {
                    assert_eq!(future_seq, 24);
                    assert_eq!(offset_10ms, expected_offset);
                    assert_eq!(missing_frames_10ms, 2);
                    assert_eq!(future_payload.as_ref(), b"dred24");
                }
                other => panic!("step {i} (consecutive={}): expected UseDred, got {other:?}", i + 1),
            }
        }

        // Seq 22 is immediately before seq 24 -> LBRR FEC check runs before timeout reset
        assert!(matches!(jb.pop_next(), JitterPop::UseFec { .. }));
        // Seq 24 itself arrives intact
        match jb.pop_next() {
            JitterPop::Packet { payload, .. } => assert_eq!(payload.as_ref(), b"dred24"),
            other => panic!("expected packet 24 after recovery, got {other:?}"),
        }
    }
}
