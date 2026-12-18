use std::collections::BTreeMap;

use bytes::Bytes;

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
    Plc {
        frames_10ms: u8,
        consecutive: u32,
    },
    Silence,
}

/// Adaptive jitter buffer for Mumble voice packets (sequence numbers advance by `frames_10ms`).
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
        }
    }

    pub fn reset(&mut self) {
        self.packets.clear();
        self.next_seq = None;
        self.primed = false;
        self.unprimed_ticks = 0;
        self.consecutive_plc = 0;
        self.clean_in_order_packets = 0;
    }

    pub fn is_active(&self) -> bool {
        self.next_seq.is_some() || !self.packets.is_empty()
    }

    pub fn push(&mut self, seq: u64, payload: Bytes, frames_10ms: u8, is_last: bool) {
        let frames_10ms = frames_10ms.max(1);
        self.last_packet_frames = frames_10ms;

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
                    self.target_delay_frames_10ms = (self.target_delay_frames_10ms + 1).min(10);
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

    /// Pops next packet (or FEC/PLC instruction) when `available_10ms_frames` in decoded FIFO is low.
    pub fn pop_next(&mut self) -> JitterPop {
        let Some(expected) = self.next_seq else {
            return JitterPop::Silence;
        };

        if !self.primed {
            let buffered_10ms: u64 = self
                .packets
                .values()
                .fold(0u64, |acc, p| acc.saturating_add(u64::from(p.frames_10ms)));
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
                if self.target_delay_frames_10ms > 4 && self.clean_in_order_packets >= 50 {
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

        // Expected packet missing! Check if next sequential packet exists for FEC.
        self.clean_in_order_packets = 0;
        self.consecutive_plc += 1;
        if self.consecutive_plc > 6 {
            // Talkspurt ended abruptly without terminator packet (>120 ms lost)
            self.reset();
            return JitterPop::Silence;
        }

        let step = u64::from(self.last_packet_frames);
        if let Some(next_pkt) = self.packets.get(&expected.saturating_add(step)) {
            let next_payload = next_pkt.payload.clone();
            self.next_seq = Some(expected.saturating_add(step));
            return JitterPop::UseFec {
                next_payload,
                missing_frames_10ms: self.last_packet_frames,
            };
        }

        // Otherwise check if ANY packet is slightly ahead
        if let Some((&ahead_seq, _)) = self.packets.iter().next() {
            let gap = ahead_seq
                .saturating_sub(expected)
                .min(u64::from(self.last_packet_frames)) as u8;
            self.next_seq = Some(expected.saturating_add(u64::from(gap)));
            return JitterPop::Plc {
                frames_10ms: gap,
                consecutive: self.consecutive_plc,
            };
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
    fn jitter_buffer_streams_20ms_packets_with_zero_plc_and_handles_jitter() {
        let mut jb = AdaptiveJitterBuffer::new();
        let total_packets = 25u64;
        // Simulate sending 25 x 20ms packets (500ms) with arrival jitter up to ±15ms,
        // sampled on a steady 10ms playback consumer clock once buffered.
        let mut arrival_ticks: Vec<(u64, u64)> = (0..total_packets)
            .map(|i| {
                let nominal_tick = i * 2;
                let jitter: i64 = match i % 5 {
                    1 => 1,  // +10ms late
                    2 => 1,  // +10ms late
                    3 => 0,
                    4 => 1,  // +10ms late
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
                    JitterPop::UseFec { missing_frames_10ms, .. } => {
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
        // Buffer kept newest 24 even packets (seq 12..=58), next_seq should align on 12!
        match jb.pop_next() {
            JitterPop::Packet { payload, .. } => assert_eq!(payload[0], 12),
            other => panic!("expected aligned packet seq=12 without PLC, got {other:?}"),
        }
    }

    #[test]
    fn jitter_cushion_decays_after_smooth_reception() {
        let mut jb = AdaptiveJitterBuffer::new();
        // Prime initial 40 ms buffer so playback begins, then inject late packets
        jb.push(10, Bytes::from_static(b"a"), 2, false);
        jb.push(12, Bytes::from_static(b"b"), 2, false);
        assert!(matches!(jb.pop_next(), JitterPop::Packet { .. }));
        jb.push(8, Bytes::from_static(b"late1"), 2, false);
        jb.push(8, Bytes::from_static(b"late2"), 2, false);
        assert_eq!(jb.target_delay_frames_10ms, 6);

        // Stream 52 clean in-order packets (cushion kept shallow < 4 packets, yet must decay!)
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
        // Near u64::MAX should never overflow
        jb.push(u64::MAX - 2, Bytes::from_static(b"hi"), 2, true);
        match jb.pop_next() {
            JitterPop::Packet { payload, is_last, .. } => {
                assert_eq!(payload.as_ref(), b"hi");
                assert!(is_last);
            }
            other => panic!("expected hi, got {other:?}"),
        }

        // Back-to-back talkspurt buffered before first terminator pops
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
        // Prime talkspurt and inject 3 late packets to bump target delay to 7 (70ms)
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

        // New talkspurt (unprimed): seq=202 arrives before seq=200 and waits full 7-tick cushion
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
}
