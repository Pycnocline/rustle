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
    },
    Silence,
}

/// Adaptive jitter buffer for Mumble voice packets (sequence numbers advance by `frames_10ms`).
pub struct AdaptiveJitterBuffer {
    packets: BTreeMap<u64, QueuedPacket>,
    next_seq: Option<u64>,
    primed: bool,
    target_delay_frames_10ms: u64,
    consecutive_plc: u32,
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
            target_delay_frames_10ms: 2, // 20 ms initial cushion (1 standard packet)
            consecutive_plc: 0,
            max_packets: 24,
            last_packet_frames: 2,
        }
    }

    pub fn reset(&mut self) {
        self.packets.clear();
        self.next_seq = None;
        self.primed = false;
        self.consecutive_plc = 0;
    }

    pub fn is_active(&self) -> bool {
        self.next_seq.is_some() || !self.packets.is_empty()
    }

    pub fn push(&mut self, seq: u64, payload: Bytes, frames_10ms: u8, is_last: bool) {
        let frames_10ms = frames_10ms.max(1);
        self.last_packet_frames = frames_10ms;

        // If a brand new talkspurt starts far ahead of old state or after idle, resync cleanly.
        if let Some(expected) = self.next_seq {
            if seq + (self.max_packets as u64 * 4) < expected || seq > expected + 100 {
                self.packets.clear();
                self.next_seq = Some(seq);
                self.primed = false;
                self.consecutive_plc = 0;
            } else if seq < expected {
                // Too late; adjust jitter cushion slightly upward
                self.target_delay_frames_10ms = (self.target_delay_frames_10ms + 1).min(6);
                return;
            }
        } else {
            self.next_seq = Some(seq);
            self.primed = false;
            self.consecutive_plc = 0;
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
                    && oldest_seq >= next {
                        self.next_seq = Some(oldest_seq + 1);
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
            let buffered_10ms: u64 = self.packets.values().map(|p| u64::from(p.frames_10ms)).sum();
            let has_last = self.packets.values().any(|p| p.is_last);
            if buffered_10ms < self.target_delay_frames_10ms && !has_last {
                return JitterPop::Silence;
            }
            self.primed = true;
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
                self.next_seq = None;
                self.primed = false;
            } else {
                self.next_seq = Some(expected + u64::from(pkt.frames_10ms));
            }
            // Gently decay target cushion down toward 20 ms during smooth reception
            if self.target_delay_frames_10ms > 2 && self.packets.len() >= 3 {
                self.target_delay_frames_10ms -= 1;
            }
            return JitterPop::Packet {
                payload: pkt.payload,
                frames_10ms: pkt.frames_10ms,
                is_last: pkt.is_last,
            };
        }

        // Expected packet missing! Check if next sequential packet exists for FEC.
        self.consecutive_plc += 1;
        if self.consecutive_plc > 15 {
            // Talkspurt ended abruptly without terminator packet (>150 ms lost)
            self.reset();
            return JitterPop::Silence;
        }

        let step = u64::from(self.last_packet_frames);
        if let Some(next_pkt) = self.packets.get(&(expected + step)) {
            let next_payload = next_pkt.payload.clone();
            self.next_seq = Some(expected + step);
            return JitterPop::UseFec {
                next_payload,
                missing_frames_10ms: self.last_packet_frames,
            };
        }

        // Otherwise check if ANY packet is slightly ahead
        if let Some((&ahead_seq, _)) = self.packets.iter().next() {
            let gap = (ahead_seq - expected).min(u64::from(self.last_packet_frames)) as u8;
            self.next_seq = Some(expected + u64::from(gap));
            return JitterPop::Plc { frames_10ms: gap };
        }

        // Buffer ran dry mid-stream -> short PLC until packet arrives or timeout resets
        self.next_seq = Some(expected + step);
        JitterPop::Plc {
            frames_10ms: self.last_packet_frames,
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
}
