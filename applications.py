import random
from typing import List, Tuple
from base import FlowID, LookupResult
from fcf_acsm import FingerprintCompressedFilterACSM
from sbf_acsm import StatefulBloomFilterACSM
from dbf_acsm import DirectBloomFilterACSM


# ============================================================================
# Application 1: Video Congestion Control
# ============================================================================

class MPEGFrameType:
    """MPEG frame types for video congestion control"""
    I_FRAME = 0  # I-frame (most important, complete frame)
    P_FRAME = 1  # P-frame (predicted frame, references I or other P)
    B_FRAME = 2  # B-frame (bidirectional, least important)


class VideoCongestionController:
    """
    Active Queue Management for MPEG video streams using ACSM
    
    Tracks the current frame type of each video flow to enable discriminating
    dropping during congestion (drop B-frames before P-frames before I-frames).
    
    Without ACSM: Must store full flow-id (100 bits) + state (~2 bits) = ~102 bits/flow
    With ACSM: Can reduce to ~25 bits/flow (4x reduction)
    """
    
    def __init__(self, use_acsm: bool = True, num_flows: int = 1000000):
        """
        Initialize video congestion controller
        
        Args:
            use_acsm: If True, use ACSM; if False, use full state
            num_flows: Expected number of concurrent video flows
        """
        self.use_acsm = use_acsm
        
        if use_acsm:
            # Use FCF ACSM - best performance
            # 3 states (I, P, B), d=3, height=6
            # For 1M flows: buckets ≈ 1M/12 ≈ 83K
            buckets = max(1000, num_flows // 12)
            self.acsm = FingerprintCompressedFilterACSM(
                num_states=3,
                d=3,
                buckets_per_subtable=buckets,
                height=6,
                fingerprint_bits=12,
                phase_length=num_flows * 100  # Timeout after ~100 packets/flow
            )
        else:
            # Full state: dictionary mapping flow-id to state
            self.full_state = {}
        
        # Statistics
        self.packets_processed = 0
        self.packets_dropped = 0
        self.i_frames_dropped = 0
        self.p_frames_dropped = 0
        self.b_frames_dropped = 0
        self.errors = 0
    
    def process_packet(self, flow: FlowID, frame_type: int, is_congested: bool = False):
        """
        Process a video packet
        
        Args:
            flow: Flow identifier
            frame_type: Current frame type (I/P/B)
            is_congested: Whether network is congested
        """
        self.packets_processed += 1
        
        if self.use_acsm:
            # Lookup current frame state
            current_state, result = self.acsm.lookup(flow)
            
            # Update state if frame type changed
            if current_state is None:
                # New flow
                self.acsm.insert_entry(flow, frame_type)
                current_state = frame_type
            elif current_state != frame_type:
                # Frame type changed
                self.acsm.modify_entry(flow, frame_type)
                current_state = frame_type
            
            # Handle errors
            if result == LookupResult.DONT_KNOW:
                self.errors += 1
                # Conservative: treat as I-frame to avoid dropping important data
                current_state = MPEGFrameType.I_FRAME
        else:
            # Full state
            if flow not in self.full_state:
                self.full_state[flow] = frame_type
            else:
                self.full_state[flow] = frame_type
            current_state = frame_type
        
        # Discriminating drop policy during congestion
        if is_congested:
            drop = self._should_drop(current_state)
            if drop:
                self.packets_dropped += 1
                if current_state == MPEGFrameType.I_FRAME:
                    self.i_frames_dropped += 1
                elif current_state == MPEGFrameType.P_FRAME:
                    self.p_frames_dropped += 1
                elif current_state == MPEGFrameType.B_FRAME:
                    self.b_frames_dropped += 1
    
    def _should_drop(self, frame_type: int) -> bool:
        """
        Decide whether to drop packet based on frame type
        
        Drop policy:
        - B-frames: 80% drop probability
        - P-frames: 40% drop probability
        - I-frames: 10% drop probability
        """
        if frame_type == MPEGFrameType.B_FRAME:
            return random.random() < 0.8
        elif frame_type == MPEGFrameType.P_FRAME:
            return random.random() < 0.4
        elif frame_type == MPEGFrameType.I_FRAME:
            return random.random() < 0.1
        return False
    
    def get_statistics(self):
        """Get controller statistics"""
        stats = {
            "packets_processed": self.packets_processed,
            "packets_dropped": self.packets_dropped,
            "drop_rate": self.packets_dropped / self.packets_processed if self.packets_processed > 0 else 0,
            "i_frames_dropped": self.i_frames_dropped,
            "p_frames_dropped": self.p_frames_dropped,
            "b_frames_dropped": self.b_frames_dropped,
            "errors": self.errors,
            "error_rate": self.errors / self.packets_processed if self.packets_processed > 0 else 0
        }
        
        if self.use_acsm:
            stats["acsm_stats"] = self.acsm.get_statistics()
        
        return stats


# ============================================================================
# Application 2: P2P Traffic Detection
# ============================================================================

class P2PTrafficDetector:
    """
    Real-time P2P traffic detection using ACSM
    
    Uses heuristics to identify P2P traffic:
    - Multiple connections from same source
    - Specific port patterns
    - Connection duration
    
    States:
    0: Unknown
    1: Likely P2P (few indicators)
    2: Very likely P2P (multiple indicators)
    3: Confirmed P2P
    """
    
    def __init__(self, num_flows: int = 100000):
        """
        Initialize P2P detector
        
        Args:
            num_flows: Expected number of flows
        """
        # Use SBF ACSM for P2P detection
        buckets = max(1000, num_flows // 10)
        self.acsm = StatefulBloomFilterACSM(
            num_states=4,  # 0=unknown, 1-3=P2P confidence levels
            num_cells=buckets * 8,
            num_hash_functions=4,
            use_counters=False,
            phase_length=num_flows * 50
        )
        
        # Statistics
        self.flows_analyzed = 0
        self.p2p_detected = 0
        self.false_positives = 0
        self.false_negatives = 0
    
    def analyze_flow(self, flow: FlowID, indicators: dict) -> int:
        """
        Analyze flow for P2P characteristics
        
        Args:
            flow: Flow identifier
            indicators: Dictionary with P2P indicators
                - 'multi_connection': Multiple connections from same source
                - 'suspicious_port': Known P2P port
                - 'long_duration': Long-lived connection
                - 'high_upload': High upload ratio
        
        Returns:
            P2P confidence level (0-3)
        """
        self.flows_analyzed += 1
        
        # Calculate P2P score from indicators
        score = 0
        if indicators.get('multi_connection', False):
            score += 1
        if indicators.get('suspicious_port', False):
            score += 1
        if indicators.get('long_duration', False):
            score += 1
        if indicators.get('high_upload', False):
            score += 1
        
        # Map score to state (0-3)
        if score == 0:
            state = 0  # Unknown
        elif score == 1:
            state = 1  # Likely P2P
        elif score == 2:
            state = 2  # Very likely P2P
        else:
            state = 3  # Confirmed P2P
        
        # Update ACSM
        current_state, result = self.acsm.lookup(flow)
        
        if current_state is None:
            # New flow
            self.acsm.insert_entry(flow, state)
        else:
            # Update state if changed
            if current_state != state:
                self.acsm.modify_entry(flow, state)
        
        # Count P2P detections
        if state >= 2:
            self.p2p_detected += 1
        
        return state
    
    def is_p2p(self, flow: FlowID, threshold: int = 2) -> Tuple[bool, float]:
        """
        Check if flow is P2P
        
        Args:
            flow: Flow identifier
            threshold: Minimum state for P2P classification
        
        Returns:
            (is_p2p, confidence) tuple
        """
        state, result = self.acsm.lookup(flow)
        
        if result == LookupResult.DONT_KNOW:
            # Conservative: assume not P2P
            return False, 0.0
        
        if state is None:
            return False, 0.0
        
        is_p2p = state >= threshold
        confidence = state / 3.0  # Normalize to [0, 1]
        
        return is_p2p, confidence
    
    def get_statistics(self):
        """Get detector statistics"""
        return {
            "flows_analyzed": self.flows_analyzed,
            "p2p_detected": self.p2p_detected,
            "p2p_rate": self.p2p_detected / self.flows_analyzed if self.flows_analyzed > 0 else 0,
            "acsm_stats": self.acsm.get_statistics()
        }


# ============================================================================
# Simulation Functions
# ============================================================================

def simulate_video_congestion_control():
    """Simulate video congestion control with and without ACSM"""
    print("\n" + "="*80)
    print("Simulation: Video Congestion Control")
    print("="*80)
    
    # Parameters
    num_flows = 50000
    packets_per_flow = 100
    congestion_probability = 0.3  # 30% of time is congested
    
    # Run with ACSM
    print("\n1. With ACSM (FCF):")
    controller_acsm = VideoCongestionController(use_acsm=True, num_flows=num_flows)
    
    # Simulate traffic
    for _ in range(num_flows):
        flow = FlowID(f"flow_{random.randint(0, num_flows)}")
        for _ in range(packets_per_flow):
            frame_type = random.choice([MPEGFrameType.I_FRAME, MPEGFrameType.P_FRAME, 
                                       MPEGFrameType.P_FRAME, MPEGFrameType.B_FRAME, 
                                       MPEGFrameType.B_FRAME, MPEGFrameType.B_FRAME])
            is_congested = random.random() < congestion_probability
            controller_acsm.process_packet(flow, frame_type, is_congested)
    
    stats_acsm = controller_acsm.get_statistics()
    print(f"  Packets processed: {stats_acsm['packets_processed']:,}")
    print(f"  Packets dropped: {stats_acsm['packets_dropped']:,} ({stats_acsm['drop_rate']*100:.2f}%)")
    print(f"  I-frames dropped: {stats_acsm['i_frames_dropped']:,}")
    print(f"  P-frames dropped: {stats_acsm['p_frames_dropped']:,}")
    print(f"  B-frames dropped: {stats_acsm['b_frames_dropped']:,}")
    print(f"  Error rate: {stats_acsm['error_rate']*100:.4f}%")
    print(f"  Memory utilization: {stats_acsm['acsm_stats']['utilization']*100:.2f}%")
    print(f"  Bits per flow: {stats_acsm['acsm_stats']['bits_per_flow']:.2f}")
    
    # Run without ACSM
    print("\n2. Without ACSM (Full State):")
    controller_full = VideoCongestionController(use_acsm=False, num_flows=num_flows)
    
    # Simulate same traffic pattern
    random.seed(42)  # Reset seed for same pattern
    for _ in range(num_flows):
        flow = FlowID(f"flow_{random.randint(0, num_flows)}")
        for _ in range(packets_per_flow):
            frame_type = random.choice([MPEGFrameType.I_FRAME, MPEGFrameType.P_FRAME,
                                       MPEGFrameType.P_FRAME, MPEGFrameType.B_FRAME,
                                       MPEGFrameType.B_FRAME, MPEGFrameType.B_FRAME])
            is_congested = random.random() < congestion_probability
            controller_full.process_packet(flow, frame_type, is_congested)
    
    stats_full = controller_full.get_statistics()
    print(f"  Packets processed: {stats_full['packets_processed']:,}")
    print(f"  Packets dropped: {stats_full['packets_dropped']:,} ({stats_full['drop_rate']*100:.2f}%)")
    print(f"  Bits per flow: ~100 (full flow-id + state)")
    
    # Memory savings
    memory_savings = (1 - stats_acsm['acsm_stats']['bits_per_flow'] / 100) * 100
    print(f"\n  Memory Savings: {memory_savings:.1f}%")
    print(f"  Accuracy Loss: {stats_acsm['error_rate']*100:.4f}%")


def simulate_p2p_detection():
    """Simulate P2P traffic detection"""
    print("\n" + "="*80)
    print("Simulation: P2P Traffic Detection")
    print("="*80)
    
    num_flows = 10000
    p2p_percentage = 0.25  # 25% of flows are P2P
    
    detector = P2PTrafficDetector(num_flows=num_flows)
    
    # Simulate flows
    actual_p2p_count = 0
    detected_p2p_count = 0
    
    for i in range(num_flows):
        flow = FlowID(f"flow_{i}")
        
        # Determine if actually P2P
        is_actually_p2p = random.random() < p2p_percentage
        if is_actually_p2p:
            actual_p2p_count += 1
        
        # Generate indicators based on whether it's P2P
        if is_actually_p2p:
            # P2P flow - more indicators
            indicators = {
                'multi_connection': random.random() < 0.8,
                'suspicious_port': random.random() < 0.7,
                'long_duration': random.random() < 0.9,
                'high_upload': random.random() < 0.8
            }
        else:
            # Non-P2P flow - fewer indicators
            indicators = {
                'multi_connection': random.random() < 0.2,
                'suspicious_port': random.random() < 0.1,
                'long_duration': random.random() < 0.3,
                'high_upload': random.random() < 0.2
            }
        
        # Analyze flow
        state = detector.analyze_flow(flow, indicators)
        
        # Check detection
        is_detected_p2p, confidence = detector.is_p2p(flow, threshold=2)
        if is_detected_p2p:
            detected_p2p_count += 1
    
    stats = detector.get_statistics()
    
    print(f"\nResults:")
    print(f"  Total flows: {num_flows:,}")
    print(f"  Actual P2P flows: {actual_p2p_count:,} ({actual_p2p_count/num_flows*100:.1f}%)")
    print(f"  Detected P2P flows: {detected_p2p_count:,} ({detected_p2p_count/num_flows*100:.1f}%)")
    print(f"  Detection rate: {detected_p2p_count/actual_p2p_count*100:.1f}%")
    print(f"\nACSM Statistics:")
    print(f"  Utilization: {stats['acsm_stats']['utilization']*100:.2f}%")
    print(f"  DK cells: {stats['acsm_stats']['dk_cells']:,}")


if __name__ == "__main__":
    # Run simulations
    simulate_video_congestion_control()
    simulate_p2p_detection()
