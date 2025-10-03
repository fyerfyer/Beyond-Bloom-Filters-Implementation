from typing import Optional, Tuple, List
import numpy as np
from base import ACSM, FlowID, LookupResult, HashFunction, Timer
import hashlib


class FingerprintCompressedFilterACSM(ACSM):
    """
    Fingerprint Compressed Filter ACSM using d-left hashing
    
    Hash table divided into d subtables. Each flow has d possible locations
    (one per subtable). Flows are placed in the least-loaded bucket (ties to left).
    
    Each bucket stores h flows, with each flow represented by:
    - f-bit fingerprint
    - state value
    - timer bit
    """
    
    def __init__(self, num_states: int, d: int = 3, buckets_per_subtable: int = 1000,
                 height: int = 6, fingerprint_bits: int = 12, phase_length: int = 10000):
        """
        Initialize FCF ACSM
        
        Args:
            num_states: Number of possible states
            d: Number of subtables (choices per flow)
            buckets_per_subtable: Number of buckets in each subtable
            height: Maximum flows per bucket
            fingerprint_bits: Bits for fingerprint (12 gives ~0.024% false positive)
            phase_length: Operations before timer phase boundary
        
        Example configuration from paper:
            d=3, height=6, buckets=n/12 gives utilization=2/3, overflow≈5.6e-31
        """
        super().__init__(num_states)
        
        self.d = d
        self.buckets_per_subtable = buckets_per_subtable
        self.height = height
        self.fingerprint_bits = fingerprint_bits
        self.fingerprint_mask = (1 << fingerprint_bits) - 1
        
        # Calculate bits needed for state
        state_bits = (num_states - 1).bit_length()
        
        # Total cells and space
        self.total_buckets = d * buckets_per_subtable
        self.total_cells = self.total_buckets * height
        
        # Each cell stores: fingerprint + state + timer bit
        # We use structured array for clarity
        self.table = np.zeros(
            (d, buckets_per_subtable, height),
            dtype=[
                ('fingerprint', np.uint32),  # Can hold up to 32-bit fingerprint
                ('state', np.uint16),        # Can hold up to 65536 states
                ('timer', np.uint8),         # Timer flag
                ('occupied', np.uint8)       # Is cell occupied
            ]
        )
        
        self.timer = Timer(phase_length)
        
        # Statistics
        self.num_flows = 0
        self.num_overflow = 0
        self.num_dk = 0
    
    def _compute_fingerprint(self, flow: FlowID) -> int:
        """
        Compute fingerprint of a flow
        
        Args:
            flow: Flow identifier
        
        Returns:
            Fingerprint value
        """
        # Use SHA256 for fingerprint to get good distribution
        hash_val = hashlib.sha256(flow.to_bytes()).digest()
        # Take first few bytes and mask to fingerprint size
        fp = int.from_bytes(hash_val[:4], byteorder='big')
        return fp & self.fingerprint_mask
    
    def _get_bucket_indices(self, flow: FlowID) -> List[Tuple[int, int]]:
        """
        Get d bucket locations for a flow (one per subtable)
        
        Args:
            flow: Flow identifier
        
        Returns:
            List of (subtable_index, bucket_index) tuples
        """
        flow_bytes = flow.to_bytes()
        indices = []
        
        for i in range(self.d):
            # Use different hash seeds for each subtable
            bucket = HashFunction.murmur_hash(flow_bytes, seed=i, max_value=self.buckets_per_subtable)
            indices.append((i, bucket))
        
        return indices
    
    def _find_flow_location(self, flow: FlowID, fingerprint: int) -> Optional[Tuple[int, int, int]]:
        """
        Find the location of a flow in the table
        
        Args:
            flow: Flow identifier
            fingerprint: Flow's fingerprint
        
        Returns:
            (subtable, bucket, slot) if found, None otherwise
        """
        bucket_indices = self._get_bucket_indices(flow)
        
        for subtable, bucket in bucket_indices:
            for slot in range(self.height):
                cell = self.table[subtable, bucket, slot]
                if cell['occupied'] and cell['fingerprint'] == fingerprint:
                    return (subtable, bucket, slot)
        
        return None
    
    def _get_least_loaded_bucket(self, bucket_indices: List[Tuple[int, int]]) -> Tuple[int, int]:
        """
        Find the least loaded bucket among the choices (break ties to the left)
        
        Args:
            bucket_indices: List of (subtable, bucket) indices
        
        Returns:
            (subtable, bucket) of least loaded bucket
        """
        min_load = self.height + 1
        best_bucket = bucket_indices[0]
        
        for subtable, bucket in bucket_indices:
            # Count occupied cells in this bucket
            load = np.sum(self.table[subtable, bucket]['occupied'])
            
            if load < min_load:
                min_load = load
                best_bucket = (subtable, bucket)
        
        return best_bucket
    
    def insert_entry(self, flow: FlowID, state: int) -> None:
        """
        Insert a new flow with initial state
        
        Uses d-left hashing: place in least loaded bucket (ties to left)
        """
        if state < 0 or state >= self.num_states:
            raise ValueError(f"Invalid state: {state}")
        
        fingerprint = self._compute_fingerprint(flow)
        bucket_indices = self._get_bucket_indices(flow)
        
        # Find least loaded bucket
        subtable, bucket = self._get_least_loaded_bucket(bucket_indices)
        
        # Find empty slot in the bucket
        inserted = False
        for slot in range(self.height):
            if not self.table[subtable, bucket, slot]['occupied']:
                # Empty slot found - insert here
                self.table[subtable, bucket, slot]['fingerprint'] = fingerprint
                self.table[subtable, bucket, slot]['state'] = state
                self.table[subtable, bucket, slot]['timer'] = 1
                self.table[subtable, bucket, slot]['occupied'] = 1
                inserted = True
                break
        
        if not inserted:
            # Overflow - all buckets full
            self.num_overflow += 1
            # In practice, would use a small TCAM for overflows
        else:
            self.num_flows += 1
        
        self.operations_count += 1
    
    def modify_entry(self, flow: FlowID, new_state: int, reinsert: bool = False) -> None:
        """
        Modify flow state
        
        Two approaches:
        1. reinsert=False: Simply change state in place (faster)
        2. reinsert=True: Delete and re-insert (better load balancing)
        
        Args:
            flow: Flow identifier
            new_state: New state value
            reinsert: If True, delete and re-insert for load balancing
        """
        if new_state < 0 or new_state >= self.num_states:
            raise ValueError(f"Invalid state: {new_state}")
        
        fingerprint = self._compute_fingerprint(flow)
        location = self._find_flow_location(flow, fingerprint)
        
        if location is None:
            # Flow not found - might be a new flow or error
            self.insert_entry(flow, new_state)
            return
        
        if reinsert:
            # Delete and re-insert for better load distribution
            subtable, bucket, slot = location
            self.table[subtable, bucket, slot]['occupied'] = 0
            self.num_flows -= 1
            self.insert_entry(flow, new_state)
        else:
            # Simply update state in place
            subtable, bucket, slot = location
            self.table[subtable, bucket, slot]['state'] = new_state
            self.table[subtable, bucket, slot]['timer'] = 1
        
        self.operations_count += 1
    
    def lookup(self, flow: FlowID, expected_state: Optional[int] = None) -> Tuple[Optional[int], LookupResult]:
        """
        Lookup flow state
        
        Searches all d buckets for matching fingerprint.
        
        Args:
            flow: Flow identifier
            expected_state: Ignored (fingerprint determines lookup)
        
        Returns:
            (state, result_type)
        """
        fingerprint = self._compute_fingerprint(flow)
        bucket_indices = self._get_bucket_indices(flow)
        
        matches = []
        
        for subtable, bucket in bucket_indices:
            # Mark all cells in bucket as touched
            for slot in range(self.height):
                if self.table[subtable, bucket, slot]['occupied']:
                    self.table[subtable, bucket, slot]['timer'] = 1
                
                # Check for fingerprint match
                cell = self.table[subtable, bucket, slot]
                if cell['occupied'] and cell['fingerprint'] == fingerprint:
                    matches.append((subtable, bucket, slot, cell['state']))
        
        self.operations_count += 1
        
        # Analyze matches
        if len(matches) == 0:
            # No matches - flow not in table
            return None, LookupResult.FALSE_NEGATIVE
        elif len(matches) == 1:
            # Single match - return state
            _, _, _, state = matches[0]
            return state, LookupResult.SUCCESS
        else:
            # Multiple matches - ambiguous (DK)
            # This happens when fingerprint collision occurs
            self.num_dk += 1
            return None, LookupResult.DONT_KNOW
    
    def delete_entry(self, flow: FlowID) -> bool:
        """
        Delete a flow entry
        
        Finds and removes the flow's fingerprint from the table.
        
        Returns:
            True if deletion successful
        """
        fingerprint = self._compute_fingerprint(flow)
        location = self._find_flow_location(flow, fingerprint)
        
        if location is None:
            return False
        
        subtable, bucket, slot = location
        
        # Clear the cell (don't mark timer - want to age out)
        self.table[subtable, bucket, slot]['occupied'] = 0
        self.table[subtable, bucket, slot]['fingerprint'] = 0
        self.table[subtable, bucket, slot]['state'] = 0
        # Don't set timer flag - let it age out naturally
        
        self.num_flows -= 1
        self.operations_count += 1
        return True
    
    def timer_tick(self) -> None:
        """
        Process timer phase boundary
        
        Resets untouched cells to empty.
        """
        if self.timer.tick():
            # Phase boundary - reset untouched cells
            for i in range(self.d):
                for j in range(self.buckets_per_subtable):
                    for k in range(self.height):
                        if self.table[i, j, k]['timer'] == 0 and self.table[i, j, k]['occupied']:
                            # Cell was not touched and is occupied - reset it
                            self.table[i, j, k]['occupied'] = 0
                            self.table[i, j, k]['fingerprint'] = 0
                            self.table[i, j, k]['state'] = 0
                        # Reset timer flag
                        self.table[i, j, k]['timer'] = 0
    
    def get_false_positive_probability(self) -> float:
        """
        Calculate false positive probability
        
        False positive occurs when fingerprint matches by chance.
        With f-bit fingerprint: P(FP) ≤ d * h * 2^(-f)
        
        Returns:
            False positive probability upper bound
        """
        return self.d * self.height * (2 ** (-self.fingerprint_bits))
    
    def get_utilization(self) -> float:
        """
        Calculate table utilization
        
        Returns:
            Fraction of occupied cells
        """
        occupied = np.sum(self.table['occupied'])
        return occupied / self.total_cells
    
    def get_max_bucket_load(self) -> int:
        """
        Get maximum load of any bucket
        
        Returns:
            Maximum number of flows in any bucket
        """
        max_load = 0
        for i in range(self.d):
            for j in range(self.buckets_per_subtable):
                load = np.sum(self.table[i, j]['occupied'])
                max_load = max(max_load, load)
        return max_load
    
    def get_statistics(self) -> dict:
        """Get ACSM statistics"""
        stats = super().get_statistics()
        stats.update({
            "type": "Fingerprint Compressed Filter",
            "d": self.d,
            "buckets_per_subtable": self.buckets_per_subtable,
            "height": self.height,
            "fingerprint_bits": self.fingerprint_bits,
            "total_cells": self.total_cells,
            "num_flows": self.num_flows,
            "num_overflow": self.num_overflow,
            "num_dk": self.num_dk,
            "utilization": self.get_utilization(),
            "max_bucket_load": self.get_max_bucket_load(),
            "fp_probability": self.get_false_positive_probability(),
            "bits_per_flow": (self.fingerprint_bits + (self.num_states-1).bit_length() + 1) / self.get_utilization() if self.get_utilization() > 0 else 0
        })
        return stats
