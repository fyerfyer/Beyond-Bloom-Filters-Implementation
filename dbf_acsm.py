from typing import Optional, Tuple, List
import numpy as np
from base import ACSM, FlowID, LookupResult, HashFunction, Timer


class DirectBloomFilterACSM(ACSM):
    """
    Direct Bloom Filter ACSM
    
    Stores (flow-id, state) pairs in a counting Bloom filter.
    The current set consists of all (flow-id, current-state) pairs.
    """
    
    def __init__(self, num_states: int, num_cells: int, num_hash_functions: int, 
                 use_counters: bool = True, phase_length: int = 10000):
        """
        Initialize DBF ACSM
        
        Args:
            num_states: Number of possible states
            num_cells: Number of cells in the filter (m)
            num_hash_functions: Number of hash functions (k)
            use_counters: If True, use counters; if False, use only timer-based deletion
            phase_length: Operations before timer phase boundary
        """
        super().__init__(num_states)
        self.num_cells = num_cells
        self.num_hash_functions = num_hash_functions
        self.use_counters = use_counters
        
        # Initialize cells - either counters or single bits
        if use_counters:
            # Use 4-bit counters (0-15)
            self.cells = np.zeros(num_cells, dtype=np.uint8)
            self.max_counter = 15
        else:
            # Use single bits (0 or 1)
            self.cells = np.zeros(num_cells, dtype=np.uint8)
        
        # Timer flags for each cell
        self.timer_flags = np.zeros(num_cells, dtype=np.uint8)
        self.timer = Timer(phase_length)
        
        # Statistics
        self.num_flows = 0
    
    def _get_hash_indices(self, flow: FlowID, state: int) -> List[int]:
        """
        Get hash indices for a (flow-id, state) pair
        
        Args:
            flow: Flow identifier
            state: State value
        
        Returns:
            List of hash indices
        """
        # Combine flow-id and state for hashing
        combined = flow.to_bytes() + state.to_bytes(4, byteorder='big')
        return HashFunction.hash_family(combined, self.num_hash_functions, self.num_cells)
    
    def insert_entry(self, flow: FlowID, state: int) -> None:
        """
        Insert a new flow with initial state
        
        Increments counters (or sets bits) at all hash locations for (flow, state)
        """
        if state < 0 or state >= self.num_states:
            raise ValueError(f"Invalid state: {state}")
        
        indices = self._get_hash_indices(flow, state)
        
        for idx in indices:
            if self.use_counters:
                # Increment counter (with overflow protection)
                if self.cells[idx] < self.max_counter:
                    self.cells[idx] += 1
            else:
                # Set bit
                self.cells[idx] = 1
            
            # Mark cell as touched
            self.timer_flags[idx] = 1
        
        self.num_flows += 1
        self.operations_count += 1
    
    def modify_entry(self, flow: FlowID, new_state: int, old_state: Optional[int] = None) -> None:
        """
        Modify flow state
        
        If old_state is provided, this is more efficient (direct deletion + insertion).
        Otherwise, must try all possible states.
        
        Args:
            flow: Flow identifier
            new_state: New state value
            old_state: Optional old state for efficiency
        """
        if new_state < 0 or new_state >= self.num_states:
            raise ValueError(f"Invalid state: {new_state}")
        
        # If old state is known, delete it directly
        if old_state is not None:
            self._delete_flow_state(flow, old_state)
        else:
            # Try to find and delete old state
            # This is expensive - must check all states
            for s in range(self.num_states):
                if self._check_membership(flow, s):
                    self._delete_flow_state(flow, s)
                    break
        
        # Insert new state
        self.insert_entry(flow, new_state)
    
    def lookup(self, flow: FlowID, expected_state: Optional[int] = None) -> Tuple[Optional[int], LookupResult]:
        """
        Lookup flow state
        
        If expected_state is provided, checks only that state.
        Otherwise, checks all possible states.
        
        Returns:
            (state, result_type) where state may be None
        """
        self.operations_count += 1
        
        # Mark cells as touched for all checked states
        if expected_state is not None:
            states_to_check = [expected_state]
        else:
            states_to_check = list(range(self.num_states))
        
        found_states = []
        for state in states_to_check:
            indices = self._get_hash_indices(flow, state)
            
            # Mark cells as touched
            for idx in indices:
                self.timer_flags[idx] = 1
            
            # Check if all cells are non-zero
            if self._check_membership(flow, state):
                found_states.append(state)
        
        # Analyze results
        if len(found_states) == 0:
            return None, LookupResult.FALSE_NEGATIVE
        elif len(found_states) == 1:
            return found_states[0], LookupResult.SUCCESS
        else:
            # Multiple states found - ambiguous
            return None, LookupResult.DONT_KNOW
    
    def _check_membership(self, flow: FlowID, state: int) -> bool:
        """
        Check if (flow, state) pair is in the filter
        
        Returns:
            True if all hash locations are non-zero
        """
        indices = self._get_hash_indices(flow, state)
        return all(self.cells[idx] > 0 for idx in indices)
    
    def delete_entry(self, flow: FlowID, state: Optional[int] = None) -> bool:
        """
        Delete a flow entry
        
        If state is provided, deletes that specific (flow, state) pair.
        Otherwise, tries to find the state (expensive).
        
        Returns:
            True if deletion successful
        """
        if state is None:
            # Must find the state first
            for s in range(self.num_states):
                if self._check_membership(flow, s):
                    state = s
                    break
            
            if state is None:
                return False
        
        return self._delete_flow_state(flow, state)
    
    def _delete_flow_state(self, flow: FlowID, state: int) -> bool:
        """
        Delete a specific (flow, state) pair
        
        Returns:
            True if deletion successful
        """
        if not self.use_counters:
            # Without counters, can't safely delete - rely on timer
            return False
        
        indices = self._get_hash_indices(flow, state)
        
        for idx in indices:
            if self.cells[idx] > 0:
                self.cells[idx] -= 1
            # Don't mark as touched - want this to age out
        
        self.num_flows -= 1
        self.operations_count += 1
        return True
    
    def timer_tick(self) -> None:
        """
        Process timer phase boundary
        
        Resets untouched cells to 0 and clears all timer flags
        """
        if self.timer.tick():
            # Phase boundary - reset untouched cells
            for i in range(self.num_cells):
                if self.timer_flags[i] == 0:
                    # Cell was not touched - reset it
                    self.cells[i] = 0
            
            # Clear all timer flags for next phase
            self.timer_flags.fill(0)
    
    def get_false_positive_probability(self, n: int) -> float:
        """
        Calculate theoretical false positive probability
        
        Args:
            n: Number of flows
        
        Returns:
            False positive probability
        """
        m = self.num_cells
        k = self.num_hash_functions
        
        # f ≈ (1 - e^(-kn/m))^k
        import math
        return (1 - math.exp(-k * n / m)) ** k
    
    def get_statistics(self) -> dict:
        """Get ACSM statistics"""
        stats = super().get_statistics()
        stats.update({
            "type": "Direct Bloom Filter",
            "num_cells": self.num_cells,
            "num_hash_functions": self.num_hash_functions,
            "use_counters": self.use_counters,
            "num_flows": self.num_flows,
            "utilization": np.count_nonzero(self.cells) / self.num_cells,
            "avg_counter_value": np.mean(self.cells),
            "max_counter_value": np.max(self.cells)
        })
        return stats
