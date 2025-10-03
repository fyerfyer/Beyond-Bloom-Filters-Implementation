from typing import Optional, Tuple, List
import numpy as np
from base import ACSM, FlowID, LookupResult, HashFunction, Timer

CELL_EMPTY = 255      # Empty cell (no flow)
CELL_DONT_KNOW = 254  # Multiple flows with different states (collision)


class StatefulBloomFilterACSM(ACSM):
    """
    Stateful Bloom Filter ACSM
    
    Cells store state values directly. When flows with different states
    collide at a cell, the cell is marked as "don't know" (DK).
    """
    
    def __init__(self, num_states: int, num_cells: int, num_hash_functions: int,
                 use_counters: bool = False, phase_length: int = 10000):
        """
        Initialize SBF ACSM
        
        Args:
            num_states: Number of possible states (must be <= 253)
            num_cells: Number of cells in the filter
            num_hash_functions: Number of hash functions
            use_counters: If True, maintain counters (default False, use timers)
            phase_length: Operations before timer phase boundary
        """
        super().__init__(num_states)
        
        if num_states > 253:
            raise ValueError("SBF ACSM supports maximum 253 states (due to special values)")
        
        self.num_cells = num_cells
        self.num_hash_functions = num_hash_functions
        self.use_counters = use_counters
        
        # Cell values: 0 to num_states-1 for states, CELL_EMPTY, CELL_DONT_KNOW
        self.cells = np.full(num_cells, CELL_EMPTY, dtype=np.uint8)
        
        # Counters (optional)
        if use_counters:
            self.counters = np.zeros(num_cells, dtype=np.uint8)
            self.max_counter = 15
        else:
            self.counters = None
        
        # Timer flags for each cell
        self.timer_flags = np.zeros(num_cells, dtype=np.uint8)
        self.timer = Timer(phase_length)
        
        # Statistics
        self.num_flows = 0
        self.dk_cells = 0
    
    def _get_hash_indices(self, flow: FlowID) -> List[int]:
        """
        Get hash indices for a flow
        
        Args:
            flow: Flow identifier
        
        Returns:
            List of hash indices
        """
        return HashFunction.hash_family(flow.to_bytes(), self.num_hash_functions, self.num_cells)
    
    def insert_entry(self, flow: FlowID, state: int) -> None:
        """
        Insert a new flow with initial state
        
        Rules:
        - If cell is empty (count 0): write state, set count to 1
        - If cell is DK: increment count
        - If cell state equals flow state: increment count
        - If cell state differs from flow state: increment count, change to DK
        """
        if state < 0 or state >= self.num_states:
            raise ValueError(f"Invalid state: {state}")
        
        indices = self._get_hash_indices(flow)
        
        for idx in indices:
            current_value = self.cells[idx]
            
            if current_value == CELL_EMPTY:
                # Empty cell - write state
                self.cells[idx] = state
                if self.use_counters:
                    self.counters[idx] = 1
            elif current_value == CELL_DONT_KNOW:
                # Already DK - just increment counter
                if self.use_counters and self.counters[idx] < self.max_counter:
                    self.counters[idx] += 1
            elif current_value == state:
                # Same state - increment counter
                if self.use_counters and self.counters[idx] < self.max_counter:
                    self.counters[idx] += 1
            else:
                # Different state - create collision (DK)
                self.cells[idx] = CELL_DONT_KNOW
                if self.use_counters and self.counters[idx] < self.max_counter:
                    self.counters[idx] += 1
                self.dk_cells += 1
            
            # Mark as touched
            self.timer_flags[idx] = 1
        
        self.num_flows += 1
        self.operations_count += 1
    
    def modify_entry(self, flow: FlowID, new_state: int) -> None:
        """
        Modify flow state
        
        Rules:
        - If cell is DK: leave it
        - If current count is 1: change the cell value
        - If current count > 1: change to DK
        """
        if new_state < 0 or new_state >= self.num_states:
            raise ValueError(f"Invalid state: {new_state}")
        
        indices = self._get_hash_indices(flow)
        
        for idx in indices:
            current_value = self.cells[idx]
            
            if current_value == CELL_DONT_KNOW:
                # Already DK - leave it
                pass
            elif self.use_counters and self.counters[idx] == 1:
                # Single flow in this cell - safe to change
                self.cells[idx] = new_state
            elif self.use_counters and self.counters[idx] > 1:
                # Multiple flows - must mark as DK
                self.cells[idx] = CELL_DONT_KNOW
                self.dk_cells += 1
            elif not self.use_counters:
                # Without counters, can't determine count - mark as DK to be safe
                if current_value != CELL_EMPTY:
                    self.cells[idx] = CELL_DONT_KNOW
                    self.dk_cells += 1
            
            # Mark as touched
            self.timer_flags[idx] = 1
        
        self.operations_count += 1
    
    def lookup(self, flow: FlowID, expected_state: Optional[int] = None) -> Tuple[Optional[int], LookupResult]:
        """
        Lookup flow state
        
        Rules:
        - If all cells are DK: return DK
        - If all cells have value i or DK (and at least one has i): return i
        - If there is more than one non-DK value: item not in set (false positive or error)
        
        Args:
            flow: Flow identifier
            expected_state: Ignored for SBF (can determine state from cells)
        
        Returns:
            (state, result_type)
        """
        indices = self._get_hash_indices(flow)
        
        # Mark cells as touched
        for idx in indices:
            self.timer_flags[idx] = 1
        
        # Collect cell values
        values = [self.cells[idx] for idx in indices]
        
        # Filter out DK and EMPTY values, keep actual states
        state_values = [v for v in values if v != CELL_DONT_KNOW and v != CELL_EMPTY]
        
        # Check for DK values
        has_dk = CELL_DONT_KNOW in values
        has_empty = CELL_EMPTY in values
        
        self.operations_count += 1
        
        # All cells are DK or empty
        if len(state_values) == 0:
            if has_dk:
                return None, LookupResult.DONT_KNOW
            else:
                return None, LookupResult.FALSE_NEGATIVE
        
        # Check if all non-DK values are the same
        unique_states = set(state_values)
        
        if len(unique_states) == 1:
            # All non-DK cells agree on state
            state = state_values[0]
            return state, LookupResult.SUCCESS
        else:
            # Multiple different states - shouldn't happen for valid flow
            # This indicates the item is not in the set (false positive)
            return None, LookupResult.FALSE_POSITIVE
    
    def delete_entry(self, flow: FlowID) -> bool:
        """
        Delete a flow entry
        
        Rules:
        - If count is 1: reset cell to empty
        - If count >= 1: decrement count, leave value/DK as is
        
        Without counters, relies on timer for deletion.
        
        Returns:
            True if deletion successful
        """
        if not self.use_counters:
            # Without counters, rely on timer-based deletion
            return False
        
        indices = self._get_hash_indices(flow)
        
        for idx in indices:
            if self.counters[idx] == 1:
                # Last flow using this cell - reset to empty
                self.cells[idx] = CELL_EMPTY
                self.counters[idx] = 0
            elif self.counters[idx] > 1:
                # Multiple flows - decrement counter
                self.counters[idx] -= 1
            # Don't mark as touched - want this to age out
        
        self.num_flows -= 1
        self.operations_count += 1
        return True
    
    def timer_tick(self) -> None:
        """
        Process timer phase boundary
        
        Resets untouched cells to empty and clears timer flags.
        This handles deletion when not using counters.
        """
        if self.timer.tick():
            # Phase boundary - reset untouched cells
            for i in range(self.num_cells):
                if self.timer_flags[i] == 0:
                    # Cell was not touched - reset it
                    if self.cells[i] == CELL_DONT_KNOW:
                        self.dk_cells -= 1
                    self.cells[i] = CELL_EMPTY
                    if self.use_counters:
                        self.counters[i] = 0
            
            # Clear all timer flags for next phase
            self.timer_flags.fill(0)
    
    def get_dk_probability(self, n: int, ni: int) -> float:
        """
        Calculate probability that a flow with state i yields DK
        
        Args:
            n: Total number of flows
            ni: Number of flows with state i
        
        Returns:
            Probability of DK result
        """
        import math
        m = self.num_cells
        k = self.num_hash_functions
        
        # Probability each cell is hashed to by flow with different state
        # ≈ (1 - e^(-k(n-ni)/m))^k
        return (1 - math.exp(-k * (n - ni) / m)) ** k
    
    def get_statistics(self) -> dict:
        """Get ACSM statistics"""
        stats = super().get_statistics()
        
        # Count cell types
        empty_cells = np.count_nonzero(self.cells == CELL_EMPTY)
        dk_cells = np.count_nonzero(self.cells == CELL_DONT_KNOW)
        state_cells = self.num_cells - empty_cells - dk_cells
        
        stats.update({
            "type": "Stateful Bloom Filter",
            "num_cells": self.num_cells,
            "num_hash_functions": self.num_hash_functions,
            "use_counters": self.use_counters,
            "num_flows": self.num_flows,
            "empty_cells": empty_cells,
            "dk_cells": dk_cells,
            "state_cells": state_cells,
            "utilization": (state_cells + dk_cells) / self.num_cells,
        })
        
        if self.use_counters:
            stats["avg_counter_value"] = np.mean(self.counters)
            stats["max_counter_value"] = np.max(self.counters)
        
        return stats
