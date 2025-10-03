from abc import ABC, abstractmethod
from typing import Optional, Tuple, List
from enum import Enum
import mmh3  # MurmurHash3 for better hash distribution


class LookupResult(Enum):
    """Possible outcomes of a state lookup operation"""
    SUCCESS = "success"           # State found successfully
    FALSE_POSITIVE = "false_positive"  # Non-extant flow appears to have state
    FALSE_NEGATIVE = "false_negative"  # Extant flow appears to have no state
    DONT_KNOW = "dont_know"       # Cannot determine state (unique to ACSMs)
    FALSE_STATE = "false_state"   # Wrong state returned for extant flow


class HashFunction:
    """Collection of hash functions for ACSM implementations"""
    
    @staticmethod
    def murmur_hash(data: bytes, seed: int, max_value: int) -> int:
        """
        MurmurHash3 - provides good distribution
        
        Args:
            data: Data to hash
            seed: Hash seed for different hash functions
            max_value: Maximum value to return (for array indexing)
        
        Returns:
            Hash value in range [0, max_value)
        """
        hash_val = mmh3.hash(data, seed=seed, signed=False)
        return hash_val % max_value
    
    @staticmethod
    def double_hash(data: bytes, i: int, max_value: int) -> int:
        """
        Double hashing: h(x,i) = (h1(x) + i*h2(x)) mod m
        
        Args:
            data: Data to hash
            i: Hash function index
            max_value: Maximum value to return
        
        Returns:
            Hash value in range [0, max_value)
        """
        h1 = mmh3.hash(data, seed=0, signed=False)
        h2 = mmh3.hash(data, seed=1, signed=False)
        # Ensure h2 is odd to avoid issues with modulo
        if h2 % 2 == 0:
            h2 += 1
        return (h1 + i * h2) % max_value
    
    @staticmethod
    def hash_family(data: bytes, num_hashes: int, max_value: int) -> List[int]:
        """
        Generate multiple hash values using different seeds
        
        Args:
            data: Data to hash
            num_hashes: Number of hash values to generate
            max_value: Maximum value for each hash
        
        Returns:
            List of hash values
        """
        return [HashFunction.murmur_hash(data, seed=i, max_value=max_value) 
                for i in range(num_hashes)]


class FlowID:
    """Represents a flow identifier (e.g., TCP 5-tuple)"""
    
    def __init__(self, flow_id: str):
        self.flow_id = flow_id
    
    def to_bytes(self) -> bytes:
        """Convert flow ID to bytes for hashing"""
        return self.flow_id.encode('utf-8')
    
    def __str__(self):
        return self.flow_id
    
    def __eq__(self, other):
        if isinstance(other, FlowID):
            return self.flow_id == other.flow_id
        return False
    
    def __hash__(self):
        return hash(self.flow_id)


class ACSM(ABC):
    """
    Abstract base class for Approximate Concurrent State Machines
    
    An ACSM tracks the state of multiple concurrent flows in a space-efficient manner,
    allowing for controlled approximation errors (false positives, false negatives, 
    or "don't know" responses).
    """
    
    def __init__(self, num_states: int):
        """
        Initialize ACSM
        
        Args:
            num_states: Number of possible states in the state machine
        """
        self.num_states = num_states
        self.operations_count = 0  # Track operations for timer
    
    @abstractmethod
    def insert_entry(self, flow: FlowID, state: int) -> None:
        """
        Insert a new flow with initial state
        
        Args:
            flow: Flow identifier
            state: Initial state value
        """
        pass
    
    @abstractmethod
    def modify_entry(self, flow: FlowID, new_state: int) -> None:
        """
        Modify the state of an existing flow
        
        Args:
            flow: Flow identifier
            new_state: New state value
        """
        pass
    
    @abstractmethod
    def lookup(self, flow: FlowID, expected_state: Optional[int] = None) -> Tuple[Optional[int], LookupResult]:
        """
        Lookup the current state of a flow
        
        Args:
            flow: Flow identifier
            expected_state: Optional expected state for faster lookup
        
        Returns:
            Tuple of (state value or None, lookup result type)
        """
        pass
    
    @abstractmethod
    def delete_entry(self, flow: FlowID) -> bool:
        """
        Delete a flow from the ACSM
        
        Args:
            flow: Flow identifier
        
        Returns:
            True if deletion successful, False otherwise
        """
        pass
    
    @abstractmethod
    def timer_tick(self) -> None:
        """
        Process timer events for aging/cleanup
        Called periodically to clean up stale entries
        """
        pass
    
    def get_statistics(self) -> dict:
        """
        Get statistics about the ACSM
        
        Returns:
            Dictionary with statistics
        """
        return {
            "operations_count": self.operations_count,
            "num_states": self.num_states
        }


class Timer:
    """
    Timer-based deletion mechanism for ACSMs
    
    Uses a single flag bit per cell and a global counter to track phases.
    Untouched cells are reset at phase boundaries.
    """
    
    def __init__(self, phase_length: int):
        """
        Initialize timer
        
        Args:
            phase_length: Number of operations before phase boundary
        """
        self.phase_length = phase_length
        self.current_phase = 0
        self.operations_in_phase = 0
    
    def tick(self) -> bool:
        """
        Increment operation counter
        
        Returns:
            True if phase boundary reached, False otherwise
        """
        self.operations_in_phase += 1
        if self.operations_in_phase >= self.phase_length:
            self.operations_in_phase = 0
            self.current_phase += 1
            return True
        return False
    
    def reset(self) -> None:
        """Reset timer to initial state"""
        self.current_phase = 0
        self.operations_in_phase = 0
