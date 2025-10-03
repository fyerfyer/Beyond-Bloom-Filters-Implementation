from typing import Optional, Tuple
import numpy as np
import hashlib


class DLeftCountingBloomFilter:
    """
    d-left Counting Bloom Filter
    
    Uses d-left hashing with fingerprints to implement a counting Bloom filter.
    Key innovation: Uses permutations to ensure each item has at most one
    fingerprint in the entire table.
    """
    
    def __init__(self, d: int = 3, buckets_per_subtable: int = 1000,
                 height: int = 6, fingerprint_bits: int = 11, counter_bits: int = 2):
        """
        Initialize d-left CBF
        
        Args:
            d: Number of subtables (choices)
            buckets_per_subtable: Number of buckets per subtable
            height: Maximum items per bucket
            fingerprint_bits: Bits for fingerprint
            counter_bits: Bits for counter (2 is usually sufficient)
        
        Example from paper:
            d=3, h=6, b=n/12, f=11, counter=2
            Total: 13 bits per cell, utilization=2/3 → 19.5 bits/item
            FP probability ≈ 0.59%
        """
        self.d = d
        self.buckets_per_subtable = buckets_per_subtable
        self.height = height
        self.fingerprint_bits = fingerprint_bits
        self.counter_bits = counter_bits
        
        self.fingerprint_mask = (1 << fingerprint_bits) - 1
        self.counter_mask = (1 << counter_bits) - 1
        
        # Total space calculation
        self.total_cells = d * buckets_per_subtable * height
        
        # Each cell: fingerprint + counter
        self.table = np.zeros(
            (d, buckets_per_subtable, height),
            dtype=[
                ('fingerprint', np.uint32),
                ('counter', np.uint8)
            ]
        )
        
        # Statistics
        self.num_items = 0
    
    def _hash_item(self, item: bytes) -> bytes:
        """
        Hash item to f+z bits where f=fingerprint_bits, z=log2(buckets)
        
        Args:
            item: Item to hash
        
        Returns:
            Hash bytes (sufficient for fingerprint + bucket index)
        """
        # Use SHA256 to get (f+z) bits
        return hashlib.sha256(item).digest()
    
    def _permute(self, hash_bytes: bytes, subtable: int) -> Tuple[int, int]:
        """
        Apply permutation for subtable to get fingerprint and bucket index
        
        Args:
            hash_bytes: Original hash of item
            subtable: Subtable index
        
        Returns:
            (fingerprint, bucket_index) tuple
        """
        # Simple permutation: XOR with subtable-specific constant and rotate
        # In practice, would use more sophisticated permutation
        
        # Convert to integer
        hash_int = int.from_bytes(hash_bytes[:8], byteorder='big')
        
        # Apply subtable-specific permutation (simple XOR + rotate)
        permuted = hash_int ^ (subtable * 0x123456789ABCDEF)
        permuted = ((permuted << subtable) | (permuted >> (64 - subtable))) & ((1 << 64) - 1)
        
        # Extract fingerprint (f bits) and bucket index (z bits)
        z = (self.buckets_per_subtable - 1).bit_length()
        fingerprint = permuted & self.fingerprint_mask
        bucket_index = (permuted >> self.fingerprint_bits) % self.buckets_per_subtable
        
        return fingerprint, bucket_index
    
    def _find_item(self, item: bytes) -> Optional[Tuple[int, int, int]]:
        """
        Find item in the table
        
        Args:
            item: Item to find
        
        Returns:
            (subtable, bucket, slot) if found, None otherwise
        """
        hash_bytes = self._hash_item(item)
        
        for i in range(self.d):
            fingerprint, bucket = self._permute(hash_bytes, i)
            
            # Search bucket for matching fingerprint
            for slot in range(self.height):
                if (self.table[i, bucket, slot]['fingerprint'] == fingerprint and
                    self.table[i, bucket, slot]['counter'] > 0):
                    return (i, bucket, slot)
        
        return None
    
    def _get_least_loaded_bucket(self, item: bytes) -> Tuple[int, int]:
        """
        Find least loaded bucket among d choices (ties to left)
        
        Args:
            item: Item to insert
        
        Returns:
            (subtable, bucket) of least loaded bucket
        """
        hash_bytes = self._hash_item(item)
        
        min_load = self.height + 1
        best_subtable = 0
        best_bucket = 0
        
        for i in range(self.d):
            fingerprint, bucket = self._permute(hash_bytes, i)
            
            # Count non-zero counters in bucket
            load = np.sum(self.table[i, bucket]['counter'] > 0)
            
            if load < min_load:
                min_load = load
                best_subtable = i
                best_bucket = bucket
        
        return best_subtable, best_bucket
    
    def insert(self, item: bytes) -> bool:
        """
        Insert an item into the filter
        
        If fingerprint already exists, increment counter.
        Otherwise, insert in least loaded bucket.
        
        Args:
            item: Item to insert
        
        Returns:
            True if successful, False if overflow
        """
        hash_bytes = self._hash_item(item)
        
        # First check if fingerprint already exists in any subtable
        for i in range(self.d):
            fingerprint, bucket = self._permute(hash_bytes, i)
            
            for slot in range(self.height):
                cell = self.table[i, bucket, slot]
                if cell['fingerprint'] == fingerprint and cell['counter'] > 0:
                    # Fingerprint exists - increment counter
                    if cell['counter'] < self.counter_mask:
                        self.table[i, bucket, slot]['counter'] += 1
                    self.num_items += 1
                    return True
        
        # Fingerprint doesn't exist - insert in least loaded bucket
        subtable, bucket = self._get_least_loaded_bucket(item)
        fingerprint, _ = self._permute(hash_bytes, subtable)
        
        # Find empty slot in bucket
        for slot in range(self.height):
            if self.table[subtable, bucket, slot]['counter'] == 0:
                # Empty slot - insert here
                self.table[subtable, bucket, slot]['fingerprint'] = fingerprint
                self.table[subtable, bucket, slot]['counter'] = 1
                self.num_items += 1
                return True
        
        # Bucket overflow
        return False
    
    def delete(self, item: bytes) -> bool:
        """
        Delete an item from the filter
        
        Decrements counter or removes fingerprint if counter reaches 0.
        
        Args:
            item: Item to delete
        
        Returns:
            True if successful, False if item not found
        """
        location = self._find_item(item)
        
        if location is None:
            return False
        
        i, bucket, slot = location
        
        # Decrement counter
        if self.table[i, bucket, slot]['counter'] > 0:
            self.table[i, bucket, slot]['counter'] -= 1
            
            # If counter reaches 0, can optionally clear fingerprint
            # (but not necessary - counter=0 means empty)
            
            self.num_items -= 1
            return True
        
        return False
    
    def lookup(self, item: bytes) -> bool:
        """
        Check if item is in the filter
        
        Args:
            item: Item to check
        
        Returns:
            True if item appears to be in filter (may have false positives)
        """
        return self._find_item(item) is not None
    
    def get_false_positive_probability(self, n: int) -> float:
        """
        Calculate false positive probability
        
        Args:
            n: Number of items
        
        Returns:
            False positive probability
        """
        # FP occurs when fingerprint matches by chance
        # With z bits for bucket index, probability is n * 2^(-f-z)
        # where f is fingerprint bits and z is bucket index bits
        z = (self.buckets_per_subtable - 1).bit_length()
        total_bits = self.fingerprint_bits + z
        return n * (2 ** (-total_bits))
    
    def get_utilization(self) -> float:
        """
        Calculate table utilization
        
        Returns:
            Fraction of cells with non-zero counter
        """
        occupied = np.sum(self.table['counter'] > 0)
        return occupied / self.total_cells
    
    def get_bits_per_item(self) -> float:
        """
        Calculate average bits per item
        
        Returns:
            Bits per item based on utilization
        """
        utilization = self.get_utilization()
        if utilization == 0:
            return 0
        
        bits_per_cell = self.fingerprint_bits + self.counter_bits
        return bits_per_cell / utilization
    
    def get_statistics(self) -> dict:
        """Get filter statistics"""
        utilization = self.get_utilization()
        
        return {
            "type": "d-left Counting Bloom Filter",
            "d": self.d,
            "buckets_per_subtable": self.buckets_per_subtable,
            "height": self.height,
            "fingerprint_bits": self.fingerprint_bits,
            "counter_bits": self.counter_bits,
            "total_cells": self.total_cells,
            "num_items": self.num_items,
            "utilization": utilization,
            "bits_per_cell": self.fingerprint_bits + self.counter_bits,
            "bits_per_item": self.get_bits_per_item(),
            "fp_probability": self.get_false_positive_probability(self.num_items) if self.num_items > 0 else 0
        }


def compare_with_standard_cbf():
    """
    Compare d-left CBF with standard counting Bloom filter
    
    From the paper:
    - d-left CBF: d=3, h=6, b=n/12, f=11, counter=2
      Total: 13 bits/cell, util=2/3 → 19.5 bits/item, FP≈0.59%
    
    - Standard CBF: 10 counters/item, 4 bits/counter
      Total: 40 bits/item, FP≈0.82%
    """
    print("Comparison: d-left CBF vs Standard Counting Bloom Filter")
    print("=" * 60)
    
    # d-left CBF configuration
    print("\nd-left CBF Configuration:")
    print("  d=3, height=6, fingerprint=11 bits, counter=2 bits")
    print("  Utilization ≈ 2/3")
    print("  Bits per cell: 13")
    print("  Bits per item: 19.5")
    print("  False positive rate: ~0.59%")
    
    # Standard CBF configuration
    print("\nStandard CBF Configuration:")
    print("  10 hash functions, 4-bit counters")
    print("  Bits per item: 40")
    print("  False positive rate: ~0.82%")
    
    print("\nSpace Savings: {:.1f}%".format((1 - 19.5/40) * 100))
    print("=" * 60)


if __name__ == "__main__":
    compare_with_standard_cbf()
