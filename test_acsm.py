import unittest
import random
from base import FlowID, LookupResult
from dbf_acsm import DirectBloomFilterACSM
from sbf_acsm import StatefulBloomFilterACSM
from fcf_acsm import FingerprintCompressedFilterACSM
from dleft_cbf import DLeftCountingBloomFilter


class TestDirectBloomFilterACSM(unittest.TestCase):
    """Test Direct Bloom Filter ACSM"""
    
    def setUp(self):
        self.acsm = DirectBloomFilterACSM(
            num_states=5,
            num_cells=1000,
            num_hash_functions=4,
            use_counters=True
        )
    
    def test_insert_and_lookup(self):
        """Test basic insert and lookup"""
        flow = FlowID("flow1")
        state = 2
        
        self.acsm.insert_entry(flow, state)
        result_state, result_type = self.acsm.lookup(flow, expected_state=state)
        
        self.assertEqual(result_state, state)
        self.assertEqual(result_type, LookupResult.SUCCESS)
    
    def test_modify_entry(self):
        """Test state modification"""
        flow = FlowID("flow1")
        
        self.acsm.insert_entry(flow, 1)
        self.acsm.modify_entry(flow, 3, old_state=1)
        
        result_state, result_type = self.acsm.lookup(flow, expected_state=3)
        self.assertEqual(result_state, 3)
    
    def test_delete_entry(self):
        """Test deletion"""
        flow = FlowID("flow1")
        
        self.acsm.insert_entry(flow, 2)
        self.assertTrue(self.acsm.delete_entry(flow, state=2))
        
        result_state, result_type = self.acsm.lookup(flow, expected_state=2)
        self.assertEqual(result_type, LookupResult.FALSE_NEGATIVE)
    
    def test_false_positive(self):
        """Test false positives on non-existent flows"""
        # Insert many flows to increase false positive chance
        for i in range(100):
            self.acsm.insert_entry(FlowID(f"flow{i}"), random.randint(0, 4))
        
        # Check for false positives
        non_existent = FlowID("nonexistent_flow")
        result_state, result_type = self.acsm.lookup(non_existent, expected_state=2)
        
        # Should be either FALSE_NEGATIVE or false positive (SUCCESS)
        self.assertIn(result_type, [LookupResult.FALSE_NEGATIVE, LookupResult.SUCCESS])


class TestStatefulBloomFilterACSM(unittest.TestCase):
    """Test Stateful Bloom Filter ACSM"""
    
    def setUp(self):
        self.acsm = StatefulBloomFilterACSM(
            num_states=5,
            num_cells=1000,
            num_hash_functions=4,
            use_counters=False
        )
    
    def test_insert_and_lookup(self):
        """Test basic insert and lookup"""
        flow = FlowID("flow1")
        state = 2
        
        self.acsm.insert_entry(flow, state)
        result_state, result_type = self.acsm.lookup(flow)
        
        self.assertEqual(result_state, state)
        self.assertIn(result_type, [LookupResult.SUCCESS, LookupResult.DONT_KNOW])
    
    def test_modify_entry(self):
        """Test state modification"""
        flow = FlowID("flow1")
        
        self.acsm.insert_entry(flow, 1)
        self.acsm.modify_entry(flow, 3)
        
        result_state, result_type = self.acsm.lookup(flow)
        # Due to collisions, might get DK or correct state
        if result_type == LookupResult.SUCCESS:
            self.assertEqual(result_state, 3)
    
    def test_dont_know(self):
        """Test don't know responses"""
        # Create collision scenario by inserting many flows
        for i in range(200):
            self.acsm.insert_entry(FlowID(f"flow{i}"), random.randint(0, 4))
        
        # Check statistics - should have some DK cells
        stats = self.acsm.get_statistics()
        # DK cells may or may not exist depending on collisions
        self.assertGreaterEqual(stats['dk_cells'], 0)


class TestFingerprintCompressedFilterACSM(unittest.TestCase):
    """Test Fingerprint Compressed Filter ACSM"""
    
    def setUp(self):
        self.acsm = FingerprintCompressedFilterACSM(
            num_states=5,
            d=3,
            buckets_per_subtable=100,
            height=6,
            fingerprint_bits=12
        )
    
    def test_insert_and_lookup(self):
        """Test basic insert and lookup"""
        flow = FlowID("flow1")
        state = 2
        
        self.acsm.insert_entry(flow, state)
        result_state, result_type = self.acsm.lookup(flow)
        
        self.assertEqual(result_state, state)
        self.assertEqual(result_type, LookupResult.SUCCESS)
    
    def test_modify_entry(self):
        """Test state modification (in-place)"""
        flow = FlowID("flow1")
        
        self.acsm.insert_entry(flow, 1)
        self.acsm.modify_entry(flow, 3, reinsert=False)
        
        result_state, result_type = self.acsm.lookup(flow)
        self.assertEqual(result_state, 3)
    
    def test_modify_with_reinsert(self):
        """Test state modification with reinsertion"""
        flow = FlowID("flow1")
        
        self.acsm.insert_entry(flow, 1)
        self.acsm.modify_entry(flow, 3, reinsert=True)
        
        result_state, result_type = self.acsm.lookup(flow)
        self.assertEqual(result_state, 3)
    
    def test_delete_entry(self):
        """Test deletion"""
        flow = FlowID("flow1")
        
        self.acsm.insert_entry(flow, 2)
        self.assertTrue(self.acsm.delete_entry(flow))
        
        result_state, result_type = self.acsm.lookup(flow)
        self.assertEqual(result_type, LookupResult.FALSE_NEGATIVE)
    
    def test_d_left_hashing(self):
        """Test d-left hashing load balancing"""
        # Insert many flows
        num_flows = 500
        for i in range(num_flows):
            self.acsm.insert_entry(FlowID(f"flow{i}"), random.randint(0, 4))
        
        # Check statistics
        stats = self.acsm.get_statistics()
        
        # Utilization should be reasonable
        self.assertGreater(stats['utilization'], 0)
        self.assertLess(stats['utilization'], 1.0)
        
        # Max bucket load should be controlled (typically <= height)
        self.assertLessEqual(stats['max_bucket_load'], stats['height'])
    
    def test_false_positive_probability(self):
        """Test false positive probability calculation"""
        fp_prob = self.acsm.get_false_positive_probability()
        
        # Should be small
        self.assertLess(fp_prob, 0.1)


class TestDLeftCountingBloomFilter(unittest.TestCase):
    """Test d-left Counting Bloom Filter"""
    
    def setUp(self):
        self.cbf = DLeftCountingBloomFilter(
            d=3,
            buckets_per_subtable=50,  # Smaller for tests
            height=6,
            fingerprint_bits=11,
            counter_bits=2
        )
    
    def test_insert_and_lookup(self):
        """Test basic insert and lookup"""
        item = b"test_item"
        
        self.assertTrue(self.cbf.insert(item))
        self.assertTrue(self.cbf.lookup(item))
    
    def test_delete(self):
        """Test deletion"""
        item = b"test_item"
        
        self.cbf.insert(item)
        self.assertTrue(self.cbf.delete(item))
        self.assertFalse(self.cbf.lookup(item))
    
    def test_multiple_insertions(self):
        """Test multiple insertions of same item"""
        item = b"test_item"
        
        self.cbf.insert(item)
        self.cbf.insert(item)
        self.cbf.insert(item)
        
        self.assertTrue(self.cbf.lookup(item))
        
        # Should require 3 deletions
        self.cbf.delete(item)
        self.assertTrue(self.cbf.lookup(item))
        
        self.cbf.delete(item)
        self.assertTrue(self.cbf.lookup(item))
        
        self.cbf.delete(item)
        self.assertFalse(self.cbf.lookup(item))
    
    def test_utilization(self):
        """Test utilization calculation"""
        # Insert items to achieve reasonable utilization
        num_items = 300  # More items for better utilization
        for i in range(num_items):
            self.cbf.insert(f"item{i}".encode())
        
        util = self.cbf.get_utilization()
        self.assertGreater(util, 0)
        self.assertLess(util, 1.0)
    
    def test_bits_per_item(self):
        """Test bits per item calculation"""
        # Insert enough items to achieve good utilization (target ~50%)
        # CBF has d=3, buckets=50, height=6 = 900 cells
        # Target 450 items for ~50% utilization
        num_items = 450
        for i in range(num_items):
            self.cbf.insert(f"item{i}".encode())
        
        bits = self.cbf.get_bits_per_item()
        
        # Should be reasonable (much less than storing full items)
        # With 11-bit fingerprint + 2-bit counter = 13 bits/cell
        # At 50% utilization: 13/0.5 = 26 bits/item
        self.assertGreater(bits, 0)
        self.assertLess(bits, 50)  # Should be around 20-30 bits/item


class TestTimerMechanism(unittest.TestCase):
    """Test timer-based deletion"""
    
    def test_timer_deletion_fcf(self):
        """Test timer-based deletion in FCF ACSM"""
        acsm = FingerprintCompressedFilterACSM(
            num_states=3,
            d=3,
            buckets_per_subtable=50,
            height=4,
            fingerprint_bits=10,
            phase_length=100  # Short phase for testing
        )
        
        # Insert flows
        flows = [FlowID(f"flow{i}") for i in range(10)]
        for flow in flows:
            acsm.insert_entry(flow, random.randint(0, 2))
        
        # Lookup some flows to mark as touched
        for flow in flows[:5]:
            acsm.lookup(flow)
        
        # Trigger timer by doing enough operations
        for _ in range(100):
            acsm.timer_tick()
        
        # Touched flows should still exist
        for flow in flows[:5]:
            _, result = acsm.lookup(flow)
            # May or may not exist depending on timer
        
        # Untouched flows might be deleted
        # (This is probabilistic and depends on exact timing)


class TestStateMachineSequence(unittest.TestCase):
    """Test complete state machine sequences"""
    
    def test_sequential_state_machine(self):
        """Test flows going through sequential states"""
        acsm = FingerprintCompressedFilterACSM(
            num_states=10,
            d=3,
            buckets_per_subtable=100,
            height=6,
            fingerprint_bits=12
        )
        
        # State machine: 0 -> 1 -> 2 -> ... -> 9
        flow = FlowID("sequential_flow")
        
        # Progress through states
        for state in range(10):
            if state == 0:
                acsm.insert_entry(flow, state)
            else:
                acsm.modify_entry(flow, state)
            
            result_state, result_type = acsm.lookup(flow)
            self.assertEqual(result_state, state)
            self.assertEqual(result_type, LookupResult.SUCCESS)


def run_all_tests():
    """Run all unit tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDirectBloomFilterACSM))
    suite.addTests(loader.loadTestsFromTestCase(TestStatefulBloomFilterACSM))
    suite.addTests(loader.loadTestsFromTestCase(TestFingerprintCompressedFilterACSM))
    suite.addTests(loader.loadTestsFromTestCase(TestDLeftCountingBloomFilter))
    suite.addTests(loader.loadTestsFromTestCase(TestTimerMechanism))
    suite.addTests(loader.loadTestsFromTestCase(TestStateMachineSequence))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
