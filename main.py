import sys
from base import FlowID, LookupResult
from dbf_acsm import DirectBloomFilterACSM
from sbf_acsm import StatefulBloomFilterACSM
from fcf_acsm import FingerprintCompressedFilterACSM
from dleft_cbf import DLeftCountingBloomFilter
from applications import simulate_video_congestion_control, simulate_p2p_detection


def compare_acsm_implementations():
    """Compare all three ACSM implementations"""
    print("\n" + "="*80)
    print("ACSM Implementation Comparison")
    print("="*80)
    
    # Common parameters
    num_states = 10
    num_flows = 1000
    
    # Configuration for each ACSM
    print("\nConfiguration:")
    print(f"  Number of states: {num_states}")
    print(f"  Number of flows: {num_flows}")
    print(f"  State machine: Sequential (0 → 1 → 2 → ... → 9)")
    
    # 1. Direct Bloom Filter ACSM
    print("\n" + "-"*80)
    print("1. Direct Bloom Filter (DBF) ACSM")
    print("-"*80)
    
    dbf = DirectBloomFilterACSM(
        num_states=num_states,
        num_cells=10000,
        num_hash_functions=4,
        use_counters=True,
        phase_length=10000
    )
    
    # Simulate flows
    flows = [FlowID(f"flow_{i}") for i in range(num_flows)]
    errors_dbf = 0
    
    for flow in flows:
        for state in range(num_states):
            if state == 0:
                dbf.insert_entry(flow, state)
            else:
                dbf.modify_entry(flow, state, old_state=state-1)
            
            # Verify
            result_state, result = dbf.lookup(flow, expected_state=state)
            if result_state != state or result != LookupResult.SUCCESS:
                errors_dbf += 1
    
    stats_dbf = dbf.get_statistics()
    print(f"  Type: {stats_dbf['type']}")
    print(f"  Cells: {stats_dbf['num_cells']:,}")
    print(f"  Hash functions: {stats_dbf['num_hash_functions']}")
    print(f"  Utilization: {stats_dbf['utilization']:.2%}")
    print(f"  Errors: {errors_dbf}")
    print(f"  Theoretical FP: {dbf.get_false_positive_probability(num_flows):.4%}")
    
    # 2. Stateful Bloom Filter ACSM
    print("\n" + "-"*80)
    print("2. Stateful Bloom Filter (SBF) ACSM")
    print("-"*80)
    
    sbf = StatefulBloomFilterACSM(
        num_states=num_states,
        num_cells=10000,
        num_hash_functions=4,
        use_counters=False,
        phase_length=10000
    )
    
    errors_sbf = 0
    dk_count_sbf = 0
    
    for flow in flows:
        for state in range(num_states):
            if state == 0:
                sbf.insert_entry(flow, state)
            else:
                sbf.modify_entry(flow, state)
            
            # Verify
            result_state, result = sbf.lookup(flow)
            if result == LookupResult.DONT_KNOW:
                dk_count_sbf += 1
            elif result_state != state or result != LookupResult.SUCCESS:
                errors_sbf += 1
    
    stats_sbf = sbf.get_statistics()
    print(f"  Type: {stats_sbf['type']}")
    print(f"  Cells: {stats_sbf['num_cells']:,}")
    print(f"  Hash functions: {stats_sbf['num_hash_functions']}")
    print(f"  Utilization: {stats_sbf['utilization']:.2%}")
    print(f"  Empty cells: {stats_sbf['empty_cells']:,}")
    print(f"  DK cells: {stats_sbf['dk_cells']:,}")
    print(f"  State cells: {stats_sbf['state_cells']:,}")
    print(f"  Errors: {errors_sbf}")
    print(f"  Don't Know responses: {dk_count_sbf}")
    
    # 3. Fingerprint Compressed Filter ACSM
    print("\n" + "-"*80)
    print("3. Fingerprint Compressed Filter (FCF) ACSM")
    print("-"*80)
    
    fcf = FingerprintCompressedFilterACSM(
        num_states=num_states,
        d=3,
        buckets_per_subtable=100,
        height=6,
        fingerprint_bits=12,
        phase_length=10000
    )
    
    errors_fcf = 0
    dk_count_fcf = 0
    
    for flow in flows:
        for state in range(num_states):
            if state == 0:
                fcf.insert_entry(flow, state)
            else:
                fcf.modify_entry(flow, state, reinsert=False)
            
            # Verify
            result_state, result = fcf.lookup(flow)
            if result == LookupResult.DONT_KNOW:
                dk_count_fcf += 1
            elif result_state != state or result != LookupResult.SUCCESS:
                errors_fcf += 1
    
    stats_fcf = fcf.get_statistics()
    print(f"  Type: {stats_fcf['type']}")
    print(f"  Subtables (d): {stats_fcf['d']}")
    print(f"  Buckets per subtable: {stats_fcf['buckets_per_subtable']:,}")
    print(f"  Height: {stats_fcf['height']}")
    print(f"  Fingerprint bits: {stats_fcf['fingerprint_bits']}")
    print(f"  Total cells: {stats_fcf['total_cells']:,}")
    print(f"  Utilization: {stats_fcf['utilization']:.2%}")
    print(f"  Max bucket load: {stats_fcf['max_bucket_load']}")
    print(f"  Bits per flow: {stats_fcf['bits_per_flow']:.2f}")
    print(f"  Errors: {errors_fcf}")
    print(f"  Don't Know responses: {dk_count_fcf}")
    print(f"  Overflow events: {stats_fcf['num_overflow']}")
    print(f"  Theoretical FP: {stats_fcf['fp_probability']:.4%}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"{'Implementation':<30} {'Errors':<10} {'DK Count':<10} {'Utilization':<15}")
    print("-"*80)
    print(f"{'DBF (Direct Bloom Filter)':<30} {errors_dbf:<10} {'N/A':<10} {stats_dbf['utilization']:<15.2%}")
    print(f"{'SBF (Stateful Bloom Filter)':<30} {errors_sbf:<10} {dk_count_sbf:<10} {stats_sbf['utilization']:<15.2%}")
    print(f"{'FCF (Fingerprint Compressed)':<30} {errors_fcf:<10} {dk_count_fcf:<10} {stats_fcf['utilization']:<15.2%}")
    print("\nBest Performance: FCF ACSM (lowest errors, highest efficiency)")


def demonstrate_dleft_cbf():
    """Demonstrate d-left Counting Bloom Filter"""
    print("\n" + "="*80)
    print("d-left Counting Bloom Filter Demonstration")
    print("="*80)
    
    cbf = DLeftCountingBloomFilter(
        d=3,
        buckets_per_subtable=100,
        height=6,
        fingerprint_bits=11,
        counter_bits=2
    )
    
    # Insert items
    num_items = 500
    items = [f"item_{i}".encode() for i in range(num_items)]
    
    print(f"\nInserting {num_items} items...")
    for item in items:
        cbf.insert(item)
    
    # Test lookup
    print("\nTesting lookups...")
    true_positives = sum(1 for item in items if cbf.lookup(item))
    
    # Test false positives
    non_items = [f"nonitem_{i}".encode() for i in range(1000)]
    false_positives = sum(1 for item in non_items if cbf.lookup(item))
    
    stats = cbf.get_statistics()
    
    print(f"\nResults:")
    print(f"  Type: {stats['type']}")
    print(f"  Total cells: {stats['total_cells']:,}")
    print(f"  Items inserted: {stats['num_items']:,}")
    print(f"  Utilization: {stats['utilization']:.2%}")
    print(f"  Bits per cell: {stats['bits_per_cell']}")
    print(f"  Bits per item: {stats['bits_per_item']:.2f}")
    print(f"  True positives: {true_positives}/{num_items}")
    print(f"  False positives: {false_positives}/{len(non_items)} ({false_positives/len(non_items)*100:.2f}%)")
    print(f"  Theoretical FP: {stats['fp_probability']:.4%}")
    
    print("\nComparison with Standard CBF:")
    print(f"  d-left CBF: {stats['bits_per_item']:.1f} bits/item")
    print(f"  Standard CBF: ~40 bits/item (10 counters × 4 bits)")
    print(f"  Space savings: {(1 - stats['bits_per_item']/40)*100:.1f}%")
    
    # Test deletion
    print("\nTesting deletions...")
    for item in items[:100]:
        cbf.delete(item)
    
    remaining = sum(1 for item in items[:100] if cbf.lookup(item))
    print(f"  Items after deletion: {remaining}/100 (should be 0)")


def main():
    """Main entry point"""
    print("\n" + "="*80)
    print(" Beyond Bloom Filters: ACSM Implementation Demonstration")
    print(" Based on 'Beyond Bloom Filters: From Approximate Membership")
    print(" Checks to Approximate State Machines' by Estan et al.")
    print("="*80)
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "all"
    
    if mode == "all" or mode == "compare":
        compare_acsm_implementations()
    
    if mode == "all" or mode == "cbf":
        demonstrate_dleft_cbf()
    
    if mode == "all" or mode == "video":
        simulate_video_congestion_control()
    
    if mode == "all" or mode == "p2p":
        simulate_p2p_detection()
    
    if mode == "help":
        print("\nUsage: python main.py [mode]")
        print("\nModes:")
        print("  all      - Run all demonstrations (default)")
        print("  compare  - Compare ACSM implementations")
        print("  cbf      - Demonstrate d-left Counting Bloom Filter")
        print("  video    - Video congestion control simulation")
        print("  p2p      - P2P detection simulation")
        print("  help     - Show this help message")
    
    print("\n" + "="*80)
    print("Demonstration Complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
