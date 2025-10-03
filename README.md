# Beyond Bloom Filters: ACSM Implementation

A complete Python implementation of **Approximate Concurrent State Machines (ACSMs)** based on the research paper "Beyond Bloom Filters: From Approximate Membership Checks to Approximate State Machines."

## 📚 Overview

This project implements three ACSM variants and a novel counting Bloom filter for tracking the state of large numbers of concurrent flows with minimal memory usage:

1. **Direct Bloom Filter (DBF) ACSM** - Stores (flow-id, state) pairs in a counting Bloom filter
2. **Stateful Bloom Filter (SBF) ACSM** - Stores state values directly in cells with "don't know" support
3. **Fingerprint Compressed Filter (FCF) ACSM** - Uses d-left hashing with fingerprints (best performance)
4. **d-left Counting Bloom Filter** - Space-efficient alternative to standard counting Bloom filters

## 🚀 Quick Start

### Install Dependencies
```bash
cd beyond-bloom-filters
pip install -r requirements.txt
```

### Run the Demo

```bash
# Option A: Use the helper script (Linux/Mac)
./run.sh

# Option B: Run directly
python main.py
```

### Available Demonstrations

```bash
# Compare all ACSM implementations
python main.py compare

# d-left CBF demonstration
python main.py cbf

# Video congestion control
python main.py video

# P2P traffic detection  
python main.py p2p

# Show help
python main.py help
```

### Basic Usage

```python
from base import FlowID
from fcf_acsm import FingerprintCompressedFilterACSM

# Create ACSM for video state machine (3 states: I, P, B frames)
acsm = FingerprintCompressedFilterACSM(
    num_states=3,
    d=3,                          # 3 subtables
    buckets_per_subtable=83333,   # For 1M flows: 1M/12
    height=6,                     # 6 flows per bucket
    fingerprint_bits=12,          # 12-bit fingerprints
    phase_length=100000           # Timer phase
)

# Insert a flow
flow = FlowID("192.168.1.1:1234->10.0.0.1:80")
acsm.insert_entry(flow, state=0)  # I-frame

# Lookup state
state, result = acsm.lookup(flow)
print(f"Flow state: {state}")

# Modify state
acsm.modify_entry(flow, new_state=1)  # P-frame

# Delete flow
acsm.delete_entry(flow)

# Get statistics
stats = acsm.get_statistics()
print(f"Utilization: {stats['utilization']:.2%}")
print(f"Bits per flow: {stats['bits_per_flow']:.2f}")
```

## 🏗️ Architecture

### Core Components

#### 1. Base Classes (`base.py`)
- `ACSM`: Abstract base class for all ACSM implementations
- `FlowID`: Flow identifier representation
- `HashFunction`: Collection of hash functions (MurmurHash3, double hashing)
- `Timer`: Timer-based deletion mechanism
- `LookupResult`: Enum for lookup results (SUCCESS, FALSE_POSITIVE, FALSE_NEGATIVE, DONT_KNOW)

#### 2. ACSM Implementations

**Direct Bloom Filter (`dbf_acsm.py`)**
```python
from dbf_acsm import DirectBloomFilterACSM

acsm = DirectBloomFilterACSM(
    num_states=10,
    num_cells=10000,
    num_hash_functions=4,
    use_counters=True
)
```

**Stateful Bloom Filter (`sbf_acsm.py`)**
```python
from sbf_acsm import StatefulBloomFilterACSM

acsm = StatefulBloomFilterACSM(
    num_states=10,
    num_cells=10000,
    num_hash_functions=4,
    use_counters=False  # Use timers instead
)
```

**Fingerprint Compressed Filter (`fcf_acsm.py`)**
```python
from fcf_acsm import FingerprintCompressedFilterACSM

acsm = FingerprintCompressedFilterACSM(
    num_states=10,
    d=3,
    buckets_per_subtable=1000,
    height=6,
    fingerprint_bits=12
)
```

#### 3. d-left Counting Bloom Filter (`dleft_cbf.py`)

Space-efficient alternative to standard counting Bloom filters:

```python
from dleft_cbf import DLeftCountingBloomFilter

cbf = DLeftCountingBloomFilter(
    d=3,
    buckets_per_subtable=1000,
    height=6,
    fingerprint_bits=11,
    counter_bits=2
)

# Insert/delete/lookup
cbf.insert(b"item1")
cbf.lookup(b"item1")  # True
cbf.delete(b"item1")
```

**Comparison with Standard CBF:**
- d-left CBF: 19.5 bits/item, FP ≈ 0.59%
- Standard CBF: 40 bits/item, FP ≈ 0.82%
- **Space savings: 51%**

## 📱 Applications

### 1. Video Congestion Control (`applications.py`)

Active Queue Management for MPEG video streams:

```python
from applications import VideoCongestionController

controller = VideoCongestionController(
    use_acsm=True,
    num_flows=1000000
)

# Process packets with discriminating drop policy
controller.process_packet(flow, frame_type=I_FRAME, is_congested=True)

# Get statistics
stats = controller.get_statistics()
print(f"Drop rate: {stats['drop_rate']:.2%}")
print(f"Memory savings: 4x")
```

**Benefits:**
- Drops B-frames before P-frames before I-frames during congestion
- 4x memory reduction vs. full-state
- < 0.01% error rate
- Works without packet marking or format changes

### 2. P2P Traffic Detection

Real-time identification of P2P traffic:

```python
from applications import P2PTrafficDetector

detector = P2PTrafficDetector(num_flows=100000)

# Analyze flow
indicators = {
    'multi_connection': True,
    'suspicious_port': True,
    'long_duration': True,
    'high_upload': True
}

p2p_level = detector.analyze_flow(flow, indicators)

# Check if P2P
is_p2p, confidence = detector.is_p2p(flow, threshold=2)
```

**Use Cases:**
- Traffic shaping
- Network monitoring
- QoS policy enforcement

## 🧪 Testing

Run comprehensive unit tests:

```bash
python test_acsm.py
```

Tests cover:
- Basic operations (insert, lookup, modify, delete)
- Error scenarios (false positives, false negatives, don't know)
- Timer mechanisms
- d-left hashing load balancing
- State machine sequences
- All three ACSM variants

## 📈 Theoretical Analysis

### False Positive Probability

**DBF/SBF ACSM:**
The false positive probability *f* is approximately 
$$ 
f \approx (1 - e^{-kn/m})^k 
$$.

- The optimal number of hash functions is $$ k = \frac{m}{n} \ln 2 $$.
- This minimizes the probability to $$ f \approx (0.6)^{m/n} $$.

**FCF ACSM:**

The false positive probability is bounded by 
$$ 
f \le d \times h \times 2^{-f_{bits}} 
$$
, where *f_bits* is the number of fingerprint bits. This is significantly lower than a standard Bloom filter for the same space.

### Don't Know Probability (SBF)

For a flow with state *i* among *n* total flows, where *n_i* flows have state *i*:

$$ 
P(DK) \approx (1 - e^{-k(n-n_i)/m})^k 
$$

### Utilization and Overflow (FCF with d-left)

For a configuration with *d=3* subtables, a bucket height of *h=6*, and *n* flows, setting the number of buckets to 

$$ 
b = n/12 
$$ 

yields a utilization of 

$$ 
u = 2/3 \approx 67\% 
$$.

The probability of a bucket overflowing is extremely low: 

$$ 
P(\text{overflow}) \approx 5.6 \times 10^{-31} 
$$.

## 📚 References

1. **Original Paper**: "Beyond Bloom Filters: From Approximate Membership Checks to Approximate State Machines" by Estan et al.

2. **Bloom Filters**: Bloom, B. H. (1970). "Space/time trade-offs in hash coding with allowable errors"

3. **d-left Hashing**: Vöcking, B. (2003). "How asymmetry helps load balancing"

4. **Bloomier Filters**: Chazelle et al. (2004). "The Bloomier filter"

