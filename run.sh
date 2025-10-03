#!/bin/bash
echo "=========================================="
echo "Beyond Bloom Filters: ACSM Implementation"
echo "=========================================="
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

echo "Python version:"
python3 --version
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -q numpy mmh3 || {
    echo "Error: Failed to install dependencies"
    exit 1
}
echo "✓ Dependencies installed"
echo ""

# Show menu
echo "Select what to run:"
echo "  1) Run all demonstrations"
echo "  2) Compare ACSM implementations"
echo "  3) d-left Counting Bloom Filter demo"
echo "  4) Video congestion control simulation"
echo "  5) P2P traffic detection simulation"
echo "  6) Run unit tests"
echo "  7) Show help"
echo ""

read -p "Enter choice [1-7]: " choice

case $choice in
    1)
        echo ""
        echo "Running all demonstrations..."
        python3 main.py all
        ;;
    2)
        echo ""
        echo "Comparing ACSM implementations..."
        python3 main.py compare
        ;;
    3)
        echo ""
        echo "d-left CBF demonstration..."
        python3 main.py cbf
        ;;
    4)
        echo ""
        echo "Video congestion control simulation..."
        python3 main.py video
        ;;
    5)
        echo ""
        echo "P2P detection simulation..."
        python3 main.py p2p
        ;;
    6)
        echo ""
        echo "Running unit tests..."
        python3 test_acsm.py
        ;;
    7)
        echo ""
        python3 main.py help
        ;;
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "Done!"
echo "=========================================="
