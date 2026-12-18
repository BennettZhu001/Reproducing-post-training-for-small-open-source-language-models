import os
import sys

# Make the build directory importable as the root (rewards/, analysis/, scripts/ ...).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
