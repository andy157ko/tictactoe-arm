"""Lets the tests import the tictactoe package and synthetic.py without building the workspace."""

import os
import sys

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TEST_DIR)
sys.path.insert(0, os.path.dirname(TEST_DIR))
