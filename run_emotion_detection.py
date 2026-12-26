#!/usr/bin/env python
import os
import sys

# Set environment variables FIRST, before any other imports
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Now import emotion_detection
import emotion_detection
emotion_detection.main()
