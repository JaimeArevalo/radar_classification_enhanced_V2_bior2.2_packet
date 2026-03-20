#!/usr/bin/env python3
"""
Test script to verify bior2.2 wavelet implementation
"""

import numpy as np
import pywt
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_bior2_2_wavelet():
    """Test the bior2.2 wavelet implementation"""
    
    # Create a test signal
    t = np.linspace(0, 1, 1024)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    
    logger.info("Testing bior2.2 wavelet implementation...")
    logger.info(f"Test signal shape: {test_signal.shape}")
    
    # Normalize signal (same as in data_loader.py)
    signal = (test_signal - np.mean(test_signal)) / (np.std(test_signal) + 1e-8)
    
    # Apply bior2.2 wavelet transform (level 3)
    coeffs = pywt.wavedec(signal.squeeze(), 'bior2.2', level=3)
    
    # Concatenate coefficients
    wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
    
    logger.info(f"Number of wavelet coefficients: {len(wavelet_feats)}")
    logger.info(f"Wavelet coefficients shape: {wavelet_feats.shape}")
    
    # Print coefficient information
    for i, coeff in enumerate(coeffs):
        logger.info(f"Level {i} coefficients shape: {coeff.shape}")
    
    # Test that we can reconstruct the signal
    reconstructed = pywt.waverec(coeffs, 'bior2.2')
    reconstruction_error = np.mean(np.abs(signal - reconstructed))
    
    logger.info(f"Reconstruction error: {reconstruction_error:.6f}")
    
    if reconstruction_error < 1e-10:
        logger.info("✅ bior2.2 wavelet test PASSED")
        return True
    else:
        logger.error("❌ bior2.2 wavelet test FAILED")
        return False

def compare_with_db6():
    """Compare bior2.2 with db6 wavelet"""
    
    # Create a test signal
    t = np.linspace(0, 1, 1024)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    signal = (test_signal - np.mean(test_signal)) / (np.std(test_signal) + 1e-8)
    
    # Apply both wavelets
    coeffs_bior = pywt.wavedec(signal.squeeze(), 'bior2.2', level=3)
    coeffs_db6 = pywt.wavedec(signal.squeeze(), 'db6', level=3)
    
    # Get feature vectors
    feats_bior = np.concatenate([c.flatten() for c in coeffs_bior])
    feats_db6 = np.concatenate([c.flatten() for c in coeffs_db6])
    
    logger.info(f"bior2.2 features: {len(feats_bior)}")
    logger.info(f"db6 features: {len(feats_db6)}")
    
    # Check if they have the same number of coefficients
    if len(feats_bior) == len(feats_db6):
        logger.info("✅ Both wavelets produce the same number of coefficients")
    else:
        logger.warning(f"⚠️ Different number of coefficients: bior2.2={len(feats_bior)}, db6={len(feats_db6)}")

if __name__ == "__main__":
    logger.info("Starting bior2.2 wavelet tests...")
    
    # Test bior2.2 implementation
    success = test_bior2_2_wavelet()
    
    # Compare with db6
    compare_with_db6()
    
    if success:
        logger.info("All tests completed successfully!")
    else:
        logger.error("Some tests failed!") 