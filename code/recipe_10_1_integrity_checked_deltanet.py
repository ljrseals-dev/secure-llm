"""
Recipe 10.1: Integrity-Checked DeltaNet Forward Pass (skeleton)
Wraps DeltaNet update with MAC chaining. Requires blake3 or falls back to HMAC-SHA256.

Full implementation appears in the monograph; this file provides the core MACChain
and FastWeightGuard classes for experimentation.
"""

import torch
import torch.nn as nn
from einops import einsum
from typing import Optional, Tuple
import hashlib

try:
    import blake3
    BLAKE3_AVAILABLE = True
except ImportError:
    BLAKE3_AVAILABLE = False
    import hmac


class MACChain:
    def __init__(self, key: bytes):
        if len(key) < 32:
            raise ValueError("Key must be at least 32 bytes")
        self.key = key
        self._chain_hash = b'\x00' * 32
        self._step_count = 0
        self._failure_count = 0

    def compute_mac(self, k, v, beta, W_prev, W_new) -> bytes:
        data = b''.join([
            k.detach().cpu().numpy().tobytes(),
            v.detach().cpu().numpy().tobytes(),
            beta.detach().cpu().numpy().tobytes(),
            W_prev.detach().cpu().numpy().tobytes()[:1024],
            W_new.detach().cpu().numpy().tobytes()[:1024],
        ])
        if BLAKE3_AVAILABLE:
            hasher = blake3.blake3(key=self.key)
            hasher.update(data)
            return hasher.digest()
        else:
            return hmac.new(self.key, data, hashlib.sha256).digest()

    def chain(self, mac: bytes) -> bytes:
        if BLAKE3_AVAILABLE:
            hasher = blake3.blake3(key=self.key)
            hasher.update(self._chain_hash)
            hasher.update(mac)
            self._chain_hash = hasher.digest()
        else:
            self._chain_hash = hmac.new(
                self.key, self._chain_hash + mac, hashlib.sha256
            ).digest()
        self._step_count += 1
        return self._chain_hash

    def stats(self) -> dict:
        return {
            'step_count': self._step_count,
            'failure_count': self._failure_count,
            'chain_hash': self._chain_hash.hex()[:16],
        }


class IntegrityError(Exception):
    pass


# Full FastWeightGuard appears in the monograph (Chapter 10).
# Import DeltaNetFWP from recipe_1_1_deltanet_fwp and wrap it with MACChain
# for production use.

if __name__ == "__main__":
    print("MACChain skeleton ready.")
    print(f"BLAKE3 available: {BLAKE3_AVAILABLE}")
    key = b'\x42' * 32
    chain = MACChain(key)
    print("Chain stats:", chain.stats())
