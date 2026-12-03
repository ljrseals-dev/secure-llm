"""
Recipe 7.1: AES-256-GCM + HKDF encryption for safetensors with anti-rollback.

Requirements: cryptography, hashlib, struct, json
"""

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend


@dataclass
class EncryptionManifest:
    version: str
    epoch: int
    salt: bytes
    nonce: bytes
    ciphertext_hash: str
    plaintext_hash: str
    original_size: int

    def to_dict(self) -> Dict:
        return {
            'version': self.version,
            'epoch': self.epoch,
            'salt': self.salt.hex(),
            'nonce': self.nonce.hex(),
            'ciphertext_hash': self.ciphertext_hash,
            'plaintext_hash': self.plaintext_hash,
            'original_size': self.original_size,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: Dict) -> 'EncryptionManifest':
        return cls(
            version=d['version'],
            epoch=d['epoch'],
            salt=bytes.fromhex(d['salt']),
            nonce=bytes.fromhex(d['nonce']),
            ciphertext_hash=d['ciphertext_hash'],
            plaintext_hash=d['plaintext_hash'],
            original_size=d['original_size'],
        )

    @classmethod
    def from_json(cls, s: str) -> 'EncryptionManifest':
        return cls.from_dict(json.loads(s))


class SafetensorsEncryptor:
    """AES-256-GCM encryption for safetensors files with HKDF key derivation."""

    VERSION = "1.0"
    SALT_SIZE = 32
    NONCE_SIZE = 12
    KEY_SIZE = 32

    def __init__(self, master_secret: bytes, anti_rollback_nvram: Optional[bytes] = None):
        if len(master_secret) < 32:
            raise ValueError("Master secret must be at least 32 bytes")
        self.master_secret = master_secret
        self.nvram = anti_rollback_nvram or b'\x00' * 8
        self._current_epoch = struct.unpack('<Q', self.nvram)[0]

    def _derive_key(self, salt: bytes, info: bytes = b'safetensors-encryption') -> bytes:
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=self.KEY_SIZE,
            salt=salt,
            info=info,
            backend=default_backend(),
        )
        return hkdf.derive(self.master_secret)

    def _compute_hash(self, data: bytes) -> str:
        return "sha256:" + hashlib.sha256(data).hexdigest()

    def encrypt(self, plaintext_path: str, output_path: str, epoch_increment: bool = True) -> EncryptionManifest:
        with open(plaintext_path, 'rb') as f:
            plaintext = f.read()

        salt = os.urandom(self.SALT_SIZE)
        nonce = os.urandom(self.NONCE_SIZE)
        key = self._derive_key(salt)

        aesgcm = AESGCM(key)
        ciphertext = aesgcm.encrypt(nonce, plaintext, None)

        plaintext_hash = self._compute_hash(plaintext)
        ciphertext_hash = self._compute_hash(ciphertext)

        if epoch_increment:
            self._current_epoch += 1
            self.nvram = struct.pack('<Q', self._current_epoch)

        manifest = EncryptionManifest(
            version=self.VERSION,
            epoch=self._current_epoch,
            salt=salt,
            nonce=nonce,
            ciphertext_hash=ciphertext_hash,
            plaintext_hash=plaintext_hash,
            original_size=len(plaintext),
        )

        manifest_bytes = manifest.to_json().encode('utf-8')
        with open(output_path, 'wb') as f:
            f.write(struct.pack('<Q', len(manifest_bytes)))
            f.write(manifest_bytes)
            f.write(ciphertext)

        print(f"Encrypted {plaintext_path} -> {output_path}")
        print(f"  Plaintext size: {len(plaintext):,} bytes")
        print(f"  Ciphertext size: {len(ciphertext):,} bytes")
        print(f"  Epoch: {self._current_epoch}")
        return manifest

    def decrypt(self, encrypted_path: str, output_path: str,
                expected_manifest: Optional[EncryptionManifest] = None) -> bytes:
        with open(encrypted_path, 'rb') as f:
            manifest_len = struct.unpack('<Q', f.read(8))[0]
            manifest_bytes = f.read(manifest_len)
            manifest = EncryptionManifest.from_json(manifest_bytes.decode('utf-8'))
            ciphertext = f.read()

        if expected_manifest:
            if manifest.ciphertext_hash != expected_manifest.ciphertext_hash:
                raise ValueError("Ciphertext hash mismatch")
            if manifest.plaintext_hash != expected_manifest.plaintext_hash:
                raise ValueError("Plaintext hash mismatch")

        if manifest.epoch < self._current_epoch:
            raise ValueError(
                f"Rollback attack detected: epoch {manifest.epoch} < current {self._current_epoch}"
            )

        key = self._derive_key(manifest.salt)
        aesgcm = AESGCM(key)
        plaintext = aesgcm.decrypt(manifest.nonce, ciphertext, None)

        actual_hash = self._compute_hash(plaintext)
        if actual_hash != manifest.plaintext_hash:
            raise ValueError(f"Plaintext hash mismatch: {actual_hash} != {manifest.plaintext_hash}")

        with open(output_path, 'wb') as f:
            f.write(plaintext)

        print(f"Decrypted {encrypted_path} -> {output_path}")
        print(f"  Epoch: {manifest.epoch}")
        print(f"  Plaintext hash verified: {actual_hash[:32]}...")
        return plaintext

    def save_nvram(self, path: str) -> None:
        with open(path, 'wb') as f:
            f.write(self.nvram)

    def load_nvram(self, path: str) -> None:
        with open(path, 'rb') as f:
            self.nvram = f.read()
        self._current_epoch = struct.unpack('<Q', self.nvram)[0]


def demonstrate_encryption():
    import tempfile
    print("=" * 60)
    print("SAFETENSORS ENCRYPTION DEMONSTRATION")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        plaintext_path = os.path.join(tmpdir, 'model.safetensors')
        encrypted_path = os.path.join(tmpdir, 'model.safetensors.enc')
        decrypted_path = os.path.join(tmpdir, 'model.dec.safetensors')
        nvram_path = os.path.join(tmpdir, 'nvram.bin')

        # Minimal valid safetensors
        header = {'test_tensor': {'dtype': 'F32', 'shape': [25600], 'data_offsets': [0, 102400]}}
        header_bytes = json.dumps(header).encode()
        with open(plaintext_path, 'wb') as f:
            f.write(struct.pack('<Q', len(header_bytes)))
            f.write(header_bytes)
            f.write(os.urandom(102400))

        master_secret = os.urandom(32)
        encryptor = SafetensorsEncryptor(master_secret)

        print("\n1. Encrypting...")
        manifest = encryptor.encrypt(plaintext_path, encrypted_path)
        encryptor.save_nvram(nvram_path)

        print("\n2. Decrypting...")
        encryptor2 = SafetensorsEncryptor(master_secret)
        encryptor2.load_nvram(nvram_path)
        plaintext = encryptor2.decrypt(encrypted_path, decrypted_path, expected_manifest=manifest)

        with open(plaintext_path, 'rb') as f:
            original = f.read()
        print("\n3. Content match:", plaintext == original)

        print("\n4. Testing rollback protection...")
        encryptor2._current_epoch += 10
        try:
            encryptor2.decrypt(encrypted_path, decrypted_path)
            print("   ✗ Rollback NOT detected")
        except ValueError as e:
            print(f"   ✓ Rollback detected: {e}")


if __name__ == "__main__":
    demonstrate_encryption()
