"""Owner keys.

Identity is an Ed25519 public key created on the owner's device. The
X25519 key is what payload encryption is addressed to. Private keys live
outside the bundle, in a file the owner controls; nothing in this module
ever writes a private key into a .dna file.

v0 has no recovery key and no owner-key rotation, matching the defaults
in the approved build plan. Losing the private key means losing the DNA.
That is a real cost of strict binding and we say so in the README rather
than hiding it.
"""

from __future__ import annotations

import base64
import json
import os
import stat
from dataclasses import dataclass

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


@dataclass
class OwnerKeys:
    signing: Ed25519PrivateKey
    encryption: X25519PrivateKey

    @classmethod
    def generate(cls) -> "OwnerKeys":
        return cls(Ed25519PrivateKey.generate(), X25519PrivateKey.generate())

    def public_dict(self) -> dict:
        return {
            "ed25519": _b64(
                self.signing.public_key().public_bytes(
                    Encoding.Raw, PublicFormat.Raw
                )
            ),
            "x25519": _b64(
                self.encryption.public_key().public_bytes(
                    Encoding.Raw, PublicFormat.Raw
                )
            ),
        }

    def save(self, path: str) -> None:
        data = {
            "format": "persona-owner-keys-v0",
            "ed25519_private": _b64(
                self.signing.private_bytes(
                    Encoding.Raw, PrivateFormat.Raw, NoEncryption()
                )
            ),
            "x25519_private": _b64(
                self.encryption.private_bytes(
                    Encoding.Raw, PrivateFormat.Raw, NoEncryption()
                )
            ),
        }
        # O_NOFOLLOW: refuse to write private keys through a symlink, so
        # a planted link cannot redirect them into a file someone else
        # controls. The mode passed to os.open only applies to a newly
        # created file, so fchmod unconditionally before truncating or
        # writing: a pre-existing 0644 file must not keep its old,
        # wider permissions once it holds private keys.
        flags = os.O_WRONLY | os.O_CREAT
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("owner key path is not a regular file")
            os.fchmod(fd, 0o600)
            os.ftruncate(fd, 0)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd = None  # the file object owns it now
                json.dump(data, fh, indent=2)
                fh.write("\n")
        finally:
            if fd is not None:
                os.close(fd)

    @classmethod
    def load(cls, path: str) -> "OwnerKeys":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("format") != "persona-owner-keys-v0":
            raise ValueError("not a persona owner key file")
        return cls(
            Ed25519PrivateKey.from_private_bytes(_unb64(data["ed25519_private"])),
            X25519PrivateKey.from_private_bytes(_unb64(data["x25519_private"])),
        )


def ed25519_public_from_b64(text: str) -> Ed25519PublicKey:
    return Ed25519PublicKey.from_public_bytes(_unb64(text))


def x25519_public_from_b64(text: str) -> X25519PublicKey:
    return X25519PublicKey.from_public_bytes(_unb64(text))
