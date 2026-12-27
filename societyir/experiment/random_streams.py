"""Addressed Counter-Based PRNG for SocietyIR v1.0.

Implements shard-invariant, order-independent, domain-separated pseudorandom
number generation following the counter-based PRNG paradigm of:
- Salmon, Moraes, Dror & Shaw (2011), *Parallel Random Numbers: As Easy as 1, 2, 3*, SC'11.
- Lemire (2019), *Fast Random Integer Generation in an Interval*, ACM TOMACS.

All randomness is derived from an explicit address `(experiment_seed, coupling_group,
draw_site, *coords)` using length-prefixed BLAKE2b hashing so that:
1. Execution order across threads, workers, or community shards never alters outputs.
2. Paired counterfactual experiments can isolate exogenous noise via Common Random
   Numbers (`coupling_group`).
3. No global mutable PRNG state (`random.Random` / `np.random`) is ever touched.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Sequence, TypeVar

T = TypeVar("T")

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_U64_MOD = 1 << 64
_INV_2_53 = 1.0 / (1 << 53)
_TWO_PI = 2.0 * math.pi


def _update_framed_parts(h: "hashlib._Hash", master_seed: int, parts: tuple[object, ...]) -> None:
    """Hash `(master_seed, *parts)` with unambiguous length-prefixed framing.

    Length prefixing prevents concatenation collisions such as `("ab", "c")`
    versus `("a", "bc")`.
    """
    h.update(struct.pack("<Q", master_seed & _U64_MASK))
    for part in parts:
        if isinstance(part, bytes):
            raw = part
            tag = b"b"
        elif isinstance(part, bool):
            raw = b"1" if part else b"0"
            tag = b"?"
        elif isinstance(part, int):
            raw = str(part).encode("ascii")
            tag = b"i"
        else:
            raw = str(part).encode("utf-8")
            tag = b"s"
        h.update(tag)
        h.update(struct.pack("<I", len(raw)))
        h.update(raw)


def keyed_u64(master_seed: int, *parts: object) -> int:
    """Compute an order- and shard-independent 64-bit unsigned integer via BLAKE2b-64.

    Completely immune to Python `PYTHONHASHSEED`, thread scheduling, and domain
    concatenation ambiguity.
    """
    h = hashlib.blake2b(digest_size=8)
    _update_framed_parts(h, master_seed, parts)
    return struct.unpack("<Q", h.digest())[0]


def u64_to_unit_pos(x: int) -> float:
    """Map an unsigned 64-bit integer uniformly to `(0.0, 1.0]` (strictly positive).

    Guarantees `u > 0.0`, preventing `math.log(0.0)` domain errors in geometric
    skip-sampling and Box-Muller transforms.
    """
    return (((x & _U64_MASK) >> 11) + 1) * _INV_2_53


def u64_to_unit_float(x: int) -> float:
    """Map an unsigned 64-bit integer uniformly to `[0.0, 1.0)`."""
    return ((x & _U64_MASK) >> 11) * _INV_2_53


def keyed_bp(master_seed: int, *parts: object) -> int:
    """Deterministically draw an unbiased integer in `[0, 10000]` basis points."""
    return CounterStream(master_seed, *parts).next_bp()


class CounterStream:
    """Domain-separated counter-based PRNG stream backed by keyed BLAKE2b.

    Each stream is bound to a single entity, block, or draw site via a 128-bit
    derived key and an internal 64-bit monotonic counter.
    """

    __slots__ = ("_key", "_ctr")

    def __init__(self, master_seed: int, *parts: object) -> None:
        h = hashlib.blake2b(digest_size=16)
        _update_framed_parts(h, master_seed, parts)
        self._key: bytes = h.digest()
        self._ctr: int = 0

    @property
    def counter(self) -> int:
        """Current counter value (number of 64-bit blocks drawn so far)."""
        return self._ctr

    def next_u64(self) -> int:
        """Draw the next uniformly distributed 64-bit unsigned integer."""
        c = self._ctr
        self._ctr = c + 1
        digest = hashlib.blake2b(
            struct.pack("<Q", c & _U64_MASK),
            key=self._key,
            digest_size=8,
        ).digest()
        return struct.unpack("<Q", digest)[0]

    def next_unit_pos(self) -> float:
        """Draw a uniform float strictly in `(0.0, 1.0]` (never `0.0`)."""
        return u64_to_unit_pos(self.next_u64())

    def next_float(self) -> float:
        """Draw a uniform float in `[0.0, 1.0)`."""
        return u64_to_unit_float(self.next_u64())

    def next_int(self, n: int) -> int:
        """Draw an unbiased integer uniformly from `[0, n)`.

        Uses rejection sampling equivalent to Lemire (2019) to eliminate modulo
        bias completely.
        """
        if n <= 0:
            raise ValueError(f"Upper bound n must be positive, got {n}")
        if n == 1:
            return 0
        if n <= _U64_MOD:
            limit = _U64_MOD - (_U64_MOD % n)
            while True:
                x = self.next_u64()
                if x < limit:
                    return x % n
        # Arbitrary-precision fallback for n > 2^64
        num_bits = n.bit_length()
        num_words = (num_bits + 63) // 64
        mask = (1 << num_bits) - 1
        while True:
            val = 0
            for _ in range(num_words):
                val = (val << 64) | self.next_u64()
            val &= mask
            if val < n:
                return val

    def next_bp(self) -> int:
        """Draw an unbiased integer uniformly from `[0, 10000]` basis points."""
        return self.next_int(10_001)

    def next_normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        """Draw an approximately normal variate via deterministic Box-Muller.

        Uses `next_unit_pos()` so `math.log(u1)` never encounters `0.0` and
        results remain reproducible across platforms.
        """
        if std < 0.0:
            raise ValueError(f"Standard deviation must be non-negative, got {std}")
        if std == 0.0:
            return float(mean)
        u1 = self.next_unit_pos()
        u2 = self.next_unit_pos()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI * u2)
        return mean + std * z

    def choice(
        self,
        seq: Sequence[T],
        weights: Sequence[int | float] | None = None,
    ) -> T:
        """Choose one element from `seq` uniformly or according to non-negative `weights`.

        When all weights are exact integers, uses exact integer rejection
        sampling with zero floating-point rounding error.
        """
        n = len(seq)
        if n == 0:
            raise ValueError("Cannot choose from an empty sequence")
        if weights is None:
            return seq[self.next_int(n)]
        if len(weights) != n:
            raise ValueError(
                f"Length of weights ({len(weights)}) must match sequence length ({n})"
            )

        all_int = all(isinstance(w, int) and not isinstance(w, bool) for w in weights)
        if all_int:
            int_weights = [int(w) for w in weights]
            if any(w < 0 for w in int_weights):
                raise ValueError("All weights must be non-negative")
            total_int = sum(int_weights)
            if total_int <= 0:
                raise ValueError("Total weight must be strictly positive")
            target = self.next_int(total_int)
            acc = 0
            for item, w in zip(seq, int_weights):
                acc += w
                if target < acc:
                    return item
            return seq[-1]

        float_weights = [float(w) for w in weights]
        if any(math.isnan(w) or math.isinf(w) or w < 0.0 for w in float_weights):
            raise ValueError("All weights must be finite and non-negative")
        total = math.fsum(float_weights)
        if total <= 0.0:
            raise ValueError("Total weight must be strictly positive")
        threshold = self.next_float() * total
        acc_f = 0.0
        last_positive_idx = 0
        for idx, w in enumerate(float_weights):
            if w > 0.0:
                last_positive_idx = idx
                acc_f += w
                if threshold < acc_f:
                    return seq[idx]
        return seq[last_positive_idx]


@dataclass(frozen=True)
class AddressedRNG:
    """Hierarchical, stateless, addressed random number generator.

    Supports Common Random Numbers (CRN) paired counterfactual experiments by
    binding stochastic sites to explicit `(experiment_seed, coupling_group,
    draw_site, *coords)` tuples.
    """

    experiment_seed: int
    coupling_group: str = "default"

    def stream(self, draw_site: str, *coords: object) -> CounterStream:
        """Create an independent counter stream for `(draw_site, *coords)`."""
        return CounterStream(self.experiment_seed, self.coupling_group, draw_site, *coords)

    def u64(self, draw_site: str, *coords: object) -> int:
        """Compute a single deterministic 64-bit unsigned integer at `(draw_site, *coords)`."""
        return keyed_u64(self.experiment_seed, self.coupling_group, draw_site, *coords)

    def uniform(self, draw_site: str, *coords: object) -> float:
        """Draw a single uniform float in `[0.0, 1.0)` at `(draw_site, *coords)`."""
        return u64_to_unit_float(self.u64(draw_site, *coords))

    def unit_pos(self, draw_site: str, *coords: object) -> float:
        """Draw a single uniform float strictly in `(0.0, 1.0]` at `(draw_site, *coords)`."""
        return u64_to_unit_pos(self.u64(draw_site, *coords))

    def randint(
        self,
        draw_site: str,
        low: int,
        high_exclusive: int,
        *coords: object,
    ) -> int:
        """Draw an unbiased integer in `[low, high_exclusive)` at `(draw_site, *coords)`."""
        if high_exclusive <= low:
            raise ValueError(
                f"high_exclusive ({high_exclusive}) must be strictly greater than low ({low})"
            )
        return low + self.stream(draw_site, *coords).next_int(high_exclusive - low)

    def normal_approx(
        self,
        draw_site: str,
        mean: float = 0.0,
        std: float = 1.0,
        *coords: object,
    ) -> float:
        """Draw a deterministic Box-Muller normal variate from `next_unit_pos`."""
        return self.stream(draw_site, *coords).next_normal(mean=mean, std=std)

    def with_coupling(self, coupling_group: str) -> AddressedRNG:
        """Return a new `AddressedRNG` bound to a different CRN coupling group."""
        return AddressedRNG(
            experiment_seed=self.experiment_seed,
            coupling_group=coupling_group,
        )


__all__ = [
    "AddressedRNG",
    "CounterStream",
    "keyed_bp",
    "keyed_u64",
    "u64_to_unit_float",
    "u64_to_unit_pos",
]
