"""Wire protocol shared with the BepInEx plugin.

Keep in sync with unity-plugin/CupheadRLPlugin/Communication/Protocol.cs. All values little-endian.

  server -> client on connect   HELLO        "CHRL" | u16 version | u16 width | u16 height | u16 channels
  client -> server              COMMAND      u8 type | u8 frames | i8 h | i8 v | u16 buttons
  server -> client per command  OBSERVATION  u32 payload_len | STATE | u16 n | n * ENTITY | width*height*channels
                                              (entities nearest to the player first, image rows top-down,
                                               channels 3 = RGB, 1 = luminance)
"""
from __future__ import annotations

import enum
import struct
from dataclasses import dataclass, field, fields

import numpy as np

MAGIC = b"CHRL"
VERSION = 3

HELLO = struct.Struct("<4sHHHH")
COMMAND = struct.Struct("<BBbbH")
LENGTH = struct.Struct("<I")
STATE = struct.Struct("<qiii????ff??????iiiiiffff")
COUNT = struct.Struct("<H")
ENTITY = struct.Struct("<B??xffffff")

# Columns of Observation.entities (float32), world units / world units per second.
ENTITY_FIELDS = ("kind", "parryable", "harmful", "cx", "cy", "half_w", "half_h", "vx", "vy")
KIND_ENEMY = 0        # boss body / part (contact damage)
KIND_PROJECTILE = 1   # enemy projectile or other hazard
_ENTITY_DTYPE = np.dtype([("kind", "u1"), ("parryable", "u1"), ("harmful", "u1"), ("pad", "u1"),
                          ("cx", "<f4"), ("cy", "<f4"), ("half_w", "<f4"), ("half_h", "<f4"),
                          ("vx", "<f4"), ("vy", "<f4")])
assert _ENTITY_DTYPE.itemsize == ENTITY.size

CMD_STEP = 0
CMD_RESET = 1


class Button(enum.IntFlag):
    """Bits of COMMAND.buttons (InputBridge.cs)."""
    NONE = 0
    JUMP = 1
    SHOOT = 2
    DASH = 4
    LOCK = 8
    EX = 16
    SWITCH = 32


@dataclass
class Observation:
    id: int               # 0 right after reset, +1 per observation
    frame: int            # game frames simulated since reset
    hp: int
    hp_max: int
    dead: bool
    level_started: bool   # intro ("Ready? Wallop!") is over
    level_ending: bool    # win or lose sequence started
    won: bool
    pos_x: float          # world units, arena is roughly x in [-640, 640], y in [-360, 360]
    pos_y: float
    hit: bool
    dashing: bool
    grounded: bool
    ducking: bool
    locked: bool          # aim-lock held
    parrying: bool
    dash_direction: int
    look_x: int
    look_y: int
    move_x: int
    move_y: int
    super_meter: float
    super_meter_max: float
    boss_hp: float        # remaining boss health over all phases
    boss_hp_max: float
    image: np.ndarray     # (height, width, channels) uint8, RGB or luminance, row 0 = top of the screen
    entities: np.ndarray = field(default_factory=lambda: np.zeros((0, len(ENTITY_FIELDS)), np.float32))
    # (n, 9) float32, columns ENTITY_FIELDS, nearest to the player first

    def info(self) -> dict:
        """Scalar fields as a plain dict (no image / entities)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name not in _ARRAY_FIELDS}


_ARRAY_FIELDS = ("image", "entities")


def encode_command(cmd_type: int, frames: int = 0, h: int = 0, v: int = 0, buttons: int = 0) -> bytes:
    if not 0 <= frames <= 255:
        raise ValueError("frames must be in [0, 255]")
    if h not in (-1, 0, 1) or v not in (-1, 0, 1):
        raise ValueError("h and v must be -1, 0 or 1")
    return COMMAND.pack(cmd_type, frames, h, v, int(buttons) & 0xFFFF)


def decode_hello(raw: bytes) -> tuple[int, int, int, int]:
    """Returns (version, width, height, channels)."""
    magic, version, width, height, channels = HELLO.unpack(raw)
    if magic != MAGIC:
        raise ConnectionError(f"not a Cuphead RL server (magic {magic!r})")
    if version != VERSION:
        raise ConnectionError(f"protocol version mismatch: server {version}, client {VERSION}")
    return version, width, height, channels


def decode_observation(payload: bytes, width: int, height: int, channels: int = 3) -> Observation:
    image_bytes = width * height * channels
    if len(payload) < STATE.size + COUNT.size + image_bytes:
        raise ValueError(f"observation payload too short ({len(payload)} bytes)")
    values = STATE.unpack_from(payload, 0)
    (n,) = COUNT.unpack_from(payload, STATE.size)
    off = STATE.size + COUNT.size
    expected = off + n * ENTITY.size + image_bytes
    if len(payload) != expected:
        raise ValueError(f"observation payload is {len(payload)} bytes, expected {expected}")
    raw = np.frombuffer(payload, _ENTITY_DTYPE, n, off)
    entities = np.stack([raw[name].astype(np.float32) for name in ENTITY_FIELDS], axis=1) if n else \
        np.zeros((0, len(ENTITY_FIELDS)), np.float32)
    image = np.frombuffer(payload, np.uint8, image_bytes, off + n * ENTITY.size).reshape(height, width, channels)
    return Observation(*values, image=image, entities=entities)


def encode_observation(obs: Observation) -> bytes:
    """Server side encoding (used by the fake server and tests)."""
    values = [getattr(obs, f.name) for f in fields(obs) if f.name not in _ARRAY_FIELDS]
    ents = b"".join(ENTITY.pack(int(e[0]), bool(e[1]), bool(e[2]), *map(float, e[3:])) for e in obs.entities)
    payload = (STATE.pack(*values) + COUNT.pack(len(obs.entities)) + ents
               + np.ascontiguousarray(obs.image, np.uint8).tobytes())
    return LENGTH.pack(len(payload)) + payload
