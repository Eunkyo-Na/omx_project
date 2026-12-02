"""OMX-only constants; imported before model/action head initialization."""
from enum import Enum

class NormalizationType(str, Enum):
    NORMAL = 'normal'
    BOUNDS = 'bounds'
    BOUNDS_Q99 = 'bounds_q99'

IGNORE_INDEX = -100
ACTION_TOKEN_BEGIN_IDX = 31743
STOP_INDEX = 2
ACTION_DIM = 6
PROPRIO_DIM = 6
NUM_ACTIONS_CHUNK = 8
ACTION_PROPRIO_NORMALIZATION_TYPE = NormalizationType.BOUNDS
