"""Redis key layout (single place so every service agrees)."""

PREFIX = "mmserve"

CONFIG = f"{PREFIX}:config"                 # hash: runtime-tunable knobs
IMAGE_QUEUE = f"{PREFIX}:q:image"            # list: queued job ids (RPUSH tail = newest, consumers LMOVE from LEFT)
IMAGE_PROCESSING = f"{PREFIX}:q:image:processing"  # list: claimed job ids
IMAGE_LEASES = f"{PREFIX}:q:image:leases"    # zset: job id -> lease deadline (epoch s)
IMAGE_DLQ = f"{PREFIX}:q:image:dlq"          # list: dead-lettered job ids
CTRL_IMAGE_THROTTLE = f"{PREFIX}:ctrl:image_throttle"  # hash: level, reason, ts
STATS = f"{PREFIX}:stats"                    # hash: counters for accounting


def job(job_id: str) -> str:
    return f"{PREFIX}:job:{job_id}"


def heartbeat(worker_id: str) -> str:
    return f"{PREFIX}:hb:{worker_id}"


HEARTBEAT_PATTERN = f"{PREFIX}:hb:*"

# mock-mode shared "GPU" model (lets CPU mocks emulate contention)
MOCK_GPU_ACTIVE = f"{PREFIX}:mock:gpu_active"   # hash: workload -> active units
MOCK_GPU_MEM = f"{PREFIX}:mock:gpu_mem"         # hash: workload -> bytes
