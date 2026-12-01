"""approach_sim.py가 띄우는 정책 프로세스: 한 줄 JSON 요청마다 관절 궤적을 돌려준다."""
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import ApproachPolicy  # noqa: E402

policy = ApproachPolicy(Path(sys.argv[1]), Path(sys.argv[2]))
print(json.dumps({'ready': True}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    with Image.open(request['rgb']) as image:
        plan = policy.plan(image, request['instruction'], request['state'], request['perceived'])
    print(json.dumps(plan.tolist(), allow_nan=False), flush=True)
