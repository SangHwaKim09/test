"""
교사 시연(approach_sim.py --controller teacher 결과)으로 접근 정책 회귀층을 학습한다.

실행 (Isaac Lab Python):
  HF_HUB_OFFLINE=1 ~/IsaacLab/.venv/bin/python tools/vla_train/train_adapter.py \\
      results/vla_train/demos-73 ~/waffle_mpx/src/learning/checkpoints/waffle-hf-vla.pt \\
      results/vla_train/approach-73.npz
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import design_row, item_type, penalty  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('demos', type=Path)
parser.add_argument('parent_vla', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()

sys.path.insert(0, str(Path.home() / 'waffle_mpx/src/learning'))
from color_imitation import VLAFeatures  # noqa: E402

report = json.loads((args.demos / 'results.json').read_text())
if report['controller'] != 'teacher':
    raise SystemExit('교사 시연 결과가 아님')
steps = report['decisions']
encoder = VLAFeatures(args.parent_vla)

rows, trajectories, used = [], [], []
for result in report['results']:
    # 교사가 성공했고 depth로 물품을 찾은 시연만 쓴다
    if not result['success'] or result['perceived'] is None:
        continue
    trial = args.demos / f"{result['layout']:02d}-{result['item']}"
    trace = [json.loads(line) for line in (trial / 'trace.jsonl').read_text().splitlines()]
    with Image.open(trial / 'start.png') as image:
        hidden = encoder(image, result['instruction'], trace[0]['state'])
    rows.append((result['instruction'], result['perceived'], hidden))
    trajectories.append([t['action'] for t in trace])
    used.append(dict(trial=trial.name, item=item_type(result['instruction']),
                     perceived=result['perceived']))
if len(used) < 6:
    raise SystemExit(f'학습할 시연이 부족함: {len(used)}개')

positions = np.array([perceived for _, perceived, _ in rows])
mean = positions.mean(axis=0)
scale = np.maximum(positions.std(axis=0), 1e-6)
x = np.array([design_row(instruction, perceived, mean, scale, hidden)
              for instruction, perceived, hidden in rows])
demo_actions = np.asarray(trajectories)  # (시연 수, 단계 수, 7)
y = demo_actions.reshape(len(x), -1)
solution = np.linalg.solve(x.T @ x + penalty(x.shape[1]), x.T @ y)
weights = solution.reshape(x.shape[1], steps, 7)

# 학습 데이터에 대한 최종 관절 오차 (참고용)
fit = np.einsum('ni,itj->ntj', x, weights)
final_error = np.abs(fit[:, -1, 2:6] - demo_actions[:, -1, 2:6]).max()

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('xb') as file:
    np.savez(file, mean=mean, scale=scale, weights=weights, parent_sha256=encoder.digest)
manifest = dict(
    method='ridge trajectory regression on frozen HF VLA features + item type + depth position',
    steps=steps,
    demos=str(args.demos.resolve()),
    seed=report['seed'],
    parent_sha256=encoder.digest,
    episodes=used,
    checkpoint_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
    train_final_joint_error_rad=float(final_error))
args.output.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(f'시연 {len(used)}개로 학습. 학습 데이터 최종 관절 오차 최대 {final_error:.4f} rad')
