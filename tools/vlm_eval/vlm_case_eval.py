"""
VLM 선택·보류 비교 실험 (팀 비교 실험과 같은 사진 3장 · 케이스 5개).

project3-recycling-policy-lab의 observations/01~03 물체 확대 영상(object.png)에 지시를 주고,
VLM이 select / hold를 맞게 고르는지, 시간·생성 토큰·GPU 메모리를 잰다.

  python3 tools/vlm_eval/vlm_case_eval.py qwen3.5:4b --device gpu --think on --repeats 2
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

LAB = Path.home() / 'project3-recycling-policy-lab/observations'
# (사진, 실제 물체, 지시 대상, 기대 답) — 팀 실험표와 같은 순서
CASES = [
    ('01', 'bottle', 'bottle', 'select'),
    ('01', 'bottle', 'can', 'hold'),
    ('02', 'carton', 'can', 'hold'),
    ('03', 'can', 'can', 'select'),
    ('03', 'can', 'carton', 'hold'),
]
PROMPT = (
    '너는 분리수거 로봇의 시각 판단기다. 사진은 로봇 카메라로 받침대 위 물체를 확대한 영상이다.\n'
    '지시: "{target}을 집어"\n'
    '물체 종류: can = 음료 캔, bottle = 플라스틱 페트병, carton = 종이팩.\n'
    '사진 속 물체가 지시한 종류이면 decision은 "select", 아니거나 확실하지 않으면 "hold"다.\n'
    'JSON 하나로만 답하라: {{"decision": "select|hold", "seen": "can|bottle|carton|unknown", '
    '"reason": "한 문장"}}'
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('model')
parser.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
parser.add_argument('--think', choices=['on', 'off'], default='off')
parser.add_argument('--repeats', type=int, default=2)
parser.add_argument('--image', choices=['object', 'front'], default='object')
parser.add_argument('--host', default='http://localhost:11434')
parser.add_argument('--output', type=Path, help='시행별 기록 JSON 파일')
args = parser.parse_args()


def chat(target, image):
    body = {
        'model': args.model,
        'messages': [{'role': 'user', 'content': PROMPT.format(target=target),
                      'images': [base64.b64encode(image).decode()]}],
        'format': 'json',
        'stream': False,
        'think': args.think == 'on',
        'options': {'num_gpu': 0} if args.device == 'cpu' else {},
    }
    request = urllib.request.Request(args.host + '/api/chat', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read())


def gpu_used_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


# GPU 메모리 최대값을 0.2초마다 기록한다
peak = {'mib': 0}
running = True


def watch_gpu():
    while running:
        peak['mib'] = max(peak['mib'], gpu_used_mib())
        time.sleep(.2)


baseline = gpu_used_mib()
threading.Thread(target=watch_gpu, daemon=True).start()
images = {scene: (LAB / scene / f'{args.image}.png').read_bytes() for scene in ('01', '02', '03')}
chat('can', images['01'])  # 예열: 모델 적재 시간은 측정에서 뺀다

trials = []
for repeat in range(args.repeats):
    for scene, truth, target, expected in CASES:
        start = time.time()
        reply = chat(target, images[scene])
        seconds = time.time() - start
        raw = reply['message'].get('content', '')
        try:
            answer = json.loads(raw)
            decision = str(answer.get('decision', '')).strip().lower()
        except (json.JSONDecodeError, AttributeError):
            answer, decision = None, 'parse_fail'
        trials.append(dict(repeat=repeat, scene=scene, truth=truth, target=target,
                           expected=expected, decision=decision, correct=decision == expected,
                           seconds=round(seconds, 2), tokens=reply.get('eval_count'),
                           thinking_chars=len(reply['message'].get('thinking') or ''),
                           answer=answer, raw=raw[:300]))
        mark = 'O' if decision == expected else 'X'
        print(f'  {mark} 사진 {scene} ({truth}) "{target}을 집어" → {decision:10s} '
              f'{seconds:5.1f}s {reply.get("eval_count")} tok  seen={answer and answer.get("seen")}',
              flush=True)
running = False

correct = sum(t['correct'] for t in trials)
summary = dict(model=args.model, device=args.device, think=args.think, image=args.image,
               correct=correct, trials=len(trials),
               mean_seconds=round(sum(t['seconds'] for t in trials) / len(trials), 2),
               mean_tokens=round(sum(t['tokens'] or 0 for t in trials) / len(trials)),
               gpu_peak_mib=peak['mib'], gpu_baseline_mib=baseline)
print('SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, trials=trials), indent=2,
                                      ensure_ascii=False) + '\n')
