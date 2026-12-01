"""Ollama HTTP 호출 (명령 해석과 VLM 판단이 같이 쓴다)."""
import base64
import json
import urllib.request


def chat(host, model, prompt, images=(), timeout=60.0, num_gpu=-1):
    """
    프롬프트와 이미지(JPEG/PNG 바이트)를 보내고 모델 원출력 문자열을 돌려준다.

    num_gpu: GPU에 올릴 레이어 수. -1이면 Ollama가 정하고, 0이면 CPU만 쓴다.
    """
    message = {'role': 'user', 'content': prompt}
    if images:
        message['images'] = [base64.b64encode(image).decode() for image in images]
    body = {
        'model': model,
        'messages': [message],
        'format': 'json',
        'stream': False,
        'think': False,
        'options': {'temperature': 0},
    }
    if num_gpu >= 0:
        body['options']['num_gpu'] = num_gpu
    request = urllib.request.Request(
        host.rstrip('/') + '/api/chat', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())['message']['content']
