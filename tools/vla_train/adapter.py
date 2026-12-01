"""
접근 정책 (Isaac Lab Python에서 실행): 지시문 + 시작 영상 + depth 추정 위치 → 관절 궤적.

waffle_mpx learning/color_imitation.py(Apache-2.0)의 방식을 따른다. HF VLA(waffle-hf-vla.pt)의
SmolVLM2 인코더와 행동 헤드 은닉층(128차원)을 고정해 특징으로 쓰고, 그 위에 궤적 회귀층만 학습한다.
색 대신 물품 종류(지시문)와 depth 분할로 구한 3D 위치를 조건으로 넣는다.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.home() / 'waffle_mpx/src/learning'))

TYPES = ('can', 'pet', 'carton')
KEYWORDS = {'can': ('can',), 'pet': ('bottle', 'pet'), 'carton': ('carton', 'pack')}


def item_type(instruction):
    """지시문에서 물품 종류 하나를 찾는다 (없거나 여러 개면 오류)."""
    words = instruction.lower().replace('.', ' ').split()
    found = [t for t in TYPES if any(k in words for k in KEYWORDS[t])]
    if len(found) != 1:
        raise ValueError(f'지시문에서 물품 종류 하나를 찾지 못함: {instruction}')
    return found[0]


def design_row(instruction, perceived, mean, scale, hidden):
    """회귀 입력 한 줄: [상수, 종류 원-핫 3, 정규화 위치 3, 위치 제곱·곱 6, VLA 특징 128]."""
    onehot = [float(item_type(instruction) == t) for t in TYPES]
    p = (np.asarray(perceived) - mean) / scale
    quadratic = [p[0] * p[0], p[1] * p[1], p[2] * p[2], p[0] * p[1], p[0] * p[2], p[1] * p[2]]
    return np.r_[1., onehot, p, quadratic, hidden]


def penalty(width):
    """릿지 규제: 상수는 거의 없이, 종류·위치는 약하게, VLA 특징은 강하게 (color_imitation과 같은 생각)."""
    return np.diag(np.r_[1e-6, [.004] * 3, [.004] * 3, [.04] * 6, [.5] * (width - 13)])


class ApproachPolicy:
    def __init__(self, checkpoint, parent):
        from color_imitation import VLAFeatures
        self.vla = VLAFeatures(Path(parent))
        with np.load(checkpoint, allow_pickle=False) as model:
            if str(model['parent_sha256']) != self.vla.digest:
                raise ValueError('HF VLA 부모 체크포인트 해시가 다름')
            self.mean, self.scale, self.weights = model['mean'], model['scale'], model['weights']

    def plan(self, image, instruction, state, perceived):
        row = design_row(instruction, perceived, self.mean, self.scale,
                         self.vla(image, instruction, state))
        return np.einsum('i,itj->tj', row, self.weights)
