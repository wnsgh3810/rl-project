# 링크 길이로 무릎 변속비를 바꾸는 점프 로봇의 강화학습

**발표 자료: [RL_CVT_jump_report.pptx](RL_CVT_jump_report.pptx)**

엉덩이·무릎 모터 두 개로 뛰는 한 다리 로봇. 무릎 모터는 무릎을 직접 돌리지 않고 4절 링크를 거쳐 돌림.
4절 링크의 **입력 링크 길이를 바꾸면 무릎의 변속비가 바뀜.**
점프 도중에 입력 링크 길이를 바꿀 수 있는 **변속 다리**가, 길이가 30 mm로 고정된 **고정 다리**보다
더 높이(수직 점프)·더 멀리(수평 점프) 뛸 수 있는지를 PPO로 학습해 비교함.

## 변속 원리

<img src="figures/mechanism_input_link.gif" width="560">

무릎 모터가 **입력 링크**(빨간 선)를 돌리면, 커넥팅 링크와 무릎의 출력 링크(30 mm)를 거쳐 무릎이 회전함.
길이 조절 모터가 리드 스크류를 돌려 입력 링크 길이를 10–30 mm 사이에서 바꿈.

<img src="figures/mechanism_same_motor.gif" width="640">

같은 모터 회전(80°)에도 입력 링크 길이에 따라 무릎이 도는 양과 힘이 달라짐.
입력 링크가 출력 링크와 같은 30 mm면 네 링크가 평행사변형이 되어 무릎도 모터와 똑같이 80° 회전함.
15 mm로 줄이면 무릎은 36°만 도는 대신, 같은 모터 토크로 평균 약 2.2배 큰 무릎 토크를 냄.

![변속비와 토크·속도](figures/ratio_torque.png)

- **변속비 N = 무릎 토크 ÷ 모터 토크** (= 모터 각속도 ÷ 무릎 각속도). 30 mm면 무릎 각도와 상관없이 N = 1.
- 왼쪽: 입력 링크가 짧을수록 N이 커지고, 무릎이 움직일 수 있는 각도 범위는 좁아짐.
- 오른쪽: 무릎 토크 = N × 모터 토크, 무릎 속도 = 모터 속도 ÷ N. N이 크면 큰 힘을 내지만 빨리 돌지 못함.
- 점프는 웅크린 자세에서 큰 힘이, 다리를 펼 때 빠른 속도가 필요함. 그래서 점프 도중 N을 바꾸면 둘 다 얻을 수 있는지를 확인함.

## 환경과 학습

| 항목 | 내용 |
|---|---|
| 시뮬레이터 | MuJoCo 로봇 모델 (질량 3.20 kg, 허벅지·정강이 250 mm, 무릎 4절 링크를 닫힌 고리 그대로 계산). MuJoCo Warp로 GPU에서 8,192대를 동시에 계산 (물리 0.5 ms, 제어 10 ms) |
| 과제 | 수직 점프: 몸통이 수직 레일에 매달림 · 수평 점프: 몸통이 회전 지지대 끝에 붙어 앞으로 뜀 |
| State (12) | 엉덩이 높이, 몸통 속도, 엉덩이·무릎 각도·각속도, 입력 링크 길이, 현재 변속비, 발 접촉, 이륙 여부, 경과 시간 |
| Action | 엉덩이·무릎 모터 토크 (최대 15 N·m) + 변속 다리만 입력 링크 길이 명령 |
| Reward | 수직: 10 × (최고 엉덩이 높이가 올라간 양) · 수평: 10 × (앞으로 간 양), 안전 착지가 아니면 일부만 · 실패 −1 |
| 알고리즘 | PPO (직접 구현, γ 0.99, GAE λ 0.95, clip 0.2, 수직 600회·수평 1000회 반복) |

비교한 다리 네 가지:

- **고정**: 입력 링크 30 mm 고정 (N = 1)
- **변속 (이상적 구동)**: 입력 링크 길이가 명령대로 곧바로 바뀜 (길이 조절 모터의 힘 제한 없음)
- **변속 (속도 제한)**: 입력 링크 길이 변화가 10 ms에 최대 1 mm (0.1 m/s), 힘 제한 없음
- **변속 (속도 제한, 힘 204 N)**: 속도 제한에 더해 길이 조절 모터가 미는 힘을 204 N 이하로 제한 (실제 길이 조절 모터의 정격 힘)

## 결과

평가값 = 학습이 끝난 정책을 탐색 잡음 없이, 시작 자세 ±1.5° 무작위로 512회 실행한 평균.
같은 설정을 난수(seed)만 바꿔 여러 번(n = 학습 횟수) 따로 학습하고, 그 평가값들의 평균 ± 95 % 신뢰구간을 적음.

| 과제 | 다리 | 평가값 평균 ± 95 % 신뢰구간 [m] | 학습마다의 평가값 [m] |
|---|---|---|---|
| 수직 점프 (최고 엉덩이 높이) | 고정 (입력 링크 30 mm) | 0.885 ± 0.000 | 0.884, 0.885, 0.885, 0.884, 0.885 |
| 수직 점프 (최고 엉덩이 높이) | 변속 (이상적 구동) | 0.895 ± 0.682 | 1.397, 1.292, 0.299, 1.190, 0.299 |
| 수직 점프 (최고 엉덩이 높이) | 변속 (속도 제한) | 0.935 ± 0.002 | 0.932, 0.935, 0.935, 0.937, 0.936 |
| 수직 점프 (최고 엉덩이 높이) | 변속 (속도 제한, 힘 204 N) | 0.918 ± 0.000 | 0.918, 0.919, 0.918, 0.918, 0.918 |
| 수평 점프 (점프 거리) | 고정 (입력 링크 30 mm) | 0.615 ± 0.242 | 0.806, 0.558, 0.753, 0.311, 0.647 |
| 수평 점프 (점프 거리) | 변속 (이상적 구동) | 2.717 ± 1.311 | 2.055, 3.515, 1.369, 3.970, 2.673 |
| 수평 점프 (점프 거리) | 변속 (속도 제한) | 0.856 ± 0.164 | 0.986, 0.655, 0.963, 0.823, 0.855 |
| 수평 점프 (점프 거리) | 변속 (속도 제한, 힘 204 N) | 0.756 ± 0.061 | 0.836, 0.702, 0.747, 0.751, 0.742 |

| 학습 곡선 (학습 중 값, 탐색 잡음 포함) | 학습 후 평가 |
|---|---|
| ![](figures/curve_vertical.png) | ![](figures/bar_vertical.png) |
| ![](figures/curve_horizontal.png) | ![](figures/bar_horizontal.png) |

- 이상적 구동과 속도 제한 다리는 길이 조절 모터의 힘에 제한이 없는 조건. 이상적 구동에서 가장 높게·멀리 뛴 정책을 힘만 204 N으로 제한해 다시 평가하면 수직 1.397 → 0.547 m, 수평 3.970 → 0.022 m.
- 힘 204 N 다리: 수직 점프는 고정보다 +3.8 % (신뢰구간 겹치지 않음). 수평 점프는 평균 0.756 대 0.615 m로 신뢰구간이 겹침.
- 수평 점프에서 512회 중 안전하게 착지한 점프만 평균한 거리는 고정 0.817–0.838 m, 힘 204 N 0.789–0.838 m로 같은 수준 (학습 5번의 범위). 평균의 차이는 착지 실패(거리 0) 비율의 차이(고정 3–62 %, 힘 204 N 0–16 %)에서 옴.
- 수직 점프 이상적 구동은 5번 학습 중 2번(0.299, 0.299 m)이 낮은 답에 갇힘 (학습 후반 내내 값이 그대로).
- 학습 곡선은 학습 중(행동에 탐색 잡음이 섞인 상태)의 값이라, 잡음 없이 평가한 막대보다 낮게 나옴.

학습 한 번마다 그린 학습 곡선:

![학습 한 번마다 (수직 점프)](figures/seeds_vertical.png)

![학습 한 번마다 (수평 점프)](figures/seeds_horizontal.png)

- 수평 점프는 학습 중 값이 끝까지 크게 오르내림. 저장된 정책은 마지막 반복의 것 하나뿐이라, 학습이 끝난 시점에 따라 평가값이 달라짐 (고정 0.311–0.806 m).

## 점프하는 동안의 변속비

아래 영상과 같은 점프에서의 변속비 N(= 무릎 토크 ÷ 모터 토크) 변화. 점은 발이 땅에서 떨어진 순간.

![점프하는 동안의 변속비](figures/ratio_during_jump.png)

같은 점프를 무릎 굽힘 각도 기준으로 다시 그린 그래프 (출발부터 발이 떨어질 때까지, 왼쪽이 웅크린 자세).

![무릎 각도에 따른 변속비](figures/ratio_vs_knee.png)

- 수직 · 변속 (이상적 구동): 출발 N 1.0 → 무릎 53°에서 최대 2.1 → 발이 떨어질 때 1.1
- 수직 · 변속 (속도 제한): 출발 N 1.0 → 무릎 105°에서 최대 1.4 → 발이 떨어질 때 1.2
- 수직 · 변속 (속도 제한, 힘 204 N): 출발 N 1.0 → 무릎 94°에서 최대 1.2 → 발이 떨어질 때 1.0
- 수평 · 변속 (이상적 구동): 출발 N 1.3 → 무릎 72°에서 최대 4.5 → 발이 떨어질 때 1.0
- 수평 · 변속 (속도 제한): 출발 N 1.0 → 무릎 37°에서 최대 2.3 → 발이 떨어질 때 2.3
- 수평 · 변속 (속도 제한, 힘 204 N): 출발 N 1.0 → 무릎 39°에서 최대 1.3 → 발이 떨어질 때 1.3
- N이 크면 같은 모터 토크로 무릎 토크가 크고, N = 1이면 같은 모터 속도로 무릎이 가장 빠름.


## 학습된 policy 시행 결과 영상

각 다리의 학습 중 평가값이 가장 높은 것으로 만든 영상과 그 학습의 평가값.

**수직 점프**

<table>
<tr><td align="center"><img src="figures/policy_vertical_fixed.gif" width="380"><br>고정 (입력 링크 30 mm)<br>평가값 0.885 m</td><td align="center"><img src="figures/policy_vertical_ideal.gif" width="380"><br>변속 (이상적 구동)<br>평가값 1.397 m</td></tr>
<tr><td align="center"><img src="figures/policy_vertical_rate.gif" width="380"><br>변속 (속도 제한)<br>평가값 0.937 m</td><td align="center"><img src="figures/policy_vertical_rate204.gif" width="380"><br>변속 (속도 제한, 힘 204 N)<br>평가값 0.919 m</td></tr>
</table>

**수평 점프**

<table>
<tr><td align="center"><img src="figures/policy_horizontal_fixed.gif" width="380"><br>고정 (입력 링크 30 mm)<br>평가값 0.806 m</td><td align="center"><img src="figures/policy_horizontal_ideal.gif" width="380"><br>변속 (이상적 구동)<br>평가값 3.970 m</td></tr>
<tr><td align="center"><img src="figures/policy_horizontal_rate.gif" width="380"><br>변속 (속도 제한)<br>평가값 0.986 m</td><td align="center"><img src="figures/policy_horizontal_rate204.gif" width="380"><br>변속 (속도 제한, 힘 204 N)<br>평가값 0.836 m</td></tr>
</table>

## 실행 방법

```bash
pip install -r requirements.txt

# 학습 (결과: runs_long/<과제>_<다리>_ppo_<tag>_s<seed>/)
python train_full.py --task vertical --robot fixed --iters 600 --tag long --out runs_long --seed 0       # 고정
python train_full.py --task vertical --robot cvt --iters 600 --tag long --out runs_long --seed 0         # 변속 (이상적 구동)
python train_full.py --task vertical --robot cvt --arm_zero30 --l_rate 0.1 --iters 600 --tag lr01long --out runs_long --seed 0   # 변속 (속도 제한)
python train_full.py --task vertical --robot cvt --arm_zero30 --l_rate 0.1 --arm_force 204 --iters 600 --tag lr01f204long --out runs_long --seed 0   # 변속 (속도 제한, 힘 204 N)
python train_full.py --task horizontal --robot fixed --iters 1000 --tag long --out runs_long --seed 0    # 수평 점프

# 평가 (탐색 잡음 없이 512회)
python evaluate.py runs_long/vertical_fixed_ppo_long_s0
```

## 학습된 모델

같은 설정을 난수(seed)만 바꿔 여러 번 학습함. 아래 0, 1, 2…는 그 난수 번호 (학습할 때 `--seed 0`처럼 넣은 값).

| 과제 | 다리 | 학습된 모델 (난수 번호) |
|---|---|---|
| 수직 점프 | 고정 (입력 링크 30 mm) | [0](runs_long/vertical_fixed_ppo_long_s0/model.pt) · [1](runs_long/vertical_fixed_ppo_long_s1/model.pt) · [2](runs_long/vertical_fixed_ppo_long_s2/model.pt) · [3](runs_long/vertical_fixed_ppo_long_s3/model.pt) · [4](runs_long/vertical_fixed_ppo_long_s4/model.pt) |
| 수직 점프 | 변속 (이상적 구동) | [0](runs_long/vertical_cvt_ppo_long_s0/model.pt) · [1](runs_long/vertical_cvt_ppo_long_s1/model.pt) · [2](runs_long/vertical_cvt_ppo_long_s2/model.pt) · [3](runs_long/vertical_cvt_ppo_long_s3/model.pt) · [4](runs_long/vertical_cvt_ppo_long_s4/model.pt) |
| 수직 점프 | 변속 (속도 제한) | [0](runs_long/vertical_cvt_ppo_lr01long_s0/model.pt) · [1](runs_long/vertical_cvt_ppo_lr01long_s1/model.pt) · [2](runs_long/vertical_cvt_ppo_lr01long_s2/model.pt) · [3](runs_long/vertical_cvt_ppo_lr01long_s3/model.pt) · [4](runs_long/vertical_cvt_ppo_lr01long_s4/model.pt) |
| 수직 점프 | 변속 (속도 제한, 힘 204 N) | [0](runs_long/vertical_cvt_ppo_lr01f204long_s0/model.pt) · [1](runs_long/vertical_cvt_ppo_lr01f204long_s1/model.pt) · [2](runs_long/vertical_cvt_ppo_lr01f204long_s2/model.pt) · [3](runs_long/vertical_cvt_ppo_lr01f204long_s3/model.pt) · [4](runs_long/vertical_cvt_ppo_lr01f204long_s4/model.pt) |
| 수평 점프 | 고정 (입력 링크 30 mm) | [0](runs_long/horizontal_fixed_ppo_long_s0/model.pt) · [1](runs_long/horizontal_fixed_ppo_long_s1/model.pt) · [2](runs_long/horizontal_fixed_ppo_long_s2/model.pt) · [3](runs_long/horizontal_fixed_ppo_long_s3/model.pt) · [4](runs_long/horizontal_fixed_ppo_long_s4/model.pt) |
| 수평 점프 | 변속 (이상적 구동) | [0](runs_long/horizontal_cvt_ppo_long_s0/model.pt) · [1](runs_long/horizontal_cvt_ppo_long_s1/model.pt) · [2](runs_long/horizontal_cvt_ppo_long_s2/model.pt) · [3](runs_long/horizontal_cvt_ppo_long_s3/model.pt) · [4](runs_long/horizontal_cvt_ppo_long_s4/model.pt) |
| 수평 점프 | 변속 (속도 제한) | [0](runs_long/horizontal_cvt_ppo_lr01long_s0/model.pt) · [1](runs_long/horizontal_cvt_ppo_lr01long_s1/model.pt) · [2](runs_long/horizontal_cvt_ppo_lr01long_s2/model.pt) · [3](runs_long/horizontal_cvt_ppo_lr01long_s3/model.pt) · [4](runs_long/horizontal_cvt_ppo_lr01long_s4/model.pt) |
| 수평 점프 | 변속 (속도 제한, 힘 204 N) | [0](runs_long/horizontal_cvt_ppo_lr01f204long_s0/model.pt) · [1](runs_long/horizontal_cvt_ppo_lr01f204long_s1/model.pt) · [2](runs_long/horizontal_cvt_ppo_lr01f204long_s2/model.pt) · [3](runs_long/horizontal_cvt_ppo_lr01f204long_s3/model.pt) · [4](runs_long/horizontal_cvt_ppo_lr01f204long_s4/model.pt) |
