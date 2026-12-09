# Straight Conditionals, Curved Trajectories

서울대학교 2026년 2학기 시스템소프트웨어특강(Mathematical Principles of Diffusion Models) 최종 프로젝트다.

- 웹사이트: <https://mang330.github.io/2026-2-flow-matching-viz/>
- 소스 코드: <https://github.com/mang330/2026-2-flow-matching-viz>

π0, GR00T N1 같은 로봇 VLA 모델은 flow matching으로 행동을 생성한다. 노이즈에서 출발해 속도장을 따라 ODE를 풀면 행동이 나오고, 로봇은 빠르게 반응해야 해서 이 ODE를 적은 스텝으로 푼다(π0는 10스텝). 같은 상황에서 가능한 행동이 여러 개일 수도 있다. 장애물을 왼쪽으로도 오른쪽으로도 피할 수 있으면 행동 분포에 모드가 두 개 생긴다.

이런 분포에서 ODE 궤적과 적은 스텝 샘플이 어떻게 되는지 2D 가우시안 혼합으로 시각화했다. 속도장은 신경망을 학습하지 않고 닫힌 형태로 계산했다. 브라우저만 있으면 실행된다.

## 1. 주제와 수학적 배경

시간 방향은 강의 Lecture 4를 따랐다. $T=1$이고 $t=0$이 prior, $t=1$이 데이터다. 제목은 Lecture 4의 슬라이드 제목 “Straight conditionals, curved trajectories”에서 가져왔다. 강의의 가우시안 예를 2D 가우시안 혼합과 적은 스텝 샘플링으로 넓혔다.

노이즈 $x_0\sim\mathcal N(0,\mathbf I)$와 데이터 $x_T$를 독립으로 짝지어 보간한다. 생성에 쓰는 주변 속도 $v_t$는 $x_t=x$일 때 조건부 속도 $u_t$의 평균이다.

$$x_t=a_tx_0+b_tx_T,\qquad u_t=\dot a_tx_0+\dot b_tx_T,\qquad v_t(x)=\mathbb E[u_t\mid x_t=x]$$

ODE $d\tilde x_t/dt=v_t(\tilde x_t)$를 $t=0$부터 $1$까지 풀면 prior가 데이터 분포로 옮겨진다(강의 Proposition 4). 조건부 손실 $\mathcal L_{\mathrm{CFM}}$은 주변 손실 $\mathcal L_{\mathrm{FM}}$과 상수만큼만 달라서(Theorem 5), 조건부 속도에 회귀해도 $v_t$를 배운다.

데이터가 등방 가우시안 혼합 $\sum_k\pi_k\mathcal N(m_k,\sigma_k^2\mathbf I)$이면 성분마다 $(x_0,x_T,x_t)$가 결합 가우시안이라 $v_t$가 닫힌 형태로 나온다. $c_k=a_t^2+b_t^2\sigma_k^2$로 두면 다음과 같다.

$$v_t(x)=\sum_k w_k(x)\Big[\dot b_tm_k+\frac{a_t\dot a_t+b_t\dot b_t\sigma_k^2}{c_k}(x-b_tm_k)\Big],\qquad w_k(x)\propto\pi_k\mathcal N(x;b_tm_k,c_k\mathbf I)$$

Gaussian FM의 흐름은 확산 과정의 PF-ODE와 같다(강의 Part IV). score로 쓰면 $v_t=\frac{\dot b}{b}x+a^2(\frac{\dot b}{b}-\frac{\dot a}{a})\nabla\log p_t$이다. 대응하는 확산은 시각 $s=1-t$에서 $\alpha_s=b_{1-s}$, $\sigma_s=a_{1-s}$이다. $s$에 대한 미분을 점으로 쓰면 $f=\dot\alpha_s/\alpha_s$, $g^2=2\sigma_s^2(\dot\sigma_s/\sigma_s-\dot\alpha_s/\alpha_s)$이다.

$\lambda_t=a_t+b_t$, $\tau=b_t/(a_t+b_t)$로 두면 같은 짝 $(x_0,x_T)$에 대해 $a_tx_0+b_tx_T=\lambda_t\big[(1-\tau)x_0+\tau x_T\big]$이다. 가우시안 스케줄의 흐름은 모두 linear 흐름을 시각 $\tau(t)$로 따라가며 $\lambda_t$배 한 것이고, $\lambda_0=\lambda_1=1$이라 도착점이 같다.

직진성은 강의 Part V의 정의 $S=\int_0^1\mathbb E|(\tilde x_1-\tilde x_0)-v_t(\tilde x_t)|^2dt$를 두 스케줄에 적용해 쟀다. $S=0$이면 1스텝 Euler가 정확하다. 경로 길이 $L=\int_0^1|v_t|dt$를 써서 $S$를 모양항 $\mathbb E[L^2-|\tilde x_1-\tilde x_0|^2]$과 시간표항 $\mathbb E\int_0^1(|v_t|-L)^2dt$로 나눴다. 이 분해는 직접 유도했다. Lemma 9 증명의 분산 항등식 $\int|v_t|^2dt-|\tilde x_1-\tilde x_0|^2=\int|v_t-(\tilde x_1-\tilde x_0)|^2dt$에, 같은 항등식을 속력 $|v_t|$에 쓴 $\int|v_t|^2dt=L^2+\int(|v_t|-L)^2dt$를 대입해 얻었다.

## 2. 사용법

툴바에서 데이터 분포를 고른다. 장애물 회피(2모드), 3모드, 원형 8모드, 단일 가우시안이 있고 모드 추가·삭제, 초기화, 표본 다시 뽑기도 툴바에 있다. 2D 그림의 원(모드 중심)과 네모(σ)를 끌면 데이터가 바뀌고, 바뀐 데이터는 모든 2D 그림에 반영된다. 패널 A의 1D 그림만 따로 1D 데이터를 쓴다.

- A. 직선 경로와 ODE 궤적: 학습에 쓰는 직선 경로와 ODE 궤적을 겹쳐 그린다. 1D 그림에서 교차하는 쌍을 세고, 2D 그림의 배경은 각 노이즈가 도착하는 모드를 나타낸다.
- B. 속도장: $t$를 바꾸며 속도장 화살표, 입자, 탐침의 사후확률 $w_k$와 성분 속도 $v_k$를 그린다. “MC 보기”를 켜면 조건부 속도와 그 몬테카를로 평균, 후보 화살표로 본 Theorem 5의 손실 분해가 나온다.
- C. 스텝 수와 solver: 스텝 수 $N$(1–50)과 Euler/Heun을 바꿔 샘플과 NFE–오차 그래프를 비교한다. 그림을 클릭하면 그 점에서 출발하는 경로를 그린다.
- D. 스케줄 비교: linear와 cos/sin의 궤적을 겹쳐 그린다. “λ로 맞추기”, $S$ 분해 표, 등가 확산 계수 그래프, 적은 스텝 오차 그래프가 있다.
- 검증: 7가지 검사를 브라우저에서 실행한다. 접혀 있고 제목 줄에 통과 수가 나온다.

패널 B·C·D 아래의 “수식: …”을 펼치면 유도와 정의가 나온다. URL 파라미터로 시작 상태를 정한다(예: `?preset=ring8`, `?t=0.3`, `?n=4&solver=heun`, `?view=both`, 발표용 큰 글씨 `?present=1`). 로컬에서는 `index.html`을 바로 열면 되고(인터넷 불필요), 프로젝트 폴더에서 `python -m http.server`로 띄워도 된다.

## 3. 핵심 구현

빌드 도구나 프레임워크 없이 HTML/CSS/JavaScript로 만들었다. 수식은 KaTeX, 그래프는 Plotly.js(basic)로 그렸고 두 라이브러리는 `vendor/`에 넣었다.

계산은 `js/flow.js`에 모으고 화면 코드와 분리했다. `js/app.js`는 공유 상태와 갱신 순서를, `js/panel-a.js`–`panel-d.js`와 `js/verify.js`는 패널별 계산과 그리기를 맡는다.

- 속도장은 시각 $t$마다 성분별 상수를 한 번 계산해 두고 점마다 다시 쓴다. 사후확률은 log-sum-exp로 정규화해서 $\sigma=0.1$이나 먼 점에서도 값이 깨지지 않는다.
- 닫힌 형태가 맞는지 확인하려고 $v_t$를 몬테카를로로 따로 추정했다. 데이터 표본 $x_T^{(i)}$에 가중치 $\mathcal N(x;b_tx_T^{(i)},a_t^2\mathbf I)$를 주는 자기정규화 중요도 표집이라 닫힌 형태의 조건화 공식을 쓰지 않는다. 두 값의 차이는 델타법 표준오차로 만든 z-점수와 ESS로 판정했다.
- 적은 스텝 샘플의 분포 오차는 32개 방향의 sliced Wasserstein-2(SW₂)로 쟀다. 기준은 같은 노이즈에서 RK4로 푼 샘플이라 이산화 오차만 남는다.
- 드래그하는 동안에는 표본과 스텝을 줄인 미리보기만 그린다. 무거운 계산은 드래그가 끝난 뒤 화면에 보이는 패널부터 작게 나눠서 한다.
- `tests/reference.py`가 numpy로 따로 구현한 기준값을 만든다. 엔진 테스트 47개(`tests/test.html` 또는 `python tests/run_tests.py`)는 이 기준값과의 대조, 연속 방정식, MC z-점수 등을 검사한다. `tests/pw_smoke.py`는 Playwright로 드래그와 슬라이더를 실제로 조작하며 오류와 렌더링을 검사한다.

## 4. 주요 관찰과 해석

따로 적지 않은 수치는 장애물 회피 프리셋(모드 $(\pm2.5,2.5)$, $\sigma=0.5$)의 기본 설정에서 잰 값이다.

1. 궤적 교차. 1D 그림의 기본 데이터(모드 $\pm2$, $\sigma=0.4$)에서 직선 경로 40개는 780쌍 중 325쌍이 교차했고, ODE 궤적은 한 쌍도 교차하지 않았다. ODE 궤적은 각 점을 지나는 조건부 속도들의 평균을 따라가며 휜다. 2D 그림은 시간 축이 빠진 투영이라 궤적이 겹쳐 보일 수 있다.
2. 노이즈 공간 분할. 각 모드로 가는 노이즈 영역의 prior 질량은 그 모드의 비율과 같아야 한다(Proposition 4). 장애물 회피 프리셋은 좌우 대칭이라 반반은 대칭만으로도 나온다. 이 관계는 3모드 프리셋에서 확인했다. prior 질량은 33.3/33.3/33.4%, 데이터 표본 비율은 33.1/33.3/33.7%로 표본 오차 안에서 같았다.
3. 모드 평균화. linear에서 $v_0(x)=\mathbb E[x_T]-x$이므로 1스텝 Euler는 모든 샘플을 데이터 평균으로 보낸다. 장애물 회피 프리셋에서는 이 평균이 두 모드 사이의 장애물 위치다. 1스텝 Heun의 결과 $\mathbb E[x_T]+x_0/2$도 평균 근처에 있다. NFE 2에서는 Euler 2스텝의 SW₂(0.64)가 Heun 1스텝(1.44)보다 작았고, NFE 4부터는 Heun의 SW₂가 더 작았다.
4. 수렴 차수. $N=20$과 $N=40$의 끝점 오차 비로 잰 샘플별 차수의 중앙값은 Euler 0.99, Heun 1.93으로 이론값 1, 2와 비슷했다. SW₂로 보면 Heun의 기울기는 NFE 6–50에서 약 −1.5, NFE 50–400에서 약 −1.86으로 −2에 더 가까웠다.
5. 스케줄 비교. 같은 노이즈에서 출발한 linear와 cos/sin 궤적은 같은 점에 도착했다. 도착점의 최대 차이는 RK4 200스텝에서 $2.6\times10^{-7}$, 400스텝에서 $1.7\times10^{-8}$로 스텝을 늘리면 줄어드는 수치 오차다. 중간 시각 $t=0.25, 0.5, 0.75$에서도 $\tilde x_t^{\cos/\sin}=\lambda_t\tilde x_{\tau(t)}^{\mathrm{lin}}$가 성립했다. 경로 모양과 시간표는 다르다. $S$는 linear가 1.484(모양 1.072, 시간표 0.412)로 cos/sin의 2.665(모양 0.774, 시간표 1.891)보다 작았다. 그러나 NFE 4에서 Euler의 SW₂는 cos/sin이 0.267로 linear의 0.302보다 작았다(prior 표본 시드 10개 모두 같은 순서). 어느 스케줄의 적은 스텝 오차가 작은지는 solver와 데이터에 따라 달랐고(Euler는 cos/sin, Heun은 linear가 작은 경우가 많았다), $S$만으로는 정해지지 않았다.
6. 등가 확산. 두 스케줄 모두 $g^2$가 양수라 compatibility 조건($\alpha_s/\sigma_s$가 $s$에 대해 감소)을 만족하고, $g^2$는 prior 쪽 끝에서 발산한다. cos/sin은 $g^2=-2f$, $\alpha^2+\sigma^2=1$인 VP 확산과 같은 꼴이다.

강의 Part V의 reflow는 닫힌 형태가 없어 다루지 않았다.

## 5. 참고문헌

1. 문태섭, Lecture 4: Flow-based perspective (v3), *Mathematical Principles of Diffusion Models*, 서울대학교, 2026 가을.
2. C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon, *The Principles of Diffusion Models*, arXiv:2510.21890, 2025.
3. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, “Flow Matching for Generative Modeling,” ICLR 2023 (arXiv:2210.02747).
4. Y. Lipman et al., “Flow Matching Guide and Code,” arXiv:2412.06264, 2024.
5. X. Liu, C. Gong, Q. Liu, “Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow,” ICLR 2023 (arXiv:2209.03003).
6. M. S. Albergo, E. Vanden-Eijnden, “Building Normalizing Flows with Stochastic Interpolants,” ICLR 2023 (arXiv:2209.15571).
7. Y. Song et al., “Score-Based Generative Modeling through Stochastic Differential Equations,” ICLR 2021 (arXiv:2011.13456).
8. D. P. Kingma, T. Salimans, B. Poole, J. Ho, “Variational Diffusion Models,” NeurIPS 2021 (arXiv:2107.00630).
9. T. Karras, M. Aittala, T. Aila, S. Laine, “Elucidating the Design Space of Diffusion-Based Generative Models,” NeurIPS 2022 (arXiv:2206.00364).
10. A. Nichol, P. Dhariwal, “Improved Denoising Diffusion Probabilistic Models,” ICML 2021 (arXiv:2102.09672).
11. K. Black et al., “π0: A Vision-Language-Action Flow Model for General Robot Control,” RSS 2025 (arXiv:2410.24164).
12. NVIDIA (J. Bjorck et al.), “GR00T N1: An Open Foundation Model for Generalist Humanoid Robots,” arXiv:2503.14734, 2025.

외부 라이브러리: KaTeX 0.16.11(MIT), plotly.js-basic-dist-min 2.35.2(MIT). 라이선스는 `vendor/` 안에 있다.
