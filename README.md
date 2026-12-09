# Straight Conditionals, Curved Trajectories

flow matching의 궤적과 적은 스텝 샘플링을 2D 가우시안 혼합에서 시각화했다. 속도장은 신경망을 학습하지 않고 닫힌 형태로 계산했다.

- 웹사이트: <https://mang330.github.io/2026-2-flow-matching-viz/>
- 소스 코드: <https://github.com/mang330/2026-2-flow-matching-viz>
- 과목: Mathematical Principles of Diffusion Models (시스템소프트웨어특강, 서울대학교, 2026 가을) 최종 프로젝트
- 실행 환경: 브라우저만 필요 (설치·서버 없음)

## 1. 주제와 수학적 배경

강의 Lecture 4의 시간 방향을 따른다($T=1$, $t=0$이 prior, $t=1$이 데이터). 제목은 강의 Lecture 4의 슬라이드 제목 “Straight conditionals, curved trajectories”에서 따왔다. 강의의 가우시안 예를 2D 가우시안 혼합과 적은 스텝 샘플링으로 넓혔다.

- 노이즈 $x_0\sim\mathcal N(0,\mathbf I)$와 데이터 $x_T\sim p_{\mathrm{data}}$를 독립으로 짝짓고 보간 $x_t=a_tx_0+b_tx_T$로 잇는다. 조건부 속도는 $u_t=\dot a_tx_0+\dot b_tx_T$이다.
- 생성에 쓰는 주변 속도는 $v_t(x)=\mathbb E[u_t\mid x_t=x]$이고, $\dot{\tilde x}_t=v_t(\tilde x_t)$를 적분하면 prior가 데이터 분포로 옮겨진다(강의 Proposition 4). 조건부 손실 $\mathcal L_{\mathrm{CFM}}$은 주변 손실 $\mathcal L_{\mathrm{FM}}$과 상수만큼 차이 나므로, 조건부 속도에 회귀해도 이 평균을 배운다(Theorem 5).
- 닫힌 형태: 데이터가 등방 가우시안 혼합 $\sum_k\pi_k\mathcal N(m_k,\sigma_k^2\mathbf I)$이면 성분마다 $(x_0,x_T,x_t)$가 결합 가우시안이다. $c_k=a_t^2+b_t^2\sigma_k^2$로 두면
  $$v_t(x)=\sum_k w_k(x)\Big[\dot b_tm_k+\frac{a_t\dot a_t+b_t\dot b_t\sigma_k^2}{c_k}(x-b_tm_k)\Big],\qquad w_k(x)\propto\pi_k\,\mathcal N(x;\,b_tm_k,\,c_k\mathbf I).$$
- Gaussian FM = PF-ODE(강의 Part IV): $v_t=\frac{\dot b}{b}x+a^2(\frac{\dot b}{b}-\frac{\dot a}{a})\nabla\log p_t$. 확산 쪽 시각 $s=1-t$에서 $\alpha_s=b_{1-s}$, $\sigma_s=a_{1-s}$이고 $f=\dot\alpha/\alpha$, $g^2=2\sigma^2(\dot\sigma/\sigma-\dot\alpha/\alpha)$이다.
- 스케줄 불변성: 같은 짝에 대해 $a_tx_0+b_tx_T=\lambda_t\big[(1-\tau)x_0+\tau x_T\big]$, $\lambda_t=a_t+b_t$, $\tau=b_t/(a_t+b_t)$이므로, 모든 가우시안 스케줄의 흐름은 linear 흐름을 시각 $\tau(t)$로 따라가며 $\lambda_t$배 한 것이다. $\lambda_0=\lambda_1=1$이라 도착점이 같다.
- 직진성: $S=\int_0^1\mathbb E\|(\tilde x_1-\tilde x_0)-v_t(\tilde x_t)\|^2dt$(강의 Part V의 정의를 두 스케줄에 적용). $S=0$이면 1스텝 Euler가 정확하다. 모양항 $\mathbb E[L^2-|\tilde x_1-\tilde x_0|^2]$과 시간표항 $\mathbb E\int(|v_t|-L)^2dt$로 나누는 분해($L=\int|v_t|dt$)는 직접 유도했다. 강의 Lemma 9 증명의 분산 항등식 $\int|v_t|^2dt-|\tilde x_1-\tilde x_0|^2=\int|v_t-(\tilde x_1-\tilde x_0)|^2dt$에 같은 항등식을 속력 $|v_t|$에 한 번 더 쓰면 $\int|v_t|^2dt=L^2+\int(|v_t|-L)^2dt$이다.

## 2. 사용법

- 툴바: 데이터 분포 선택(장애물 회피 2모드 / 3모드 / 원형 8모드 / 단일 가우시안), 모드 추가·삭제, 초기화, “표본 다시 뽑기”(prior·데이터 표본을 새로 뽑음)
- 드래그: 2D 그림의 원(모드 중심)과 네모(σ). 바꾼 데이터는 모든 2D 그림에 반영된다. 패널 A의 1D 그림은 별도 1D 데이터를 쓴다.
- “수식: …”(패널 B·C·D 아래): 접어 둔 수식과 정의

| 패널 | 내용 | 조작 |
|---|---|---|
| A. 직선 경로와 ODE 궤적 | 1D에서 직선 경로와 ODE 궤적의 교차 쌍 수. 2D에서 노이즈 공간의 모드별 분할과 영역별 prior 질량 | 1D·2D 모드 드래그, 쌍 수, 색(도착 모드/시각) |
| B. 속도장 | $v_t$ 화살표, 입자, 탐침의 사후확률 $w_k$와 성분 속도 $v_k$. MC 보기: 조건부 속도, 몬테카를로 평균, ESS, 후보 화살표로 본 Theorem 5의 손실 분해 | $t$ 슬라이더·재생, 탐침·후보 화살표 드래그 |
| C. 스텝 수와 solver | N스텝 샘플, 스텝 경로와 정확한 궤적, NFE–오차 그래프(SW₂ 또는 끝점 오차) | $N$(1–50), Euler/Heun, 클릭으로 $x_0$ 지정 |
| D. 스케줄 비교 | linear와 cos/sin의 궤적과 시간 눈금, λ로 맞추기, $S$ 분해 표, 등가 확산 계수 $-f$, $g^2$, 적은 스텝 오차 비교 | 보기 전환, 시간 눈금, λ로 맞추기 |
| 검증 | 7가지 검사를 브라우저에서 실행. 접혀 있고 제목 줄에 통과 수 표시 | 제목 줄을 눌러 펼치기, 다시 실행 |

- URL 파라미터: `?preset=ring8`, `?t=0.3`(B), `?n=4&solver=heun`(C), `?view=both`(D), `?present=1`(프로젝터용 큰 글씨), `?perf=1`(계산 시간 표시). 예: `index.html?preset=avoid2&n=1#panel-c`
- 로컬 실행: `index.html` 더블클릭(인터넷 연결 불필요), 또는 이 폴더에서 `python -m http.server` 후 <http://localhost:8000>

## 3. 핵심 구현

빌드 단계와 프레임워크 없이 HTML/CSS/JavaScript로 작성했다. 수식은 KaTeX, 그래프는 Plotly.js(basic)를 썼고 둘 다 `vendor/`에 포함했다.

| 파일 | 역할 |
|---|---|
| `js/flow.js` | 계산 엔진(전역 `FM`, 화면과 무관). 스케줄, GMM 닫힌 형태 속도·사후확률·밀도·score(log-sum-exp), Euler/Heun/RK4, 1D 판, 단일 가우시안 닫힌 해, 자기정규화 중요도 표집 MC, 등가 확산 계수, λ 사상, 지표(SW₂, 직진성 분해, 수렴 차수 등) |
| `js/app.js` | 공유 상태·프리셋·URL 파라미터, 갱신 스케줄러 `App.invalidate(kind)` |
| `js/plane.js` | 캔버스 그림판(세계↔화면 좌표, 화살표·원), 모드 드래그 편집 |
| `js/panel-a.js` … `panel-d.js`, `js/verify.js` | 패널별 계산·그리기·조작 |
| `tests/` | 엔진 단위 테스트와 브라우저 스모크 테스트 |

- 닫힌 형태 속도장: 시각 $t$마다 성분 상수($c_k$, $\gamma_k$, 정규화 상수)를 한 번 계산하고 점마다 재사용한다. 사후확률은 log-sum-exp로 정규화해 $\sigma=0.1$, 먼 점에서도 안정적이다.
- 독립 검증: MC는 데이터 표본 $x_T^{(i)}$에 우도 가중치 $\mathcal N(x;\,b_tx_T^{(i)},a_t^2\mathbf I)$를 주는 SNIS로, 닫힌 형태의 조건화 공식을 쓰지 않는다. 판정은 델타법 표준오차로 만든 z-점수와 ESS로 한다.
- 분포 오차: 32개 방향의 sliced Wasserstein-2. 비교 대상은 같은 노이즈에서 RK4로 푼 샘플(공통 난수)이라 이산화 오차만 잰다.
- 갱신 방식: 드래그 중에는 표본·스텝을 줄인 미리보기만 그린다. 무거운 계산은 드래그가 끝난 뒤 보이는 패널부터 시작하고, 작은 조각으로 나눠 그 사이에 화면을 그린다. 새 변경이 오면 진행 중인 계산은 세대 번호로 버린다.
- 테스트:
  - `tests/reference.py`: numpy로 독립 구현한 기준값 → `tests/fixtures.js`
  - `tests/test.html`(또는 `python tests/run_tests.py`): 엔진 테스트 47개(기준값 대조, 연속 방정식, 1D 분위수 사상, $S$ 닫힌 형태, MC z-점수 등)
  - `tests/pw_smoke.py`: Playwright로 실제 드래그·슬라이더 조작과 오류·렌더링 검사(`--url <사이트 주소>`를 주면 배포된 사이트를 검사)

## 4. 주요 관찰과 해석

수치는 따로 적지 않으면 장애물 회피 프리셋(모드 $(\pm2.5,2.5)$, $\sigma=0.5$)의 기본 설정에서 사이트가 계산한 값이다.

1. 궤적의 교차. 1D 그림의 기본 데이터(모드 $\pm2$, $\sigma=0.4$)에서 직선 경로 40개는 780쌍 중 325쌍이 교차하고, ODE 궤적은 교차하지 않는다. ODE 궤적은 한 점을 지나는 조건부 속도들의 평균을 따라가며 휜다. 2D 그림은 시간 축이 빠진 투영이라 궤적이 겹쳐 보일 수 있다.
2. 노이즈 공간 분할. 각 모드로 가는 노이즈 영역의 prior 질량은 데이터의 모드 비율과 같아야 한다(Proposition 4). 장애물 회피 프리셋은 좌우 대칭이라 반반이라는 결과가 대칭만으로도 나오므로 3모드 프리셋에서 확인했다. prior 질량은 33.3% / 33.3% / 33.4%, 데이터 표본 비율은 33.1% / 33.3% / 33.7%로 표본 오차 안에서 같다.
3. 모드 평균화. linear에서 $v_0(x)=\mathbb E[x_T]-x$이므로 1스텝 Euler는 모든 샘플을 데이터 평균으로 보낸다. 이 프리셋에서 그 점은 두 모드 사이의 장애물 위치다. 1스텝 Heun의 결과 $\mathbb E[x_T]+x_0/2$도 평균 근처에 있다. NFE 2에서는 Euler 2스텝의 SW₂(0.64)가 Heun 1스텝(1.44)보다 작다. NFE 4부터는 Heun의 오차가 더 작다. 모드의 $\sigma$를 0.1로 줄이면 NFE 8까지 Euler의 오차가 Heun보다 작다.
4. 수렴 차수. 샘플별 끝점 오차 비의 중앙값으로 잰 차수는 Euler 0.99, Heun 1.93으로 이론값 1, 2와 비슷하다. SW₂로 보면 Euler는 $N\ge3$부터 기울기 −1을 따르고, Heun은 NFE 6–50에서 기울기가 약 −1.5이고 NFE 50–400에서 약 −1.86으로 −2에 가까워진다.
5. 스케줄 비교. 두 스케줄의 도착점 최대 차이는 RK4 200스텝에서 $2.6\times10^{-7}$, 400스텝에서 $1.7\times10^{-8}$로, 스텝을 늘리면 줄어드는 수치 오차다. 경로 전체도 $\tilde x^{\cos/\sin}_t=\lambda_t\tilde x^{\mathrm{lin}}_{\tau(t)}$를 만족한다. 경로의 모양과 시간표는 다르다. $S$는 linear 1.484(모양 1.072 + 시간표 0.412), cos/sin 2.665(모양 0.774 + 시간표 1.891)이다. 4개 프리셋 모두에서 모양항은 cos/sin이 작고, 시간표항은 원형 8모드를 빼면 linear가 작다. $\sigma=0.1$인 단일 가우시안에서는 linear가 두 항 모두 작다. 이 프리셋에서는 $S$가 linear 쪽이 작지만 적은 스텝 Euler의 SW₂는 cos/sin 쪽이 작다(NFE 4에서 0.267, linear는 0.302. prior 표본 시드 10개에서 모두 같은 순서). 적은 스텝에서 어느 스케줄의 오차가 작은지는 solver와 데이터에 따라 달랐고(Euler는 cos/sin, Heun은 linear 쪽이 작은 경우가 많았다), $S$만으로는 정해지지 않았다.
6. FM = PF-ODE. 등가 확산 계수는 두 스케줄 모두 $g^2>0$이어서 compatibility 조건($\alpha_s/\sigma_s$가 $s$에 대해 감소)을 만족하고, prior 끝에서 발산한다. cos/sin은 $g^2=-2f$, $\alpha^2+\sigma^2=1$인 VP 확산과 같은 꼴이다.

강의 Part V의 reflow(이 흐름이 만든 결정적 짝을 다시 직선으로 잇기)는 닫힌 형태가 없어 다루지 않았다.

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
