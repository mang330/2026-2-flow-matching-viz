# Straight Conditionals, Curved Trajectories

Flow matching은 직선으로 배우는데 왜 궤적은 휘고, 스텝을 줄이면 무엇이 무너지는가. 2D 가우시안 혼합 위에서 **정확한(닫힌 형태) 속도장**으로 직접 조작해 보는 인터랙티브 시각화.

- **웹사이트**: <https://mang330.github.io/2026-2-flow-matching-viz/>
- **소스 코드**: <https://github.com/mang330/2026-2-flow-matching-viz>
- **과목**: Mathematical Principles of Diffusion Models (시스템소프트웨어특강, 서울대학교, 2026 가을) 최종 프로젝트
- 설치·서버·신경망 없이 브라우저에서 모든 계산을 한다. 인터넷이 없어도 `index.html`을 더블클릭하면 동작한다.

## 1. 주제와 수학적 배경

강의 Lecture 4의 flow 시계를 따른다($T=1$, $t=0$이 prior, $t=1$이 데이터).

- 노이즈 $x_0\sim\mathcal N(0,\mathbf I)$와 데이터 $x_T\sim p_{\mathrm{data}}$를 독립으로 짝짓고 보간 $x_t=a_tx_0+b_tx_T$로 잇는다. 조건부 속도는 $u_t=\dot a_tx_0+\dot b_tx_T$이다.
- 생성에 쓰는 주변 속도는 $v_t(x)=\mathbb E[u_t\mid x_t=x]$이고, $\dot{\tilde x}_t=v_t(\tilde x_t)$를 적분하면 prior가 데이터 분포로 옮겨진다(강의 Proposition 4). 조건부 손실 $\mathcal L_{\mathrm{CFM}}$은 주변 손실 $\mathcal L_{\mathrm{FM}}$과 상수만큼 차이 나므로, 조건부 속도에 회귀해도 이 평균을 배운다(Theorem 5).
- **닫힌 형태**: 데이터가 등방 가우시안 혼합 $\sum_k\pi_k\mathcal N(m_k,\sigma_k^2\mathbf I)$이면 성분마다 $(x_0,x_T,x_t)$가 결합 가우시안이다. 그래서 $c_k=a_t^2+b_t^2\sigma_k^2$로 두면
  $$v_t(x)=\sum_k w_k(x)\Big[\dot b_tm_k+\frac{a_t\dot a_t+b_t\dot b_t\sigma_k^2}{c_k}(x-b_tm_k)\Big],\qquad w_k(x)\propto\pi_k\,\mathcal N(x;\,b_tm_k,\,c_k\mathbf I).$$
- **Gaussian FM = PF-ODE**(강의 Part IV): $v_t=\frac{\dot b}{b}x+a^2(\frac{\dot b}{b}-\frac{\dot a}{a})\nabla\log p_t$. 확산의 시계 $s=1-t$에서 $\alpha_s=b_{1-s}$, $\sigma_s=a_{1-s}$이고 $f=\dot\alpha/\alpha$, $g^2=2\sigma^2(\dot\sigma/\sigma-\dot\alpha/\alpha)$이다.
- **스케줄 불변성**: 같은 짝에 대해 $a_tx_0+b_tx_T=\lambda_t\big[(1-\tau)x_0+\tau x_T\big]$, $\lambda_t=a_t+b_t$, $\tau=b_t/(a_t+b_t)$이므로, 모든 가우시안 스케줄의 흐름은 linear 흐름을 시각 $\tau(t)$로 따라가며 $\lambda_t$배 한 것이다. $\lambda_0=\lambda_1=1$이라 도착점이 같다.
- **직진성**(강의 Part V): $S=\int_0^1\mathbb E\|(\tilde x_1-\tilde x_0)-v_t(\tilde x_t)\|^2dt$. $S=0$이면 1스텝 Euler가 정확하다. 이 페이지는 이를 정확히 모양항 $\mathbb E[L^2-|\tilde x_1-\tilde x_0|^2]$과 시간표항 $\mathbb E\int(|v_t|-L)^2dt$으로 나눈다($L=\int|v_t|dt$).

## 2. 사용법

맨 위 툴바에서 데이터 분포(장애물 회피 2모드 / 3모드 / 원형 8모드 / 단일 가우시안)를 고른다. 모든 2D 그림에서 모드의 중심(동그라미)과 반지름(네모)을 끌어 바꿀 수 있고, 바꾼 데이터는 모든 패널이 공유한다. “표본 다시 뽑기”는 prior 표본(초기 조건)을 새로 뽑는다.

| 패널 | 보여 주는 것 | 조작 |
|---|---|---|
| A. 직선 vs 곡선 | 1D 시공간에서 직선 경로는 교차하고 ODE 궤적은 교차하지 않음(교차 쌍 수 표시). 2D에서 ODE가 노이즈 공간을 모드별로 나누고, 각 영역의 prior 질량이 데이터의 모드 비율과 같음 | 1D·2D 모드 드래그, 쌍 수, 색(도착 모드/시각) |
| B. 속도장 | $v_t$ 화살표, 입자 흐름, 탐침의 사후확률 $w_k$와 성분 속도 $v_k$. MC 보기: 조건부 속도 부채꼴, 몬테카를로 평균, ESS. 후보 화살표로 Theorem 5의 손실 분해 | $t$ 슬라이더·재생, 탐침·후보 화살표 드래그 |
| C. 스텝 수와 solver | N-스텝 샘플, 스텝 경로 vs 정확한 궤적, NFE–오차 그래프(SW₂ 또는 끝점 오차) | $N$(1–50), Euler/Heun, 클릭으로 $x_0$ 찍기 |
| D. 스케줄 비교 | linear와 cos/sin의 궤적·시간 눈금, λ로 맞추기, $S$=모양+시간표 표, 등가 확산 계수 $-f,g^2$, 두 스케줄의 적은 스텝 성능 | 보기 전환, 시간 눈금, λ로 맞추기 |
| 검증 | 현재 데이터로 7가지 정확성 검사를 브라우저에서 실행 | 다시 실행 |

URL 파라미터로 상태를 바로 열 수 있다(발표용 바로가기): `?preset=ring8`, `?t=0.3`(B), `?n=4&solver=heun`(C), `?view=both`(D), `?present=1`(프로젝터용 큰 글씨), `?perf=1`(계산 시간 표시). 예: `index.html?preset=avoid2&n=1#panel-c`.

로컬 실행: `index.html`을 더블클릭하거나, 이 폴더에서 `python -m http.server` 후 <http://localhost:8000>.

## 3. 핵심 구현

빌드 단계·프레임워크 없는 순수 HTML/CSS/JavaScript. 수식은 KaTeX, 그래프는 Plotly.js(basic), 모두 `vendor/`에 로컬 사본으로 두어 오프라인에서도 동작한다.

| 파일 | 역할 |
|---|---|
| `js/flow.js` | 계산 엔진(전역 `FM`, 화면과 무관). 스케줄, GMM 닫힌 형태 속도·사후확률·밀도·score(log-sum-exp), Euler/Heun/RK4, 1D 판, 단일 가우시안 닫힌 해, 자기정규화 중요도 표집 MC, 등가 확산 계수, λ 사상, 지표(SW₂, 직진성 분해, 수렴 차수 등) |
| `js/app.js` | 공유 상태·프리셋·URL 파라미터, 갱신 스케줄러 `App.invalidate(kind)` |
| `js/plane.js` | 캔버스 그림판(세계↔화면 좌표, 화살표·원), 모드 드래그 편집 |
| `js/panel-a.js` … `panel-d.js`, `js/verify.js` | 패널별 계산·그리기·조작 |
| `tests/` | 엔진 단위 테스트와 브라우저 스모크 테스트 |

- **정확한 속도장**: 시각 $t$마다 성분 상수($c_k$, $\gamma_k$, 정규화 상수)를 한 번 계산하고 점마다 재사용한다. 사후확률은 log-sum-exp로 정규화해 $\sigma=0.1$, 먼 점에서도 안정적이다.
- **독립 검증 경로**: MC는 데이터 표본 $x_T^{(i)}$에 우도 가중치 $\mathcal N(x;\,b_tx_T^{(i)},a_t^2\mathbf I)$를 주는 SNIS로, 닫힌 형태의 조건화 공식을 쓰지 않는다. 판정은 델타법 표준오차로 만든 z-점수와 ESS로 한다.
- **분포 오차**: 32개 방향의 sliced Wasserstein-2. 비교 대상은 같은 노이즈에서 RK4로 푼 정확한 샘플(공통 난수)이라 이산화 오차만 잰다.
- **끊김 없는 갱신**: 드래그 중에는 표본·스텝을 줄인 미리보기만 그리고, 손을 놓으면 무거운 계산을 시작한다. 보이는 패널부터 계산하고, 계산을 작은 조각으로 나눠 사이사이 화면을 그리며, 새 변경이 오면 세대 번호로 진행 중인 계산을 버린다.
- **테스트**:
  - `tests/reference.py`: numpy로 독립 구현한 기준값 → `tests/fixtures.js`
  - `tests/test.html`: 브라우저로 열면 엔진 테스트 47개 실행(기준값 대조, 연속 방정식, 1D 분위수 사상, $S$ 닫힌 형태, MC z-점수 등)
  - `python tests/run_tests.py`: Edge headless로 같은 테스트
  - `tests/pw_smoke.py`: Playwright로 실제 드래그·슬라이더 조작과 오류·렌더링 검사(`--url <사이트 주소>`를 주면 배포된 사이트를 검사)
  - `tests/check_paths.py`: 배포 전 경로 대소문자 검사

## 4. 주요 관찰과 해석

수치는 “장애물 회피” 프리셋(모드 $(\pm2.5,2.5)$, $\sigma=0.5$)에서 사이트가 계산한 값이다.

1. **직선으로 배워도 궤적은 휜다.** 1D에서 무작위 짝의 직선 경로는 780쌍 중 수백 쌍이 교차하지만 ODE 궤적은 0쌍이다. 한 점을 지나는 조건부 속도들의 평균이 곡선을 만든다. 2D 그림에서 궤적이 겹쳐 보이는 것은 시간을 눌러 담은 투영 때문이다.
2. **흐름은 노이즈 공간을 나눈다.** 각 모드로 가는 노이즈 영역의 prior 질량(예: 50.0% / 50.0%)이 데이터의 모드 비율과 같다. Proposition 4를 수치로 확인한 것이다.
3. **모드 평균화.** linear $t=0$에서 $v_0(x)=\mathbb E[x_T]-x$라서 1스텝 Euler는 모든 샘플을 데이터 평균, 곧 두 모드 사이의 “장애물”로 보낸다. 1스텝 Heun도 $\mathbb E[x_T]+x_0/2$로 평균 근처다. 그래서 다봉 데이터의 NFE 2에서는 Euler 2스텝(SW₂ 0.64)이 Heun 1스텝(1.44)보다 낫다. 기본 프리셋에서는 NFE 4부터 Heun이 앞서지만, 모드의 $\sigma$를 0.1로 줄이면 Euler가 NFE 8 근처까지 버틴다.
4. **수렴 차수.** 샘플별 끝점 오차 비의 중앙값으로 잰 차수는 Euler 0.99, Heun 1.93으로 이론(1, 2)과 맞는다. 분포 오차(SW₂)로 보면 기본 프리셋의 Euler는 $N\ge3$부터 기울기 −1을 따르지만, Heun은 이 범위(NFE ≤ 50)에서 약 −1.5에 머문다. NFE가 한 자릿수인 영역에서는 차수보다 “모드를 고를 시간”이 먼저다.
5. **스케줄은 도착점을 바꾸지 못한다.** linear와 cos/sin의 도착점 차이는 $10^{-7}$ 이하이고(RK4×400이면 $10^{-8}$ 수준), 경로 전체가 $\tilde x^{\cos/\sin}_t=\lambda_t\tilde x^{\mathrm{lin}}_{\tau(t)}$를 만족한다. 바뀌는 것은 경로의 모양과 시간표다. 이 프리셋에서 $S$는 linear 1.48(모양 1.07 + 시간표 0.41), cos/sin 2.67(모양 0.77 + 시간표 1.89)이다. 4개 프리셋 모두 cos/sin의 경로가 짧고, 시간표는 대체로 linear가 고르다(원형 8모드는 예외). 그러나 $\sigma$가 작은 단일 가우시안에서는 linear가 두 항 모두 앞선다. 또 이 프리셋에서는 $S$가 linear 쪽이 작은데도 Euler의 적은 스텝 오차는 cos/sin이 작다. 어느 스케줄이 적은 스텝에 유리한지는 solver와 데이터에 따라 달라서(Euler는 cos/sin, Heun은 linear가 유리한 경우가 많음) 경로의 굽은 정도나 $S$ 하나로 답할 수 없다.
6. **FM = PF-ODE.** 등가 확산 계수는 두 스케줄 모두 $g^2>0$이다. 곧 compatibility 조건($\alpha_s/\sigma_s$가 $s$에 대해 감소, 데이터에서 prior로 갈수록 SNR 감소)을 만족하고, prior 끝에서 발산한다. cos/sin은 $g^2=-2f$, $\alpha^2+\sigma^2=1$인 VP 확산과 같은 꼴이다.

확장 가능성: 강의 Part V의 reflow(이 흐름이 만든 결정적 짝을 다시 직선으로 잇기)는 닫힌 형태가 없어 이번 범위에서 제외했다.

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
