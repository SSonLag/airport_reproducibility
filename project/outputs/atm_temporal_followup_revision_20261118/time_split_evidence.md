# Time split 근거 점검

현재 3.2에는 기간·시간순 분리·rolling 목적은 있었지만 7:3/6:1:3 배분 설명은 없었다. 2016–2025 완전연도 기준으로 학습6년·calibration1년·주평가3년을 배정하고, 2026년1–3월은 동일cutoff로 평가를 계속한 설계라고 보강했다. 2022는 pre-evaluation 개발구간이면서 기본모형 fitting과 구별되는 보정 추정구간이다.

명목 6:1:3은 calendar-year allocation이다. 2026년3개월을 포함한 일수비율과 동일하지 않다. 실제일수 train/calibration/test: [2192, 365, 1186].

문헌·기존 문서에서 70:30 비율과 calibration 분리를 직접 차용했다는 근거는 찾지 못했다. 따라서 특정 논문이 이 비율을 처방·최적화했다고 인용하지 않았다. 기존 Tashman 인용은 시간순 평가 원칙을 지지하는 용도로 유지했다.

확인한 직접 선행연구:
- Zhang et al., https://arxiv.org/html/2404.06064v2, Section3.2: 96개 초기월관측에서 시작하는 expanding evaluation이다. 70:30 calibration 분리 근거로 쓰지 않았다.
- Brandão Calixto et al., https://doi.org/10.1016/j.jairtraman.2026.103091, Section3.5:2000–2018학습·2019평가이며 해당비율의 근거가 아니다.
- Khalesian et al., https://doi.org/10.1016/j.trc.2023.104410:공개초록의3단계는 확인했지만 별도70:30 배분은 확인하지 못했다. 비율 근거로 추가하지 않았다.

직접 선례가 향후 확인되면 자료 분리 역할과 비율을 따로 인용할 수 있다. 이번 보강은 연구자의 달력연도 배정 논리를 기술하며 최적 split을 검증했다는 주장이 아니다.
