# 2026-11-19 패키지 검증

- 원고 정적 검사: 수정 파일 TeX 괄호·label/ref·citation 키 통과. 컴파일 미실행.
- reproduce.py metrics: 주 평가 계층 수치 88개, 실제–무작위 요약 88개, 초기 두 모형 후속 수치 16개 통과.
- tools/verify_followup_11_models.py: 현재 동일 11모형 후속 WAPE 176개, 원166원점 Base 보존·고정 행렬 일치·projection replay·coherence 통과.
- reproduce.py smoke: 별도 로그 참조. 새 학습 없이 데이터·모형 로드 확인.
- reproduce.py verify: 최종 MANIFEST 생성 후 실행.

work/는 검산 출력으로 Git 제외. 이번에 bootstrap 재계산·재학습·원자료 재수집은 하지 않았다. 예전 검증 기록은 history/에 보존했다.
