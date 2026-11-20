# GitHub 동기화

이 폴더 airport_reproducibility/ 자체를 저장소 루트로 사용합니다. 아직 원격 저장소 생성·git init·commit·push는 수행하지 않았습니다. 기존 공항 작업 루트의 .git과 별개입니다.

1. GitHub에서 빈 저장소를 만듭니다. 초기 README·license·gitignore 자동 생성은 생략하면 첫 push가 간단합니다. 공개/비공개와 심사자 접근 방식을 결정합니다.
2. Git과 Git LFS를 설치한 뒤 아래 명령을 실행합니다.

```bash
cd /home/stevenpark00/research/airport/airport_reproducibility
git init -b main
git lfs install
python reproduce.py verify
git add .
git commit -m "Add airport study reproducibility package"
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

이미 생성한 저장소에 연결하는 경우 실제 branch·remote 상태에 맞춰 실행합니다. 대용량 배열·checkpoint는 .gitattributes에 따라 LFS로 관리합니다. 배포할 자료의 권한과 저장소 LFS 사용량은 저자가 확인합니다.

이후 로컬 내용을 갱신하면 검증 → manifest 갱신 → 변경 검토 → commit·push 순서로 동기화합니다. tools/build_from_workspace.py는 이전 review용 갱신 도구이므로 새 패키지에서는 실행하지 마세요. 패키지 갱신 시 현재 원고와 출처를 먼저 확인하고 tools/seal_package.py로 봉인합니다.

새 clone에서 git lfs pull 후 python reproduce.py verify를 실행하여 포인터 대신 실파일이 내려왔는지 확인합니다. 저장소 URL·release가 정해지면 원고 Appendix H의 자료 접근 문장을 추가합니다.
