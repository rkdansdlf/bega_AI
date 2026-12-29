# Python 3.14 전처리 비교

동일한 합성 행을 4개 워커, 3회 반복으로 측정했다. Docker는 네트워크를 차단한 임시 컨테이너에서 실행했다. 결과는 순차 실행과 동일한지 검사했다.

| 행 수 | 로컬 순차 / 스레드 중앙값(ms) | Docker 순차 / 스레드 중앙값(ms) |
| --- | --- | --- |
| 100 | 2.336 / 3.294 | 2.429 / 3.767 |
| 1,000 | 22.674 / 28.904 | 26.132 / 33.076 |
| 5,000 | 105.826 / 133.432 | 134.798 / 175.983 |

로컬 Python 3.14.10과 Docker 3.14.11 모두 GIL이 활성화되어 있다. 이 표본에서는 스레드 전처리가 순차 실행보다 느렸다. 서브인터프리터는 두 환경 모두 `pydantic_core`를 로드하지 못했다. free-threaded 런타임은 설치된 로컬 환경과 Docker 이미지에서 찾지 못해 성능을 측정하지 못했다. 표준 런타임을 유지한다.

현재 코드의 실험 정리는 `c4d75aa`에서 반영됐다. `Dockerfile.free_threaded`와 수집용 subinterpreter 엔진이 제거됐고, 현재 `--parallel-engine subinterp`는 종료 코드 2로 거부된다. 비교 스크립트의 서브인터프리터 시도는 런타임 호환성 감사에만 남아 있다.

이 결과는 행 전처리만 측정한다. DB 쓰기나 임베딩 호출을 포함한 전체 수집 처리량은 입증하지 않는다.

재현 명령은 `python scripts/benchmark_ingest_preprocessing.py --rows 100 1000 5000 --workers 4 --repetitions 3`이다. 원시 측정값은 [로컬](ingest-preprocessing-local-py314-20261230.json)과 [Docker](ingest-preprocessing-docker-py314-20261230.json)에 있다.
