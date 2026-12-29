# Canonical Guard CLI 격리 비교

기존 `tests/test_canonical_matrix_payloads_pg.py`의 합성 픽스처를 임시 PostgreSQL에 생성하고 실제 Guard CLI를 실행했다. 테스트 컨테이너는 실행 후 제거했다. 운영 DB와 GitHub Actions는 사용하지 않았다.

`outside_regression`, 2022년, 4개 팀, 단계당 12개 조회를 사용했다. `dual`과 `canonical_only` 두 단계를 모두 실행했다. 순차와 4연결을 1·4·4·1·1·4 순서로 각각 세 번 실행하고 프로세스 시작부터 종료까지 시간을 측정했다. DB 연결은 Guard가 읽기 전용으로 설정한다.

| 연결 수 | 전체 경과시간 중앙값 | 양 단계 SQL 호출 수 | SQL 실패 |
| --- | ---: | ---: | ---: |
| 1 | 0.2297초 | 66 | 0 |
| 4 | 0.1850초 | 64 | 0 |

시간·프로파일 필드를 제외한 결과와 오류 표본 및 순서가 여섯 번 모두 일치했다. [원시 측정값](canonical-guard-cli-fixture-20261230.json)을 참고한다. 작은 루프백 픽스처의 결과이며 운영 데이터와 CI 전체 소요시간의 개선 여부는 추가 확인이 필요하다.

재현 도구는 기존 테스트 픽스처를 생성하고 정리한다. 전용 임시 PostgreSQL의 DB 이름은 `guardtest`여야 한다. `TEST_PGVECTOR_URL`에 루프백 주소와 명시적 포트로 해당 DB를 지정한 후 AI 디렉토리에서 실행한다. 도구는 다른 호스트와 DB 이름을 거부한다.

```bash
.venv/bin/python tests/bench_canonical_guard_cli.py --output /tmp/guard.json
```
