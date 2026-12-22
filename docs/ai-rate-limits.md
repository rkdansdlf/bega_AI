# AI 요청 제한 설정

각 값은 프로세스별 클라이언트 키에 적용하는 60초 요청 상한이다. 기본값은 기존 제한값을 유지한다.

| 환경변수 | 기본값 |
| --- | ---: |
| `AI_CHAT_RATE_LIMIT_PER_MINUTE` | 1000 |
| `AI_CHAT_VOICE_RATE_LIMIT_PER_MINUTE` | 20 |
| `AI_COACH_RATE_LIMIT_PER_MINUTE` | 25 |
| `AI_VISION_RATE_LIMIT_PER_MINUTE` | 15 |
| `AI_DEBUG_RATE_LIMIT_PER_MINUTE` | 30 |

값은 1 이상의 정수여야 한다. 잘못된 값은 시작 시 설정 오류로 처리한다. Compose에서는 배포 환경의 값을 전달한다. 값을 바꾼 뒤 AI 컨테이너를 재생성해야 새 환경변수가 적용된다.

제한 초과 시 429와 `Retry-After`를 반환한다. 클라이언트 키는 기본적으로 연결 주소를 사용한다. 프록시 헤더 신뢰는 기존 `AI_TRUST_X_FORWARDED_FOR`와 `AI_TRUSTED_PROXY_COUNT` 정책을 따른다. 직접 접근이 차단된 신뢰 프록시 구성에서만 활성화한다.

기본 `AI_RATE_LIMIT_BACKEND=memory`는 프로세스별로 제한한다. `redis`를 선택하면 같은 Redis와 키 비밀값을 쓰는 인스턴스의 요청을 합산한다. 백엔드 BFF 제한은 별도로 적용된다.

Redis 모드에는 다음 설정이 필요하다.

| 환경변수 | 용도 |
| --- | --- |
| `AI_RATE_LIMIT_REDIS_URL` | 전용 Redis 연결 URL. 자격증명은 기존 시크릿 경로로 전달한다. |
| `AI_RATE_LIMIT_KEY_SECRET` | 모든 AI 인스턴스에 동일하게 전달하는 32바이트 이상의 무작위 비밀값. 원시 클라이언트 키 대신 HMAC을 저장한다. |

Redis 서버 시간을 기준으로 Lua에서 만료 정리, 개수 확인, 기록 및 TTL 설정을 원자적으로 수행한다. 클라이언트 추적 상한은 10,000개이며 초과한 새 키는 공유 overflow 버킷을 사용한다. 같은 제한 영역의 키는 동일한 Redis Cluster 해시 슬롯에 배치한다. 제한 초과는 429와 `Retry-After`를 반환한다. 연결·명령·ACL 실패는 503으로 거부하며 메모리 제한기로 우회하지 않는다.

운영 활성화 전 전용 Redis 7 이상의 `noeviction` 정책, 용량, 장애 대응과 최소 ACL을 확인한다. 필요한 명령은 `EVAL`, `TIME`, `ZREMRANGEBYSCORE`, `ZSCORE`, `ZCARD`, `ZRANGE`, `ZADD`, `PEXPIRE`이며 키 범위는 `kbo:ai:rate-limit:*`이다. Lua는 쓰기 전에 키와 명령 권한을 점검한다. 기존 Compose의 AI Redis는 `allkeys-lru`이므로 키 축출 시 제한이 초기화될 수 있다. DB 번호 분리로 축출을 막을 수 없다. 현재 클라이언트는 단일 Redis 또는 호환 프록시를 대상으로 하며 Redis Cluster의 리다이렉션을 처리하지 않는다. 이 변경은 운영 Redis 설정이나 배포를 수정하지 않는다.

로컬 격리 Compose는 `AI_RATE_LIMIT_BACKEND`와 두 자격 설정을 환경변수에서
전달한다. 운영 Compose는 현재 AI 서비스에 공유 `env_file`을 연결하고 이
세 키를 별도로 명시하지 않는다. 루트 `.env`나 `.env.prod`에만 넣으면
해당 값이 자동 전달되지 않는다. 운영 서비스별 시크릿 분리는 아직 Compose에
연결되지 않았으므로 실제 배포의 전달 경로를 확인한다.

운영 활성화는 전용 Redis 연결, ACL, 축출 정책과 시크릿 범위를 검증한 뒤
승인된 배포 절차로 수행한다. 문제가 생기면 이전 설정인 `memory`로 되돌리고
AI 컨테이너를 재생성한다. 이때 제한은 인스턴스별로 적용된다.

격리 Redis에서 동시 클라이언트, TTL, ACL 거부를 검증하려면 `TEST_AI_RATE_LIMIT_REDIS_URL`을 폐기 가능한 Redis에만 지정하고 `pytest tests/test_redis_ratelimit.py`를 실행한다. 테스트는 임시 ACL 사용자를 생성하고 제거한다.
