# AI 스트리밍 타임아웃 점검

## 현재 설정

아래 값은 저장소 기본값이다. 배포 환경의 실제 환경변수와 ingress 설정을 함께 확인한다.

| 구간 | 기본값 | 의미 |
| --- | --- | --- |
| 브라우저 채팅 | 30초 | 응답 연결 및 각 스트림 읽기의 기본 제한 |
| 브라우저 Coach | 자동 30초, 수동 90초 | 요청 모드별 연결 및 읽기 제한 |
| Backend BFF | 30초 | AI 스트림 응답 연결 대기 제한 |
| Backend MVC | 180초 | 비동기 요청 제한 |
| AI Coach | 60초 | 공급자 읽기 유휴 제한의 기본값 |
| AI Coach 특수 수동 요청 | 15초/18초, 35초/45초, 18초/24초 | 각각 조건별 공급자 유휴/전체 제한 |
| AI Coach 상태 전송 | 3초 | 생성 대기 중 상태 하트비트 간격 |

브라우저 읽기 제한은 매 읽기마다 적용된다. Coach 상태 하트비트가 전달되더라도 공급자 응답 제한은 별도로 적용된다. 공급자 제한과 브라우저 제한의 차이, BFF 연결 대기와 전체 요청 제한의 차이를 고려한다. 프록시가 SSE를 버퍼링하면 하트비트가 브라우저에 도달하지 않을 수 있다.

## Compose 설정

| 환경변수 | 기본값 | 적용 구간 |
| --- | --- | --- |
| `APP_AI_PROXY_REQUEST_TIMEOUT_SECONDS` | 180 | BFF 일반 요청 대기 |
| `APP_AI_PROXY_STREAM_HEADER_TIMEOUT_SECONDS` | 30 | BFF 스트림 응답 헤더 대기 |
| `CHAT_COMPLETION_TIMEOUT_SECONDS` | 0 | AI 완료 응답 전체 제한. 0이면 비활성 |
| `CHAT_SSE_PING_SECONDS` | 15 | AI SSE 연결 하트비트 |
| `CHAT_STREAM_FIRST_TOKEN_WATCHDOG_SECONDS` | 10 | AI 스트림 첫 토큰 대기 |
| `CHAT_STREAM_FIRST_TOKEN_RETRY_MAX_ATTEMPTS` | 1 | 첫 토큰 대기 재시도 설정 |

세 Compose 파일에서 위 값을 전달한다. 설정 변경 시 클라이언트 읽기 제한과 프록시 설정도 함께 확인한다.

## 측정

Prometheus의 `kbo-ai-chatbot` 대상에서 아래 식으로 15분 단위 추세를 확인한다. 표본 수와 함께 해석한다.

```promql
histogram_quantile(0.95, sum by (le, provider, route) (rate(ai_llm_call_duration_seconds_bucket{job="kbo-ai-chatbot"}[15m])))
sum by (provider, route) (increase(ai_llm_call_duration_seconds_count{job="kbo-ai-chatbot"}[15m]))
sum by (route) (rate(ai_http_requests_total{job="kbo-ai-chatbot",status_group="5xx"}[15m]))
  / clamp_min(sum by (route) (rate(ai_http_requests_total{job="kbo-ai-chatbot"}[15m])), 0.001)
```

LLM 히스토그램은 기록된 호출의 재시도 포함 소요시간이며 상위 유한 버킷은 60초다. 스트리밍 HTTP 미들웨어의 소요시간은 응답 시작까지의 시간으로 해석한다. 스트림 완료와 중단은 별도 클라이언트 측정이 필요하다. 5xx 비율만으로 공급자 타임아웃 비율을 산출할 수 없다. 승인된 환경에서 `scripts/smoke_chatbot_quality.py`의 타임아웃율과 오류율을 함께 확인한다.

품질 스모크의 `end_to_end_latency_ms`는 재시도 대기와 실패한 시도를 포함한 클라이언트 총 소요시간이다. 엔드포인트별 p95와 표본 수를 함께 확인한다. `latency_ms`는 마지막 시도의 소요시간이며 이전 보고서와 비교할 때 사용한다. `request_error_rate`는 최종 HTTP 및 요청 오류 비율이고 기존 `error_rate`에는 품질 판정 실패도 포함된다. `timeout_rate`는 재시도 후 최종 결과의 타임아웃 비율이다. `retried_requests`와 `retry_count`로 재시도 규모를 함께 확인한다. 이전 보고서를 이어 실행하면 총 소요시간 표본 수가 전체 요청 수보다 적을 수 있다.

## 조정 절차

1. 승인된 스테이징에서 캐시 적중과 미적중을 구분하고 채팅과 Coach 모드별로 충분한 표본을 수집한다. 실제 LLM 호출 비용을 사전에 확인한다.
2. BFF와 ingress에서 `text/event-stream` 전달, 첫 이벤트 및 하트비트 간격, 중단과 재연결을 확인한다.
3. 측정한 p95, 타임아웃율, 오류율에 따라 해당 구간의 제한값만 검토한다. 기본값을 바꿀 때는 관련 클라이언트와 서버의 제한을 함께 검증한다.
4. 승인된 변경 후 기존 값과 비교하고 오류율 또는 중단율이 악화되면 이전 환경변수와 배포 버전으로 복구한다.

현재 로컬 스모크는 운영 지연시간 분포를 대표할 만큼의 표본을 확보하지 못했다. 운영 제한값 변경은 이 측정 결과만으로 적용하지 않았다.

## 로컬 스트림 회귀 검사

`tests/test_coach_stream_lifecycle.py`는 모의 공급자로 첫 응답 이후 유휴 제한, 하트비트가 유휴 제한을 연장하지 않는 동작, 소비자 종료 시 공급자 정리, 부분 응답 이후 오류 전파를 확인한다. 테스트 시간은 운영 제한값과 독립적이다.

2026-12-16 캐시 우회 canary 1개를 완료와 스트림에 각각 요청했다. 두 요청은 성공했고 지연은 259.75ms와 47.62ms였다. 둘 다 `player_fast_path`였고 모델 사용 기록은 없었다. 실제 모델 호출 지연이나 청구량을 확인할 수 없다.

별도 Coach 공급자 JSON 스모크는 2회 중 첫 시도가 실패하고 재확인에서 성공했다. 성공한 명령의 전체 소요시간은 약 12초이며 컨테이너 실행 오버헤드가 포함된다. 첫 실패의 상세 원인은 확보하지 못했다. 이 표본을 운영 p95와 제한값 조정 근거로 사용하지 않는다.
