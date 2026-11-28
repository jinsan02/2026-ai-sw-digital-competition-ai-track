# AI 코딩 에이전트 행동 예측

코딩 에이전트가 다음에 사용할 도구를 14개 중 하나로 예측합니다.

## 1. 팀 소개

토큰강도 · 4인 팀

| [노진산](https://github.com/jinsan02) | 팀원 A | 팀원 B | 팀원 C |
|---|---|---|---|
| 팀장·추론·INT4·제출 | Consensus Sieve·INT8 초안·공동 학습 | 공동 데이터 분석 | 공동 발표 자료 |

## 2. 프로젝트 개요

모델을 늘리면 예측 결과를 결합할 수 있지만 제출 패키지는 1GB 안에 들어야 합니다.  
추론 시간에도 제한이 있습니다.  
팀은 모델별 저장 정밀도와 추론 경로를 함께 비교했습니다.

**목표** 자원 한도 안에서 클래스별 예측을 고르게 개선합니다.

## 3. 기술 스택

![Python](https://img.shields.io/badge/Python-34465A?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-34465A?style=flat-square) ![Transformers](https://img.shields.io/badge/Transformers-34465A?style=flat-square)

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 기여 분담 | [CONTRIBUTIONS.md](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/blob/175a0fe964630cac40ad9f401d2526dac97ed3d0/CONTRIBUTIONS.md) |
| 학습 단계 | [docs/img/training_pipeline.svg](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/blob/175a0fe964630cac40ad9f401d2526dac97ed3d0/docs/img/training_pipeline.svg) |
| 추론 구성 | [docs/img/inference_architecture.svg](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/blob/175a0fe964630cac40ad9f401d2526dac97ed3d0/docs/img/inference_architecture.svg) |

## 5. 요구사항 명세

제출 용량·시간 제한을 지키고 평가 지표 Macro-F1을 기록합니다.

[저장소 이슈 목록](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/issues) · [구현 근거](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/blob/175a0fe964630cac40ad9f401d2526dac97ed3d0/docs/img/inference_architecture.svg)

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["에이전트 이력"] --> N1["모델별 출력"] --> N2["14개 도구 중 예측"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

![시스템 구성](https://raw.githubusercontent.com/jinsan02/2026-ai-sw-digital-competition-ai-track/175a0fe964630cac40ad9f401d2526dac97ed3d0/docs/img/inference_architecture.svg)

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

예선 8위로 본선 진출, 최종 9위/269팀·AI부문 후원기업상. 팀원의 INT8 초안을 보조 모델용 INT4 저장 코덱으로 확장했습니다.

![팀 실험에서 비교한 개선 요인입니다. 개인별 구현 범위는 기여 문서에서 확인할 수 있습니다.](https://raw.githubusercontent.com/jinsan02/2026-ai-sw-digital-competition-ai-track/175a0fe964630cac40ad9f401d2526dac97ed3d0/docs/img/lever_contrib.svg)

팀 실험에서 비교한 개선 요인입니다. 개인별 구현 범위는 기여 문서에서 확인할 수 있습니다.

[기존 상세 문서](https://github.com/jinsan02/2026-ai-sw-digital-competition-ai-track/blob/175a0fe964630cac40ad9f401d2526dac97ed3d0/README.md)

## 9. 회고

세 모델을 1GB에 담으려면 가중치를 줄여야 했지만, 주 모델의 예측까지 달라지면 앙상블을 만든 이유가 약해졌습니다.  
팀원이 만든 INT8 저장 코덱을 INT4로 확장한 뒤 복원 전후의 예측을 비교했습니다.  
최종 제출에서는 주 모델에 INT8을 유지하고 보조 모델에만 INT4를 적용했습니다.
