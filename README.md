# 스트리밍 알고리즘 2종 구현 및 성능 분석

## 1. 프로젝트 개요

MovieLens 100K 데이터셋을 활용하여 Bloom Filter와
Count-Min Sketch를 직접 구현하고 정확도, 메모리 사용량,
처리시간 및 파라미터 변화에 따른 성능을 비교한다.

## 2. 데이터셋

- MovieLens 100K
- 전체 레코드: 100,000개
- 사용자: 943명
- 영화: 1,682개
- 처리 대상: movie_id
- 처리 방식: 한 줄씩 순차 처리

## 3. Google Colab 실행 방법

### 저장소 다운로드

```python
!git clone https://github.com/SonihiK/Streaming_algorithm.git
%cd /content/Streaming_algorithm
```

### 라이브러리 설치

```python
!pip install -r requirements.txt
```

### 전체 실험 실행

```python
!python run_experiment.py --repeats 5
```

### 실험 결과 확인

```python
import pandas as pd

display(pd.read_csv("results/bloom_results.csv"))
display(pd.read_csv("results/cms_results.csv"))
```

## 4. 로컬 환경 실행 방법

```bash
pip install -r requirements.txt
python run_experiment.py --repeats 5
```

## 5. 실험 파라미터

### Bloom Filter

- (4096, 3)
- (8192, 3)
- (8192, 5)
- (8192, 7)
- (16384, 7)
- (32768, 7)

### Count-Min Sketch

- (100, 3)
- (300, 3)
- (500, 3)
- (500, 5)
- (1000, 5)
- (2000, 7)

각 파라미터별 5회 반복 실험을 수행한다.

## 6. 성능 평가 지표

- False Positive Rate
- False Negative
- MAE
- RMSE
- 상대오차
- 정확 일치율
- 메모리 사용량
- 평균 처리시간
- 초당 처리량

## 7. 데이터 출처

https://grouplens.org/datasets/movielens/100k/
