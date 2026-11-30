# Streaming Algorithms Assignment

MovieLens 100K 스트림을 한 줄씩 읽으면서 **Bloom Filter**와 **Count-Min Sketch**를 직접 구현하고, 정확도/메모리/처리시간 및 파라미터 변화에 따른 trade-off를 비교하는 과제 코드입니다.

## 실행

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python run_experiment.py
```

`run_experiment.py`는 데이터가 없으면 GroupLens의 MovieLens 100K ZIP을 내려받아 `data/ml-100k/u.data`를 사용합니다.

인터넷 다운로드가 막힌 환경에서는 MovieLens 100K를 직접 내려받아 압축을 푼 뒤 다음처럼 실행하면 됩니다.

```bash
python run_experiment.py --data data/ml-100k/u.data --out results
```

## 핵심 구현

- `iter_movie_ids`: 전체 파일을 메모리에 올리지 않고 한 줄씩 generator로 처리
- `BloomFilter`: `bytearray` 비트 배열 + double hashing
- `CountMinSketch`: `array('I')` 32-bit counter 배열 + depth별 독립 해시
- Ground Truth: 정확한 `dict` 빈도 집계 및 실제 `set` 개념으로 비교
- 성능 측정: 파라미터별 5회 실행 평균, 처리량(records/sec), 실제 자료구조 메모리 크기
- 결과: `results/bloom_results.csv`, `results/cms_results.csv`, PNG 그래프

## 실험 파라미터

Bloom Filter: `(m_bits, k)` = `(4096,3), (8192,3), (8192,5), (8192,7), (16384,7), (32768,7)`

Count-Min Sketch: `(width, depth)` = `(100,3), (300,3), (500,3), (500,5), (1000,5), (2000,7)`

## 데이터셋

MovieLens 100K, GroupLens Research. 100,000 ratings, 943 users, 1,682 movies.

Official page: https://grouplens.org/datasets/movielens/100k/
