import cv2
import numpy as np
from ultralytics import YOLO
import time
import logging

# --- ログ設定 ---
# (YOLOのINFOレベルのログと区別するため、自前のログを設定)
logger = logging.getLogger("Benchmark")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s')

# --- 設定項目 ---
MODEL_PATH = 'yolov8n_int8.onnx'   # 計測したいONNXモデルのパス
IMG_WIDTH = 640                # ダミー画像の幅
IMG_HEIGHT = 640               # ダミー画像の高さ
NUM_WARMUP_RUNS = 10           # ウォームアップ（助走）の回数
NUM_TEST_RUNS = 100            # 速度測定の実行回数

def create_dummy_image(width, height):
    """
    指定した解像度のダミー画像（ランダムノイズ）を生成する
    """
    logger.info(f"Creating dummy image ({width}x{height})")
    # 3チャンネル (BGR) のランダムなuint8画像を生成
    return np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

def run_benchmark():
    """
    YOLOモデルの推論速度をベンチマークする
    """
    
    # 1. モデルのロード
    logger.info(f"Loading model from {MODEL_PATH}...")
    try:
        model = YOLO(MODEL_PATH, task='detect')
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return

    # 2. ダミー画像の生成
    try:
        dummy_image = create_dummy_image(IMG_WIDTH, IMG_HEIGHT)
    except Exception as e:
        logger.error(f"Failed to create dummy image: {e}")
        return

    # 3. ウォームアップ実行
    logger.info(f"Starting {NUM_WARMUP_RUNS} warmup runs...")
    for _ in range(NUM_WARMUP_RUNS):
        # verbose=False でYOLOの推論結果ログを非表示にする
        model(dummy_image, verbose=False)
    logger.info("Warmup complete.")

    # 4. ベンチマーク（推論速度）の測定
    logger.info(f"Starting {NUM_TEST_RUNS} test runs...")
    latency_list = []
    
    for i in range(NUM_TEST_RUNS):
        # 推論直前で時間計測開始
        start_time = time.perf_counter()
        
        # --- 推論実行 ---
        model(dummy_image, verbose=False)
        # ---------------
        
        # 推論直後で時間計測終了
        end_time = time.perf_counter()
        
        latency_ms = (end_time - start_time) * 1000.0  # ミリ秒に変換
        latency_list.append(latency_ms)
        
        # 10回ごとに進捗を表示
        if (i + 1) % 10 == 0:
            logger.info(f"  Run {i+1}/{NUM_TEST_RUNS} complete.")

    logger.info("Benchmark complete.")

    # 5. 統計情報の集計と表示
    if latency_list:
        avg_latency = np.mean(latency_list)
        min_latency = np.min(latency_list)
        max_latency = np.max(latency_list)
        p95_latency = np.percentile(latency_list, 95) # 95パーセンタイル
        avg_fps = 1000.0 / avg_latency

        logger.info("--- Inference Benchmark Results ---")
        logger.info(f"  Model: {MODEL_PATH}")
        logger.info(f"  Input Size: {IMG_WIDTH}x{IMG_HEIGHT}")
        logger.info(f"  Total Runs: {NUM_TEST_RUNS} (after {NUM_WARMUP_RUNS} warmup runs)")
        logger.info("-------------------------------------")
        logger.info(f"  Avg Latency: {avg_latency:.2f} ms")
        logger.info(f"  Min Latency: {min_latency:.2f} ms")
        logger.info(f"  Max Latency: {max_latency:.2f} ms")
        logger.info(f"  95th Percentile: {p95_latency:.2f} ms")
        logger.info(f"  Avg FPS (Inference only): {avg_fps:.2f}")
        logger.info("-------------------------------------")
    else:
        logger.warn("No latency data collected.")

if __name__ == '__main__':
    run_benchmark()
