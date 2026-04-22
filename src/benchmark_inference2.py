import logging
import time
import numpy as np  # <<< 変更 (Numpyをインポート)
import onnxruntime as ort # <<< 変更 (ONNX Runtimeをインポート)
# from ultralytics import YOLO # <<< 変更 (YOLOクラスは使わないので削除)

# --- ロギング設定 (変更なし) ---
logger = logging.getLogger("Benchmark")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - [%(name)s] - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.hasHandlers():
    logger.addHandler(handler)

# --- ベンチマーク設定 (変更なし) ---
MODEL_PATH = "yolov10n.onnx"
IMAGE_SIZE = (640, 640) # (height, width)
WARMUP_RUNS = 10
BENCHMARK_RUNS = 100

def run_benchmark():
    logger.info(f"Loading model from {MODEL_PATH} using ONNX Runtime...") # <<< 変更

    # --- 変更点 1: Ultralytics から ONNX Runtime でのロードに変更 ---
    # model = YOLO(MODEL_PATH) # <- 元のコード
    
    # CPUで実行
    providers = ['CPUExecutionProvider']
    sess = ort.InferenceSession(MODEL_PATH, providers=providers)
    
    # モデルの入力名を取得 (通常は "images")
    input_name = sess.get_inputs()[0].name
    # ------------------------------------------------------------

    logger.info("Model loaded successfully.")
    logger.info(f"Creating dummy image ({IMAGE_SIZE[0]}x{IMAGE_SIZE[1]})")

    # --- 変更点 2: ダミーイメージの形式をモデルの入力に合わせる ---
    # (H, W, C) 形式ではなく、(B, C, H, W) 形式で、
    # 0-255のuint8ではなく、0.0-1.0のfloat32にする
    # (量子化スクリプトの前処理に合わせる)
    
    # dummy_image = np.random.rand(IMAGE_SIZE[0], IMAGE_SIZE[1], 3).astype(np.uint8) * 255 # <- 元のコード
    
    dummy_image_np = np.random.rand(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1]).astype(np.float32)
    # ------------------------------------------------------------

    logger.info(f"Starting {WARMUP_RUNS} warmup runs...")
    for _ in range(WARMUP_RUNS):
        # --- 変更点 3: 推論の実行方法を変更 ---
        # model(dummy_image, verbose=False) # <- 元のコード
        sess.run(None, {input_name: dummy_image_np})
        # -------------------------------------

    logger.info("Warmup finished.")

    timings = []
    logger.info(f"Starting {BENCHMARK_RUNS} benchmark runs...")
    for _ in range(BENCHMARK_RUNS):
        start_time = time.time()
        
        # --- 変更点 4: ベンチマーク推論の実行 ---
        # model(dummy_image, verbose=False) # <- 元のコード
        sess.run(None, {input_name: dummy_image_np})
        # --------------------------------------

        end_time = time.time()
        timings.append(end_time - start_time)

    logger.info("Benchmark finished.")

    # --- 統計情報の計算 (変更なし) ---
    avg_latency_ms = (sum(timings) / BENCHMARK_RUNS) * 1000
    fps = 1 / (avg_latency_ms / 1000)
    
    # 99パーセンタイルレイテンシ
    timings_ms = [t * 1000 for t in timings]
    p99_latency_ms = np.percentile(timings_ms, 99)

    logger.info(f"--- Benchmark Results ---")
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Total runs: {BENCHMARK_RUNS}")
    logger.info(f"Average Latency: {avg_latency_ms:.2f} ms")
    logger.info(f"99th Percentile Latency: {p99_latency_ms:.2f} ms")
    logger.info(f"Frames Per Second (FPS): {fps:.2f}")
    logger.info(f"-------------------------")

if __name__ == "__main__":
    run_benchmark()
