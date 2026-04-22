import os
import glob
import time
import logging
import numpy as np
import onnxruntime as ort
import pandas as pd  # 結果をきれいに表示するために使用 (pip install pandas)

# --- ロギング設定 ---
logger = logging.getLogger("AutoBenchmark")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(message)s') # シンプルな表示に変更
handler.setFormatter(formatter)
if not logger.hasHandlers():
    logger.addHandler(handler)

# --- 設定 ---
MODEL_DIR = "./quantized_models"  # 前回のスクリプトの出力先
WARMUP_RUNS = 10
BENCHMARK_RUNS = 100
USE_GPU = False  # GPUを使う場合はTrue (今回はCPU性能比較の文脈と思われるためFalse推奨)

def get_dummy_input(sess):
    """
    ONNXモデルの入力定義から、適切な形状のダミーデータを作成する
    """
    input_info = sess.get_inputs()[0]
    input_name = input_info.name
    input_shape = input_info.shape

    # 動的軸(Dynamic Axes)の処理: 文字列やNoneの場合は固定値を入れる
    # 通常 shape は [Batch, Channel, Height, Width]
    final_shape = []
    for dim in input_shape:
        if isinstance(dim, str) or dim is None:
            # バッチサイズ等の動的軸は1に固定
            final_shape.append(1)
        else:
            final_shape.append(dim)
    
    # input_shapeが正しく取得できなかった場合のフォールバック (timm標準)
    if len(final_shape) != 4:
        final_shape = [1, 3, 224, 224]

    # ランダムデータの生成 (0.0 - 1.0)
    dummy_data = np.random.rand(*final_shape).astype(np.float32)
    
    return input_name, dummy_data, final_shape

def run_benchmark(model_path):
    filename = os.path.basename(model_path)
    logger.info(f"Processing: {filename} ...")

    try:
        # プロバイダー設定
        providers = ['CPUExecutionProvider']
        if USE_GPU and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers = ['CUDAExecutionProvider']

        # セッションの作成
        # Int8モデルのロード時に警告が出ることがあるので、ログレベルを調整しても良い
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3 # Errorのみ表示
        sess = ort.InferenceSession(model_path, sess_options, providers=providers)

        # ダミー入力の作成
        input_name, dummy_input, shape = get_dummy_input(sess)
        
        # input shapeの記録 (H, W)
        resolution = f"{shape[2]}x{shape[3]}"

        # ウォームアップ
        for _ in range(WARMUP_RUNS):
            sess.run(None, {input_name: dummy_input})

        # 計測
        timings = []
        for _ in range(BENCHMARK_RUNS):
            start = time.time()
            sess.run(None, {input_name: dummy_input})
            timings.append(time.time() - start)

        # 集計
        avg_ms = (sum(timings) / BENCHMARK_RUNS) * 1000
        p99_ms = np.percentile(timings, 99) * 1000
        fps = 1000 / avg_ms

        return {
            "Model": filename,
            "Resolution": resolution,
            "Avg Latency (ms)": round(avg_ms, 2),
            "P99 Latency (ms)": round(p99_ms, 2),
            "FPS": round(fps, 2)
        }

    except Exception as e:
        logger.error(f"Failed to benchmark {filename}: {e}")
        return None

def main():
    # ONNXファイルを検索
    onnx_files = sorted(glob.glob(os.path.join(MODEL_DIR, "*.onnx")))
    
    if not onnx_files:
        logger.error(f"No .onnx files found in {MODEL_DIR}")
        return

    results = []
    
    print(f"{'='*10} Starting Benchmark {'='*10}")
    print(f"Target Directory: {MODEL_DIR}")
    print(f"Device: {'GPU' if USE_GPU else 'CPU'}")
    print(f"Files found: {len(onnx_files)}\n")

    for model_path in onnx_files:
        res = run_benchmark(model_path)
        if res:
            results.append(res)

    # 結果の表示
    if results:
        df = pd.DataFrame(results)
        
        # モデル名でソート（Float32とInt8が並ぶように）
        df = df.sort_values(by="Model")
        
        print("\n" + "="*20 + " Final Results " + "="*20)
        # Markdown形式で見やすく表示
        print(df.to_markdown(index=False))
        
        # CSVにも保存しておく
        df.to_csv("benchmark_results.csv", index=False)
        print(f"\nResults saved to benchmark_results.csv")
    else:
        print("No results collected.")

if __name__ == "__main__":
    main()