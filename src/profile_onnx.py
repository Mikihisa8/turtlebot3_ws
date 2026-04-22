import onnxruntime
import numpy as np
import time
import json
import cv2

# --- 設定 ---
onnx_model_path = "/home/ishino/turtlebot3_ws/yolov8n_int8.onnx" # 使用するONNXモデルのパス
input_name = "images"               # モデルの入力層名 (Netronで確認)
input_size = 640                    # モデルが想定する入力サイズ (例: 320x320)
num_threads = 4                     # Pi4Bのコア数

# --- 1. Sessionの作成とプロファイリングの有効化 ---
options = onnxruntime.SessionOptions()
# Pi4Bのコア数を指定 (パフォーマンスに必須)
options.intra_op_num_threads = num_threads
options.inter_op_num_threads = num_threads

# ★ プロファイリングを有効化する設定
options.enable_profiling = True

sess = onnxruntime.InferenceSession(onnx_model_path, options)

# --- 2. ダミーデータの準備 ---
# モデルが [B, C, H, W] = [1, 3, 320, 320] を想定している場合
dummy_input = np.zeros((1, 3, input_size, input_size), dtype=np.float32)

# --- 3. 推論と計測 ---
print("Starting profiling...")

# 推論実行 (プロファイリングデータが記録される)
start_time = time.time()
outputs = sess.run(None, {input_name: dummy_input})
end_time = time.time()

# --- 4. プロファイリング結果の取得と出力 ---
# プロファイリングセッションを閉じてJSONファイルを出力
prof_file = sess.end_profiling()

print(f"\n--- Result ---")
print(f"Total inference time: {(end_time - start_time) * 1000:.2f} ms")
print(f"Profiling data saved to: {prof_file}")

# ※ prof_file は通常、'onnx_model_path' + '.json' のような名前になります