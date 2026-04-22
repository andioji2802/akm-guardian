from flask import Flask, request, jsonify
import requests
import time
import os
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
from threading import Lock
from io import BytesIO

app = Flask(__name__)

# ================= CONFIG =================
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8235938094:AAHfJMu8JwkT9FC_13-WLiU69vNWK8_P6lk")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "7031788409")

MODEL_FILE = "model.pkl"
BUFFER_FILE = "training_buffer.npy"
LOG_FILE = "log.csv"

ESP32_ALARM_URL = os.getenv("ESP32_ALARM_URL")
ESP32CAM_CAPTURE_URL = "http://10.15.3.218/capture"

COOLDOWN = int(os.getenv("ALERT_COOLDOWN", "15"))
TRAINING_SIZE = int(os.getenv("TRAINING_SIZE", "200"))

# ================= STATE =================
state = {"alarm": False, "last_trigger": 0}
state_lock = Lock()

training_mode = True
already_triggered = False

last_distance = None
anomaly_count = 0

# ================= MODEL =================
if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
    trained = True
    print("MODEL LOADED")
else:
    model = IsolationForest(contamination=0.05, random_state=42)
    trained = False
    print("MODEL BELUM ADA")

if os.path.exists(BUFFER_FILE):
    try:
        buffer = list(np.load(BUFFER_FILE))
        print(f"BUFFER LOADED: {len(buffer)}")
    except:
        buffer = []
else:
    buffer = []

# ================= STATE =================
def set_alarm(val):
    with state_lock:
        state["alarm"] = val

def get_alarm():
    with state_lock:
        return state["alarm"]

def update_last_trigger():
    with state_lock:
        now = time.time()
        if now - state["last_trigger"] > COOLDOWN:
            state["last_trigger"] = now
            return True
    return False

# ================= TELEGRAM =================
def send_msg(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": text})
        print("TELEGRAM:", r.text)
    except:
        pass

def send_photo(image_bytes, caption=""):
    if not image_bytes:
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    files = {"photo": ("img.jpg", BytesIO(image_bytes), "image/jpeg")}
    requests.post(url, data={"chat_id": CHAT_ID, "caption": caption}, files=files)

# ================= DEVICE =================
def call_device(url):
    if not url:
        return
    try:
        requests.get(url, timeout=5)
    except:
        pass

def request_camera_image():
    try:
        r = requests.get(ESP32CAM_CAPTURE_URL, timeout=5)
        return r.content
    except:
        return None

# ================= TRAINING =================
def save_buffer():
    # 🔥 FIX UTAMA
    if len(buffer) > 0:
        np.save(BUFFER_FILE, np.vstack(buffer))

def fit_model():
    global trained
    model.fit(buffer)
    joblib.dump(model, MODEL_FILE)
    trained = True
    send_msg("✅ Model selesai training")

# ================= LOG =================
def log_data(x, score):
    line = ",".join(map(str, x)) + f",{score},{time.time()}\n"
    with open(LOG_FILE, "a") as f:
        f.write(line)

# ================= ALERT =================
def trigger_anomaly_alert(score, hour, minute):
    global already_triggered

    if already_triggered:
        return

    if not update_last_trigger():
        return

    already_triggered = True
    set_alarm(True)

    send_msg(f"""
🚨 ANOMALI TERDETEKSI!
Score: {score:.3f}
Waktu: {hour}:{minute}
""")

    call_device(ESP32_ALARM_URL)

    for i in range(3):
        image_bytes = request_camera_image()
        if image_bytes:
            send_photo(image_bytes, f"📸 Bukti ({i+1})")
        time.sleep(1)

# ================= SENSOR =================
@app.route("/sensor", methods=["POST"])
def sensor():
    global last_distance, anomaly_count

    data = request.get_json()

    now = time.localtime()
    hour = now.tm_hour
    minute = now.tm_min

    dist = float(data.get("dist", 0))

    if last_distance is None:
        delta_dist = 0
    else:
        delta_dist = dist - last_distance

    last_distance = dist

    x = np.array([
        float(data["mag1"]),
        float(data["mag2"]),
        float(data["pir"]),
        float(data["vib"]),
        dist,
        delta_dist,
        hour,
        minute
    ])

    # ===== TRAINING =====
    if training_mode:
        buffer.append(x)

        # hanya simpan kalau shape sama
        if len(buffer) > 1:
            if len(buffer[-1]) == len(buffer[0]):
                save_buffer()

        print("TRAIN:", len(buffer))
        return jsonify({"status": "training"})

    # ===== DETEKSI =====
    score = model.decision_function([x])[0]
    print("SCORE:", score)

    log_data(x, score)

    if score < -0.15:
        anomaly_count += 1
    else:
        anomaly_count = 0

    print("COUNT:", anomaly_count)

    if anomaly_count >= 3:
        trigger_anomaly_alert(score, hour, minute)
        anomaly_count = 0

    return jsonify({"status": "ok", "alarm": get_alarm()})

# ================= TELEGRAM =================
@app.route("/telegram", methods=["POST"])
def telegram():
    global buffer, trained, training_mode, already_triggered

    data = request.get_json()
    text = data.get("message", {}).get("text", "").lower().strip()

    if text == "/start":
        send_msg("🤖 Sistem aktif, Ketik /help")

    elif text == "/status":
        send_msg(f"""
        Alarm: {get_alarm()}
        Training: {training_mode}
        Data: {len(buffer)}
        Model: {trained}
        """)

    elif text == "/alarm_off":
        set_alarm(False)
        already_triggered = False
        send_msg("🔕 Alarm dimatikan")
    
    elif text == "/help":
        send_msg("""
        /start
        /status
        /alarm_off
        /trainulang
        /mulai
        /foto
        /video
        """)
        
    elif text == "/trainulang":
        buffer = []
        trained = False
        training_mode = True
        already_triggered = False

        if os.path.exists(MODEL_FILE):
            os.remove(MODEL_FILE)
        if os.path.exists(BUFFER_FILE):
            os.remove(BUFFER_FILE)

        send_msg("🔄 Reset training")

    elif text == "/mulai":
        if len(buffer) < 50:
            send_msg("⚠ Data kurang")
        else:
            fit_model()
            training_mode = False
            send_msg("🧠 Deteksi aktif")

    elif "/foto" in text:
        send_msg("📸 Request diterima, mengambil foto...")
        time.sleep(1)

        image_bytes = request_camera_image()

        if image_bytes:
            send_photo(image_bytes, "📸 Foto manual")
        else:
            send_msg("❌ Gagal ambil foto")

    elif "/video" in text:
        send_msg("🎥 Mengambil video singkat...")

        for i in range(5):
            image_bytes = request_camera_image()
            if image_bytes:
                send_photo(image_bytes, f"Frame {i+1}")
            time.sleep(0.3)

    return jsonify({"ok": True})

# ================= LEGACY =================
@app.route("/cmd")
def cmd():
    return "ON" if get_alarm() else "OFF"

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

# ================= RUN =================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)