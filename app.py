from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2, preprocess_input, decode_predictions
)
from PIL import Image
import numpy as np

app = Flask(__name__)

# Memuat model FreshScan
model = load_model("FreshScan_model.keras")

# Model tambahan untuk mengenali jenis gambar
validator_model = MobileNetV2(
    weights="imagenet",
    include_top=True
)

@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    confidence = None
    pesan = None

    if request.method == "POST":
        file = request.files.get("gambar")

        if file and file.filename:
            try:
                gambar = Image.open(file).convert("RGB")
                gambar = gambar.resize((224, 224))

                gambar_array = np.array(gambar)
                input_array = np.expand_dims(gambar_array, axis=0)

                # Validasi apakah gambar merupakan buah
                input_validasi = preprocess_input(
                    input_array.astype("float32").copy()
                )

                prediksi_validasi = validator_model.predict(
                    input_validasi, verbose=0
                )

                label = decode_predictions(
                    prediksi_validasi, top=5
                )[0]

                jenis_buah = ["apple", "banana", "orange", "granny_smith"]

                terdeteksi_buah = any(
                    any(kata in nama.lower() for kata in jenis_buah)
                    for _, nama, skor in label
                )

                if not terdeteksi_buah:
                    pesan = (
                        "Gambar tidak dikenali sebagai apel, "
                        "pisang, atau jeruk. Silakan unggah "
                        "gambar buah yang sesuai."
                    )
                else:
                    # Prediksi kesegaran buah
                    input_model = preprocess_input(
                        input_array.astype("float32")
                    )

                    prediksi = model.predict(
                        input_model, verbose=0
                    )[0][0]

                    if prediksi >= 0.5:
                        hasil = "Rotten (Busuk)"
                        confidence = prediksi * 100
                    else:
                        hasil = "Fresh (Segar)"
                        confidence = (1 - prediksi) * 100

            except Exception:
                pesan = "Gambar gagal diproses. Silakan coba gambar lain."

    return render_template(
        "index.html",
        hasil=hasil,
        confidence=confidence,
        pesan=pesan
    )

if __name__ == "__main__":
    app.run(debug=True)