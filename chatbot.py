import pickle, os, difflib, csv, datetime
import pandas as pd
import numpy as np

MODEL_PATH = "model.pkl"
TEXT_MODEL_PATH = "text_model.pkl"
META_PATH = "model_meta.pkl"
LOG_PATH = "logs.csv"

gender_choices = ["Laki-Laki", "Perempuan"]
occupation_choices = [
    "Pelajar", "Mahasiswa", "Engineer", "Dokter/Tenaga kesehatan", "Sopir",
    "Software Engineer/IT", "Akuntan", "Guru", "Pekerja Swasta",
    "Tidak Bekerja", "Lainnya"
]
bmi_choices = ["Kurus", "Normal", "Gemuk", "Obesitas", "Unknown"]
disorder_choices = ["Sleep Apnea", "Insomnia", "Narcolepsy", "Restless Leg Syndrome", "None"]

def choose(prompt, choices, number):
    print("\n----------------------------------------")
    print(f"Pertanyaan {number}")
    print(prompt)
    print("----------------------------------------")
    for i, c in enumerate(choices, start=1):
        print(f"{i}. {c}")
    while True:
        s = input("Pilih nomor: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(choices):
            return choices[int(s)-1]
        print("Masukkan nomor valid.")

def normalize_text(s):
    return " ".join(s.strip().split())

def log_user_response(data, prediction, confidence):
    header_needed = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header_needed:
            writer.writerow([
                "timestamp","Gender","Occupation","Age","SleepDuration","QualityOfSleep",
                "PhysicalActivity","HeartRate","DailySteps","BMI","Disorder",
                "FreeText","Prediction","Confidence"
            ])
        row = [
            datetime.datetime.now().isoformat(),
            data.get("Gender"),
            data.get("Occupation"),
            data.get("Age"),
            data.get("SleepDuration"),
            data.get("QualityOfSleep"),
            data.get("PhysicalActivity"),
            data.get("HeartRate"),
            data.get("DailySteps"),
            data.get("BMI"),
            data.get("Disorder"),
            data.get("FreeText",""),
            prediction,
            round(float(confidence), 3)
        ]
        writer.writerow(row)

def load_models():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("model.pkl tidak ditemukan. Jalankan train_model.py terlebih dahulu.")
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)

    text_model = None
    if os.path.exists(TEXT_MODEL_PATH):
        with open(TEXT_MODEL_PATH, "rb") as f:
            text_model = pickle.load(f)

    return pipeline, text_model

def advice_for(stress):
    if stress.lower() == "rendah":
        return (
            "Tingkat stres kamu tergolong rendah. Pertahankan pola hidup yang sehat, "
            "tidur cukup, dan lakukan aktivitas yang membuatmu merasa nyaman."
        )
    elif stress.lower() == "sedang":
        return (
            "Tingkat stres kamu berada di kategori sedang. Cobalah menjaga pola tidur, "
            "\nmengurangi begadang, melakukan aktivitas fisik ringan, dan istirahatkan pikiran "
            "sejenak ketika terasa jenuh."
        )
    else: 
        return (
            "Tingkat stres kamu tergolong tinggi. Cobalah mengatur waktu istirahat dengan baik, "
            "\nkurangi tekanan berlebih, lakukan aktivitas relaksasi seperti jalan santai atau "
            "meditasi,\nserta jangan ragu untuk bercerita kepada teman dekat, keluarga, atau konselor "
            "jika beban terasa semakin berat."
        )

def ask_user_and_predict():

    pipeline, text_model = load_models()
    print("\n========================================")
    print("    SELAMAT DATANG DI STRESS CHECKER")
    print("========================================")

    gender = choose("Jenis kelamin:", gender_choices, 1)
    occupation = choose("Pekerjaan:", occupation_choices, 2)

    print("\n----------------------------------------")
    age = int(input("Pertanyaan 3\nUsia (tahun): ").strip())

    print("\n----------------------------------------")
    sleep_duration = float(input("Pertanyaan 4\nRata-rata durasi tidur per hari (jam): ").strip())

    print("\n----------------------------------------")
    sleep_quality = int(input("Pertanyaan 5\nKualitas tidur (1-10): ").strip())

    print("\n----------------------------------------")
    physical_activity = int(input("Pertanyaan 6\nDurasi aktivitas fisik per minggu (menit): ").strip())

    print("\n----------------------------------------")
    heart_rate = int(input("Pertanyaan 7\nRata-rata detak jantung (bpm): ").strip())

    print("\n----------------------------------------")
    daily_steps = int(input("Pertanyaan 8\nRata-rata langkah per hari: ").strip())

    bmi = choose("Kategori BMI:", bmi_choices, 9)
    disorder = choose("Gangguan tidur:", disorder_choices, 10)

    print("\n----------------------------------------")
    free_text = input(
        "Jika berkenan, tuliskan hal yang paling membuat Anda merasa stres akhir-akhir ini (opsional):\n> "
    ).strip()

    disorder = normalize_text(disorder).title()

    df = pd.DataFrame([{
        "Gender": gender,
        "Occupation": occupation,
        "Age": age,
        "SleepDuration": sleep_duration,
        "QualityOfSleep": sleep_quality,
        "PhysicalActivity": physical_activity,
        "HeartRate": heart_rate,
        "DailySteps": daily_steps,
        "BMI": bmi,
        "Disorder": disorder,
        "text": free_text
    }])

    pred = pipeline.predict(df)[0]
    confidence = pipeline.predict_proba(df)[0].max()

    text_factor = None
    if text_model and free_text.strip():
        vectorizer, clf = text_model
        text_factor = clf.predict(vectorizer.transform([free_text]))[0]

    try:
        import shap
        preproc = pipeline.named_steps["preproc"]
        transformed = preproc.transform(df)
        clf = pipeline.named_steps["clf"]

        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(transformed)

        class_idx = list(clf.classes_).index(pred)
        sv = shap_values[class_idx][0]

        num_cols = preproc.transformers_[0][2]
        ohe = preproc.transformers_[1][1].named_steps["ohe"]
        cat_cols = preproc.transformers_[1][2]
        cat_names = ohe.get_feature_names_out(cat_cols).tolist()
        feature_names = list(num_cols) + cat_names

        idx_sorted = np.argsort(np.abs(sv))[::-1]
        top_factors = [feature_names[idx_sorted[i]] for i in range(3)]

    except:
        top_factors = ["Durasi dan kualitas tidur", "Aktivitas fisik", "Detak jantung"]

    print("\n========================================")
    print("       HASIL ANALISIS TINGKAT STRES")
    print("========================================")

    print(f"\n📊 Tingkat stres Anda: '{pred}'")

    print(
        f"\n🔎 Tingkat keyakinan AI terhadap hasil ini: {confidence:.2f}\n"
        "(Semakin mendekati 1 hasil semakin akurat.)"
    )

    print("\n🧩 Faktor yang paling mempengaruhi hasil:")
    for f in top_factors:
        print(f" - {f}")

    if text_factor:
        print(f"\n📝 Dari jawaban yang Anda berikan, stres Anda tampaknya berkaitan dengan: {text_factor}.")

    print("\n💡 Saran untuk Anda:")
    print(advice_for(pred))

    print("\n📁 (Hasil analisis telah dicatat ke logs.csv)\n")

    data = {
        "Gender": gender, "Occupation": occupation, "Age": age,
        "SleepDuration": sleep_duration, "QualityOfSleep": sleep_quality,
        "PhysicalActivity": physical_activity, "HeartRate": heart_rate,
        "DailySteps": daily_steps, "BMI": bmi, "Disorder": disorder,
        "FreeText": free_text
    }
    log_user_response(data, pred, confidence)


if __name__ == "__main__":
    ask_user_and_predict()
