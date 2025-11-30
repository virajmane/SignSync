#!/usr/bin/env python3
"""
SignSync – Real-time ISL (Alphabets & Numbers) → Hindi speech
Run this from the repo root or from src/ with model.eim in ../edge_impulse/
"""

import os
import cv2
import threading
import time

from edge_impulse_linux.image import ImageImpulseRunner
import pyttsx3


# ------------ CONFIG ------------

# Path to your exported Edge Impulse model
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "edge_impulse", "model.eim")

# Confidence threshold to accept a prediction
CONFIDENCE_THRESHOLD = 0.85

# Map model labels -> Hindi text (EDIT THIS TO MATCH YOUR LABELS)
label_to_hindi = {
    # Alphabets
    "A": "ए",
    "B": "बी",
    "C": "सी",
    "D": "डी",
    "E": "ई",
    "F": "एफ",
    "G": "जी",
    "H": "एच",
    "I": "आई",
    "J": "जे",
    "K": "के",
    "L": "एल",
    "M": "एम",
    "N": "एन",
    "O": "ओ",
    "P": "पी",
    "Q": "क्यू",
    "R": "आर",
    "S": "एस",
    "T": "टी",
    "U": "यू",
    "V": "वी",
    "W": "डब्ल्यू",
    "X": "एक्स",
    "Y": "वाइ",
    "Z": "ज़ेड",

    # Numbers
    "0": "शून्य",
    "1": "एक",
    "2": "दो",
    "3": "तीन",
    "4": "चार",
    "5": "पाँच",
    "6": "छह",
    "7": "सात",
    "8": "आठ",
    "9": "नौ",

    # If you used any word labels instead of single chars, add them here:
    # "hello": "नमस्ते",
    # "thank_you": "धन्यवाद",
}

# ------------ GLOBALS ------------

runner = None
engine = pyttsx3.init()
last_spoken = ""
lock = threading.Lock()


# ------------ TTS ------------

def speak(text: str):
    """Speak text in a background thread, avoid repeating same output."""
    global last_spoken
    with lock:
        if text == last_spoken:
            return
        last_spoken = text
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"[TTS ERROR] {e}")


# ------------ MAIN LOOP ------------

def main():
    global runner

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found at: {MODEL_PATH}")
        return

    print(f"[INFO] Loading model from: {MODEL_PATH}")
    runner = ImageImpulseRunner(MODEL_PATH)

    try:
        model_info = runner.init()
        labels = model_info['model_parameters']['labels']

        print(f"[INFO] Loaded Edge Impulse model:")
        print(f"       Project: {model_info['project']['owner']} / {model_info['project']['name']}")
        print(f"       Labels: {labels}")
        print("")
        print("[INFO] Starting webcam. Press 'q' to quit.")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Could not open webcam")
            return

        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame")
                break

            # Convert BGR (OpenCV) -> RGB (Edge Impulse)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Edge Impulse Linux SDK handles resize & preprocessing internally
            res = runner.classify(rgb)

            classification = res["result"].get("classification", {})
            best_label = None
            best_conf = 0.0

            for label, conf in classification.items():
                if conf > best_conf:
                    best_label = label
                    best_conf = conf

            display_text = "No sign / low confidence"

            if best_label is not None and best_conf >= CONFIDENCE_THRESHOLD:
                hindi_text = label_to_hindi.get(best_label, None)
                if hindi_text:
                    display_text = f"{best_label} → {hindi_text} ({best_conf:.2f})"
                    # Fire TTS in a separate thread to avoid blocking video
                    threading.Thread(target=speak, args=(hindi_text,), daemon=True).start()
                else:
                    display_text = f"{best_label} ({best_conf:.2f})"
            else:
                # show top-1 anyway for debugging
                if best_label is not None:
                    display_text = f"{best_label} ({best_conf:.2f}) – below threshold"

            # FPS estimate
            current_time = time.time()
            fps = 1.0 / (current_time - prev_time) if current_time != prev_time else 0.0
            prev_time = current_time

            cv2.putText(frame, display_text, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("SignSync – ISL to Hindi", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"[FATAL] {e}")
    finally:
        if runner:
            runner.stop()
        try:
            engine.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
