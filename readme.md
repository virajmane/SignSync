# SignSync – Real-time Indian Sign Language to Hindi Speech Translator

A real-time edge-deployed AI system that recognizes Indian Sign Language
(Alphabets + Numbers) using a laptop webcam and converts it into spoken Hindi.

---

## 🎯 Problem

There are over **1.2 million deaf Indians** who primarily communicate using
Indian Sign Language (ISL).  
However, most speech-enabled systems are trained on English or ASL.

This creates a communication barrier in everyday situations:

- Hospitals
- Banks
- Schools
- Public offices

---

## 💡 Solution

SignSync enables **hands-free, camera-based ISL recognition**, running **offline
on Edge devices**, converting gesture to **real-time Hindi speech**.

---

## 🧠 Technical Architecture

| Component | Implementation |
|---------|----------------|
| ML Platform | Edge Impulse Studio |
| Model Type | Image classification (Transfer Learning) |
| Hardware | Any Linux machine / Raspberry Pi with camera |
| Language Output | Hindi Speech via pyttsx3 TTS |
| Dataset | Public ISL dataset (Kaggle) |

---

## 📊 Edge Impulse Project

🔗 Public project URL: **https://studio.edgeimpulse.com/studio/841480**

---

## 🛠 Setup & Installation

```bash
git clone https://github.com/virajmane/SignSync
cd SignSync
pip3 install -r requirements.txt
