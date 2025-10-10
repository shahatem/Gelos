# Gelos 🎭

**Gelos** (Altgriechisch: γέλως, "Lachen") ist eine Python-Pipeline zur Klassifizierung von Lachern in Audiodateien mithilfe der GPT-4o-Audio-API von OpenAI.

## Überblick

Diese Pipeline analysiert MP3-Audiodateien mit Lachern und klassifiziert sie automatisch in drei Kategorien:

- **Natürlich**: Echtes, spontanes Lachen einer realen Person
- **Geschauspielert**: Gespieltes oder inszeniertes Lachen (z.B. für Film, Theater oder Comedy)
- **Synthetisch**: Künstlich generiertes oder stark bearbeitetes Lachen (z.B. durch KI oder digitale Bearbeitung)

## Features

✨ **Automatische Batch-Verarbeitung** von MP3-Dateien  
🔄 **Audio-Konvertierung** zu mono, 16 kHz WAV-Format  
🤖 **KI-gestützte Analyse** mit GPT-4o-Audio-API  
📊 **CSV-Export** mit Klassifizierung und Confidence-Scores  
🔐 **Sichere API-Key-Verwaltung** über .env-Datei  

## Installation

### Voraussetzungen

- Python 3.8 oder höher
- OpenAI API-Key ([hier erhalten](https://platform.openai.com/api-keys))
- FFmpeg (für PyDub Audio-Konvertierung)

#### FFmpeg Installation

**macOS** (mit Homebrew):
```bash
brew install ffmpeg
```

**Ubuntu/Debian**:
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Windows**:
Laden Sie FFmpeg von [ffmpeg.org](https://ffmpeg.org/download.html) herunter und fügen Sie es zu Ihrem PATH hinzu.

### Setup

1. **Repository klonen oder herunterladen**

2. **Virtuelle Umgebung erstellen** (empfohlen):
```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# oder
.venv\Scripts\activate     # Windows
```

3. **Abhängigkeiten installieren**:
```bash
pip install -r requirements.txt
```

4. **API-Key konfigurieren**:
```bash
cp .env.example .env
```

Öffnen Sie die `.env`-Datei und fügen Sie Ihren OpenAI API-Key ein:
```
OPENAI_API_KEY=sk-your-actual-api-key-here
```

## Verwendung

### Grundlegende Verwendung

1. **Legen Sie Ihre MP3-Dateien** in den Ordner `audio_input/`
   - Der Ordner wird automatisch erstellt, falls er nicht existiert

2. **Führen Sie das Skript aus**:
```bash
python classify_laughter.py
```

3. **Ergebnisse finden Sie**:
   - CSV-Datei im Ordner `output/` mit Zeitstempel
   - Konvertierte WAV-Dateien im Ordner `audio_converted/`

### Ausgabe

Die CSV-Datei enthält folgende Spalten:

| Spalte | Beschreibung |
|--------|--------------|
| `dateiname` | Name der ursprünglichen MP3-Datei |
| `kategorie` | Klassifizierung (natürlich, geschauspielert, synthetisch) |
| `confidence` | Confidence-Score (0.0 - 1.0) |
| `erklaerung` | Kurze Begründung der KI für die Klassifizierung |
| `verarbeitet_am` | Zeitstempel der Verarbeitung |

### Beispiel-Ausgabe

```
╔═══════════════════════════════════════════════════════════╗
║                    GELOS                                  ║
║         Lacher-Klassifizierungs-Pipeline                 ║
║              mit GPT-4o-Audio-API                         ║
╚═══════════════════════════════════════════════════════════╝

============================================================
Gefunden: 3 MP3-Datei(en)
============================================================

[1/3] Verarbeite: lachen_1.mp3
------------------------------------------------------------
Konvertiere: lachen_1.mp3
  → Konvertiert zu: lachen_1.wav
Analysiere: lachen_1.wav
  → Klassifizierung: natürlich (Confidence: 0.92)
✓ Erfolgreich verarbeitet

[2/3] Verarbeite: lachen_2.mp3
------------------------------------------------------------
...
```

## Projektstruktur

```
Gelos/
├── classify_laughter.py    # Hauptskript
├── requirements.txt         # Python-Abhängigkeiten
├── .env.example            # Beispiel-Umgebungsvariablen
├── .env                    # Ihre API-Key-Konfiguration (nicht in Git)
├── README.md               # Diese Datei
├── audio_input/            # Ordner für Input-MP3-Dateien
├── audio_converted/        # Ordner für konvertierte WAV-Dateien
└── output/                 # Ordner für CSV-Ergebnisse
```

## API-Kosten

Die Verwendung der GPT-4o-Audio-API verursacht Kosten. Bitte beachten Sie:

- Prüfen Sie die aktuellen Preise auf [OpenAI Pricing](https://openai.com/api/pricing/)
- Die Audio-API wird nach Tokens und Audio-Sekunden abgerechnet
- Testen Sie zunächst mit wenigen Dateien, um die Kosten abzuschätzen

## Technische Details

### Audio-Konvertierung

- **Format**: WAV (PCM)
- **Sample Rate**: 16 kHz
- **Kanäle**: Mono (1 Kanal)
- **Tool**: PyDub mit FFmpeg

### KI-Modell

- **Modell**: gpt-4o-audio-preview
- **Modalitäten**: Text und Audio
- **Eingabe**: WAV-Audiodatei + strukturierter Prompt
- **Ausgabe**: JSON mit Kategorie, Confidence und Erklärung

### Klassifizierungskriterien

Das Modell analysiert:
- Natürlichkeit und Spontaneität der Atmung
- Variation und Mikrofluktuationen in Tonhöhe und Lautstärke
- Authentizität der emotionalen Qualität
- Vorhandensein von Artefakten oder unnatürlichen Mustern

## Fehlerbehebung

### "Kein API-Key gefunden"
→ Stellen Sie sicher, dass die `.env`-Datei existiert und `OPENAI_API_KEY` gesetzt ist

### "FFmpeg not found"
→ Installieren Sie FFmpeg (siehe Installation oben)

### "Keine MP3-Dateien gefunden"
→ Legen Sie MP3-Dateien in den Ordner `audio_input/`

### API-Fehler
→ Prüfen Sie Ihr OpenAI-Konto auf ausreichendes Guthaben  
→ Stellen Sie sicher, dass Ihr API-Key gültig ist  
→ Überprüfen Sie Ihre Internetverbindung

## Lizenz

Dieses Projekt ist Open Source. Bitte beachten Sie die OpenAI [Terms of Use](https://openai.com/policies/terms-of-use) bei der Verwendung der API.

## Kontakt & Support

Bei Fragen oder Problemen:
- Prüfen Sie die [OpenAI API-Dokumentation](https://platform.openai.com/docs)
- Überprüfen Sie die Issue-Liste dieses Repositories

---

**Hinweis**: Dieses Projekt verwendet die GPT-4o-Audio-API, die sich noch in der Preview-Phase befinden kann. Die API-Spezifikationen können sich ändern.
