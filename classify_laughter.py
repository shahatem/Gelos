#!/usr/bin/env python3
"""
Gelos - Lacher-Klassifizierungs-Pipeline mit GPT-4o-Audio-API

Dieses Skript verarbeitet MP3-Audiodateien mit Lachern und klassifiziert sie
in drei Kategorien: natürliches Lachen, geschauspielertes Lachen und synthetisches Lachen.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from pydub import AudioSegment
from openai import OpenAI
from dotenv import load_dotenv
import json
from datetime import datetime

# Laden der Umgebungsvariablen
load_dotenv()


class LaughterClassifier:
    """Klassifiziert Lacher in Audiodateien mit GPT-4o-Audio."""
    
    def __init__(self, api_key: str = None):
        """
        Initialisiert den Classifier.
        
        Args:
            api_key: OpenAI API Key. Falls None, wird OPENAI_API_KEY aus .env verwendet.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Kein API-Key gefunden. Bitte setzen Sie OPENAI_API_KEY in der .env-Datei "
                "oder übergeben Sie den Key direkt."
            )
        
        self.client = OpenAI(api_key=self.api_key)
        self.categories = ["natürlich", "geschauspielert", "synthetisch"]
        
    def convert_mp3_to_wav(self, mp3_path: Path, output_dir: Path) -> Path:
        """
        Konvertiert eine MP3-Datei in mono, 16 kHz WAV-Format.
        
        Args:
            mp3_path: Pfad zur MP3-Datei
            output_dir: Ausgabeverzeichnis für WAV-Dateien
            
        Returns:
            Pfad zur konvertierten WAV-Datei
        """
        print(f"Konvertiere: {mp3_path.name}")
        
        # Lade MP3-Datei
        audio = AudioSegment.from_mp3(str(mp3_path))
        
        # Konvertiere zu mono und 16 kHz
        audio = audio.set_channels(1)  # Mono
        audio = audio.set_frame_rate(16000)  # 16 kHz
        
        # Exportiere als WAV
        output_path = output_dir / f"{mp3_path.stem}.wav"
        audio.export(str(output_path), format="wav")
        
        print(f"  → Konvertiert zu: {output_path.name}")
        return output_path
    
    def classify_laughter(self, audio_path: Path) -> Tuple[str, float, str]:
        """
        Klassifiziert Lacher in einer Audiodatei mit GPT-4o-Audio.
        
        Args:
            audio_path: Pfad zur WAV-Audiodatei
            
        Returns:
            Tuple von (Kategorie, Confidence-Score, Erklärung)
        """
        print(f"Analysiere: {audio_path.name}")
        
        # Lese Audiodatei
        with open(audio_path, "rb") as audio_file:
            audio_data = audio_file.read()
        
        # Erstelle Prompt für die Klassifizierung
        prompt = """Analysiere das Lachen in dieser Audiodatei und klassifiziere es in eine der folgenden drei Kategorien:

1. **Natürlich**: Echtes, spontanes Lachen einer realen Person
2. **Geschauspielert**: Gespieltes oder inszeniertes Lachen einer realen Person (z.B. für Film, Theater oder Comedy)
3. **Synthetisch**: Künstlich generiertes oder stark bearbeitetes Lachen (z.B. durch KI oder digitale Bearbeitung)

Bitte antworte im folgenden JSON-Format:
{
    "kategorie": "natürlich" | "geschauspielert" | "synthetisch",
    "confidence": 0.0 bis 1.0,
    "erklaerung": "Kurze Begründung für die Klassifizierung"
}

Analysiere akustische Merkmale wie:
- Natürlichkeit und Spontaneität der Atmung
- Variation und Mikrofluktuationen in Tonhöhe und Lautstärke
- Authentizität der emotionalen Qualität
- Vorhandensein von Artefakten oder unnatürlichen Mustern
"""

        try:
            # Rufe GPT-4o-Audio-API auf
            # Hinweis: Die Audio-API von GPT-4o unterstützt die Analyse von Audiodateien
            response = self.client.chat.completions.create(
                model="gpt-4o-audio-preview",
                modalities=["text", "audio"],
                audio={"voice": "alloy", "format": "wav"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": audio_data.hex(),
                                    "format": "wav"
                                }
                            }
                        ]
                    }
                ]
            )
            
            # Parse Antwort
            response_text = response.choices[0].message.content
            
            # Versuche, JSON aus der Antwort zu extrahieren
            try:
                # Entferne mögliche Markdown-Formatierung
                if "```json" in response_text:
                    response_text = response_text.split("```json")[1].split("```")[0].strip()
                elif "```" in response_text:
                    response_text = response_text.split("```")[1].split("```")[0].strip()
                
                result = json.loads(response_text)
                kategorie = result.get("kategorie", "unbekannt")
                confidence = float(result.get("confidence", 0.5))
                erklaerung = result.get("erklaerung", "Keine Erklärung verfügbar")
                
            except (json.JSONDecodeError, ValueError) as e:
                print(f"  ⚠ Warnung: Konnte JSON nicht parsen: {e}")
                print(f"  Rohantwort: {response_text}")
                
                # Fallback: Versuche, Kategorie aus Text zu extrahieren
                kategorie = "unbekannt"
                for cat in self.categories:
                    if cat.lower() in response_text.lower():
                        kategorie = cat
                        break
                
                confidence = 0.5
                erklaerung = response_text[:200]  # Erste 200 Zeichen
            
            print(f"  → Klassifizierung: {kategorie} (Confidence: {confidence:.2f})")
            return kategorie, confidence, erklaerung
            
        except Exception as e:
            print(f"  ✗ Fehler bei der API-Anfrage: {e}")
            return "fehler", 0.0, str(e)
    
    def process_batch(
        self,
        input_dir: Path,
        output_dir: Path,
        converted_dir: Path,
        csv_output: Path
    ) -> pd.DataFrame:
        """
        Verarbeitet alle MP3-Dateien in einem Verzeichnis.
        
        Args:
            input_dir: Verzeichnis mit MP3-Dateien
            output_dir: Verzeichnis für Ausgabedateien
            converted_dir: Verzeichnis für konvertierte WAV-Dateien
            csv_output: Pfad zur CSV-Ausgabedatei
            
        Returns:
            DataFrame mit allen Ergebnissen
        """
        # Erstelle Verzeichnisse, falls sie nicht existieren
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        converted_dir.mkdir(parents=True, exist_ok=True)
        
        # Finde alle MP3-Dateien
        mp3_files = list(input_dir.glob("*.mp3"))
        
        if not mp3_files:
            print(f"⚠ Keine MP3-Dateien in {input_dir} gefunden.")
            return pd.DataFrame()
        
        print(f"\n{'='*60}")
        print(f"Gefunden: {len(mp3_files)} MP3-Datei(en)")
        print(f"{'='*60}\n")
        
        results = []
        
        for i, mp3_path in enumerate(mp3_files, 1):
            print(f"\n[{i}/{len(mp3_files)}] Verarbeite: {mp3_path.name}")
            print("-" * 60)
            
            try:
                # Konvertiere MP3 zu WAV
                wav_path = self.convert_mp3_to_wav(mp3_path, converted_dir)
                
                # Klassifiziere Lacher
                kategorie, confidence, erklaerung = self.classify_laughter(wav_path)
                
                # Speichere Ergebnis
                results.append({
                    "dateiname": mp3_path.name,
                    "kategorie": kategorie,
                    "confidence": confidence,
                    "erklaerung": erklaerung,
                    "verarbeitet_am": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
                
                print(f"✓ Erfolgreich verarbeitet")
                
            except Exception as e:
                print(f"✗ Fehler bei {mp3_path.name}: {e}")
                results.append({
                    "dateiname": mp3_path.name,
                    "kategorie": "fehler",
                    "confidence": 0.0,
                    "erklaerung": str(e),
                    "verarbeitet_am": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
        
        # Erstelle DataFrame und speichere als CSV
        df = pd.DataFrame(results)
        df.to_csv(csv_output, index=False, encoding="utf-8-sig")
        
        print(f"\n{'='*60}")
        print(f"✓ Verarbeitung abgeschlossen!")
        print(f"Ergebnisse gespeichert in: {csv_output}")
        print(f"{'='*60}\n")
        
        # Zeige Zusammenfassung
        print("\nZusammenfassung der Klassifizierung:")
        print("-" * 40)
        for kategorie in self.categories + ["fehler"]:
            count = len(df[df["kategorie"] == kategorie])
            if count > 0:
                print(f"  {kategorie.capitalize()}: {count}")
        
        # Zeige durchschnittliche Confidence
        valid_results = df[df["kategorie"] != "fehler"]
        if len(valid_results) > 0:
            avg_confidence = valid_results["confidence"].mean()
            print(f"\nDurchschnittliche Confidence: {avg_confidence:.2f}")
        
        return df


def main():
    """Hauptfunktion für die Batch-Verarbeitung."""
    
    print("""
╔═══════════════════════════════════════════════════════════╗
║                    GELOS                                  ║
║         Lacher-Klassifizierungs-Pipeline                 ║
║              mit GPT-4o-Audio-API                         ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    # Konfiguration
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = BASE_DIR / "audio_input"
    OUTPUT_DIR = BASE_DIR / "output"
    CONVERTED_DIR = BASE_DIR / "audio_converted"
    CSV_OUTPUT = OUTPUT_DIR / f"klassifizierung_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    # Prüfe, ob .env-Datei existiert
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        print("⚠ Keine .env-Datei gefunden!")
        print("Bitte erstellen Sie eine .env-Datei basierend auf .env.example")
        print("und fügen Sie Ihren OpenAI API-Key hinzu.\n")
        sys.exit(1)
    
    try:
        # Initialisiere Classifier
        classifier = LaughterClassifier()
        
        # Verarbeite alle Dateien
        results = classifier.process_batch(
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            converted_dir=CONVERTED_DIR,
            csv_output=CSV_OUTPUT
        )
        
        if len(results) > 0:
            print("\nErste Ergebnisse:")
            print(results.head().to_string())
        
    except Exception as e:
        print(f"\n✗ Fehler: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

