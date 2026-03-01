# Yllia Daily Notes

Lokalna aplikacja do prowadzenia dziennika głosowego z transkrypcją AI i przetwarzaniem przez lokalne modele językowe.

Nagrywasz myśli głosem → Whisper zamienia je na tekst → lokalny LLM przetwarza je według wybranego promptu.

---

## Funkcje

- **Nagrywanie notatek głosowych** — bezpośrednio w przeglądarce
- **Transkrypcja lokalna** — przez [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CPU lub CUDA)
- **Przetwarzanie LLM** — przez lokalny serwer zgodny z OpenAI API (LM Studio, Ollama, llama.cpp)
- **Baza promptów** — 5 wbudowanych + możliwość tworzenia własnych
- **Przeglądarka historii** — widok miesięczny wszystkich wpisów
- **Kopia bazy danych** — jednym kliknięciem z poziomu aplikacji
- **Dane lokalne** — wszystko przechowywane na Twoim dysku

---

## Wymagania

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/download.html) — wymagany przez faster-whisper i pydub
- (Opcjonalnie) NVIDIA GPU z CUDA — znacznie przyspiesza transkrypcję
- Serwer LLM zgodny z OpenAI API, np. [LM Studio](https://lmstudio.ai/)

---

## Instalacja

### 1. Klonowanie repozytorium

```bash
git clone https://github.com/twoj-username/yllia-daily-notes.git
cd yllia-daily-notes
```

### 2. Tworzenie środowiska wirtualnego

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Instalacja zależności

```bash
pip install -r requirements.txt
```

> **Uwaga dla użytkowników GPU:** Jeśli chcesz korzystać z CUDA, zainstaluj wcześniej odpowiednią wersję [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) i upewnij się, że PyTorch jest zainstalowany z obsługą CUDA. faster-whisper pobierze odpowiednie biblioteki automatycznie.

### 4. Instalacja ffmpeg

**Windows:**
```bash
winget install ffmpeg
# lub pobierz ręcznie z https://ffmpeg.org/download.html i dodaj do PATH
```

**Linux:**
```bash
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

### 5. Uruchomienie aplikacji

```bash
streamlit run app.py
```

Aplikacja otworzy się w przeglądarce pod adresem `http://localhost:8501`.

---

## Konfiguracja

### Whisper (transkrypcja)

W panelu bocznym, w sekcji **🎤 Whisper**:

| Ustawienie | Opis |
|---|---|
| Model | Rozmiar modelu (tiny → large-v3). Większy = dokładniejszy, wolniejszy. |
| Język | Język nagrań (pl, en, de, fr, auto). |
| Urządzenie | `cuda` dla GPU NVIDIA, `cpu` dla procesora. |
| Typ obliczeń | `float16` dla CUDA (szybki), `int8` dla CPU (oszczędny). |
| VAD Filter | Filtr aktywności głosowej — odcina ciszę. |

Pierwszy model jest pobierany automatycznie przy pierwszej transkrypcji. Domyślny model to `large-v3` (~3 GB). Rozmiar zależy od wybranego modelu (tiny ~75 MB, base ~145 MB, small ~465 MB, medium ~1,5 GB, large-v3 ~3 GB).

### LM Studio (generowanie opracowań)

1. Uruchom [LM Studio](https://lmstudio.ai/) i załaduj wybrany model
2. Włącz serwer API (Start Server) — domyślnie `http://127.0.0.1:1234`
3. W aplikacji wpisz adres endpointu i kliknij **🔍 Sprawdź i pobierz modele**
4. Wybierz model z listy

Aplikacja obsługuje każdy serwer zgodny z OpenAI Chat Completions API (LM Studio, Ollama z openai-compatible endpoint, llama.cpp server).

---

## Struktura danych

```
yllia-daily-notes/
├── app.py
├── modules/
│   ├── database.py
│   ├── transcription.py
│   └── llm.py
├── db/                    # Tworzone automatycznie, gitignored
│   └── journal.db
├── recordings/            # Tworzone automatycznie, gitignored
│   └── YYYY/MM/DD/
├── requirements.txt
└── README.md
```

Baza danych SQLite i nagrania audio są przechowywane lokalnie w katalogu projektu. Katalogi `db/` i `recordings/` są wykluczone z git.

---

## Prompty

Aplikacja zawiera 5 wbudowanych promptów:

| Prompt | Zastosowanie |
|---|---|
| **Na blog** | Formatuje notatkę jako post blogowy |
| **Do dziennika** | Przekształca w refleksyjny wpis do dziennika |
| **Esencja** | Wyciąga kluczowe myśli i cytaty |
| **Kreatywne** | Przetwarza strumień myśli w strukturowany tekst |
| **Główne punkty** | Lista wniosków, decyzji i zadań |

Możesz tworzyć własne prompty w zakładce **💡 Prompty**.

**Zmienne w promptach:**
- `{TRANSCRIPTION}` — tekst wybranej notatki
- `{ALL_DAY_TRANSCRIPTIONS}` — wszystkie notatki z danego dnia

---

## Licencja

MIT License

---

*Autor: Damian Siwicki — [Yllia Labs](https://yllialabs.com)*
