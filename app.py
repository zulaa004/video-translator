from pathlib import Path
import shutil, subprocess, uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from argostranslate import package, translate
import edge_tts

BASE = Path(__file__).parent
WORK = BASE / "work"
WORK.mkdir(exist_ok=True)
app = FastAPI(title="Video Orchuulagch")

app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2500:])

@app.post("/translate")
async def translate_video(video: UploadFile = File(...)):
    if not video.filename.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
        raise HTTPException(400, "MP4, MOV, MKV эсвэл WEBM файл оруулна уу.")
    job = uuid.uuid4().hex
    src = WORK / f"{job}_source.mp4"
    wav = WORK / f"{job}.wav"
    srt = WORK / f"{job}.srt"
    dubbed = WORK / f"{job}_voice.mp3"
    output = WORK / f"{job}_mongolian.mp4"
    with src.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    try:
        run(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
        model = WhisperModel("small", device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(wav), vad_filter=True)
        segments = list(segments)
        if not segments:
            raise RuntimeError("Яриа илэрсэнгүй.")

        # Argos Translate needs an installed English-to-Mongolian package.
        langs = translate.get_installed_languages()
        en = next((x for x in langs if x.code == "en"), None)
        mn = next((x for x in langs if x.code == "mn"), None)
        if not en or not mn:
            raise RuntimeError("Argos Translate-ийн English → Mongolian хэлний багцыг README-ийн заавраар суулгана уу.")
        translator = en.get_translation(mn)

        lines, voice_parts = [], []
        for i, seg in enumerate(segments, 1):
            translated = translator.translate(seg.text.strip())
            start = max(0, seg.start)
            end = max(start + 0.5, seg.end)
            def stamp(t):
                ms = int(t * 1000)
                h, ms = divmod(ms, 3600000)
                m, ms = divmod(ms, 60000)
                s, ms = divmod(ms, 1000)
                return f"{h:02}:{m:02}:{s:02},{ms:03}"
            lines += [str(i), f"{stamp(start)} --> {stamp(end)}", translated, ""]
            voice_parts.append((start, translated))
        srt.write_text("\n".join(lines), encoding="utf-8")

        # Generate speech segments and place them at their original timestamps.
        audio_files = []
        for i, (start, text) in enumerate(voice_parts):
            part = WORK / f"{job}_{i}.mp3"
            await edge_tts.Communicate(text, voice="mn-MN-YesuiNeural").save(str(part))
            audio_files.append((start, part))
        inputs = ["-i", str(src)]
        filters = []
        labels = []
        for i, (start, part) in enumerate(audio_files):
            inputs += ["-i", str(part)]
            delay = int(start * 1000)
            filters.append(f"[{i+1}:a]adelay={delay}|{delay}[a{i}]")
            labels.append(f"[a{i}]")
        filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0[dub]")
        # Keep original video; replace original audio with translated narration.
        run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters),
             "-map", "0:v:0", "-map", "[dub]", "-c:v", "copy", "-c:a", "aac",
             "-shortest", str(output)])
        return {
            "subtitle": f"/download/{srt.name}",
            "video": f"/download/{output.name}",
            "detected_language": info.language,
            "note": "Автомат орчуулга тул хадмал болон дууг шалгаж засварлаарай."
        }
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/download/{name}")
def download(name: str):
    path = WORK / Path(name).name
    if not path.exists():
        raise HTTPException(404, "Файл олдсонгүй.")
    return FileResponse(path, filename=path.name)
