from fastapi import FastAPI, UploadFile, File
import face_recognition
import tempfile
import shutil
import os

app = FastAPI(title="Face Service", version="1.0.0")

@app.get("/")
def home():
    return {
        "status": True,
        "message": "Face service çalışıyor."
    }

@app.post("/extract-faces-file")
async def extract_faces_file(file: UploadFile = File(...)):
    temp_path = None

    try:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".jpg", ".jpeg", ".png", ".webp"]:
            return {
                "status": False,
                "message": "Desteklenmeyen dosya uzantısı."
            }

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            temp_path = tmp.name
            shutil.copyfileobj(file.file, tmp)

        image = face_recognition.load_image_file(temp_path)
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)

        faces = []

        for index, (location, encoding) in enumerate(zip(face_locations, face_encodings)):
            top, right, bottom, left = location

            faces.append({
                "face_index": index,
                "bbox": {
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "left": left
                },
                "encoding": encoding.tolist()
            })

        return {
            "status": True,
            "message": "İşlem tamamlandı.",
            "face_count": len(faces),
            "faces": faces
        }

    except Exception as e:
        return {
            "status": False,
            "message": f"Hata oluştu: {str(e)}"
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)